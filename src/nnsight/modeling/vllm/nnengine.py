"""Run verified nnengine programs on an NNceptor vLLM engine.

A program travels to the engine as data: its ``ProgramIR`` encoded as JSON and
each request's bindings as raw tensor bytes, both inside one msgpack payload
under ``SamplingParams.extra_args["nnsight_program"]``. No code and no pickle
cross. The client side is `build_model_schema`, `compile_for` and
`prepare_program_request`; the worker side is `NNEngineRunnerBridge`, which
the model runner calls at four points of each step:

* ``prepare_inputs``: `admit` new requests, refuse a HOLISTIC prompt that
  chunked prefill split (`allow_chunked`), then `begin_step` groups the batch's
  program requests by ``(ir_hash, is_decode)`` and hooks the modules they touch.
* after the forward: `end_step` removes the hooks.
* the sampler: `on_logits` serves ``model.logits``.
* ``sample``: `on_samples` serves ``model.samples``, closes each group's step
  (state, saves, exports, ``stop_if``) and forces a stopped or failed
  request's token to its end-of-sequence id.

``collect_nnsight`` then hands each finished request's values home (`collect`).
A program error ends only its own requests: it becomes the request's
``error`` and is raised at the client.
"""

from __future__ import annotations

import copy
import hashlib
import inspect
import itertools
import struct
from functools import partial
from typing import Any, Callable, Iterable

import msgspec
import torch

from ...intervention.errors import capture_exception
from ...nnengine import (
    BatchLayout,
    BindingSpec,
    CheckpointEvictedError,
    CheckpointKey,
    CheckpointStore,
    CompiledProgram,
    ContinuationState,
    Factorizability,
    KVEffect,
    LRUCheckpointStore,
    ModelSchema,
    ProgramIR,
    StepExecutor,
    TraceFallback,
    decode_ir,
    derive_contract,
    encode_ir,
    needs_checkpoint,
    prefix_hash,
    prefix_hashes,
    resolve_cache_salt,
    run_module_calls,
    validate_request_bindings,
    verify_program,
)
from ...nnengine.dsl import ProgramTemplate
from ...nnengine.ir import with_hash

#: The ``extra_args`` key a program request carries its payload under.
PROGRAM_KEY = "nnsight_program"
#: The ``extra_args`` key listing the `ProgramRegistration` ids a plain request runs (one at most).
REGISTRATIONS_KEY = "nnsight_program_registrations"

_DTYPES = {
    str(dtype).removeprefix("torch."): dtype
    for dtype in (
        torch.bool, torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64,
        torch.float16, torch.bfloat16, torch.float32, torch.float64,
    )
}
_SHORT = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}  # the DSL's other dtype spellings
# Prompt logprobs give a request one logits row per prompt token; a program step serves one row per request.
_PROMPT_LOGPROBS = "A program request cannot ask for prompt_logprobs"


class _Binding(msgspec.Struct, frozen=True):
    name: str
    dtype: str
    shape: tuple[int, ...]
    data: bytes


class _Payload(msgspec.Struct, frozen=True):
    ir: bytes
    bindings: tuple[_Binding, ...]
    checkpoint_salt: str = ""  # program, bindings and cache salt: what a ContinuationState checkpoint is keyed under
    modules: tuple[tuple[str, str], ...] = ()  # (ModuleHandle binding, name `VLLM.attach` added the module under)


# A ModuleHandle mode, and the `rows` its attached module must have been registered with.
_ROWS = {"tokenwise": "token", "span": "span"}


# ---------------------------------------------------------------------------
# Client side
# ---------------------------------------------------------------------------


def _layer_order(module: torch.nn.Module, prefix: str) -> list[str]:
    # A ModuleList's items are the repeated blocks; a module holding none is one entry.
    if isinstance(module, torch.nn.ModuleList):
        return [f"{prefix}.{name}" if prefix else name for name, _ in module.named_children()]
    if not any(isinstance(m, torch.nn.ModuleList) for m in module.modules()):
        return [prefix] if prefix else [name for name, _ in module.named_children()]
    return [path for name, child in module.named_children() for path in _layer_order(child, f"{prefix}.{name}" if prefix else name)]


def build_model_schema(model: Any, *, config: Any = None, tokenwise: tuple[type, ...] | None = None) -> ModelSchema:
    """The ModelSchema of a VLLM model (or any Envoy): what the verifier checks programs against.

    ``layer_order`` lists the model's blocks in the order they are registered,
    which is the order vLLM's models run them in: each ModuleList's items (the
    decoder layers) and, around them, every module that holds no ModuleList
    (embeddings, final norm, head). ``tokenwise_modules`` are the modules of
    the classes `coalesce.tokenwise_classes` names (``tokenwise`` overrides
    them). ``config`` (a HF config) gives ``dims`` ``d`` and ``vocab``. The
    client and every worker build the same schema from the same architecture.
    """
    module = model._module
    if tokenwise is None:
        from .coalesce import tokenwise_classes

        always, norms = tokenwise_classes()
        tokenwise = always + norms
    names = frozenset(name for name, part in module.named_modules() if name and isinstance(part, tokenwise))
    return ModelSchema(layer_order=tuple(_layer_order(module, "")), tokenwise_modules=names, dims=_config_dims(config))


def _config_dims(config: Any) -> dict[str, int]:
    # A config that is no PretrainedConfig, or names no width or vocabulary, gives no dims: a program then cannot use them.
    from transformers import PretrainedConfig

    if not isinstance(config, PretrainedConfig):
        return {}
    text = config.get_text_config()
    present = set(vars(text)) | set(text.attribute_map)  # attribute_map: GPT-2's hidden_size is n_embd
    dims = {}
    if "hidden_size" in present:
        dims["d"] = int(text.hidden_size)
    if "vocab_size" in present:
        dims["vocab"] = int(text.vocab_size)
    return dims


def _canonical_path(model: Any, path: str) -> str:
    # Resolved through the Envoy tree, so a `rename=` alias lands on the module's own path.
    envoy = model
    try:
        for part in path.split("."):
            envoy = envoy[int(part)] if part.isdigit() else getattr(envoy, part)
    except (AttributeError, IndexError):
        return path  # no such module: the verifier names it
    return envoy.path.removeprefix(model.path).lstrip(".")


def canonical_paths(model: Any) -> Callable[[ProgramIR], ProgramIR]:
    """A ``rewrite`` for ``BoundProgram.trace`` that renames every module path the IR names to the model's own."""

    def node(item: Any) -> Any:
        attrs = dict(item.attrs)
        if "site" in attrs and attrs["site"]["module_path"]:
            attrs["site"] = {**attrs["site"], "module_path": _canonical_path(model, attrs["site"]["module_path"])}
        if "module" in attrs:
            attrs["module"] = _canonical_path(model, attrs["module"])
        return msgspec.structs.replace(item, attrs=attrs)

    def rewrite(ir: ProgramIR) -> ProgramIR:
        phases = {name: msgspec.structs.replace(graph, nodes=tuple(node(n) for n in graph.nodes)) for name, graph in ir.phases()}
        return with_hash(msgspec.structs.replace(ir, **phases))

    return rewrite


def compile_for(model: Any, program: Any, *, schema: ModelSchema, strict: bool) -> CompiledProgram | TraceFallback:
    """Trace ``program`` (a bound program, or a template with no compile-time kwargs) and verify it against ``schema``."""
    bound = program() if isinstance(program, ProgramTemplate) else program
    return bound.trace(schema=schema, strict=strict, rewrite=canonical_paths(model))


def _module_names(ir: ProgramIR, *, given: dict[str, Any]) -> tuple[tuple[str, str], ...]:
    # Each ModuleHandle binding's attached-module name; the module itself never travels.
    names = []
    for spec in sorted(ir.bindings, key=lambda s: s.name):
        if spec.kind != "module":
            continue
        if spec.name not in given:
            raise ValueError(f"{ir.name} needs bindings ['{spec.name}']")
        value = given[spec.name]
        if not isinstance(value, str) or not value:
            raise ValueError(
                f"Binding `{spec.name}` takes the name of a module added with VLLM.attach, got {type(value).__name__}: "
                "a module cannot be sent to a vLLM engine as data"
            )
        names.append((spec.name, value))
    return tuple(names)


def _pack_binding(spec: BindingSpec, value: Any) -> _Binding:
    name = spec.name
    # Cast to the declared dtype here: a Python float would otherwise travel as float32.
    dtype = None if spec.dtype is None else {**_DTYPES, **_SHORT}[spec.dtype]
    tensor = torch.as_tensor(value, dtype=dtype).detach().to("cpu").contiguous()
    dtype = str(tensor.dtype).removeprefix("torch.")
    if dtype not in _DTYPES:
        raise ValueError(f"Binding `{name}` has dtype {tensor.dtype}, which cannot be sent")
    return _Binding(name=name, dtype=dtype, shape=tuple(tensor.shape), data=tensor.reshape(-1).view(torch.uint8).numpy().tobytes())


def _unpack_binding(binding: _Binding) -> torch.Tensor:
    dtype = _DTYPES[binding.dtype]
    if any(size < 0 for size in binding.shape):
        raise ValueError(f"Binding `{binding.name}` has a negative dimension in shape {binding.shape}")
    if not binding.data:
        if 0 not in binding.shape:
            raise ValueError("Empty buffer for non-empty binding shape")
        return torch.empty(binding.shape, dtype=dtype)
    return torch.frombuffer(bytearray(binding.data), dtype=torch.uint8).view(dtype).reshape(binding.shape)


def prepare_program_request(
    prompt: Any,
    params: Any,
    *,
    compiled: CompiledProgram,
    bindings: dict[str, Any] | None,
    request_id: str,
    schema: ModelSchema | None = None,
    has_checkpoint: bool = False,
    attach_ids: dict[str, str] | None = None,
) -> tuple[Any, Any]:
    """``(prompt, params)`` that run ``compiled`` with ``bindings`` on a vLLM engine.

    The bindings are checked here on the CPU. The prompt's ``cache_salt`` and
    ``params.skip_reading_prefix_cache`` follow the program's contract
    (`resolve_cache_salt`): a pure or stateful write is salted by the program
    and a SHA-256 of its bindings, so requests that bind the same values share
    cached blocks; an opaque write is salted by ``request_id`` (random when
    empty). A caller's own salt is kept inside ours. ``has_checkpoint`` says
    the engine holds a ContinuationState for a prefix of this prompt (see
    `NNEngineRunnerBridge.has_checkpoint`), which lets a streaming, observing
    or stateful prefill read the prefix cache. ``params`` is copied.
    ``attach_ids`` maps an attached module's name to the nonce of its
    current attach (`VLLM.attach`); it enters the bindings' hash, so a name
    detached and attached again salts its requests apart from the old ones.
    """
    ir = compiled.ir
    packed, modules, binding_hash = _packed(ir, bindings or {}, schema=schema, attach_ids=attach_ids)
    prompt, params = _salted(
        prompt, params, contract=compiled.contract, binding_hash=binding_hash, request_id=request_id, has_checkpoint=has_checkpoint
    )
    checkpoint_salt = _checkpoint_salt(ir, binding_hash, prompt.get("cache_salt"))
    payload = msgspec.msgpack.encode(_Payload(ir=encode_ir(ir), bindings=packed, checkpoint_salt=checkpoint_salt, modules=modules))
    params.extra_args = {**(params.extra_args or {}), PROGRAM_KEY: payload}
    return prompt, params


def _packed(
    ir: ProgramIR, given: dict[str, Any], *, schema: ModelSchema | None, attach_ids: dict[str, str] | None
) -> tuple[tuple[_Binding, ...], tuple[tuple[str, str], ...], str]:
    # (packed tensor bindings, module names, the SHA-256 of both that salts the program's requests), checked here.
    modules = _module_names(ir, given=given)
    data = tuple(spec for spec in sorted(ir.bindings, key=lambda s: s.name) if spec.kind != "module")
    validate_request_bindings(msgspec.structs.replace(ir, bindings=data), given, schema=schema)
    packed = tuple(_pack_binding(spec, given[spec.name]) for spec in data)
    # A name this client did not attach (an operator's module bound without `VLLM.published`) has no nonce.
    attached = tuple((attach_ids or {}).get(name, "") for _, name in modules)
    return packed, modules, hashlib.sha256(msgspec.msgpack.encode((packed, modules, attached))).hexdigest()


def _checkpoint_salt(ir: ProgramIR, binding_hash: str, cache_salt: str | None) -> str:
    # A read-only program shares blocks natively, so its checkpoints are keyed by program and bindings too.
    return f"{ir.ir_hash}:{binding_hash}:{cache_salt or ''}"


def _salted(prompt: Any, params: Any, *, contract: Any, binding_hash: str, request_id: str, has_checkpoint: bool) -> tuple[dict, Any]:
    # The prompt and a copy of params, salted and kept off the prefix cache as the contract says (`resolve_cache_salt`).
    if params.n != 1:  # each sampled sequence would be a request of its own, under one engine id
        raise ValueError("A program request samples one sequence; set n=1")
    if params.prompt_logprobs is not None:
        raise ValueError(_PROMPT_LOGPROBS)
    salt, skip = resolve_cache_salt(contract, binding_hash=binding_hash, request_id=request_id, has_checkpoint=has_checkpoint)
    prompt = {"prompt": prompt} if isinstance(prompt, str) else dict(prompt)
    if salt is not None:
        prompt["cache_salt"] = salt if prompt.get("cache_salt") is None else f"{salt}:{prompt['cache_salt']}"
    params = copy.copy(params)
    # A caller's own reason to skip the cache survives.
    params.skip_reading_prefix_cache = skip or bool(params.skip_reading_prefix_cache)
    return prompt, params


class ProgramRegistration(msgspec.Struct, frozen=True):
    """A verified program installed on every worker by `VLLM.register_program`; `clear` removes it.

    Every request ``VLLM.generate`` submits while it is installed runs it (when
    several are, the one ``generate(programs=[name])`` names), and its
    outputs carry ``saves``, ``exports`` and ``stopped`` as `VLLM.run_program`'s do.
    """

    model: Any
    id: str
    name: str | None
    contract: Any
    binding_hash: str
    modules: tuple[str, ...]  # the attached modules its ModuleHandle bindings name

    def bind(self, prompt: Any, params: Any) -> tuple[dict, Any]:
        """``(prompt, params)`` that run this registration: salted as its contract says, carrying its id."""
        prompt, params = _salted(
            prompt, params, contract=self.contract, binding_hash=self.binding_hash, request_id="", has_checkpoint=False
        )
        params.extra_args = {**(params.extra_args or {}), REGISTRATIONS_KEY: [self.id]}
        return prompt, params

    def clear(self) -> None:
        """Remove the program from every worker; requests submitted from now on run without it."""
        from .registration import rpc

        held = self.model._program_registrations
        held[:] = [registration for registration in held if registration is not self]
        rpc(self.model, "nnengine_unregister", self.id)


def prepare_registration(
    compiled: CompiledProgram, bindings: dict[str, Any] | None, *, schema: ModelSchema, attach_ids: dict[str, str]
) -> tuple[bytes, str, tuple[str, ...]]:
    """The payload `VLLM.register_program` installs on every worker, packed once, the hash of its bindings, and the attached modules it binds.

    Its checkpoint key is the one `prepare_program_request` builds for a prompt
    with no salt of the caller's, so a `run_program` request sharing its
    cached blocks also sees the blocks its decodes marked unwritten.
    """
    ir = compiled.ir
    packed, modules, binding_hash = _packed(ir, bindings or {}, schema=schema, attach_ids=attach_ids)
    cache_salt, _ = resolve_cache_salt(compiled.contract, binding_hash=binding_hash)
    payload = _Payload(ir=encode_ir(ir), bindings=packed, checkpoint_salt=_checkpoint_salt(ir, binding_hash, cache_salt), modules=modules)
    return msgspec.msgpack.encode(payload), binding_hash, tuple(name for _, name in modules)


def checkpoint_salt_of(params: Any) -> str:
    """The key a prepared request's ContinuationState checkpoints are stored under."""
    return msgspec.msgpack.decode(params.extra_args[PROGRAM_KEY], type=_Payload).checkpoint_salt


# ---------------------------------------------------------------------------
# Worker side
# ---------------------------------------------------------------------------


class _Live(msgspec.Struct, frozen=True):
    request: Any  # the runner's Request: id, eos, error, named(), key()
    ir: ProgramIR | None  # None: admission failed, and `request.error` says why
    contract: Any
    bindings: dict[str, Any]
    prompt_len: int
    prompt_ids: tuple[int, ...] | None = None  # None for a prompt given as embeddings
    checkpoint_salt: str = ""
    recompute: bool = False  # preempted mid-decode: vLLM recomputes its KV as one prefill of prompt and output


class _Slot(msgspec.Struct, frozen=True):
    # One request's part of a group: batch row, its rows lo:hi of the token slab, the position of row lo, its prompt length.
    row: int
    lo: int
    hi: int
    start: int
    prompt: int


class _Rows(msgspec.Struct, frozen=True):
    # A group's rows of the engine's [T, ...] token slab: start:stop when contiguous, else `index`.
    start: int
    stop: int
    index: Any

    def take(self, tensor: torch.Tensor) -> torch.Tensor:
        # Always a copy: vLLM's fused add-norm later updates these buffers in place, and a program may hold a read.
        if self.index is not None:
            return tensor.index_select(0, self.index)
        return tensor[self.start : self.stop].clone()

    def put(self, tensor: torch.Tensor, value: torch.Tensor) -> None:
        if self.index is not None:
            tensor.index_copy_(0, self.index, value.to(tensor.dtype))
        else:
            tensor[self.start : self.stop].copy_(value)


class _Group(msgspec.Struct, frozen=True):
    executor: Any
    step: Any  # nnengine.OpenStep
    req_ids: tuple[str, ...]
    batch_rows: tuple[int, ...]
    tokens: _Rows
    modules: dict[str, Any]
    starts: tuple[int, ...]  # each request's first position this step


def _rows(positions: list[int], *, device: torch.device) -> _Rows:
    start = positions[0] if positions else 0
    if positions == list(range(start, start + len(positions))):
        return _Rows(start=start, stop=start + len(positions), index=None)
    return _Rows(start=0, stop=0, index=torch.tensor(positions, device=device))


def _replace(args: tuple, kwargs: dict, where: int | str, value: Any) -> tuple[tuple, dict]:
    if isinstance(where, int):
        return (*args[:where], value, *args[where + 1 :]), kwargs
    return args, {**kwargs, where: value}


class NNEngineRunnerBridge:
    """The worker half: admits program requests and runs their steps inside the engine's own forward.

    ``pipeline``, ``graphs`` and ``tensor_parallel`` describe the engine. A
    program is refused under pipeline parallelism (a stage holds only some
    sites) and on a CUDA-graph engine (hooks do not fire in a replay); under
    tensor parallelism a program may touch only the schema's blocks (a
    parallel layer inside one holds one rank's piece) and calls none of the
    model's modules. ``attached`` maps each name `VLLM.attach` added a module
    under to ``(module, rows)``; a ``ModuleHandle`` binding names one of them,
    which every rank holds whole.

    Prefix caching: a prefill that resumes at a cached prefix of
    ``num_computed_tokens`` restores the ContinuationState ``checkpoints``
    holds there (stored at the last two ``block_size`` boundaries of every
    prompt such a program prefills), when its contract needs one
    (`needs_checkpoint`). With none stored, or when a block of the prefix
    holds KV a program that writes did not write as its prefill would (a
    decode step filled it, or vLLM ran its rows after the program failed),
    the request fails with ``CheckpointEvictedError``. ``checkpoints=False``
    keeps none.

    A request vLLM preempts and resumes mid-prefill starts over. One
    preempted mid-decode continues when its program neither writes KV nor
    needs the whole prompt: vLLM's recompute runs unhooked, and its last row
    is the interrupted decode step. Any other resumed request fails.
    """

    def __init__(
        self,
        *,
        schema: ModelSchema,
        pipeline: bool = False,
        graphs: bool = False,
        tensor_parallel: bool = False,
        checkpoints: CheckpointStore | bool = True,
        block_size: int = 16,
    ) -> None:
        self.schema = schema
        self.blocks = frozenset(schema.layer_order)
        # Decoder blocks: the ModuleList items of layer_order, named by index. Only these pass (hidden_states, residual).
        self.stacked = frozenset(path for path in self.blocks if path.rpartition(".")[2].isdigit())
        self.pipeline, self.graphs, self.tensor_parallel = pipeline, graphs, tensor_parallel
        self.programs: dict[str, tuple[ProgramIR, Any]] = {}  # ir_hash -> verified (ir, contract)
        self.executors: dict[str, StepExecutor] = {}
        self.live: dict[str, _Live] = {}
        self.stopped: set[str] = set()
        self.open: dict[int, _Group] = {}
        self.logits: dict[int, torch.Tensor] = {}
        self.handles: list = []
        self.parameters: dict[torch.nn.Module, tuple[str, ...]] = {}  # a hooked module's forward parameter names
        self.width = 0  # rows in this step's token slab
        self.busy = False
        self.serial = 0
        # An empty store is falsy (len 0): compare to the flags, not truthiness.
        self.checkpoints: CheckpointStore | None = LRUCheckpointStore() if checkpoints is True else None if checkpoints is False else checkpoints
        self.block_size = block_size
        # Blocks a writing, checkpointed program's request had cached without its prefill writes: rows a decode step
        # filled, or rows vLLM ran after the program failed. Keyed like checkpoints.
        # ponytail: never shrinks; an entry may go only once vLLM evicted every block with its hash, which the runner does not see.
        self.unwritten_blocks: set[CheckpointKey] = set()
        self.hashers: dict[str, tuple[Any, int]] = {}  # such a request's running prefix hash and token count
        self.attached: dict[str, tuple[torch.nn.Module, str | None]] = {}  # kept by the runner's attach and detach
        self.registered: dict[str, bytes] = {}  # ProgramRegistration id -> its payload (`register`)

    # -- admission ----------------------------------------------------------

    def admit(
        self,
        request: Any,
        extra_args: dict,
        *,
        prompt_len: int,
        prompt_logprobs: int | None = None,
        prompt_token_ids: Iterable[int] | None = None,
    ) -> None:
        """Take a new request's program; a payload that fails to decode, verify or validate becomes ``request.error``.

        A request already live was preempted and is resumed (see the class).
        ``prompt_logprobs`` is the request's own setting, refused here so the
        request never joins a group that serves its logits.
        ``prompt_token_ids`` key its prefix checkpoints; without them it stores and restores none.
        """
        if request.id in self.live:
            self._resume(request)
            return
        try:
            if prompt_logprobs is not None:
                raise ValueError(_PROMPT_LOGPROBS)
            payload = msgspec.msgpack.decode(self._payload_of(extra_args), type=_Payload)
            ir, contract = self._verified(payload.ir)
            self._refuse(ir)
            bindings = {binding.name: _unpack_binding(binding) for binding in payload.bindings}
            # Through nnsight-serve, an owner's own names map to the names the engine holds its modules under.
            bindings.update(self._modules(ir, names=payload.modules, extra_args=extra_args))
            validate_request_bindings(ir, bindings, schema=self.schema, prompt_len=prompt_len)
        except Exception as error:  # a bad request must not take down the engine every tenant shares
            if request.error is None:
                request.error = capture_exception(error)
            self.live[request.id] = _Live(request=request, ir=None, contract=None, bindings={}, prompt_len=prompt_len)
            return
        ids = None if prompt_token_ids is None else tuple(prompt_token_ids)
        self.live[request.id] = _Live(
            request=request, ir=ir, contract=contract, bindings=bindings, prompt_len=prompt_len,
            prompt_ids=ids or None, checkpoint_salt=payload.checkpoint_salt,
        )
        if ids and self._marks_decode_blocks(contract):
            hasher = hashlib.sha256()
            hasher.update(struct.pack(f"<{len(ids)}q", *ids))
            self.hashers[request.id] = (hasher, len(ids))

    def register(self, registration_id: str, payload: bytes) -> None:
        """Install a `ProgramRegistration`'s payload: verified now, so a program the engine refuses, or that binds a
        module no `VLLM.attach` added with the rows its binding needs, raises at the client."""
        decoded = msgspec.msgpack.decode(payload, type=_Payload)
        ir, _ = self._verified(decoded.ir)
        self._refuse(ir)
        self._modules(ir, names=decoded.modules, extra_args={})
        self.registered[registration_id] = payload

    def unregister(self, registration_id: str) -> None:
        """Remove a registration; a request already admitted under it keeps running it."""
        self.registered.pop(registration_id, None)

    def _payload_of(self, extra_args: dict) -> bytes:
        if PROGRAM_KEY in extra_args:
            return extra_args[PROGRAM_KEY]
        ids = extra_args[REGISTRATIONS_KEY]
        if len(ids) != 1:
            raise ValueError(f"A request runs one nnengine program; it names {len(ids)} registrations")
        if ids[0] not in self.registered:
            raise ValueError(f"Registration {ids[0]} was cleared before this request reached the engine")
        return self.registered[ids[0]]

    def _modules(self, ir: ProgramIR, *, names: tuple[tuple[str, str], ...], extra_args: dict) -> dict[str, torch.nn.Module]:
        # The attached modules a request's ModuleHandle bindings name, each registered with the rows its mode needs.
        # Through nnsight-serve (the server sets both keys) a request reaches only its owner's own modules, by the
        # names it attached them under, and the operator's published ones; never another owner's held name.
        serve = "nnsight_aliases" in extra_args
        aliases = extra_args["nnsight_aliases"] if serve else {}
        published = set(extra_args["nnsight_published"]) if serve else set()
        specs = {spec.name: spec for spec in ir.bindings if spec.kind == "module"}
        found = {}
        for binding, given in names:
            if binding not in specs:
                raise ValueError(f"`{binding}` is not a ModuleHandle binding of {ir.name}")
            if serve and given not in aliases and given not in published:
                raise ValueError(f"Binding `{binding}` names `{given}`, which is neither this owner's module nor a published one")
            name = aliases.get(given, given)
            if name not in self.attached:
                raise ValueError(f"Binding `{binding}` names `{name}`, which no VLLM.attach added to this engine")
            module, rows = self.attached[name]
            mode = specs[binding].module_mode
            if rows != _ROWS[mode]:
                raise ValueError(
                    f"Binding `{binding}` is ModuleHandle[{mode!r}], which needs a module attached with rows={_ROWS[mode]!r}; "
                    f"`{name}` was attached with rows={rows!r}"
                )
            found[binding] = module
        return found

    def _marks_decode_blocks(self, contract: Any) -> bool:
        # A decode step's KV need not be what a prefill of the same tokens writes (a prefill-only write,
        # or one that reads state the decode advanced), and vLLM caches the blocks decode fills.
        # ponytail: also marks a step program whose decode writes exactly what its prefill does.
        writes = (contract.prefill_kv_effect, contract.decode_kv_effect) != (KVEffect.READ_ONLY, KVEffect.READ_ONLY)
        return self.checkpoints is not None and needs_checkpoint(contract) and writes

    def _resume(self, request: Any) -> None:
        old = self.live[request.id]
        live = self.live[request.id] = msgspec.structs.replace(old, request=request)
        if old.request.error is not None:
            request.error = old.request.error
            return
        executor = self.executors.get(live.ir.ir_hash)
        if executor is None or request.id not in executor.continuations:
            return  # preempted before its first step: nothing ran
        held = executor.export_state(request.id).computed_tokens
        contract = live.contract
        if contract.prefill_factorizability is Factorizability.HOLISTIC or not live.prompt_len:
            reason = "its program needs the whole prompt" if live.prompt_len else "its prompt was given as embeddings"
        elif held < live.prompt_len:  # mid-prefill: nothing it returns is final yet, so it starts over
            executor.reset_state(request.id)
            self.stopped.discard(request.id)
            return
        elif (contract.prefill_kv_effect, contract.decode_kv_effect) == (KVEffect.READ_ONLY, KVEffect.READ_ONLY):
            self.live[request.id] = msgspec.structs.replace(live, recompute=True)
            return
        else:
            reason = "its program wrote KV that vLLM's recompute would not reproduce"
        self._fail_requests([request.id], RuntimeError(f"Request was preempted and resumed; {reason}"))

    def _verified(self, blob: bytes) -> tuple[ProgramIR, Any]:
        ir = decode_ir(blob)  # checks the hash against the content
        if ir.ir_hash not in self.programs:
            result = verify_program(ir, schema=self.schema)
            if not result.ok:
                raise ValueError(f"The engine refused the program: [{result.rule}] line {result.source_line}: {result.reason}")
            self.programs[ir.ir_hash] = (ir, derive_contract(ir, schema=self.schema))
        return self.programs[ir.ir_hash]

    def _refuse(self, ir: ProgramIR) -> None:
        if ir.backward is not None:
            raise ValueError(f"{ir.name} has a backward phase, which a vLLM engine does not run")
        if self.pipeline:
            raise ValueError("nnengine programs do not run under pipeline parallelism")
        if self.graphs:
            raise ValueError("nnengine programs need an eager engine; this one replays CUDA graphs (taps)")
        if not self.tensor_parallel:
            return
        for _, graph in ir.phases():
            for node in graph.nodes:
                # A block's output is whole on every rank; a parallel layer inside one holds this rank's piece.
                # An attached module (a ModuleHandle binding) is whole on every rank too.
                path = node.attrs["site"]["module_path"] if "site" in node.attrs else ""
                model_call = node.op == "call_module" and "module" in node.attrs
                if model_call or (path and path not in self.blocks):
                    where = node.attrs["module"] if model_call else path
                    raise ValueError(f"{ir.name} reaches `{where}`, which under tensor parallelism holds one rank's piece")

    def allow_chunked(self, request: Any) -> bool:
        """Whether chunked prefill may split this program request's prompt: yes unless its prefill is HOLISTIC."""
        live = self.live[request.id]
        return live.contract is None or live.contract.prefill_factorizability is not Factorizability.HOLISTIC

    # -- one step -----------------------------------------------------------

    def begin_step(self, batch: Any, model_module: torch.nn.Module) -> None:
        """Group this step's program requests by ``(ir_hash, is_decode)``, open each group's step, and hook its modules."""
        self._fail_open(RuntimeError("The engine's previous step ended before sampling"))
        self.width = int(batch.num_tokens_after_padding)
        buckets: dict[tuple[str, bool, tuple], list[_Slot]] = {}
        starts = batch.query_start_loc_np
        for row, req_id in enumerate(batch.req_ids):
            live = self.live.get(req_id)
            if live is None or live.ir is None or live.request.error is not None or req_id in self.stopped:
                continue
            lo, hi, computed = int(starts[row]), int(starts[row + 1]), int(batch.num_computed_tokens_np[row])
            prefill_len, decode = int(batch.prefill_len_np[row]), not bool(batch.is_prefilling_np[row])
            if decode and live.ir.decode is None:
                continue
            # A prompt given as embeddings was admitted with no length (0) to compare against.
            if live.prompt_len and prefill_len != live.prompt_len:
                if not live.recompute:
                    self._fail_requests([req_id], RuntimeError("vLLM preempted this request; its program does not run on the recompute"))
                    continue
                if computed + hi - lo < prefill_len:
                    continue  # recomputing KV the program already read, unhooked
                lo, computed, decode = hi - 1, computed + hi - lo - 1, True  # the last row is the decode step preemption cut off
            if not decode and not self._restore(req_id, live, computed=computed, model_module=model_module):
                continue
            # One group binds one module per ModuleHandle (the executor calls it once over the group's rows). Keyed by
            # the module objects, not names: a name detached and attached again while a request runs is another module.
            # Paired with the binding name and sorted, since a payload may list its bindings in any order.
            modules = tuple((k, id(v)) for k, v in sorted(live.bindings.items()) if isinstance(v, torch.nn.Module))
            buckets.setdefault((live.ir.ir_hash, decode, modules), []).append(
                _Slot(row=row, lo=lo, hi=hi, start=computed, prompt=live.prompt_len or prefill_len)
            )
        for (ir_hash, decode, _), slots in buckets.items():
            self._open_group(batch, model_module, ir_hash=ir_hash, decode=decode, slots=slots)
        modules = {path: module for group in self.open.values() for path, module in group.modules.items()}
        sites = {site for group in self.open.values() for site in group.step.sites}
        for path, port in sorted(sites):
            if port == "input":
                hook = modules[path].register_forward_pre_hook(partial(self._pre_hook, path), with_kwargs=True)
            else:
                hook = modules[path].register_forward_hook(partial(self._post_hook, path))
            self.handles.append(hook)

    def _executor(self, ir_hash: str, model_module: torch.nn.Module) -> StepExecutor:
        if ir_hash not in self.executors:
            self.executors[ir_hash] = StepExecutor(model_module, self.programs[ir_hash][0])
        return self.executors[ir_hash]

    def _restore(self, req_id: str, live: _Live, *, computed: int, model_module: torch.nn.Module) -> bool:
        # A prefill's first step at a cached prefix: restore the checkpoint there, or fail closed. False: the request failed.
        try:
            executor = self._executor(live.ir.ir_hash, model_module)
            if computed == 0 or req_id in executor.continuations or not needs_checkpoint(live.contract):
                return True
            executor.import_state(req_id, self._checkpoint(live, prefix_len=computed))
        except Exception as error:
            self._fail_requests([req_id], error, starts=[computed])
            return False
        return True

    def _checkpoint(self, live: _Live, *, prefix_len: int) -> ContinuationState:
        where = f"the cached prefix of {prefix_len} tokens"
        if self.checkpoints is None or live.prompt_ids is None:
            raise CheckpointEvictedError(f"{where} has no ContinuationState: this engine keeps no checkpoints for this prompt")
        hashes = prefix_hashes(live.prompt_ids[:prefix_len], block_size=self.block_size)
        if len(hashes) * self.block_size != prefix_len:
            raise CheckpointEvictedError(f"{where} does not end at a {self.block_size}-token block boundary")
        for k, digest in enumerate(hashes, 1):
            if CheckpointKey(salt=live.checkpoint_salt, prefix_len=k * self.block_size, prefix_hash=digest) in self.unwritten_blocks:
                raise CheckpointEvictedError(
                    f"{where} holds a block filled by a decode step or by a failed request, whose KV a prefill of its tokens would not reproduce"
                )
        state = self.checkpoints.get(CheckpointKey(salt=live.checkpoint_salt, prefix_len=prefix_len, prefix_hash=hashes[-1]))
        if state is None:
            raise CheckpointEvictedError(f"{where} has no ContinuationState stored (evicted, or never prefilled by this program)")
        return state

    def _cuts(self, req_ids: tuple[str, ...]) -> dict[str, tuple[int, ...]]:
        # Where a prefill stores checkpoints: the block boundary a repeat of the prompt resumes at (vLLM always
        # recomputes the last token), and the one a longer prompt extending it resumes at.
        if self.checkpoints is None:
            return {}
        out = {}
        for req in req_ids:
            live, size = self.live[req], self.block_size
            if live.prompt_ids is not None and needs_checkpoint(live.contract):
                n = len(live.prompt_ids)
                out[req] = tuple({(n - 1) // size * size, n // size * size} - {0})
        return out

    def _open_group(self, batch: Any, model_module: torch.nn.Module, *, ir_hash: str, decode: bool, slots: list[_Slot]) -> None:
        req_ids = tuple(batch.req_ids[slot.row] for slot in slots)
        ends = list(itertools.accumulate(slot.hi - slot.lo for slot in slots))
        layout = BatchLayout(
            req_ids=req_ids,
            spans=tuple(zip([0, *ends[:-1]], ends)),
            prompt_lengths=tuple(slot.prompt for slot in slots),
            chunk_starts=tuple(slot.start for slot in slots),
            is_decode=decode,
            decode_steps=tuple(slot.start - slot.prompt for slot in slots) if decode else (),
        )
        device = batch.input_ids.device
        try:
            executor = self._executor(ir_hash, model_module)
            bindings = {req: self.live[req].bindings for req in req_ids}
            step = executor.begin(layout=layout, bindings=bindings, device=device, snapshots=None if decode else self._cuts(req_ids))
            modules = {path: model_module.get_submodule(path) for path, _ in step.sites}
        except Exception as error:
            self._fail_requests(req_ids, error, starts=layout.chunk_starts)
            return
        positions = [i for slot in slots for i in range(slot.lo, slot.hi)]
        self.serial += 1
        self.open[self.serial] = _Group(
            executor=executor,
            step=step,
            req_ids=req_ids,
            batch_rows=tuple(slot.row for slot in slots),
            tokens=_rows(positions, device=device),
            modules=modules,
            starts=layout.chunk_starts,
        )

    def _argument(self, module: torch.nn.Module, args: tuple, kwargs: dict, name: str) -> int | str | None:
        # Where the forward got its argument `name`: a keyword, a position, or None when not given.
        if module not in self.parameters:  # the class's forward, unbound: `self` first whether or not nnsight wraps it
            self.parameters[module] = tuple(inspect.signature(type(module).forward).parameters)[1:]
        if name in kwargs:
            return name
        given = self.parameters[module][: len(args)]
        return given.index(name) if name in given else None

    def _pre_hook(self, path: str, module: torch.nn.Module, args: tuple, kwargs: dict) -> tuple | None:
        # `.input` is the argument vLLM names `hidden_states` (a Llama layer's first is `positions`), else the first.
        # A decoder block also given a `residual` tensor shows `hidden_states + residual` (the stream it will form).
        try:
            where = self._argument(module, args, kwargs, "hidden_states")
            if where is None:
                where = 0 if args else next(iter(kwargs))
            other = self._argument(module, args, kwargs, "residual") if path in self.stacked else None
        except Exception as error:  # no argument to read: the groups waiting here fail, not the forward
            self._fail_where(path, error)
            return None
        hidden = args[where] if isinstance(where, int) else kwargs[where]
        residual = None if other is None else (args[other] if isinstance(other, int) else kwargs[other])
        paired = isinstance(residual, torch.Tensor)
        new = self._visit_all((path, "input"), (hidden, residual) if paired else hidden)
        if new is None:
            return None
        args, kwargs = _replace(args, kwargs, where, new[0] if paired else new)
        return _replace(args, kwargs, other, new[1]) if paired else (args, kwargs)

    def _post_hook(self, path: str, _module: torch.nn.Module, _args: tuple, output: Any) -> Any:
        return self._visit_all((path, "output"), output)

    def _visit_all(self, key: tuple[str, str], value: Any) -> Any:
        # Returns the value the forward continues with, or None to keep `value`. A write replaces the
        # tensor (cloned once per hook call) rather than editing it: the caller may hold it as a residual.
        # A program sees one tensor per site. A tuple shows its token tensor, a 2D+ one before a 1D one (a
        # linear layer's (out, bias) when out_features is the token count). A decoder block's
        # (hidden_states, residual) shows their sum, the residual stream, and a write stores (new, 0) so the
        # fused add forms exactly `new`. Any other pair, such as an RMSNorm's (normed, residual), shows slot 0.
        # ponytail: three or more token tensors are refused; a per-site structure map would lift that.
        if self.busy:  # a module a program calls fires hooks of its own; they are not sites
            return None
        items = value if isinstance(value, tuple) else (value,)
        tokens = [i for i, t in enumerate(items) if isinstance(t, torch.Tensor) and t.dim() and t.shape[0] == self.width]
        slots = [i for i in tokens if items[i].dim() >= 2] or tokens
        stream = len(slots) == 2 and key[0] in self.stacked and items[slots[0]].shape == items[slots[1]].shape
        if len(slots) == 2 and not stream:
            slots = slots[:1]
        fresh: dict[int, torch.Tensor] = {}
        self.busy = True
        try:
            if len(slots) != 1 and not stream:
                for serial in [serial for serial, group in self.open.items() if key in group.step.sites]:
                    self._fail(serial, RuntimeError(f"{key[0]}.{key[1]} holds {len(slots)} token tensors; a program site holds one"))
            else:
                for serial, (got, new) in self._wave(key=key, items=items, slots=slots, stream=stream).items():
                    self._write_back(serial=serial, key=key, got=got, new=new, items=items, slots=slots, stream=stream, fresh=fresh)
        finally:
            self.busy = False
        if not fresh:
            return None
        out = tuple(fresh.get(i, item) for i, item in enumerate(items))
        return out if isinstance(value, tuple) else out[0]

    def _wave(self, *, key: tuple[str, str], items: tuple, slots: list[int], stream: bool) -> dict[int, tuple]:
        # Every group at this site visits it; with two or more, their module calls are answered a wave at a time
        # (`run_module_calls`, one call per module over all their rows) until each has finished the site.
        serials = [serial for serial, group in self.open.items() if key in group.step.sites]
        coalesce = len(serials) > 1
        held: dict[int, tuple] = {}  # serial -> (rows read, the rows the forward continues with)
        for serial in serials:
            group = self.open[serial]
            try:
                got = group.tokens.take(items[slots[0]])
                if stream:
                    got = got + group.tokens.take(items[slots[1]])
                held[serial] = (got, group.step.visit(key, got, coalesce=coalesce))
            except Exception as error:
                self._fail(serial, error)
        while waiting := [serial for serial in held if self.open[serial].step.waiting]:
            errors = run_module_calls([self.open[serial].step for serial in waiting])
            for index, serial in enumerate(waiting):
                try:
                    if index in errors:
                        raise errors[index]
                    got, new = held[serial]
                    held[serial] = (got, self.open[serial].step.visit(key, new, coalesce=True))
                except Exception as error:
                    del held[serial]
                    self._fail(serial, error)
        return held

    def _write_back(
        self, *, serial: int, key: tuple[str, str], got: Any, new: Any, items: tuple, slots: list[int], stream: bool, fresh: dict
    ) -> None:
        if new is got:
            return
        group = self.open[serial]
        try:
            if not isinstance(new, torch.Tensor) or new.shape != got.shape:
                raise RuntimeError(f"A write to {key[0]}.{key[1]} must keep the shape {tuple(got.shape)} of the rows it replaces")
            for i, part in zip(slots, (new, torch.zeros_like(new)) if stream else (new,)):
                group.tokens.put(fresh.setdefault(i, items[i].clone()), part)
        except Exception as error:
            self._fail(serial, error)

    def end_step(self) -> None:
        """Remove this step's hooks (the forward is over)."""
        handles, self.handles = self.handles, []
        for handle in handles:
            handle.remove()

    def on_logits(self, logits: torch.Tensor, batch: Any) -> torch.Tensor:
        """Serve ``model.logits`` (one row per request) to the open groups; returns ``logits``, edited in place."""
        cu = batch.cu_num_logits_np
        for serial, group in list(self.open.items()):
            try:
                if any(int(cu[row + 1]) - int(cu[row]) != 1 for row in group.batch_rows):
                    raise RuntimeError("A request has other than one logits row this step")
                index = torch.tensor([int(cu[row]) for row in group.batch_rows], device=logits.device)
                rows = logits.index_select(0, index)
                new = group.step.visit(("", "logits"), rows)
                if new is not rows:
                    logits.index_copy_(0, index, new.to(logits.dtype))
                self.logits[serial] = new
            except Exception as error:
                self._fail(serial, error)
        return logits

    def on_samples(self, sampled: torch.Tensor, batch: Any) -> torch.Tensor:
        """Serve ``model.samples``, close every open group's step, and end stopped or failed requests.

        ``sampled`` is vLLM's ``[num_reqs, 1]`` ids, edited in place: a request
        a ``stop_if`` stopped, or whose program failed, samples its
        end-of-sequence id, which finishes it.
        """
        ids = sampled[:, 0]
        for serial, group in list(self.open.items()):
            try:
                index = torch.tensor(group.batch_rows, device=ids.device)
                rows = ids.index_select(0, index)
                new = group.step.visit(("", "samples"), rows)
                if new is not rows:
                    ids.index_copy_(0, index, new.to(ids.dtype))
                logits = self.logits.pop(serial, torch.empty(0))
                result = group.executor.end(group.step, logits=logits, samples=new)
                self.stopped |= result.stopped
                self._store(result.snapshots)
                del self.open[serial]
            except Exception as error:
                self._fail(serial, error)
        for row, req_id in enumerate(batch.req_ids):
            live = self.live.get(req_id)
            if live is not None and live.request.eos is not None and (live.request.error is not None or req_id in self.stopped):
                ids[row] = live.request.eos
        self._mark_decode_blocks(ids, batch)
        return sampled

    def _store(self, snapshots: dict[str, dict[int, ContinuationState]]) -> None:
        for req_id, states in snapshots.items():
            live = self.live[req_id]
            for prefix_len, state in states.items():
                key = CheckpointKey(salt=live.checkpoint_salt, prefix_len=prefix_len, prefix_hash=prefix_hash(live.prompt_ids[:prefix_len]))
                self.checkpoints.put(key, state)

    def _mark_decode_blocks(self, ids: torch.Tensor, batch: Any) -> None:
        # Each token a tracked request keeps extends its sequence; a block that fills past the prompt held decode rows.
        rows = [
            row for row, req_id in enumerate(batch.req_ids)
            if req_id in self.hashers
            and int(batch.num_computed_tokens_np[row]) + int(batch.num_scheduled_tokens[row]) >= int(batch.prefill_len_np[row])
        ]
        if not rows:
            return
        for row, token in zip(rows, ids.index_select(0, torch.tensor(rows, device=ids.device)).tolist()):
            req_id = batch.req_ids[row]
            hasher, count = self.hashers[req_id]
            hasher.update(struct.pack("<q", token))
            self.hashers[req_id] = (hasher, count + 1)
            if (count + 1) % self.block_size == 0:
                live = self.live[req_id]
                self.unwritten_blocks.add(CheckpointKey(salt=live.checkpoint_salt, prefix_len=count + 1, prefix_hash=hasher.hexdigest()))

    def has_checkpoint(self, salt: str, token_ids: Iterable[int]) -> bool:
        """Whether a ContinuationState is stored under ``salt`` for a block-aligned prefix of ``token_ids`` shorter than all of it."""
        found = None if self.checkpoints is None else self.checkpoints.match_prefix(salt=salt, token_ids=tuple(token_ids), block_size=self.block_size)
        return found is not None

    def clear_checkpoints(self) -> None:
        """Forget every stored checkpoint (`unwritten_blocks` stays: those blocks may still be cached)."""
        if self.checkpoints is not None:
            self.checkpoints.clear()

    def _fail(self, serial: int, error: Exception) -> None:
        group = self.open.pop(serial)
        self.logits.pop(serial, None)
        self._fail_requests(group.req_ids, error, starts=group.starts)

    def _fail_where(self, path: str, error: Exception) -> None:
        for serial in [serial for serial, group in self.open.items() if (path, "input") in group.step.sites]:
            self._fail(serial, error)

    def _fail_requests(self, req_ids: Iterable[str], error: Exception, *, starts: Iterable[int] | None = None) -> None:
        # `starts`: where each request's rows the program no longer runs begin (default: its first token).
        for req_id, start in zip(req_ids, starts or itertools.repeat(0)):
            request = self.live[req_id].request
            if request.error is None:
                request.error = capture_exception(error)
            if req_id in self.hashers:  # vLLM still computes and caches the rest of its prompt, unwritten
                live = self.live[req_id]
                for k, digest in enumerate(prefix_hashes(live.prompt_ids, block_size=self.block_size), 1):
                    if k * self.block_size > start:
                        self.unwritten_blocks.add(CheckpointKey(salt=live.checkpoint_salt, prefix_len=k * self.block_size, prefix_hash=digest))

    def _fail_open(self, error: Exception) -> None:
        for serial in list(self.open):
            self._fail(serial, error)

    # -- collection ---------------------------------------------------------

    def collect(self, req_ids: Iterable[str], finalize_ids: Iterable[str]) -> dict[str, dict]:
        """``{engine_id: {"saves", "exports", "stopped"}}`` for the program requests ``req_ids`` or ``finalize_ids`` name.

        Ids are matched the way the runner's ``Request.named`` matches them.
        A finalized request is forgotten. Errors travel on ``request.error``.
        """
        finalize = set(finalize_ids)
        wanted = set(req_ids) | finalize
        out: dict[str, dict] = {}
        for req_id, live in list(self.live.items()):
            if not live.request.named(wanted):
                continue
            done = live.request.named(finalize)
            executor = None if live.ir is None else self.executors.get(live.ir.ir_hash)
            values = {"saves": {}, "exports": {}, "stopped": req_id in self.stopped}
            if executor is not None:
                result = executor.output(req_id, release=done)
                values.update(saves=result.saves, exports=result.exports)
            out[live.request.key(wanted)[0]] = values
            if done:
                del self.live[req_id]
                self.stopped.discard(req_id)
                self.hashers.pop(req_id, None)
        return out
