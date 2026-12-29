"""Running a verified program on a HuggingFace ``TransformersModel`` or a plain ``NNsight`` model.

The interpreter (``program/interpret.py``) works on *token rows*: every
request's real tokens back to back, ``[N, ...]``. A HuggingFace forward works
on a padded batch, ``[B, T, ...]``, where a short prompt sits beside a long one
behind padding. This module is the bridge between the two, and the driver of
the forward passes:

- **Rows.** The attention mask marks each request's real tokens. A site read
  gathers ``act[mask]`` into ``[N, ...]`` rows; a write scatters new rows back
  into a clone (``updated[mask] = rows``), so padding is never read or
  written, and a short prompt gets the same values batched with a long one as
  alone. ``positions`` and ``prompt_len`` come from the mask too, so they are
  the same under left padding (decoders) and right padding (encoders).
- **Sites.** Every module of the envoy tree already hands its first input,
  skip gate and output to the model's interleaver (its controller, see
  ``intervention/source.py``). For one forward the interleaver's ``handle``
  is the step's: a location the phase touches is offered to the program and
  continues with whatever it wrote; any other passes straight through. The
  module's first tensor is the site when it returns a tuple or a
  ``ModelOutput``. A site may live on another device than the batch (a
  ``device_map`` model): its rows are gathered there and served on the
  batch's device.
- **Tensor parallelism.** The controller sits inside transformers' TP
  wrapper, so a sharded side (a column-parallel output, a row-parallel input
  or partial output) is this rank's piece there; the model's
  [`TPFragments`][nnsight.modeling.tp.fragments.TPFragments] assembles it
  before the program reads it and cuts a write back down. Every rank runs the
  same program and reaches the same sites, which keeps the collectives
  matched. A host module call goes through the module's envoy, which runs it
  ad hoc on whole tensors (``TPEnvoy``).
- **Skip.** ``module.skip(value)`` with every request in the phase does not
  run the module: its output is ``value`` scattered into a zero
  ``[batch, tokens, ...]`` tensor, so a module that returns a tuple returns
  one tensor when skipped. With some requests outside a decode window the
  module runs and only the active rows take ``value``.
- **Root.** When the run decodes or the program touches ``model.logits`` /
  ``model.samples``, each request's logits at its last real token
  (``[B, V]``, or a classifier's whole ``[B, C]`` output) are offered as
  ``model.logits``, then the greedy ``model.samples``. A model without
  logits (an encoder) runs any program that leaves them alone.
- **Steps.** With ``max_new_tokens > 0`` a decode step feeds each request's
  sample back in, through the KV cache when the model's forward takes
  ``past_key_values``, else by running the whole sequence again; a request a
  ``stop_if`` ended, or outside a ``@decode(steps=...)`` window, keeps the
  model's own values and records nothing.
- **Backward.** A phase that marks a ``backward_root`` runs its forward with
  autograd on, then the backward graph: ``standard_dx`` with
  ``tensor.register_hook`` on each kept value (a hook may replace the
  gradient), ``batched_vjp`` with one gradient per root component, and
  ``linearized_dx`` with the forward run under ``linearized_mode()``.

.. code-block:: python

    out = run_hf_program(model, ir, ["Hi", "The quick brown fox"], bindings={"vec": v})
    out[0].saves["last"]  # one entry per step

``execute_program_payload`` is the server side: wire bytes in (no pickle),
decode, verify, run, wire bytes out.
"""

from __future__ import annotations

import contextlib
import copy
import hashlib
import inspect
from typing import Any, Callable, Iterator

import torch
import torch.nn.functional as F
from torch.overrides import TorchFunctionMode

from ..intervention.util import first_input, replace_first_input
from .bindings import validate_request_bindings
from .codec import decode_payload, decompress, encode_result_frame
from .dsl import _FORWARD_LOCK, ProgramOutput, build_schema
from .interpret import DTYPES, Driver, Env, ModuleBinding, Val, make_host_call, run_graph, run_module_ir, site_key
from .ir import ModuleIR, PhaseGraph, ProgramIR, ValueKind, encode_ir, encode_module_ir
from .verify import verify_module_ir, verify_program

_TOKENS, _REQUESTS = ValueKind.TOKENS, ValueKind.REQUESTS
_SITE_NODES = ("read_site", "write_site", "skip_site")
_ROOT_KEYS = (("", "logits"), ("", "samples"))
#: Verified-hash entries a server's ``schema_cache`` keeps; past it the oldest go first.
_MAX_VERIFIED = 4096


# ---------------------------------------------------------------------------
# Linearized forward
# ---------------------------------------------------------------------------


def _layer_norm(input: torch.Tensor, normalized_shape: Any, weight: Any = None, bias: Any = None, eps: float = 1e-5) -> torch.Tensor:
    dims = tuple(range(-len(normalized_shape), 0))
    mean = input.mean(dims, keepdim=True)
    scale = torch.rsqrt(input.var(dims, keepdim=True, correction=0) + eps).detach()
    out = (input - mean) * scale
    out = out * weight if weight is not None else out
    return out + bias if bias is not None else out


def _rms_norm(input: torch.Tensor, normalized_shape: Any, weight: Any = None, eps: float | None = None) -> torch.Tensor:
    dims = tuple(range(-len(normalized_shape), 0))
    eps = torch.finfo(input.dtype).eps if eps is None else eps
    out = input * torch.rsqrt(input.pow(2).mean(dims, keepdim=True) + eps).detach()
    return out * weight if weight is not None else out


def _attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_mask: Any = None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    scale: float | None = None,
    enable_gqa: bool = False,
) -> torch.Tensor:
    # scaled_dot_product_attention with its softmax weights held constant; the
    # parameters mirror F.scaled_dot_product_attention so positional calls bind alike.
    if dropout_p:
        raise ValueError("A linearized backward runs the model in eval form, without attention dropout")
    scale = scale or query.shape[-1] ** -0.5
    if enable_gqa and key.shape[-3] != query.shape[-3]:
        repeat = query.shape[-3] // key.shape[-3]
        key, value = key.repeat_interleave(repeat, -3), value.repeat_interleave(repeat, -3)
    scores = query @ key.transpose(-2, -1) * scale
    if is_causal:
        length, total = query.shape[-2], key.shape[-2]
        causal = torch.ones(length, total, dtype=torch.bool, device=query.device).tril(total - length)
        scores = scores.masked_fill(~causal, float("-inf"))
    if attn_mask is not None:
        scores = scores.masked_fill(~attn_mask, float("-inf")) if attn_mask.dtype == torch.bool else scores + attn_mask
    # A fully masked row (a left-padding query) attends to nothing: zero, as the native
    # kernel gives, where softmax would give NaN and leak it into real rows' gradients.
    empty = (scores == float("-inf")).all(-1, keepdim=True)
    return torch.softmax(scores, dim=-1).detach().masked_fill(empty, 0.0) @ value


class _Linearized(TorchFunctionMode):
    """Hold normalization scales and softmax weights constant in the model's forward.

    ``F.layer_norm`` and ``F.rms_norm`` divide by a detached scale; softmax
    (including inside ``scaled_dot_product_attention``) returns detached
    weights. ``paused`` is true while the program's own ops run, so a softmax
    the program computes (a loss over logits) keeps its gradient.
    """

    def __init__(self, paused: Callable[[], bool]) -> None:
        super().__init__()
        self.paused = paused

    def __repr__(self) -> str:
        return f"<_Linearized {'paused' if self.paused() else 'active'}>"

    def __torch_function__(self, func: Callable, types: Any, args: tuple = (), kwargs: dict | None = None) -> Any:
        kwargs = kwargs or {}
        if self.paused():
            return func(*args, **kwargs)
        if func is F.layer_norm:
            return _layer_norm(*args, **kwargs)
        if func is F.rms_norm:
            return _rms_norm(*args, **kwargs)
        if func is F.scaled_dot_product_attention:
            return _attention(*args, **kwargs)
        if func in (F.softmax, torch.softmax, torch.Tensor.softmax):
            return func(*args, **kwargs).detach()
        return func(*args, **kwargs)


def linearized_mode(paused: Callable[[], bool] = lambda: False) -> TorchFunctionMode:
    """Open a mode in which LayerNorm / RMSNorm scales and softmax weights are constants to autograd.

    A ``linearized_dx`` backward runs its forward inside this, so the gradient
    it reads is the linearized ``d(root)/d(value)``. ``paused`` (called per
    op) turns the mode off while it returns true.
    """
    return _Linearized(paused)


# ---------------------------------------------------------------------------
# The padded batch <-> token rows bridge
# ---------------------------------------------------------------------------


def _primary(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value
    if isinstance(value, tuple) and value:
        return value[0]
    if isinstance(value, dict) and value:  # a transformers ModelOutput is an OrderedDict
        return next(iter(value.values()))
    return None


def _replace_primary(value: Any, new: torch.Tensor) -> Any:
    if isinstance(value, torch.Tensor):
        return new
    if isinstance(value, tuple):
        return type(value)((new, *value[1:]))
    replaced = copy.copy(value)
    replaced[next(iter(value))] = new
    return replaced


class _Step:
    """One forward: its driver, which token rows are the program's, and whether autograd records.

    ``device`` is where the program's values live (the batch's device); a site
    may sit on another under a ``device_map``. ``locations`` maps each
    controller location the phase touches (``"model.model.layers.0.output"``)
    to its ``(path, port)``; a skipped module's ``input`` and ``output`` are
    in it too, since the skip needs the first's shape and may land in the
    second. ``fragments`` is the model's
    [`Fragments`][nnsight.intervention.fragments.Fragments] when its values
    are split across ranks, else ``None``.
    """

    def __init__(
        self,
        *,
        driver: Driver,
        row_mask: torch.Tensor,
        grad: bool,
        device: torch.device,
        locations: dict[str, tuple[str, str]],
        fragments: Any,
    ) -> None:
        self.driver = driver
        self.row_mask = row_mask
        self.grad = grad
        self.device = device
        self.locations = locations
        self.fragments = fragments
        self.skips = {path for path, port in locations.values() if port == "skip"}
        # Path -> (shape[:2], dtype, device) of a skipped module's first input, read at
        # its `.input` handoff: the zero tensor a whole skip fills. The first two dims
        # are [batch, tokens], which tensor parallelism never splits.
        self.templates: dict[str, tuple[torch.Size, torch.dtype, torch.device]] = {}

    def __repr__(self) -> str:
        return f"<_Step rows={tuple(self.row_mask.shape)} grad={self.grad} on {self.device}>"

    def visit(self, key: tuple[str, str], value: Any) -> Any:
        """Offer a site's activation to the program as rows; return the activation the forward continues with."""
        primary = _primary(value)
        if not isinstance(primary, torch.Tensor) or primary.dim() < 2 or primary.shape[:2] != self.row_mask.shape:
            shape = tuple(primary.shape) if isinstance(primary, torch.Tensor) else type(primary).__name__
            raise RuntimeError(f"Site {key[0]}.{key[1]} is {shape}, not [batch, tokens, ...] {tuple(self.row_mask.shape)}")
        mask = self.row_mask.to(primary.device)
        rows = primary[mask]
        if self.grad and not rows.requires_grad:
            rows.requires_grad_(True)  # frozen weights: the rows are the leaves gradients reach
        served = rows.to(self.device)
        new = self.driver.visit(key, served)
        if new is served and not self.grad:
            return value
        new = torch.as_tensor(new).to(device=primary.device, dtype=primary.dtype)
        if new.shape != rows.shape:
            raise RuntimeError(f"A write of shape {tuple(new.shape)} to site {key[0]}.{key[1]} of shape {tuple(rows.shape)}")
        # Out of place: padding keeps its values and autograd sees the scatter.
        updated = primary.clone()
        updated[mask] = new
        return _replace_primary(value, updated)

    def handle(self, location: str, value: Any) -> Any:
        """Stand in for [`Interleaver.handle`][nnsight.intervention.interleaver.Interleaver.handle] during this forward.

        Every instrumented module's controller hands its ``input`` (``(args,
        kwargs)``), its skip gate (``NO_SKIP``) and its ``output`` here; a
        location the phase does not touch goes straight back. Every rank runs
        the same verified program, so every rank makes the same
        ``waits_on`` decisions and reaches the same gathers.
        """
        site = self.locations.get(location)
        if site is None:
            return value
        path, port = site
        if port == "input":
            return self._input(location, path, value)
        if port == "skip":
            return self._skip(path, value)
        return self._output(location, path, value)

    def _whole(self, location: str, value: Any) -> tuple[Any, Callable | None]:
        # The value as a single device would hold it, and how to put an edit back as
        # this rank's piece; `None` for a value that is already whole.
        if self.fragments is None or not self.fragments.fragmented(location):
            return value, None
        return self.fragments.whole(location, value)

    def _offered(self, value: Any, whole: Any, served: Any, undo: Callable | None) -> Any:
        # A gathered value always goes back as this rank's piece of what the program left,
        # edited or not: the gather can consume what the original carried (a vocab-parallel
        # embedding's `_MaskPartial` mask), so handing the original on makes the module's
        # own reduce assert. The re-split is local, a slice or the whole on rank 0 only.
        # With autograd on, it also keeps the gathered tensor on the forward's path, so a
        # gradient reaching it is gathered to full width by the collectives that built it.
        if undo is not None:
            return undo(served)
        return value if served is whole else served

    def _input(self, location: str, path: str, value: tuple[tuple, dict]) -> tuple[tuple, dict]:
        if path in self.skips:
            template = first_input(*value)
            if isinstance(template, torch.Tensor) and template.dim() >= 2 and template.shape[:2] == self.row_mask.shape:
                self.templates[path] = (template.shape[:2], template.dtype, template.device)
        key = (path, "input")
        if not self.driver.waits_on(key):
            return value
        whole, undo = self._whole(location, value)
        args, kwargs = whole
        primary = first_input(args, kwargs)
        updated = self.visit(key, primary)
        served = whole if updated is primary else replace_first_input(args, kwargs, updated)
        return self._offered(value, whole, served, undo)

    def _skip(self, path: str, value: Any) -> Any:
        # Every request in the phase: the replacement covers every real row, so the module
        # need not run, and the rows land in a zero tensor shaped like the module's input
        # (padding is never read). The controller cuts it down to this rank's piece. With
        # some requests outside the phase, or no [batch, tokens] input to shape it by, the
        # module runs (`value` is NO_SKIP) and the rows land at its output instead.
        key = (path, "skip")
        template = self.templates.get(path)
        if not self.driver.waits_on(key) or len(self.driver.pending) == 4 or template is None:
            return value
        shape, dtype, device = template
        rows = torch.as_tensor(self.driver.pending[2])
        placeholder = torch.zeros(*shape, *rows.shape[1:], dtype=dtype if dtype.is_floating_point else rows.dtype, device=device)
        return self.visit(key, placeholder)

    def _output(self, location: str, path: str, value: Any) -> Any:
        keys = ((path, "skip"), (path, "output"))
        if not any(self.driver.waits_on(key) for key in keys):
            return value
        whole, undo = self._whole(location, value)
        served = whole
        for key in keys:  # a skip that ran the module, then a read of what it left
            if self.driver.waits_on(key):
                served = self.visit(key, served)
        return self._offered(value, whole, served, undo)


@contextlib.contextmanager
def _handing_off(interleaver: Any, handle: Callable[[str, Any], Any]) -> Iterator[None]:
    """Route the model's controller handoffs to ``handle`` for one forward.

    Every module of an envoy tree already carries a controller (see
    ``Controller`` in intervention/source.py), and it sits where a module's
    values mean something: inside transformers' tensor-parallel wrapper, so a
    shard is still this rank's piece, and around accelerate's device hook.
    Arming the model's own interleaver with ``handle`` reuses all of that, and
    an ad-hoc [`Envoy.__call__`][nnsight.intervention.envoy.Envoy.__call__]
    stands it down exactly as it does for a trace. The prior state is put back
    on exit. Callers hold ``_FORWARD_LOCK``, which keeps two runs apart; a trace
    does not take it, so a trace already running on this interleaver is refused
    rather than having every module's handoff routed here.
    """
    if interleaver.interleaving:
        raise RuntimeError("Cannot run a program while a trace of this model is running")
    prior = (interleaver.__dict__.get("handle"), interleaver.interleaving, interleaver.busy)
    try:  # the arming sits inside, so an async exception between two lines still restores
        interleaver.handle = handle
        interleaver.interleaving = interleaver.busy = True
        yield
    finally:
        if prior[0] is None:
            interleaver.__dict__.pop("handle", None)  # back to the class's method
        else:
            interleaver.handle = prior[0]
        interleaver.interleaving, interleaver.busy = prior[1], prior[2]


def _logits(out: Any) -> torch.Tensor:
    if isinstance(out, dict):
        if "logits" not in out:
            raise ValueError(f"model.logits needs a forward that returns logits; {type(out).__name__} holds {list(out)}")
        return out["logits"]
    return out if isinstance(out, torch.Tensor) else out[0]


def _last_index(row_mask: torch.Tensor) -> torch.Tensor:
    # The column of each row's last real token, under left or right padding.
    return row_mask.shape[1] - 1 - row_mask.flip(-1).int().argmax(-1)


def _grads(root: torch.Tensor, tensors: list[torch.Tensor], **kwargs: Any) -> list[torch.Tensor]:
    # d(root)/d(tensor) for each, zero where the root does not depend on it (or on anything).
    grads = torch.autograd.grad(root, tensors, allow_unused=True, **kwargs) if root.requires_grad else [None] * len(tensors)
    return [torch.zeros_like(tensor) if grad is None else grad for grad, tensor in zip(grads, tensors)]


def _batched_vjp(roots: list[torch.Tensor], tensors: list[torch.Tensor]) -> list[torch.Tensor]:
    flat = torch.cat([root.reshape(root.shape[0], -1) for root in roots], 1)
    # One backward per root component: K passes over the retained graph for K components.
    per = [_grads(flat[:, k].sum(), tensors, retain_graph=True) for k in range(flat.shape[1])]
    return [torch.stack([grads[i] for grads in per], 1) for i in range(len(tensors))]


def _reached(root: torch.Tensor, tensors: list[torch.Tensor]) -> list[bool]:
    # Whether a backward from `root` reaches each tensor, and so fires its hook: a non-leaf
    # by its grad_fn, a leaf by the AccumulateGrad node that holds it as `variable`.
    seen: set = set()
    stack = [root.grad_fn]
    while stack:
        node = stack.pop()
        if node is None or node in seen:
            continue
        seen.add(node)
        stack.extend(next_node for next_node, _ in node.next_functions)
    leaves = {id(node.variable) for node in seen if hasattr(node, "variable")}  # only AccumulateGrad has one
    return [tensor.grad_fn in seen if tensor.grad_fn is not None else id(tensor) in leaves for tensor in tensors]


def _drain(driver: Driver, unreached: dict[tuple[str, str], torch.Tensor]) -> None:
    # A kept value the root does not depend on is never reached, so its hook never fires;
    # while the program waits on its gradient (zero), answer it, so the next hook to fire
    # finds the program waiting on its own key.
    while driver.pending is not None and driver.pending[1] in unreached:
        key = driver.pending[1]
        driver.visit(key, torch.zeros_like(unreached[key]))


def _backward(env: Env, graph: PhaseGraph) -> None:
    names = list(env.kept)
    tensors = [env.kept[name].data for name in names]
    if not all(isinstance(tensor, torch.Tensor) and tensor.requires_grad for tensor in tensors):
        raise RuntimeError("A kept value does not depend on the model's activations, so it has no gradient")
    env.values = {}  # the backward graph numbers its nodes afresh
    driver = Driver(run_graph(env, graph.nodes))
    total = sum(root.sum() for root in env.roots)
    keys = [("grad", name) for name in names]
    if graph.backward_mode == "standard_dx":
        reached = _reached(total, tensors) if total.requires_grad else [False] * len(tensors)
        unreached = {key: tensor for key, tensor, hit in zip(keys, tensors, reached) if not hit}

        def hook(grad: torch.Tensor, key: tuple[str, str]) -> torch.Tensor:
            _drain(driver, unreached)
            return driver.visit(key, grad)

        # Tensor hooks fire in reverse forward order; a hook's return value replaces the gradient.
        handles = [tensor.register_hook(lambda grad, key=key: hook(grad, key)) for key, tensor in zip(keys, tensors)]
        try:
            _drain(driver, unreached)
            if total.requires_grad:
                # One thread: per-device autograd threads (a device_map model) would race on
                # the one driver and lose the thread-local autocast state.
                with torch.autograd.set_multithreading_enabled(False):
                    torch.autograd.grad(total, tensors, allow_unused=True)
        finally:
            for handle in handles:
                handle.remove()
        _drain(driver, unreached)
    elif graph.backward_mode == "batched_vjp":
        driver.pump(dict(zip(keys, _batched_vjp(env.roots, tensors))))
    else:  # linearized_dx: the forward ran under linearized_mode()
        driver.pump(dict(zip(keys, _grads(total, tensors))))
    driver.finish("the backward pass")


# ---------------------------------------------------------------------------
# Running a program over one batch
# ---------------------------------------------------------------------------


def _vocab_size(module: torch.nn.Module) -> int | None:
    # The rows of the table input ids index: the model's declared input embeddings (a T5 or
    # BART model registers a relative-position table that may come first), else its first
    # embedding table. None when it has none.
    getter = getattr(module, "get_input_embeddings", None)  # a transformers model; a plain nn.Module lacks it
    embedding = None
    if getter is not None:
        try:
            embedding = getter()
        except NotImplementedError:  # a PreTrainedModel with no embeddings to name
            embedding = None
    if not isinstance(embedding, torch.nn.Embedding):
        embedding = next((sub for sub in module.modules() if isinstance(sub, torch.nn.Embedding)), None)
    return None if embedding is None else embedding.num_embeddings


def _check_ids(ids: list[int], *, vocab: int | None, what: str) -> None:
    # An id outside the table reaches the embedding kernel, which on CUDA is a device-side
    # assert that poisons the process; so ids are checked on the host first.
    if vocab is not None and any(not 0 <= token < vocab for token in ids):
        raise ValueError(f"{what} holds a token id outside [0, {vocab})")


def _check_encoding(ids: torch.Tensor, mask: torch.Tensor, *, vocab: int | None) -> None:
    if ids.dim() != 2 or mask.shape != ids.shape:
        raise ValueError(f"input_ids {tuple(ids.shape)} and attention_mask {tuple(mask.shape)} must both be [batch, tokens]")
    # A request with no real token has no last row: selecting it would read its neighbour's.
    if not bool(mask.any(-1).all()):
        raise ValueError("Every request needs at least one token the attention mask marks")
    _check_ids(ids[mask].tolist(), vocab=vocab, what="input_ids")


def _piece(value: Val, mask: torch.Tensor | None, index: int, span: tuple[int, int]) -> tuple[Any, bool]:
    # Request `index`'s piece of a value and whether to record it.
    if value.kind is _TOKENS:
        piece = value.data[span[0] : span[1]]
        rows = None if mask is None else mask[span[0] : span[1]]
        return (piece, True) if rows is None else (piece[rows], bool(rows.any()))
    piece = value.data[index] if value.kind is _REQUESTS else value.data
    return piece, mask is None or bool(mask[index])


class _Run:
    """One program run over one batch: inputs, bindings, state, and each request's outputs."""

    def __init__(self, *, model: Any, ir: ProgramIR, encoding: dict[str, Any], bindings: list[dict[str, Any]], uploaded: dict) -> None:
        self.model = model
        self.module = model._module
        self.ir = ir
        self.encoding = encoding
        self.mask = encoding["attention_mask"].bool()
        self.device = self.mask.device
        self.size = self.mask.shape[0]
        self.lengths = self.mask.sum(-1)
        self.vocab = _vocab_size(self.module)
        _check_encoding(encoding["input_ids"], self.mask, vocab=self.vocab)
        if len(bindings) == 1 and self.size > 1:
            bindings = bindings * self.size
        if len(bindings) != self.size:
            raise ValueError(f"{len(bindings)} binding dicts for {self.size} requests")
        self.bindings = bindings
        self.modules = self._module_bindings(uploaded)
        self.states = {
            spec.name: torch.full((self.size, *spec.shape), spec.init_value, dtype=DTYPES[spec.dtype], device=self.device)
            for spec in ir.states
        }
        self.outputs = [ProgramOutput(saves={}, exports={}) for _ in range(self.size)]
        self.stopped = [False] * self.size
        self.params = inspect.signature(type(self.module).forward).parameters
        self.cache = "past_key_values" in self.params
        self.decoding = False  # set by `generate`: whether samples are fed back as input ids

    def __repr__(self) -> str:
        return f"<_Run {self.ir.name} over {self.size} requests>"

    def _envoy(self, path: str) -> Any:
        # The envoy over a submodule, by module identity: the one whose controller hands
        # the module off (a module reached by two paths has one), and whose call runs it
        # ad hoc on whole tensors when tensor parallelism splits it (see modeling/tp/envoys.py).
        module = self.module.get_submodule(path)
        envoy = self.model.interleaver.envoys.get(id(module))
        if envoy is None:
            raise RuntimeError(f"{path!r} was added to the module after the model was wrapped; wrap the model again")
        return envoy

    def _accepts(self, name: str) -> bool:
        return name in self.params or any(p.kind is p.VAR_KEYWORD for p in self.params.values())

    def _module_bindings(self, uploaded: dict) -> dict[str, ModuleBinding]:
        modules: dict[str, ModuleBinding] = {}
        for spec in self.ir.bindings:
            if spec.kind != "module":
                continue
            if spec.name in uploaded:
                mir, tensors = uploaded[spec.name]
                on_device = {name: tensor.to(self.device) for name, tensor in tensors.items()}

                def fn(x: torch.Tensor, mir: ModuleIR = mir, tensors: dict = on_device) -> torch.Tensor:
                    return run_module_ir(mir, tensors, x)

            else:
                paths = {request[spec.name] for request in self.bindings}
                if len(paths) != 1 or not isinstance(next(iter(paths)), str):
                    raise ValueError(f"Requests batched together bind one host module path to `{spec.name}`, got {paths}")
                fn = make_host_call(self._envoy(paths.pop()), self.device)
            modules[spec.name] = ModuleBinding(fn=fn, span=spec.module_mode == "span")
        return modules

    def _bind(self, env: Env, *, prompt: bool) -> None:
        for spec in self.ir.bindings:
            if spec.kind == "module":
                continue
            if spec.kind == "token_tensor" and not prompt:
                # A TokenTensor covers the prompt's rows; the verifier refuses a read of it
                # outside prefill, so a decode step's (unread) binding node holds nothing.
                env.bindings[spec.name] = None
                continue
            dtype = DTYPES[spec.dtype] if spec.dtype is not None else None
            given = [torch.as_tensor(request[spec.name], dtype=dtype) for request in self.bindings]
            if spec.kind != "token_tensor":
                env.bindings[spec.name] = torch.stack(given).to(self.device)
                continue
            # Each request's own unpadded prompt length: its span of real rows.
            for index, (tensor, (start, end)) in enumerate(zip(given, env.spans)):
                if tensor.dim() == 0 or tensor.shape[0] != end - start:
                    shape = tuple(tensor.shape)
                    raise ValueError(f"TokenTensor `{spec.name}` of request {index} needs one row per prompt token ({end - start}), got {shape}")
            env.bindings[spec.name] = torch.cat(given).to(self.device)

    def _env(self, *, row_mask: torch.Tensor, positions: torch.Tensor, active: list[bool]) -> Env:
        ends = torch.cumsum(row_mask.sum(-1), 0).tolist()
        spans = list(zip([0, *ends[:-1]], ends))
        env = Env(spans=spans, positions=positions, prompt_lengths=self.lengths, device=self.device)
        env.active = None if all(active) else torch.tensor(active, device=self.device)
        env.host = self._envoy
        env.modules = self.modules
        env.states = dict(self.states)
        self._bind(env, prompt=row_mask is self.mask)
        return env

    def _call(self, kwargs: dict[str, Any]) -> Any:
        kwargs = {key: value for key, value in kwargs.items() if key == "input_ids" or self._accepts(key)}
        if self._accepts("input_ids"):
            return self.module(**kwargs)
        return self.module(kwargs.pop("input_ids"), **kwargs)

    def _root(self, out: Any, driver: Driver, row_mask: torch.Tensor, *, grad: bool) -> torch.Tensor:
        full = _logits(out)
        if full.dim() == 2:  # a classifier's [B, C]: already one row per request
            if self.decoding:
                raise ValueError(f"A model whose output is [batch, classes] {tuple(full.shape)} has no next token to decode")
            served = full.to(self.device)
        else:  # [B, T, V]: each request's last real token, picked where the logits live
            picked = full[torch.arange(self.size, device=full.device), _last_index(row_mask).to(full.device)]
            served = picked.to(self.device)
        if grad and not served.requires_grad:
            served.requires_grad_(True)  # frozen weights: the logits are the leaf a kept value reaches
        logits = torch.as_tensor(driver.visit(("", "logits"), served))
        if logits.shape != served.shape:
            raise RuntimeError(f"A write of shape {tuple(logits.shape)} to model.logits of shape {tuple(served.shape)}")
        samples = torch.as_tensor(driver.visit(("", "samples"), logits.argmax(-1))).long().to(self.device)
        if samples.shape != (self.size,):
            raise RuntimeError(f"A write of shape {tuple(samples.shape)} to model.samples of shape {(self.size,)}")
        return samples

    def step(
        self, *, graph: PhaseGraph | None, kwargs: dict[str, Any], rows: tuple[torch.Tensor, torch.Tensor], active: list[bool]
    ) -> tuple[Any, torch.Tensor | None]:
        """Run one forward with ``graph`` interleaved; collect what it recorded; return the output and samples.

        The samples are ``None`` when the run does not decode and the graph
        leaves ``model.logits`` and ``model.samples`` alone: the logits are not taken.
        """
        row_mask, positions = rows
        nodes = graph.nodes if graph is not None and any(active) else ()
        env = self._env(row_mask=row_mask, positions=positions, active=active)
        driver = Driver(run_graph(env, nodes))
        grad = self.ir.backward is not None and any(node.op == "backward_root" for node in nodes)
        keys = {site_key(node) for node in nodes if node.op in _SITE_NODES}
        locations: dict[str, tuple[str, str]] = {}
        for path, port in keys - set(_ROOT_KEYS):
            prefix = self._envoy(path).path
            for side in ("input", "skip", "output") if port == "skip" else (port,):
                locations[f"{prefix}.{side}"] = (path, side)
        fragments = self.model.interleaver.fragments
        enabled = fragments is not None and fragments.enabled
        step = _Step(driver=driver, row_mask=row_mask, grad=grad, device=self.device, locations=locations, fragments=fragments if enabled else None)
        root = self.decoding or any(key in keys for key in _ROOT_KEYS)
        linear = grad and self.ir.backward.backward_mode == "linearized_dx"
        mode = linearized_mode(lambda: driver.busy) if linear else contextlib.nullcontext()
        handoffs = _handing_off(self.model.interleaver, step.handle) if locations else contextlib.nullcontext()
        with torch.enable_grad() if grad else torch.no_grad():
            with mode, handoffs:
                out = self._call(kwargs)
            samples = self._root(out, driver, row_mask, grad=grad) if root else None
            driver.finish("the forward")
            if grad:
                _backward(env, self.ir.backward)
        self._collect(env, active)
        self.states = env.states
        return out, samples

    def _collect(self, env: Env, active: list[bool]) -> None:
        stops = [cond.reshape(-1).bool().tolist() for cond in env.stops]
        for index, span in enumerate(env.spans):
            if not active[index]:
                continue
            output = self.outputs[index]
            for table, values, op in ((output.saves, env.saves, "save"), (output.exports, env.exports, "export")):
                for name, value in values.items():
                    piece, keep = _piece(value, env.masks[(op, name)], index, span)
                    if keep:
                        table.setdefault(name, []).append(piece)
            if any(cond[index] for cond in stops):
                self.stopped[index] = True

    def _agree(self, samples: torch.Tensor) -> torch.Tensor:
        # Under tensor parallelism every rank decodes, and a one-ULP difference in a rank's
        # logits can flip an argmax or a stop_if; rank 0's samples and stops go to every
        # rank so they feed back the same ids and stay in step through the collectives.
        fragments = self.model.interleaver.fragments
        if not self.decoding or fragments is None or not fragments.enabled:
            return samples
        group = fragments.mesh.get_group()
        both = torch.stack([samples.long(), torch.tensor(self.stopped, device=samples.device).long()])
        torch.distributed.broadcast(both, src=torch.distributed.get_global_rank(group, 0), group=group)
        self.stopped = [bool(flag) for flag in both[1].tolist()]
        return both[0]

    def _positions(self, mask: torch.Tensor) -> torch.Tensor:
        return (mask.long().cumsum(-1) - 1).clamp(min=0)

    def generate(self, max_new_tokens: int) -> list[ProgramOutput]:
        """Prefill every prompt, then decode ``max_new_tokens`` greedy steps; return each request's output."""
        self.decoding = max_new_tokens > 0
        kwargs = dict(self.encoding)
        if self._accepts("position_ids"):
            kwargs["position_ids"] = self._positions(self.mask)
        if self.cache:
            kwargs["use_cache"] = True
        positions = self._positions(self.mask)[self.mask]
        out, samples = self.step(graph=self.ir.prefill, kwargs=kwargs, rows=(self.mask, positions), active=[True] * self.size)
        ids, attention = self.encoding["input_ids"], self.encoding["attention_mask"]
        if samples is not None:
            samples = self._agree(samples)
            tokens = samples.tolist()
            if self.decoding:  # a program may write model.samples; what it wrote is fed back as the next input id
                _check_ids(tokens, vocab=self.vocab, what="model.samples")
            for index, token in enumerate(tokens):
                self.outputs[index].tokens.append(token)
        for step in range(max_new_tokens):
            live = [not stopped for stopped in self.stopped]
            if not any(live):
                break
            graph = self.ir.decode
            active = [alive and graph is not None and graph.runs_on(step) for alive in live]
            attention = torch.cat([attention, torch.ones_like(attention[:, :1])], 1)
            cached = self.cache and isinstance(out, dict) and out.get("past_key_values") is not None
            if cached:
                kwargs = {"input_ids": samples[:, None], "past_key_values": out["past_key_values"], "use_cache": True}
                row_mask = torch.ones(self.size, 1, dtype=torch.bool, device=self.device)
            else:  # no KV cache: run the whole sequence again; the program sees its last row
                ids = torch.cat([ids, samples[:, None].to(ids.dtype)], 1)
                kwargs = {"input_ids": ids}
                row_mask = torch.zeros_like(attention, dtype=torch.bool)
                row_mask[:, -1] = True
            kwargs["attention_mask"] = attention
            if self._accepts("position_ids"):
                kwargs["position_ids"] = self._positions(attention)[:, -row_mask.shape[1] :]
            rows = (row_mask, self.lengths + step)
            out, samples = self.step(graph=graph, kwargs=kwargs, rows=rows, active=active)
            samples = self._agree(samples)
            tokens = samples.tolist()
            _check_ids(tokens, vocab=self.vocab, what="model.samples")
            for index, token in enumerate(tokens):
                if live[index]:
                    self.outputs[index].tokens.append(token)
        return [
            ProgramOutput(saves=output.saves, exports=output.exports, tokens=output.tokens, stopped=stopped)
            for output, stopped in zip(self.outputs, self.stopped)
        ]


def _encode(model: Any, inputs: Any) -> tuple[dict[str, Any], bool]:
    # Text and token ids go through the model's own batching (tokenization, padding side,
    # attention mask); a tensor or an encoding is taken as already batched.
    if isinstance(inputs, torch.Tensor):
        inputs = {"input_ids": inputs}
    if isinstance(inputs, dict):
        encoding = {key: torch.as_tensor(value) for key, value in inputs.items()}
        single = encoding["input_ids"].dim() == 1
        if single:
            encoding = {key: value.unsqueeze(0) for key, value in encoding.items()}
    else:
        single = isinstance(inputs, str) or (isinstance(inputs, (list, tuple)) and all(type(item) is int for item in inputs))
        prompts = [inputs] if single else list(inputs)
        _, encoding = model._batch([((prompt,), {}) for prompt in prompts], None)
        encoding = dict(encoding)
    encoding.setdefault("attention_mask", torch.ones_like(encoding["input_ids"]))
    device = model.device
    encoding = {key: value.to(device) if isinstance(value, torch.Tensor) and device is not None else value for key, value in encoding.items()}
    return encoding, single


def run_hf_program(
    model: Any,
    ir: ProgramIR,
    inputs: Any,
    *,
    bindings: dict[str, Any] | list[dict[str, Any]] | None = None,
    uploaded_modules: dict[str, tuple[ModuleIR, dict[str, torch.Tensor]]] | None = None,
    max_new_tokens: int = 0,
) -> ProgramOutput | list[ProgramOutput]:
    """Run a verified ``ir`` on ``model`` (an ``NNsight`` or ``TransformersModel``) over ``inputs``.

    ``inputs`` is a prompt, a list of prompts, a token-id list or a list of
    them (each tokenized and padded by the model), or a ``[B, T]`` id tensor /
    an encoding with ``input_ids`` and an optional ``attention_mask``.
    ``bindings`` is one dict every request shares or one per request; a module
    binding is a host submodule's canonical path, or an entry of
    ``uploaded_modules``. Returns one ``ProgramOutput`` for a single prompt,
    else one per request. The IR and bindings are trusted here: verify them
    first (``execute_program_payload`` and ``Envoy.run_program`` do).
    """
    # A meta-built model loads its weights on first use; a plain NNsight model is always live.
    if not getattr(model, "dispatched", True):
        model.dispatch()
    per_request = bindings if isinstance(bindings, list) else [bindings or {}]
    # A run arms the model's shared interleaver and a schema probe installs recorders in
    # the shared modules' __dict__, so two at once would route into each other; and a
    # probe swaps the parameters for meta tensors, so even `model.device` (read by
    # `_encode`) waits for it. The lock is one for every model, so runs on two models in
    # one process also take turns.
    with _FORWARD_LOCK:
        encoding, single = _encode(model, inputs)
        run = _Run(model=model, ir=ir, encoding=encoding, bindings=per_request, uploaded=uploaded_modules or {})
        outputs = run.generate(max_new_tokens)
    return outputs[0] if single else outputs


# ---------------------------------------------------------------------------
# The server side
# ---------------------------------------------------------------------------


def _remember(cache: dict, key: tuple) -> None:
    # Clients choose the hashes, so the verified set is capped: past `_MAX_VERIFIED` entries
    # the oldest is dropped (and verified again if it returns); the schema always stays.
    cache[key] = True
    while len(cache) > _MAX_VERIFIED + ("schema" in cache):
        del cache[next(entry for entry in cache if entry != "schema")]


def _verify_payload(model: Any, payload: Any, cache: dict) -> None:
    # The cache holds the schema and the hashes of IR verified against it; the caller owns it.
    # An envoy rebuilds its schema on a cast, re-dispatch or adapter swap. Holding the schema
    # keeps its id from being reused, and a new schema drops the entries verified against the old.
    if hasattr(model, "schema"):
        schema = model.schema()
    else:  # built once
        schema = cache["schema"] if "schema" in cache else build_schema(model)
    if "schema" in cache and cache["schema"] is not schema:
        cache.clear()
    cache["schema"] = schema
    ir = payload.ir
    key = (id(schema), "program", hashlib.sha256(encode_ir(ir)).hexdigest())
    if key not in cache:
        verify_program(ir, schema)
        _remember(cache, key)
    modes = {spec.name: spec.module_mode for spec in ir.bindings if spec.kind == "module"}
    for name, (mir, _) in payload.uploaded.items():
        if name not in modes:
            raise ValueError(f"Uploaded module `{name}` is not a module binding of {ir.name}")
        key = (id(schema), "module", hashlib.sha256(encode_module_ir(mir)).hexdigest(), modes[name])
        if key not in cache:
            verify_module_ir(mir, expected_mode=modes[name], width=schema.dims.get("d_model"))
            _remember(cache, key)
    per_request = payload.bindings if isinstance(payload.bindings, list) else [payload.bindings]
    for request in per_request:
        validate_request_bindings(ir, request, schema=schema, uploaded_modules=payload.uploaded)


def execute_program_payload(model: Any, payload_bytes: bytes, *, compress: bool = False, schema_cache: dict | None = None) -> bytes:
    """Run one program request from its wire bytes and return the result frame's bytes.

    The server entry point (``remote="local"`` runs it in-process): decompress
    when ``compress``, decode with no pickle, verify the program, every
    uploaded module and every request's bindings (up to ``_MAX_VERIFIED``
    verified hashes are kept in ``schema_cache`` across calls, oldest dropped
    first), run, and encode the result, compressed
    when ``compress``. Raises ``VerificationError`` or ``ValueError`` for a
    request it refuses.
    """
    blob = decompress(payload_bytes) if compress else payload_bytes
    payload = decode_payload(blob)
    _verify_payload(model, payload, {} if schema_cache is None else schema_cache)
    outputs = run_hf_program(
        model,
        payload.ir,
        payload.inputs,
        bindings=payload.bindings,
        uploaded_modules=payload.uploaded,
        max_new_tokens=payload.max_new_tokens,
    )
    frame = encode_result_frame(outputs)
    if compress:
        import zstandard  # lazy: only compressed payloads need it

        frame = zstandard.ZstdCompressor(level=6).compress(frame)
    return frame
