"""Evaluating IR nodes on batched tensors, with no model attached.

A verified graph runs here, node by node, on the values of a whole batch at
once: a ``TOKENS`` value is held as ``[N, ...]`` (every request's token rows
back to back, request ``i`` owning rows ``spans[i]``), a ``REQUESTS`` value as
``[B, ...]``, a ``CONST`` value as is. An op on token rows runs once on the
flat rows with each per-request operand repeated to its request's rows; an op
on per-request values alone runs under ``torch.vmap``, so its body sees one
request's value as the program was written; a segment reduction reduces each
request's span.

A graph that touches the model runs as a generator: a site node *yields* a
``("read", key)`` or ``("write", key, rows[, active])`` request and resumes
when the model reaches that site (see ``program/hf_executor.py``). The
verifier drives the same generator with zero-filled CPU tensors to check
shapes and constant indices before anything runs on a device
(``program/verify.py``).

.. code-block:: python

    env = Env(spans=[(0, 3), (3, 5)], positions=positions, prompt_lengths=lengths, device=device)
    driver = Driver(run_graph(env, ir.prefill.nodes))
    rows = driver.visit(("transformer.h.0", "output"), rows)  # read, maybe write

Elementwise ops broadcast per row: the row shape of each operand (a per-token
value without its token axis, a per-request value, a constant's whole shape)
broadcasts with the others, so a ``[N]`` flag times ``[N, d]`` rows scales
each row. A dim argument that resolves to the token axis at the real rank
raises at run time; the static rules cannot see ranks.

Outside that aligned elementwise path PyTorch broadcasts from the right, so an
operand of higher rank than the token rows would prepend dims to them and pair
every row with every other request's rows; such a call raises. Every call is
sized on the ``meta`` device before it runs, and an ``Env`` refuses a tensor
over ``max_bytes`` or a step whose outputs pass ``budget``, so a program cannot
exhaust host or device memory with ``outer`` or a chain of ``cat`` calls.

An uploaded module's [`ModuleIR`][nnsight.program.ir.ModuleIR] runs through
the same handlers (``run_module_ir``): its ``module_input`` is the value it is
called on and its ``module_tensor`` nodes read the uploaded weights.
"""

from __future__ import annotations

from typing import Any, Callable, Generator

import msgspec
import torch

from .dsl import VerificationError
from .ir import IRNode, ModuleIR, SiteRef, ValueKind
from .ops import BROADCAST, INDEX_OPS, base_name, check_const_index, mixes_token_axis, resolve, safe_getitem

TOKENS, REQUESTS, CONST = ValueKind.TOKENS, ValueKind.REQUESTS, ValueKind.CONST

#: The largest tensor one node may produce, and the total its outputs may hold in one step.
MAX_INTERMEDIATE_BYTES = 2 * 1024 * 1024 * 1024
MAX_STEP_BYTES = 8 * 1024 * 1024 * 1024

#: The ops whose output is a new tensor the budget counts; the others read or record values.
_ALLOCATING = frozenset({"const", "call_torch", "call_module", "call_host_module", "segment_reduce", "index_tokens", "select_flag"})
#: Ops whose float weight operands take the float dtype of their first operand (the rows).
_WEIGHTED = frozenset({"linear", "matmul", "layer_norm", "rms_norm"})

#: Every dtype a binding, state, constant or uploaded tensor may name.
DTYPES: dict[str, torch.dtype] = {
    **{
        str(dtype).removeprefix("torch."): dtype
        for dtype in (
            torch.bool, torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64,
            torch.float16, torch.bfloat16, torch.float32, torch.float64,
        )
    },
    "bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32,
}

SITE_OPS = frozenset({"read_site", "write_site", "skip_site", "read_grad", "write_grad"})


class Val(msgspec.Struct, frozen=True):
    """One node's value and its layout over the batch."""

    data: Any
    kind: ValueKind


class ModuleBinding(msgspec.Struct, frozen=True):
    """A callable a ``call_module`` node runs: a host submodule or an uploaded module's runner."""

    fn: Any
    span: bool = False


class Env:
    """One step's batch: who owns which token rows, and every value the graph produced.

    ``spans[i]`` is request ``i``'s ``(start, end)`` rows; ``positions`` is
    each row's absolute token position and ``prompt_lengths`` each request's
    prompt length. ``active`` (a ``[B]`` bool, or ``None`` for all) marks the
    requests whose step the phase covers: the others keep the model's own
    values and commit no state.

    ``max_bytes`` caps one node's output and ``budget`` the bytes every node's
    outputs hold together (``spent``). ``allow_token_mixing`` is set only for a
    span module, which runs on one request's rows at a time and so may work
    along the token axis.
    """

    def __init__(
        self,
        *,
        spans: list[tuple[int, int]],
        positions: torch.Tensor,
        prompt_lengths: torch.Tensor,
        device: torch.device,
        max_bytes: int = MAX_INTERMEDIATE_BYTES,
        budget: int = MAX_STEP_BYTES,
    ) -> None:
        self.spans = spans
        self.device = device
        self.max_bytes = max_bytes
        self.budget = budget
        self.spent = 0
        self.allow_token_mixing = False
        self.size = len(spans)
        lengths = torch.tensor([end - start for start, end in spans], device=device)
        self.owner = torch.repeat_interleave(torch.arange(self.size, device=device), lengths)
        self.starts = torch.tensor([start for start, _ in spans], device=device, dtype=torch.long)
        self.ends = torch.tensor([end for _, end in spans], device=device, dtype=torch.long)
        self.positions = positions
        self.prompt_lengths = prompt_lengths
        self.active: torch.Tensor | None = None
        self.host: Callable[[str], Any] | None = None  # a call_host_module path -> its module or envoy
        # Values, inputs and effects of the graph, filled as it runs.
        self.values: dict[int, Val] = {}
        self.consts: dict[int, Any] = {}  # node id -> host-side values of a tensor constant
        self.bindings: dict[str, torch.Tensor | None] = {}  # None: a TokenTensor outside prefill
        self.modules: dict[str, ModuleBinding] = {}
        self.tensors: dict[str, torch.Tensor] = {}
        self.states: dict[str, torch.Tensor] = {}
        self.saves: dict[str, Val] = {}
        self.exports: dict[str, Val] = {}
        self.kept: dict[str, Val] = {}
        self.masks: dict[tuple[str, str], torch.Tensor | None] = {}
        self.roots: list[torch.Tensor] = []
        self.stops: list[torch.Tensor] = []

    def __repr__(self) -> str:
        return f"<Env {self.size} requests, {len(self.owner)} rows, {self.spent} of {self.budget} bytes spent>"

    def check(self, node: IRNode, nbytes: int | None) -> None:
        """Refuse an allocation of ``nbytes`` (``None``: size unknown) over the tensor limit or the remaining budget."""
        if nbytes is not None and (nbytes > self.max_bytes or self.spent + nbytes > self.budget):
            raise VerificationError(
                f"[bounded_work] `{node.attrs.get('fn', node.op)}` (line {node.source_line}) needs {nbytes} bytes; "
                f"the limits are {self.max_bytes} per tensor and {self.budget} per step, {self.spent} spent"
            )

    def spend(self, node: IRNode, value: Val) -> None:
        """Count the new storage ``value`` holds against the budget; a view of an input costs nothing."""
        held = {t.untyped_storage().data_ptr() for i in node.inputs for t in _flat_tensors(self.values[i].data)}
        fresh = {t.untyped_storage().data_ptr(): t.untyped_storage().nbytes() for t in _flat_tensors(value.data)}
        for pointer, nbytes in fresh.items():
            if pointer not in held:
                self.check(node, nbytes)
                self.spent += nbytes


# ---------------------------------------------------------------------------
# Calling a torch op on batched values
# ---------------------------------------------------------------------------


def fill(template: Any, given: list) -> Any:
    """Rebuild a call argument from its IR template, substituting ``{"$in": k}`` with ``given[k]``."""
    if isinstance(template, list):
        return tuple(fill(item, given) for item in template)
    if not isinstance(template, dict):
        return template
    if "$in" in template:
        return given[template["$in"]]
    if "$slice" in template:
        return slice(*(fill(part, given) for part in template["$slice"]))
    if "$ellipsis" in template:
        return Ellipsis
    if "$dtype" in template:
        return DTYPES[template["$dtype"]]
    raise ValueError(f"Unknown argument template {template!r}")


def _map_out(value: Any, fn: Callable[[torch.Tensor], torch.Tensor]) -> Any:
    if isinstance(value, torch.Tensor):
        return fn(value)
    if isinstance(value, tuple):
        return tuple(_map_out(item, fn) for item in value)
    return value


def _flat_tensors(value: Any) -> list[torch.Tensor]:
    if isinstance(value, torch.Tensor):
        return [value]
    return [tensor for item in value for tensor in _flat_tensors(item)] if isinstance(value, tuple) else []


def align(rows: torch.Tensor, rank: int) -> torch.Tensor:
    """Insert unit dims after the leading axis so a lower-rank ``rows`` broadcasts over each row's own dims."""
    return rows.view(rows.shape[0], *[1] * (rank - rows.dim()), *rows.shape[1:]) if rank > rows.dim() else rows


def _per_token(env: Env, node: IRNode, data: torch.Tensor, rank: int = 0) -> torch.Tensor:
    # Repeat each request's value to its rows; the copy is N rows, so it is sized first.
    env.check(node, data[:1].numel() * data.element_size() * len(env.owner))
    return align(data.index_select(0, env.owner), rank)


def _meta_bytes(fn: Callable, call: tuple, name: str = "") -> int | None:
    # The bytes `fn` would return, from a run on meta tensors: shapes only, nothing allocated.
    # None when the op has no meta form or a data-dependent shape (a bool mask), which never
    # outgrows its input and is counted after it runs. An elementwise op grows only by
    # broadcasting, so it is bounded from the broadcast shape at 8 bytes an element (the
    # widest dtype): its meta run takes ~90 us against ~15 us for other ops.
    if name in BROADCAST:
        tensors = [t for t in _flat_tensors((*call[0], *call[1].values())) if isinstance(t, torch.Tensor)]
        try:
            shape = torch.broadcast_shapes(*(tensor.shape for tensor in tensors))
        except RuntimeError:
            return None  # the real call raises the shape error
        return shape.numel() * 8

    def meta(tensor: torch.Tensor) -> torch.Tensor:
        return torch.empty(tensor.shape, dtype=tensor.dtype, device="meta")

    try:
        out = fn(*_map_out(call[0], meta), **{key: _map_out(value, meta) for key, value in call[1].items()})
    except Exception:  # noqa: BLE001 -- no meta form: sized after the real call instead
        return None
    return sum(tensor.numel() * tensor.element_size() for tensor in _flat_tensors(out))


def _match_dtype(name: str, call: tuple) -> tuple:
    # A float32 weight on bfloat16 rows (or the reverse) takes the rows' dtype, as the
    # model's own Linear or LayerNorm would; elementwise ops promote as PyTorch does.
    args, kwargs = call
    rows = args[0] if args else None
    if name not in _WEIGHTED or not isinstance(rows, torch.Tensor) or not rows.is_floating_point():
        return call

    def cast(value: Any) -> Any:
        floating = isinstance(value, torch.Tensor) and value.is_floating_point()
        return value.to(rows.dtype) if floating and value.dtype != rows.dtype else value

    return (rows, *(cast(arg) for arg in args[1:])), {key: cast(value) for key, value in kwargs.items()}


def _refuse_broadcast_over_rows(node: IRNode, name: str, given: list, values: list[Val]) -> None:
    # Off the aligned elementwise path torch broadcasts from the right: an operand of higher
    # rank than the token rows prepends dims to them, so row i would meet every request's
    # rows (`matmul(h[N, D], c[N, D, D])` is [N, N, D]). A constant is one row's value, so
    # cosine_similarity, which pairs it with each row, needs it a rank lower still.
    rank = max(tensor.dim() for tensor, value in zip(given, values) if value.kind is TOKENS)
    for tensor, value in zip(given, values):
        if value.kind is TOKENS or not isinstance(tensor, torch.Tensor):
            continue
        limit = rank - 1 if name == "cosine_similarity" and value.kind is CONST else rank
        if tensor.dim() > limit:
            raise RuntimeError(
                f"`{node.attrs['fn']}` broadcasts a rank-{tensor.dim()} operand against per-token rows of rank {rank}, "
                f"which pairs rows of different requests (line {node.source_line})"
            )


def _rowwise_product(name: str, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    # One weight per request, repeated to its rows: a batched product, row by row.
    if name == "linear" and weight.dim() == 3:
        weight = weight.transpose(-1, -2)
    if weight.dim() == 2:  # one vector per row: x @ v
        return (x * weight.view(weight.shape[0], *[1] * (x.dim() - 2), -1)).sum(-1)
    weight = weight.view(weight.shape[0], *[1] * (x.dim() - 2), *weight.shape[1:])
    return torch.matmul(x.unsqueeze(-2), weight).squeeze(-2)


def _einsum_rows(env: Env, node: IRNode, equation: str, values: list[Val]) -> torch.Tensor:
    inputs, arrow, output = "".join(equation.split()).partition("->")
    subscripts = inputs.split(",")
    if not arrow:  # PyTorch's implicit output: the letters that appear once, sorted
        output = "".join(sorted(letter for letter in set(inputs) if inputs.count(letter) == 1 and letter != ","))
    token = next(sub[0] for sub, value in zip(subscripts, values) if value.kind is TOKENS)
    operands = []
    for index, value in enumerate(values):
        if value.kind is REQUESTS:
            subscripts[index] = token + subscripts[index]
            operands.append(_per_token(env, node, value.data))
        else:
            operands.append(value.data)
    call = ((f"{','.join(subscripts)}->{output}", *operands), {})
    env.check(node, _meta_bytes(torch.einsum, call))
    return torch.einsum(*call[0])


def _row_rank(value: Val) -> int:
    # The rank an operand has with a leading row axis: a constant's whole shape is one row's.
    if value.kind is CONST:
        return value.data.dim() + 1 if isinstance(value.data, torch.Tensor) else 0
    return value.data.dim()


def _refuse_token_axis(node: IRNode, name: str, call: tuple, token_rank: int | None) -> None:
    args, kwargs = call
    if name in ("cat", "concat", "stack"):
        mixes = mixes_token_axis(name, args[1:], kwargs, args[0][0].dim())
    elif token_rank is None or (
        name in ("max", "min") and ((len(args) > 1 and isinstance(args[1], torch.Tensor)) or "other" in kwargs)
    ):
        mixes = False  # the elementwise maximum of two tensors takes no dim
    else:  # the dim indexes the per-row operands' rank, whichever argument (or keyword) holds the tokens
        mixes = mixes_token_axis(name, args[1:], kwargs, token_rank)
    if mixes:
        raise RuntimeError(f"`{node.attrs['fn']}` runs along the token rows, which belong to different requests (line {node.source_line})")


def _keep_rows(env: Env, node: IRNode, out: Any) -> Any:
    rows = len(env.owner)
    if any(tensor.dim() == 0 or tensor.shape[0] != rows for tensor in _flat_tensors(out)):
        raise RuntimeError(f"`{node.attrs['fn']}` did not keep one row per token (line {node.source_line})")
    return out


def _rowwise_call(env: Env, node: IRNode, name: str, values: list[Val]) -> torch.Tensor:
    args_t, kwargs_t = node.attrs["args"], node.attrs["kwargs"]
    x = values[args_t[0]["$in"]].data
    weight = _per_token(env, node, values[args_t[1]["$in"]].data)
    if x.is_floating_point() and weight.is_floating_point():
        weight = weight.to(x.dtype)  # a float32 vector binding on bfloat16 rows
    out = _rowwise_product(name, x, weight)
    bias_t = args_t[2] if len(args_t) > 2 else kwargs_t.get("bias")  # linear's optional bias
    if isinstance(bias_t, dict):  # aligned to the product's rank: a [B] bias on [N] dot products stays [N]
        held = values[bias_t["$in"]]
        out = out + (_per_token(env, node, held.data, out.dim()) if held.kind is REQUESTS else held.data)
    return _keep_rows(env, node, out)


def _row_operands(env: Env, node: IRNode, name: str, values: list[Val]) -> list:
    # Each operand as the call receives it: per-request values repeated to their rows and, for
    # an elementwise op (or the two-tensor max / min), every operand aligned to a common row rank.
    if name in BROADCAST or (name in ("max", "min") and len(values) > 1):
        rank = max(_row_rank(value) for value in values)
        return [
            _per_token(env, node, v.data, rank) if v.kind is REQUESTS else align(v.data, rank) if v.kind is TOKENS else v.data
            for v in values
        ]
    given = [_per_token(env, node, v.data) if v.kind is REQUESTS else v.data for v in values]
    if not env.allow_token_mixing:
        _refuse_broadcast_over_rows(node, name, given, values)
    return given


def _call_rows(env: Env, node: IRNode, values: list[Val]) -> Any:
    fn, name = resolve(node.attrs["fn"]), base_name(node.attrs["fn"])
    args_t, kwargs_t = node.attrs["args"], node.attrs["kwargs"]
    if name == "einsum":
        return _einsum_rows(env, node, args_t[0], [values[ref["$in"]] for ref in args_t[1:]])
    if name in ("matmul", "linear", "outer") and any(v.kind is TOKENS and v.data.dim() < 2 for v in values):
        # A [N] operand is one vector over the token axis: the product would contract every request's rows.
        raise RuntimeError(f"`{node.attrs['fn']}` on a per-token value needs rows of rank >= 1 (line {node.source_line})")
    weight = args_t[1] if len(args_t) > 1 else None
    if name in ("matmul", "linear") and isinstance(weight, dict) and values[weight["$in"]].kind is REQUESTS:
        return _rowwise_call(env, node, name, values)
    given = _row_operands(env, node, name, values)
    call = _match_dtype(name, (fill(args_t, given), {key: fill(value, given) for key, value in kwargs_t.items()}))
    if not env.allow_token_mixing:
        token_rank = max((t.dim() for t, v in zip(given, values) if v.kind is not CONST), default=None)
        _refuse_token_axis(node, name, call, token_rank)
    _check_const_index(env, node, name, call)
    env.check(node, _meta_bytes(fn, call, name))
    return _keep_rows(env, node, fn(*call[0], **call[1]))


def _call_requests(env: Env, node: IRNode, values: list[Val]) -> Any:
    fn, name = resolve(node.attrs["fn"]), base_name(node.attrs["fn"])
    args_t, kwargs_t = node.attrs["args"], node.attrs["kwargs"]
    batched = [value.data for value in values if value.kind is REQUESTS]

    def run(*tensors: torch.Tensor) -> Any:
        it = iter(tensors)
        given = [next(it) if value.kind is REQUESTS else value.data for value in values]
        call = _match_dtype(name, (fill(args_t, given), {key: fill(value, given) for key, value in kwargs_t.items()}))
        _check_const_index(env, node, name, call)
        return fn(*call[0], **call[1])

    # Sized from a meta run of one request's slice, times the batch (the closure holds the
    # constant operands, so the elementwise broadcast bound would not see them).
    one = _meta_bytes(run, (tuple(tensor[0] for tensor in batched), {}))
    env.check(node, None if one is None else one * env.size)
    if env.size == 1:  # no vmap for a batch of one
        return _map_out(run(*(tensor[0] for tensor in batched)), lambda tensor: tensor.unsqueeze(0))
    return torch.vmap(run)(*batched)


def _check_const_index(env: Env, node: IRNode, name: str, call: tuple) -> None:
    # A gather/scatter/index_select index that is a program constant is checked on the host,
    # so a constant out of range is an error, not a silent clamp to the edge row.
    if name not in INDEX_OPS:
        return
    args, kwargs = call
    template = node.attrs["args"][2] if len(node.attrs["args"]) > 2 else node.attrs["kwargs"].get("index")
    if not (isinstance(template, dict) and "$in" in template):
        return
    source = node.inputs[template["$in"]]
    if source in env.consts:
        check_const_index(args[0], args[1] if len(args) > 1 else kwargs["dim"], env.consts[source])


def _call_torch(env: Env, node: IRNode) -> Val:
    values = [env.values[index] for index in node.inputs]
    if node.kind is TOKENS:
        return Val(_call_rows(env, node, values), TOKENS)
    if node.kind is REQUESTS:
        return Val(_call_requests(env, node, values), REQUESTS)
    fn, name, given = resolve(node.attrs["fn"]), base_name(node.attrs["fn"]), [value.data for value in values]
    call = _match_dtype(name, (fill(node.attrs["args"], given), {key: fill(value, given) for key, value in node.attrs["kwargs"].items()}))
    _check_const_index(env, node, name, call)
    env.check(node, _meta_bytes(fn, call, name))
    return Val(fn(*call[0], **call[1]), CONST)


# ---------------------------------------------------------------------------
# Token selection, segment reductions, context, constants and state
# ---------------------------------------------------------------------------


def _segment(env: Env, node: IRNode) -> Val:
    # One reduction per request, over its own span: B kernel launches per segment node.
    x = env.values[node.inputs[0]].data
    reduce, dim = node.attrs["reduce"], node.attrs["dim"]
    fn = getattr(torch, reduce)
    kwargs: dict[str, Any] = {} if dim is None else {"dim": 0}
    if reduce in ("var", "std"):
        kwargs["correction"] = node.attrs["correction"]
    parts = [fn(x[start:end], **kwargs) for start, end in env.spans]
    if isinstance(parts[0], tuple):  # max / min / median along a dim: (values, indices)
        return Val((torch.stack([part[0] for part in parts]), torch.stack([part[1] for part in parts])), REQUESTS)
    return Val(torch.stack(parts), REQUESTS)


def _index_tokens(env: Env, node: IRNode) -> Val:
    x = env.values[node.inputs[0]].data
    token, rest = node.attrs["token"], fill(node.attrs["rest"], [])
    if token == ":":
        return Val(safe_getitem(x, (slice(None), *rest)), TOKENS)
    picked = x.index_select(0, env.starts if token in ("0", ":1") else env.ends - 1)
    if token in (":1", "-1:"):
        return Val(safe_getitem(picked.unsqueeze(1), (slice(None), slice(None), *rest)), REQUESTS)
    return Val(safe_getitem(picked, (slice(None), *rest)), REQUESTS)


def _select_flag(env: Env, node: IRNode) -> Val:
    rows = env.ends - 1 if node.attrs["which"] == "last_prompt" else env.starts
    return Val(env.values[node.inputs[0]].data.index_select(0, rows), REQUESTS)


def _ctx_flag(env: Env, node: IRNode) -> Val:
    if node.attrs["flag"] == "prompt_len":
        return Val(env.prompt_lengths, REQUESTS)
    # positions: per-token, or per-request in decode, where request i owns exactly row i.
    return Val(env.positions, node.kind)


def _const(env: Env, node: IRNode) -> Val:
    attrs = node.attrs
    if attrs["dtype"] is None:
        return Val(attrs["value"], CONST)
    env.consts[node.id] = attrs["value"]
    tensor = torch.tensor(attrs["value"], dtype=DTYPES[attrs["dtype"]], device=env.device)
    return Val(tensor.reshape(attrs["shape"]), CONST)


def _write_state(env: Env, node: IRNode) -> None:
    value, old = env.values[node.inputs[0]], env.states[node.attrs["name"]]
    new = torch.as_tensor(value.data, device=old.device).to(old.dtype)
    if value.kind is CONST:  # one value for every request: it must already have the state's shape
        new = new.expand(old.shape[1:]).expand_as(old)
    if new.shape != old.shape:  # torch.where would broadcast a [B] value across a [B, d] state when B == d
        raise RuntimeError(
            f"State `{node.attrs['name']}` holds {tuple(old.shape[1:])} per request, "
            f"got {tuple(new.shape[1:])} (line {node.source_line})"
        )
    if env.active is not None:  # a request outside the phase's steps keeps its state
        new = torch.where(align(env.active, old.dim()), new, old)
    env.states[node.attrs["name"]] = new


def _where(env: Env, node: IRNode, value: Val) -> torch.Tensor | None:
    if len(node.inputs) == 1:
        return None
    mask = env.values[node.inputs[1]]
    data = torch.as_tensor(mask.data, device=env.device)
    if data.dim() != 1:
        raise RuntimeError(
            f"A `where` mask holds one bool per token or request, got shape {tuple(data.shape)} (line {node.source_line})"
        )
    data = data.bool()
    # A per-request mask on a per-token value flags all of the request's rows.
    return data.index_select(0, env.owner) if value.kind is TOKENS and mask.kind is REQUESTS else data


def _record(table: str, *, detach: bool) -> Callable[[Env, IRNode], None]:
    def run(env: Env, node: IRNode) -> None:
        value = env.values[node.inputs[0]]
        stored = Val(_map_out(value.data, lambda tensor: tensor.detach()), value.kind) if detach else value
        getattr(env, table)[node.attrs["name"]] = stored
        env.masks[(node.op, node.attrs["name"])] = _where(env, node, value)

    return run


def _getitem_tuple(env: Env, node: IRNode) -> Val:
    value = env.values[node.inputs[0]]
    return Val(value.data[node.attrs["index"]], value.kind)


# ---------------------------------------------------------------------------
# Module calls
# ---------------------------------------------------------------------------


def _apply(binding: ModuleBinding, value: Val, env: Env) -> Val:
    data = value.data
    if binding.span and value.kind is not TOKENS:
        # A span module sees all the rows it is given at once: on [B, ...] per-request values
        # that would be every request's value together.
        raise RuntimeError(f"A span module runs on per-token rows, one request at a time; got a {value.kind.value} value")
    if value.kind is CONST:  # a shared value: one row
        return Val(binding.fn(torch.as_tensor(data, device=env.device).unsqueeze(0)).squeeze(0), CONST)
    if binding.span:  # each request's rows together, never two requests at once
        parts = []
        for start, end in env.spans:
            part = binding.fn(data[start:end])
            if not isinstance(part, torch.Tensor) or part.dim() == 0 or part.shape[0] != end - start:
                raise RuntimeError(f"A span module call did not keep one row per token of its request ({end - start})")
            parts.append(part)
        return Val(torch.cat(parts), TOKENS)
    out = binding.fn(data)
    if not isinstance(out, torch.Tensor) or out.dim() == 0 or out.shape[0] != data.shape[0]:
        raise RuntimeError(f"A token-wise module call did not keep one row per {value.kind.value[:-1]}")
    return Val(out, value.kind)


def make_host_call(target: Any, device: torch.device) -> Callable[[torch.Tensor], torch.Tensor]:
    """Wrap a submodule of the model so rows reach it on its own device and dtype and return on ``device``.

    ``target`` is the submodule or its envoy. Under a ``device_map`` the
    submodule may sit on another GPU than the program's rows; a float value
    meets a float module in the module's dtype (``bfloat16`` rows plus a
    ``float32`` steering vector are ``float32``, and the model's ``bfloat16``
    head takes them as ``bfloat16``). An envoy's call runs the module ad hoc,
    out of the forward's handoffs, and on a tensor-parallel model takes and
    returns whole tensors (``TPEnvoy`` in modeling/tp/envoys.py).
    """
    module = target if isinstance(target, torch.nn.Module) else target._module
    parameter = next(module.parameters(), None)

    def call(x: torch.Tensor) -> torch.Tensor:
        if parameter is not None:
            floating = x.is_floating_point() and parameter.is_floating_point()
            x = x.to(device=parameter.device, dtype=parameter.dtype if floating else x.dtype)
        return target(x).to(device)

    return call


def _call_module(env: Env, node: IRNode) -> Val:
    return _apply(env.modules[node.attrs["binding"]], env.values[node.inputs[0]], env)


def _call_host_module(env: Env, node: IRNode) -> Val:
    fn = make_host_call(env.host(node.attrs["site_path"]), env.device)
    return _apply(ModuleBinding(fn=fn), env.values[node.inputs[0]], env)


def run_module_ir(
    mir: ModuleIR,
    tensors: dict[str, torch.Tensor],
    x: torch.Tensor,
    *,
    max_bytes: int = MAX_INTERMEDIATE_BYTES,
    budget: int = MAX_STEP_BYTES,
) -> torch.Tensor:
    """Run an uploaded module's graph on ``x`` (its rows, or one request's span).

    Weights keep their own dtype. ``linear``, ``matmul``, ``layer_norm`` and
    ``rms_norm`` cast a float weight to the float dtype of the rows they run
    on, so a ``float32`` Linear runs on ``bfloat16`` activations, and an SAE
    that calls ``x.float()`` first runs in ``float32`` with its ``float32``
    weights. Autograd flows through every op, so a backward phase
    differentiates through the module. A span module may work along its
    rows' token axis: they are one request's. ``max_bytes`` and ``budget``
    bound its intermediates as in ``Env``.
    """
    empty = torch.zeros(0, dtype=torch.long, device=x.device)
    env = Env(spans=[(0, x.shape[0])], positions=empty, prompt_lengths=empty, device=x.device, max_bytes=max_bytes, budget=budget)
    env.allow_token_mixing = mir.mode == "span"
    env.tensors = {name: tensor.to(x.device) for name, tensor in tensors.items()}
    env.values[0] = Val(x, TOKENS)
    for node in mir.nodes[1:]:
        out = evaluate(env, node)
        if out is not None:
            env.values[node.id] = out
    return env.values[mir.output_id].data


def evaluate(env: Env, node: IRNode) -> Val | None:
    """Run a node that is not a site; count the new tensor it makes against ``env``'s budget."""
    out = HANDLERS[node.op](env, node)
    if out is not None and node.op in _ALLOCATING:
        env.spend(node, out)
    return out


#: The handler of every op that is not a site: it computes the node's value, or records an effect.
HANDLERS: dict[str, Callable[[Env, IRNode], Val | None]] = {
    "binding": lambda env, node: Val(env.bindings[node.attrs["name"]], node.kind),
    "module_tensor": lambda env, node: Val(env.tensors[node.attrs["name"]], CONST),
    "const": _const,
    "ctx_flag": _ctx_flag,
    "call_torch": _call_torch,
    "select_flag": _select_flag,
    "index_tokens": _index_tokens,
    "segment_reduce": _segment,
    "read_state": lambda env, node: Val(env.states[node.attrs["name"]], REQUESTS),
    "write_state": _write_state,
    "save": _record("saves", detach=True),
    "export": _record("exports", detach=True),
    "keep_for_backward": _record("kept", detach=False),
    "backward_root": lambda env, node: env.roots.append(env.values[node.inputs[0]].data),
    "stop_if": lambda env, node: env.stops.append(env.values[node.inputs[0]].data),
    "getitem_tuple": _getitem_tuple,
    "call_module": _call_module,
    "call_host_module": _call_host_module,
}


# ---------------------------------------------------------------------------
# Sites: where the graph waits for the model
# ---------------------------------------------------------------------------


def site_of(node: IRNode) -> SiteRef:
    """Read the SiteRef a site node's attrs hold."""
    return msgspec.convert(node.attrs["site"], SiteRef)


def site_key(node: IRNode) -> tuple[str, str]:
    """Map a site node to the ``(module_path, port)`` key a driver is visited with.

    A skip keeps its own ``(path, "skip")`` key, so the model can offer it
    before the module runs and not run the module; a gradient node's key is
    ``("grad", name)``.
    """
    if node.op in ("read_grad", "write_grad"):
        return ("grad", node.attrs["name"])
    site = site_of(node)
    return (site.module_path, site.port)


def site_step(env: Env, node: IRNode) -> Generator[tuple, Any, Val | None]:
    """Run one site node: yield its read or write request, return the value a read produced."""
    key = site_key(node)
    if node.op in ("read_site", "read_grad"):
        data = yield ("read", key)
        return Val(data, node.kind)
    value = env.values[node.inputs[0]]
    data = value.data
    if key[0] == "" and value.kind is CONST:  # one logits row (or sample) for every request
        data = torch.as_tensor(data, device=env.device).expand(env.size, *torch.as_tensor(data).shape)
    if env.active is None or node.op == "write_grad":
        yield ("write", key, data)
    else:  # requests outside the decode window keep the site's own value
        rows = env.active if key[0] == "" else env.active.index_select(0, env.owner)
        yield ("write", key, data, align(rows, data.dim()))
    return None


def run_graph(env: Env, nodes: tuple[IRNode, ...]) -> Generator[tuple, Any, None]:
    """Run ``nodes`` on ``env``, yielding at each site node until the model reaches it."""
    for node in nodes:
        out = (yield from site_step(env, node)) if node.op in SITE_OPS else evaluate(env, node)
        if out is not None:
            env.values[node.id] = out


class Driver:
    """Steps a ``run_graph`` generator as the model reaches the sites it waits on.

    ``visit(key, value)`` is called with every site the forward reaches; while
    the graph waits on that key, a read is answered with ``value`` and a write
    replaces it. ``busy`` is set while the graph itself runs, so a site its own
    module call reaches is not mistaken for the model's.
    """

    def __init__(self, program: Generator) -> None:
        self.program = program
        self.busy = False
        self.pending: tuple | None = None
        self.pending = self._send(None)

    def __repr__(self) -> str:
        return f"<Driver waiting on {self.pending[1] if self.pending is not None else None}>"

    def _send(self, value: Any) -> tuple | None:
        self.busy = True
        try:
            return self.program.send(value)
        except StopIteration:
            return None
        finally:
            self.busy = False

    def waits_on(self, key: tuple[str, str]) -> bool:
        """Whether the graph is parked on ``key`` (and not running a module call of its own)."""
        return not self.busy and self.pending is not None and self.pending[1] == key

    def visit(self, key: tuple[str, str], value: Any) -> Any:
        """Serve ``value`` at ``key``; return the value the forward continues with."""
        while self.waits_on(key):
            if self.pending[0] == "read":
                self.pending = self._send(value)
            else:
                pending = self.pending
                value = pending[2] if len(pending) == 3 else torch.where(pending[3], pending[2], value)
                self.pending = self._send(None)
        return value

    def pump(self, answers: dict) -> None:
        """Answer every read the graph makes from ``answers`` until it finishes or writes."""
        while self.pending is not None and self.pending[0] == "read":
            self.visit(self.pending[1], answers[self.pending[1]])

    def finish(self, where: str) -> None:
        """Raise if the graph still waits on a site ``where`` never reached."""
        if self.pending is not None:
            raise RuntimeError(f"The program waited for {self.pending[1]}, which {where} never reached")
