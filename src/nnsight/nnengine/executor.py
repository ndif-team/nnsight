"""Batched PyTorch executor for a verified ProgramIR.

The model runs on flat token rows: every request's rows of the step back to
back, as vLLM lays them out. Its forward is called as
``model(input_ids, layout, kv_cache)`` and returns ``[T, vocab]`` logits;
``kv_cache`` is a dict the model owns and extends. A phase graph runs as a
generator: module hooks resume it at each site it reads or writes, and the
root's ``logits``/``samples`` are served after the forward from each request's
last row.

Values are held batched: `TOKENS` as ``[T, ...]``, `REQUESTS` as
``[G, ...]``. An op on tokens runs once on the flat rows with per-request
operands repeated to their rows; an op on per-request values alone runs
under ``torch.vmap``; segment reductions use the monoid statistics of
``chunk_lower`` (``index_add_``/``index_reduce_``, as ``vectorized`` does).

Elementwise ops broadcast per row: the row shape of each operand (a
per-token value without its token axis, a per-request value, a constant's
whole shape) broadcasts with the others, so a ``[T]`` flag times ``[T, d]``
rows scales each row. A dim argument that resolves to the token axis at the
real rank raises at run time; the verifier cannot see ranks.
"""

from __future__ import annotations

import contextlib
import contextvars
from typing import Any, Callable, Generator, Iterator

import msgspec
import torch

from .chunk_lower import ChunkedPhasePlan, MonoidSpec, finalize_stats, identity_stats, lower_chunked_prefill, merge_stats, partial_stats
from .continuation import ContinuationState
from .dsl import ModelSchema
from .ir import BindingSpec, IRNode, PhaseGraph, ProgramIR, ValueKind
from .ops import BROADCAST, base_name, mixes_token_axis, resolve, safe_getitem
from .verify import site_of

TOKENS, REQUESTS, CONST = ValueKind.TOKENS, ValueKind.REQUESTS, ValueKind.CONST
_SITE_OPS = {"read_site", "write_site", "skip_site", "read_grad", "write_grad"}
_DTYPES = {
    **{str(d).removeprefix("torch."): d for d in (torch.bool, torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64, torch.float16, torch.bfloat16, torch.float32, torch.float64)},
    "bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32,
}
_KERNEL_DIMS = {"heads": 1}  # kernel_slice key -> the dim of a kernel site it indexes


_LINEARIZED: contextvars.ContextVar[bool] = contextvars.ContextVar("nnengine_linearized", default=False)


def is_linearized_backward() -> bool:
    """Whether the running forward feeds a ``linearized_dx`` backward.

    A model checks this in its forward and detaches the attention softmax
    weights and the normalization scales, so the gradient the backward reads
    is the linearized ``d(root)/d(t)`` with those treated as constants.
    """
    return _LINEARIZED.get()


@contextlib.contextmanager
def linearized_mode(enabled: bool = True) -> Iterator[None]:
    """Set ``is_linearized_backward()`` to ``enabled`` inside the block; the executor wraps a ``linearized_dx`` forward in it."""
    token = _LINEARIZED.set(enabled)
    try:
        yield
    finally:
        _LINEARIZED.reset(token)


class BatchLayout(msgspec.Struct, frozen=True):
    """One step's rows: request ``g`` owns rows ``spans[g]`` (start, end) at absolute positions from ``chunk_starts[g]``."""

    req_ids: tuple[str, ...]
    spans: tuple[tuple[int, int], ...]
    prompt_lengths: tuple[int, ...]
    chunk_starts: tuple[int, ...]
    is_decode: bool = False
    decode_steps: tuple[int, ...] = ()


class StepResult(msgspec.Struct, frozen=True):
    """One step's per-request saves and exports, the batch's logits and samples, and the requests a ``stop_if`` ended."""

    saves: dict[str, dict[str, Any]]
    exports: dict[str, dict[str, Any]]
    logits: Any
    samples: Any
    stopped: frozenset[str] = frozenset()
    # req -> {prefix_len: the request's ContinuationState had its prefill stopped after prefix_len tokens}
    snapshots: dict[str, dict[int, ContinuationState]] = {}


class RequestOutput(msgspec.Struct, frozen=True):
    """Everything one request returned: per-name lists with one entry per step that recorded it (the prefill is one entry)."""

    saves: dict[str, list]
    exports: dict[str, list]
    tokens: list[int]
    stopped: bool = False


class _Val(msgspec.Struct, frozen=True):
    data: Any
    kind: ValueKind


class _Env:
    def __init__(self, *, layout: BatchLayout, device: torch.device, model: torch.nn.Module, plan: ChunkedPhasePlan | None) -> None:
        self.layout = layout
        self.model = model
        self.plan = plan
        self.device = device
        self.size = len(layout.req_ids)
        lengths = torch.tensor([end - start for start, end in layout.spans], device=device)
        self.owner = torch.repeat_interleave(torch.arange(self.size, device=device), lengths)
        starts = torch.tensor([start for start, _ in layout.spans], device=device)
        offset = torch.arange(len(self.owner), device=device) - starts[self.owner]
        self.positions = torch.tensor(layout.chunk_starts, device=device)[self.owner] + offset
        self.local = offset  # position within this step's rows
        self.starts = starts
        self.ends = torch.tensor([end for _, end in layout.spans], device=device)
        self.prompt_lengths = torch.tensor(layout.prompt_lengths, device=device)
        done = [c + (e - s) >= p for c, (s, e), p in zip(layout.chunk_starts, layout.spans, layout.prompt_lengths)]
        self.final = torch.tensor([layout.is_decode or d for d in done], device=device)
        self.active: torch.Tensor | None = None  # decode: the requests whose step the phase covers; None is all
        self.masks: dict[tuple[str, str], torch.Tensor | None] = {}  # (op, name) -> the `where` mask of a save/export
        self.stops: list[torch.Tensor] = []
        self.values: dict[int, _Val] = {}
        self.bindings: dict[str, torch.Tensor] = {}
        self.modules: dict[str, torch.nn.Module] = {}
        self.span_modules: set[str] = set()
        self.states: dict[str, torch.Tensor] = {}
        self.stored: list[dict[str, torch.Tensor]] = [{} for _ in layout.req_ids]
        self.acc_out: dict[str, torch.Tensor] = {}
        # Snapshot boundaries: cuts[j][g] is an absolute prefix length inside request g's rows, or -1; cut_acc[j] the accumulators there.
        self.cuts: list[torch.Tensor] = []
        self.cut_acc: list[dict[str, torch.Tensor]] = []
        self.saves: dict[str, _Val] = {}
        self.exports: dict[str, _Val] = {}
        self.kept: dict[str, _Val] = {}
        self.roots: list[torch.Tensor] = []
        self.coalesce = False  # call_module yields a _ModuleCall instead of calling (OpenStep.visit sets it)


def _fill(template: Any, given: list) -> Any:
    if isinstance(template, list):
        return tuple(_fill(item, given) for item in template)
    if not isinstance(template, dict):
        return template
    if "$in" in template:
        return given[template["$in"]]
    if "$slice" in template:
        return slice(*(_fill(part, given) for part in template["$slice"]))
    if "$ellipsis" in template:
        return Ellipsis
    if "$dtype" in template:
        return _DTYPES[template["$dtype"]]
    if "$device" in template:
        return torch.device(template["$device"])
    raise ValueError(f"Unknown argument template {template!r}")


def _map_out(value: Any, fn: Callable[[torch.Tensor], torch.Tensor]) -> Any:
    if isinstance(value, torch.Tensor):
        return fn(value)
    if isinstance(value, tuple):
        return tuple(_map_out(item, fn) for item in value)
    return value


def _align(rows: torch.Tensor, rank: int) -> torch.Tensor:
    # A per-token value of lower rank (a ``[T]`` flag) broadcasts over each row's own dims.
    return rows.view(rows.shape[0], *[1] * (rank - rows.dim()), *rows.shape[1:]) if rank > rows.dim() else rows


def _expand(data: torch.Tensor, env: _Env, rank: int) -> torch.Tensor:
    return _align(data.index_select(0, env.owner), rank)


def _rowwise_product(name: str, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    if name == "linear" and weight.dim() == 3:
        weight = weight.transpose(-1, -2)
    if weight.dim() == 2:  # one vector per row: x @ v
        return (x * weight.view(weight.shape[0], *[1] * (x.dim() - 2), -1)).sum(-1)
    weight = weight.view(weight.shape[0], *[1] * (x.dim() - 2), *weight.shape[1:])
    return torch.matmul(x.unsqueeze(-2), weight).squeeze(-2)


def _einsum_rows(equation: str, values: list[_Val], env: _Env) -> torch.Tensor:
    inputs, arrow, output = "".join(equation.split()).partition("->")
    subscripts = inputs.split(",")
    if not arrow:  # PyTorch's implicit output: the letters that appear once, sorted
        output = "".join(sorted(letter for letter in set(inputs) if inputs.count(letter) == 1 and letter != ","))
    token = next(sub[0] for sub, value in zip(subscripts, values) if value.kind is TOKENS)
    operands = []
    for index, value in enumerate(values):
        if value.kind is REQUESTS:
            subscripts[index] = token + subscripts[index]
            operands.append(value.data.index_select(0, env.owner))
        else:
            operands.append(value.data)
    return torch.einsum(f"{','.join(subscripts)}->{output}", *operands)


def _row_rank(value: _Val) -> int:
    # The rank an operand has with a leading row axis: a constant's whole shape is one row's.
    if value.kind is CONST:
        return value.data.dim() + 1 if isinstance(value.data, torch.Tensor) else 0
    return value.data.dim()


def _refuse_token_axis(node: IRNode, name: str, args: tuple, kwargs: dict, token_rank: int | None) -> None:
    if name in ("cat", "concat", "stack"):
        mixes = mixes_token_axis(name, args[1:], kwargs, args[0][0].dim())
    elif token_rank is None or (name in ("max", "min") and ((len(args) > 1 and isinstance(args[1], torch.Tensor)) or "other" in kwargs)):
        mixes = False  # the elementwise maximum of two tensors takes no dim
    else:  # the dim indexes the per-row operands' rank, whichever argument (or keyword) holds the tokens
        mixes = mixes_token_axis(name, args[1:], kwargs, token_rank)
    if mixes:
        raise RuntimeError(f"`{node.attrs['fn']}` runs along the token rows, which belong to different requests (line {node.source_line})")


def _keep_rows(env: _Env, node: IRNode, out: Any) -> Any:
    rows = len(env.owner)
    if any(t.dim() == 0 or t.shape[0] != rows for t in _flat_tensors(out)):
        raise RuntimeError(f"`{node.attrs['fn']}` did not keep one row per token (line {node.source_line})")
    return out


def _rowwise_call(env: _Env, node: IRNode, name: str, values: list[_Val]) -> torch.Tensor:
    args_t, kwargs_t = node.attrs["args"], node.attrs["kwargs"]
    x = values[args_t[0]["$in"]].data
    out = _rowwise_product(name, x, values[args_t[1]["$in"]].data.index_select(0, env.owner))
    bias_t = args_t[2] if len(args_t) > 2 else kwargs_t.get("bias")  # linear's optional bias
    if isinstance(bias_t, dict):  # aligned to the product's rank: a [G] bias on [T] dot products stays [T]
        held = values[bias_t["$in"]]
        out = out + (_expand(held.data, env, out.dim()) if held.kind is REQUESTS else held.data)
    return _keep_rows(env, node, out)


def _call_rows(env: _Env, node: IRNode, values: list[_Val]) -> Any:
    fn, name = resolve(node.attrs["fn"]), base_name(node.attrs["fn"])
    args_t, kwargs_t = node.attrs["args"], node.attrs["kwargs"]
    if name == "einsum":
        return _einsum_rows(args_t[0], [values[ref["$in"]] for ref in args_t[1:]], env)
    if name in ("matmul", "linear", "outer") and any(v.kind is TOKENS and v.data.dim() < 2 for v in values):
        # A [T] operand is one vector over the token axis: the product would contract the rows of every request.
        raise RuntimeError(f"`{node.attrs['fn']}` on a per-token value needs one row per token of rank >= 1 (line {node.source_line})")
    weight = args_t[1] if len(args_t) > 1 else None
    if name in ("matmul", "linear") and isinstance(weight, dict) and values[weight["$in"]].kind is REQUESTS:
        return _rowwise_call(env, node, name, values)
    if name in BROADCAST:  # each operand's row shape broadcasts with the others'
        rank = max(_row_rank(v) for v in values)
        given = [_expand(v.data, env, rank) if v.kind is REQUESTS else _align(v.data, rank) if v.kind is TOKENS else v.data for v in values]
    else:
        given = [v.data.index_select(0, env.owner) if v.kind is REQUESTS else v.data for v in values]
    args, kwargs = _fill(args_t, given), {key: _fill(value, given) for key, value in kwargs_t.items()}
    token_rank = max((t.dim() for t, v in zip(given, values) if v.kind is not CONST), default=None)
    _refuse_token_axis(node, name, args, kwargs, token_rank)
    return _keep_rows(env, node, fn(*args, **kwargs))


def _flat_tensors(value: Any) -> list:
    if isinstance(value, torch.Tensor):
        return [value]
    return [t for item in value for t in _flat_tensors(item)] if isinstance(value, tuple) else []


def _call_requests(env: _Env, node: IRNode, values: list[_Val]) -> Any:
    fn = resolve(node.attrs["fn"])
    args_t, kwargs_t = node.attrs["args"], node.attrs["kwargs"]
    batched = [value.data for value in values if value.kind is REQUESTS]

    def run(*tensors: torch.Tensor) -> Any:
        it = iter(tensors)
        given = [next(it) if value.kind is REQUESTS else value.data for value in values]
        return fn(*_fill(args_t, given), **{key: _fill(value, given) for key, value in kwargs_t.items()})

    if env.size == 1:  # no vmap for a group of one, as `vectorized._each`
        return _map_out(run(*(tensor[0] for tensor in batched)), lambda t: t.unsqueeze(0))
    return torch.vmap(run)(*batched)


def _call_torch(env: _Env, node: IRNode) -> _Val:
    values = [env.values[i] for i in node.inputs]
    if node.out_kind is TOKENS:
        return _Val(_call_rows(env, node, values), TOKENS)
    if node.out_kind is REQUESTS:
        return _Val(_call_requests(env, node, values), REQUESTS)
    given = [value.data for value in values]
    fn = resolve(node.attrs["fn"])
    return _Val(fn(*_fill(node.attrs["args"], given), **{k: _fill(v, given) for k, v in node.attrs["kwargs"].items()}), CONST)


def _segment(env: _Env, node: IRNode) -> _Val:
    x = env.values[node.inputs[0]].data
    reduce, dim = node.attrs["reduce"], node.attrs["dim"]
    if reduce == "median":  # no monoid: each request's rows in turn, PyTorch's own choice among ties
        parts = [x[start:end].median() if dim is None else x[start:end].median(0) for start, end in env.layout.spans]
        if dim is None:
            return _Val(torch.stack(parts), REQUESTS)
        return _Val((torch.stack([p.values for p in parts]), torch.stack([p.indices for p in parts])), REQUESTS)
    spec = MonoidSpec(node_id=node.id, reduce=reduce, dim=dim, correction=node.attrs.get("correction", 1.0))
    positions = env.positions if env.plan is not None else env.local
    stats = partial_stats(x, spec=spec, owner=env.owner, positions=positions, size=env.size)
    if env.plan is not None:  # merge with the earlier chunks' accumulator
        acc = identity_stats(stats, spec=spec)
        for g, start in enumerate(env.layout.chunk_starts):
            if start > 0:
                for key in acc:
                    name = f"__acc{node.id}.{key}"
                    if name not in env.stored[g]:
                        raise RuntimeError(
                            f"Request {env.layout.req_ids[g]} resumes its prefill at token {start} with no accumulator "
                            f"for the reduction on line {node.source_line}; import its ContinuationState first"
                        )
                    acc[key][g] = env.stored[g][name]
        stats = merge_stats(acc, stats, spec=spec)
        env.acc_out.update({f"__acc{node.id}.{key}": value for key, value in stats.items()})
        for cut, out in zip(env.cuts, env.cut_acc):  # the accumulator over each request's tokens before its cut
            keep = env.positions < cut[env.owner]
            part = partial_stats(x[keep], spec=spec, owner=env.owner[keep], positions=env.positions[keep], size=env.size)
            out.update({f"__acc{node.id}.{key}": value for key, value in merge_stats(acc, part, spec=spec).items()})
    return _Val(finalize_stats(stats, spec=spec, dtype=x.dtype), REQUESTS)


def _index_tokens(env: _Env, node: IRNode) -> _Val:
    x = env.values[node.inputs[0]].data
    token, rest = node.attrs["token"], _fill(node.attrs["rest"], [])
    if token == ":":
        return _Val(safe_getitem(x, (slice(None), *rest)), TOKENS)
    picked = x.index_select(0, env.starts if token in ("0", ":1") else env.ends - 1)
    if token in (":1", "-1:"):
        return _Val(safe_getitem(picked.unsqueeze(1), (slice(None), slice(None), *rest)), REQUESTS)
    return _Val(safe_getitem(picked, (slice(None), *rest)), REQUESTS)


def _select_flag(env: _Env, node: IRNode) -> _Val:
    rows = env.ends - 1 if node.attrs["which"] == "last_prompt" else env.starts
    return _Val(env.values[node.inputs[0]].data.index_select(0, rows), REQUESTS)


def _ctx_flag(env: _Env, node: IRNode) -> _Val:
    if node.attrs["flag"] == "prompt_len":
        return _Val(env.prompt_lengths, REQUESTS)
    # positions: per-token, or per-request in decode, where request g owns exactly row g.
    return _Val(env.positions, node.out_kind)


def _const(env: _Env, node: IRNode) -> _Val:
    attrs = node.attrs
    if attrs["dtype"] is None:
        return _Val(attrs["value"], CONST)
    tensor = torch.tensor(attrs["value"], dtype=_DTYPES[attrs["dtype"]], device=env.device)
    return _Val(tensor.reshape(attrs["shape"]), CONST)


def _write_state(env: _Env, node: IRNode) -> None:
    value, old = env.values[node.inputs[0]], env.states[node.attrs["name"]]
    new = torch.as_tensor(value.data, device=old.device).to(old.dtype)
    if value.kind is CONST:  # one value for every request: it must already have the state's shape
        new = new.expand(old.shape[1:]).expand_as(old)
    if new.shape != old.shape:  # torch.where would broadcast a [G] value across a [G, d] state when G == d
        raise RuntimeError(
            f"State `{node.attrs['name']}` holds {tuple(old.shape[1:])} per request, got {tuple(new.shape[1:])} (line {node.source_line})"
        )
    # A prefill chunk that does not end the prompt commits no state: the store happens once, at the end.
    env.states[node.attrs["name"]] = torch.where(env.final.view(-1, *[1] * (old.dim() - 1)), new, old)


class _ModuleCall(msgspec.Struct, frozen=True):
    # A row-wise module call a coalesced program waits on; the answer is sent back into the program.
    module: Any
    tensor: Any
    mode: str


def _call_module(env: _Env, node: IRNode) -> Generator[tuple, Any, _Val]:
    value = env.values[node.inputs[0]]
    if "binding" in node.attrs:
        module, span = env.modules[node.attrs["binding"]], node.attrs["binding"] in env.span_modules
    else:
        module, span = env.model.get_submodule(node.attrs["module"]), False
    if span and value.kind is TOKENS:
        # ponytail: span calls stay per request; coalescing them needs a module that takes joined spans with their sizes.
        return _Val(torch.cat([module(value.data[start:end]) for start, end in env.layout.spans]), TOKENS)
    if env.coalesce and value.kind is not CONST and isinstance(value.data, torch.Tensor):
        return _Val((yield ("call", _ModuleCall(module=module, tensor=value.data, mode="tokenwise"))), value.kind)
    return _Val(module(value.data), value.kind)


def _where(env: _Env, node: IRNode, value: _Val) -> torch.Tensor | None:
    if len(node.inputs) == 1:
        return None
    mask = env.values[node.inputs[1]]
    data = torch.as_tensor(mask.data, device=env.device)
    if data.dim() != 1:
        raise RuntimeError(f"A `where` mask holds one bool per token or request, got shape {tuple(data.shape)} (line {node.source_line})")
    data = data.bool()
    # A per-request mask on a per-token value flags all of the request's rows.
    return data.index_select(0, env.owner) if value.kind is TOKENS and mask.kind is REQUESTS else data


def _record(table: Callable[[_Env], dict], *, detach: bool) -> Callable[[_Env, IRNode], None]:
    def run(env: _Env, node: IRNode) -> None:
        value = env.values[node.inputs[0]]
        table(env)[node.attrs["name"]] = _Val(_map_out(value.data, lambda t: t.detach()), value.kind) if detach else value
        env.masks[(node.op, node.attrs["name"])] = _where(env, node, value)

    return run


def _getitem_tuple(env: _Env, node: IRNode) -> _Val:
    value = env.values[node.inputs[0]]
    return _Val(value.data[node.attrs["index"]], value.kind)


_HANDLERS: dict[str, Callable[[_Env, IRNode], _Val | None]] = {
    "binding": lambda env, node: _Val(env.bindings[node.attrs["name"]], node.out_kind),
    "const": _const,
    "ctx_flag": _ctx_flag,
    "call_torch": _call_torch,
    "select_flag": _select_flag,
    "index_tokens": _index_tokens,
    "segment_reduce": _segment,
    "read_state": lambda env, node: _Val(env.states[node.attrs["name"]], REQUESTS),
    "write_state": _write_state,
    "save": _record(lambda env: env.saves, detach=True),
    "export": _record(lambda env: env.exports, detach=True),
    "keep_for_backward": _record(lambda env: env.kept, detach=False),
    "backward_root": lambda env, node: env.roots.append(env.values[node.inputs[0]].data),
    "stop_if": lambda env, node: env.stops.append(env.values[node.inputs[0]].data),
    "getitem_tuple": _getitem_tuple,
}


def _site_key(node: IRNode) -> tuple[str, str]:
    if node.op in ("read_grad", "write_grad"):
        return ("grad", node.attrs["name"])
    site = site_of(node)
    if site.port in ("logits", "samples"):
        return ("", site.port)
    if site.port == "kernel":
        return (f"{site.module_path}.{site.kernel_site}", "output")
    return (site.module_path, "output" if site.port == "skip" else site.port)


def _site(env: _Env, node: IRNode) -> Generator[tuple, Any, _Val | None]:
    key = _site_key(node)
    if node.op in ("read_site", "read_grad"):
        data = yield ("read", key)
        if node.op == "read_site" and site_of(node).port == "kernel":
            for name, index in site_of(node).kernel_slice.items():
                data = safe_getitem(data, (slice(None),) * _KERNEL_DIMS[name] + (index,))
        return _Val(data, node.out_kind)
    value = env.values[node.inputs[0]]
    data = value.data
    if key[0] == "" and value.kind is CONST:  # one logits row (or sample) for every request
        data = torch.as_tensor(data, device=env.device).expand(env.size, *torch.as_tensor(data).shape)
    if env.active is None or node.op == "write_grad":  # a gradient write only reaches its own request's saves
        yield ("write", key, data)
    else:  # requests outside the decode window keep the site's own value
        rows = env.active if key[0] == "" else env.active.index_select(0, env.owner)
        yield ("write", key, data, _align(rows, data.dim()))
    return None


def _program(env: _Env, graph: PhaseGraph) -> Generator[tuple, Any, None]:
    for node in graph.nodes:
        if node.op in _SITE_OPS:
            out = yield from _site(env, node)
        elif node.op == "call_module":
            out = yield from _call_module(env, node)
        else:
            out = _HANDLERS[node.op](env, node)
        if out is not None:
            env.values[node.id] = out


class _Driver:
    def __init__(self, program: Generator) -> None:
        self.program = program
        self.busy = False
        self.pending: tuple | None = None
        self.pending = self._send(None)

    def _send(self, value: Any) -> tuple | None:
        self.busy = True  # hooks that fire while the program runs (its own module calls) are not sites
        try:
            return self.program.send(value)
        except StopIteration:
            return None
        finally:
            self.busy = False

    def visit(self, key: tuple, value: Any) -> Any:
        while not self.busy and self.pending is not None and self.pending[1] == key:
            if self.pending[0] == "read":
                self.pending = self._send(value)
            else:
                value = self.pending[2] if len(self.pending) == 3 else torch.where(self.pending[3], self.pending[2], value)
                self.pending = self._send(None)
        return value

    def call(self) -> _ModuleCall | None:
        return self.pending[1] if self.pending is not None and self.pending[0] == "call" else None

    def resume(self, out: Any) -> None:
        self.pending = self._send(out)

    def pump(self, answers: dict) -> None:
        while self.pending is not None and self.pending[0] == "read":
            self.visit(self.pending[1], answers[self.pending[1]])

    def finish(self, where: str) -> None:
        if self.pending is not None:
            raise RuntimeError(f"The program waited for {self.pending[1]}, which {where} never reached")


def _install(model: torch.nn.Module, graph: PhaseGraph, driver: _Driver) -> list:
    paths = {_site_key(n)[0] for n in graph.nodes if n.op in ("read_site", "write_site", "skip_site")} - {""}
    handles = []
    for path in sorted(paths):
        module = model.get_submodule(path)
        handles.append(module.register_forward_pre_hook(
            lambda _m, args, p=path: (driver.visit((p, "input"), args[0]), *args[1:])
        ))
        handles.append(module.register_forward_hook(lambda _m, _args, out, p=path: driver.visit((p, "output"), out)))
    return handles


def _batched_vjp(roots: list, tensors: list) -> list:
    flat = torch.cat([root.reshape(root.shape[0], -1) for root in roots], 1)
    # ponytail: one backward per root component; is_grads_batched when components are many
    per = [torch.autograd.grad(flat[:, k].sum(), tensors, retain_graph=True) for k in range(flat.shape[1])]
    return [torch.stack([grads[i] for grads in per], 1) for i in range(len(tensors))]


def _token_rows(layout: BatchLayout, name: str, tensors: list[torch.Tensor]) -> torch.Tensor:
    # Each request's rows of this step: absolute positions [chunk_start, chunk_start + span length).
    pieces = []
    for req, tensor, start, (lo, hi) in zip(layout.req_ids, tensors, layout.chunk_starts, layout.spans):
        if tensor.dim() == 0 or tensor.shape[0] < start + hi - lo:
            have = tensor.shape[0] if tensor.dim() else 0
            raise ValueError(f"Request {req} binds {have} rows to TokenTensor `{name}`; this step needs rows up to {start + hi - lo}")
        pieces.append(tensor[start : start + hi - lo])
    return torch.cat(pieces)


def _split(value: _Val, g: int, span: tuple[int, int]) -> Any:
    if value.kind is TOKENS:
        return _map_out(value.data, lambda t: t[span[0] : span[1]])
    if value.kind is REQUESTS:
        return _map_out(value.data, lambda t: t[g])
    return value.data


def _piece(value: _Val, mask: torch.Tensor | None, g: int, span: tuple[int, int]) -> tuple[Any, bool]:
    # (request g's piece, whether to record it): a per-token mask keeps the flagged rows, a per-request mask the request.
    piece = _split(value, g, span)
    if mask is None:
        return piece, True
    if value.kind is TOKENS:
        rows = mask[span[0] : span[1]]
        return _map_out(piece, lambda t: t[rows]), bool(rows.any())
    return piece, bool(mask[g])


def _window(env: _Env, graph: PhaseGraph) -> PhaseGraph:
    steps = env.layout.decode_steps or (0,) * env.size
    active = [graph.runs_on(step) for step in steps]
    if not any(active):  # no request is in the window: the forward runs unhooked
        return PhaseGraph(nodes=())
    if not all(active):
        env.active = torch.tensor(active, device=env.device)
        env.final = env.final & env.active  # state writes and stop_if commit only for active requests
    return graph


class OpenStep:
    """A step opened by ``StepExecutor.begin``: the engine hands it each site its forward reaches.

    ``visit(key, value)`` takes a site key, ``(module_path, "input" | "output")``
    or ``("", "logits" | "samples")``, and the step's rows of that value; it
    returns the value the forward continues with. ``sites`` are the module
    sites the phase touches, ``(module_path, "input" | "output")``, the ones
    an engine hooks.
    """

    def __init__(self, *, env: _Env, graph: PhaseGraph) -> None:
        self.env = env
        self.driver = _Driver(_program(env, graph))
        keys = {_site_key(n) for n in graph.nodes if n.op in ("read_site", "write_site", "skip_site")}
        self.sites = frozenset(key for key in keys if key[0])

    def visit(self, key: tuple[str, str], value: Any, *, coalesce: bool = False) -> Any:
        """The value the forward continues with after the program read or wrote ``key``.

        With ``coalesce`` the program stops at its next module call instead of
        making it (`waiting`); `run_module_calls` answers it, and a further
        ``visit`` of the same site takes the program on from there.
        """
        self.env.coalesce = coalesce
        return self.driver.visit(key, value)

    @property
    def waiting(self) -> bool:
        """Whether the program stopped at a module call `run_module_calls` has not answered yet."""
        return self.driver.call() is not None


def _joined(calls: list[_ModuleCall]) -> list[Any]:
    # One call over every program's rows, split back per program; None where that program's call runs alone.
    # A tuple out (a vLLM linear's (out, bias)) splits its first item by rows; each program gets its own copy of the
    # rest, which may hold no 2D+ tensor (rows of its own the split would not divide). Every piece is a copy: a view
    # would share the joined output, so one program's in-place write could reach another's.
    if len(calls) == 1:
        return [None]
    sizes = [call.tensor.shape[0] for call in calls]
    try:
        out = calls[0].module(torch.cat([call.tensor for call in calls]))
    except Exception:  # a bad row: each program calls on its own rows, so only its own step fails
        return [None] * len(calls)
    rows, rest = (out[0], out[1:]) if isinstance(out, tuple) and out else (out, None)
    if not isinstance(rows, torch.Tensor) or rows.dim() == 0 or rows.shape[0] != sum(sizes):
        return [None] * len(calls)
    if rest is not None and any(t.dim() >= 2 for t in _flat_tensors(rest)):
        return [None] * len(calls)
    pieces = [piece.clone() for piece in torch.split(rows, sizes)]
    return pieces if rest is None else [(piece, *_map_out(rest, torch.clone)) for piece in pieces]


def run_module_calls(steps: list[OpenStep]) -> dict[int, Exception]:
    """Answer the module call each of ``steps`` is `waiting` on, one call per module, dtype, device and row shape.

    The rows of the steps calling one module with rows of one dtype, device
    and shape are joined along dim 0 and the module runs once over them. A
    joined call that raises runs again per step, so only the step whose rows
    fail it gets the error. Returns ``{index in steps: error}`` for the steps
    whose call, or whose program after it, raised.
    """
    buckets: dict[tuple, list[int]] = {}
    for index, step in enumerate(steps):
        call = step.driver.call()
        rows = call.tensor
        buckets.setdefault((id(call.module), call.mode, rows.dtype, rows.device, tuple(rows.shape[1:])), []).append(index)
    errors: dict[int, Exception] = {}
    for indices in buckets.values():
        calls = [steps[index].driver.call() for index in indices]
        for index, call, out in zip(indices, calls, _joined(calls)):
            try:
                steps[index].driver.resume(call.module(call.tensor) if out is None else out)
            except Exception as error:
                errors[index] = error
    return errors


class StepExecutor:
    """Runs a ProgramIR step by step on a model, keeping each request's ContinuationState and returned values.

    ``chunk_plan`` defaults to ``lower_chunked_prefill(ir)``; when the prefill
    has none (HOLISTIC), a prefill step must hold each request's whole prompt.
    """

    def __init__(self, model: torch.nn.Module, ir: ProgramIR, *, chunk_plan: ChunkedPhasePlan | None = None) -> None:
        self.model = model
        self.ir = ir
        self.plan = chunk_plan if chunk_plan is not None else lower_chunked_prefill(ir)
        self.continuations: dict[str, ContinuationState] = {}
        self.saves: dict[str, dict[str, list]] = {}
        self.exports: dict[str, dict[str, list]] = {}
        self.stopped: set[str] = set()
        self._pending: dict[str, dict[str, dict[str, list]]] = {"save": {}, "export": {}}

    def step(
        self,
        *,
        input_ids: torch.Tensor,
        layout: BatchLayout,
        bindings: dict[str, dict[str, Any]],
        kv: dict,
        snapshots: dict[str, tuple[int, ...]] | None = None,
    ) -> StepResult:
        """Run one forward (and the backward, if the phase marks a root) for every request in ``layout`` (``snapshots``: see `begin`)."""
        env, graph = self._open(layout=layout, bindings=bindings, device=input_ids.device)
        self._cuts(env, snapshots or {})
        grad = self.ir.backward is not None and any(node.op == "backward_root" for node in graph.nodes)
        linearized = grad and self.ir.backward.backward_mode == "linearized_dx"
        with torch.enable_grad() if grad else torch.no_grad():
            with linearized_mode(linearized):
                logits, samples = self._forward(env, graph, input_ids, kv)
            if grad:
                self._backward(env)
        return self._close(env, logits, samples)

    def begin(
        self,
        *,
        layout: BatchLayout,
        bindings: dict[str, dict[str, Any]],
        device: torch.device,
        snapshots: dict[str, tuple[int, ...]] | None = None,
    ) -> OpenStep:
        """Open one step whose forward an engine runs itself; feed it each site with ``OpenStep.visit``, then call ``end``.

        A request may start mid-prompt (``chunk_starts[g] > 0``) once its
        ContinuationState was imported (`import_state`). ``snapshots`` names,
        per request, prefix lengths at which ``end`` returns the
        ContinuationState the request would hold had its prefill stopped there
        (``StepResult.snapshots``); a length outside this step's rows is
        skipped. A program with a backward phase needs the executor's own
        forward and is refused.
        """
        if self.ir.backward is not None:
            raise ValueError(f"{self.ir.name} has a backward phase, which needs StepExecutor.step")
        env, graph = self._open(layout=layout, bindings=bindings, device=device)
        self._cuts(env, snapshots or {})
        return OpenStep(env=env, graph=graph)

    def end(self, open_step: OpenStep, *, logits: torch.Tensor, samples: torch.Tensor) -> StepResult:
        """Close a step from ``begin`` once its logits and samples were visited; commits state and collects values."""
        open_step.driver.finish("the forward")
        return self._close(open_step.env, logits, samples)

    def output(self, req: str, *, release: bool = False) -> RequestOutput:
        """What ``req`` saved and exported so far and whether a stop_if ended it (``tokens`` empty); ``release`` forgets the request."""
        out = RequestOutput(saves=self.saves.get(req, {}), exports=self.exports.get(req, {}), tokens=[], stopped=req in self.stopped)
        if release:
            self.reset_state(req)
        return out

    def export_state(self, req_id: str) -> ContinuationState:
        """``req_id``'s ContinuationState after its last step: its State values and streaming accumulators."""
        return self.continuations[req_id]

    def import_state(self, req_id: str, state: ContinuationState) -> None:
        """Resume ``req_id`` from ``state`` (exported from this program); its next prefill step starts at ``state.computed_tokens``."""
        if state.ir_hash != self.ir.ir_hash:
            raise ValueError(f"A ContinuationState of program {state.ir_hash[:12]} cannot resume {self.ir.name} ({self.ir.ir_hash[:12]})")
        self.continuations[req_id] = msgspec.structs.replace(state, request_id=req_id)

    def reset_state(self, req_id: str) -> None:
        """Forget everything ``req_id`` ran: its state, saves, exports and stop, as if it never started."""
        for table in (self.saves, self.exports, self.continuations, *self._pending.values()):
            table.pop(req_id, None)
        self.stopped.discard(req_id)

    def _cuts(self, env: _Env, snapshots: dict[str, tuple[int, ...]]) -> None:
        if env.layout.is_decode or env.plan is None:
            return
        per: list[list[int]] = []
        for req, start, (lo, hi) in zip(env.layout.req_ids, env.layout.chunk_starts, env.layout.spans):
            per.append(sorted({cut for cut in snapshots.get(req, ()) if start < cut <= start + hi - lo}))
        for j in range(max(map(len, per), default=0)):
            env.cuts.append(torch.tensor([cuts[j] if j < len(cuts) else -1 for cuts in per], device=env.device))
            env.cut_acc.append({})

    def _snapshots(self, env: _Env) -> dict[str, dict[int, ContinuationState]]:
        # Taken before the commit: a prefill stopped at a cut has committed no state write.
        out: dict[str, dict[int, ContinuationState]] = {}
        for g, req in enumerate(env.layout.req_ids):
            old = self.continuations[req]
            for cut, acc in zip(env.cuts, env.cut_acc):
                at = int(cut[g])
                if at > 0:
                    state = {**old.state, **{name: value[g].detach() for name, value in acc.items()}}
                    out.setdefault(req, {})[at] = msgspec.structs.replace(old, computed_tokens=at, state=state)
        return out

    def _open(self, *, layout: BatchLayout, bindings: dict[str, dict[str, Any]], device: torch.device) -> tuple[_Env, PhaseGraph]:
        graph = (self.ir.decode if layout.is_decode else self.ir.prefill) or PhaseGraph(nodes=())
        env = _Env(layout=layout, device=device, model=self.model, plan=None if layout.is_decode else self.plan)
        if layout.is_decode:
            graph = _window(env, graph)
        whole = bool(env.final.all()) and not any(c > 0 for c in layout.chunk_starts)
        if not layout.is_decode and env.plan is None and graph.nodes and not whole:
            raise ValueError(f"{self.ir.name}'s prefill needs each request's whole prompt in one step")
        for req, start in zip(layout.req_ids, layout.chunk_starts):
            if req not in self.continuations:  # a request served a cached prefix starts past it
                self.continuations[req] = ContinuationState(request_id=req, ir_hash=self.ir.ir_hash, step=0, computed_tokens=start, state={})
        self._bind(env, graph, bindings)
        self._gather(env)
        return env, graph

    def _close(self, env: _Env, logits: torch.Tensor, samples: torch.Tensor) -> StepResult:
        layout = env.layout
        snapshots = self._snapshots(env)
        self._commit(env)
        saves = self._collect(env, "save", env.saves, self.saves)
        exports = self._collect(env, "export", env.exports, self.exports)
        # A prefill chunk that does not end the prompt, or a request outside the decode window, does not stop.
        stopped = frozenset(
            req for g, req in enumerate(layout.req_ids) if bool(env.final[g]) and any(bool(cond[g]) for cond in env.stops)
        )
        self.stopped |= stopped
        return StepResult(
            saves=saves, exports=exports, logits=logits.detach(), samples=samples.detach(), stopped=stopped, snapshots=snapshots
        )

    def _bind(self, env: _Env, graph: PhaseGraph, bindings: dict[str, dict[str, Any]]) -> None:
        # Only the tensors this phase reads: a TokenTensor covers the prompt, not the decode steps.
        graphs = (graph, self.ir.backward) if self.ir.backward is not None else (graph,)
        read = {node.attrs["name"] for g in graphs for node in g.nodes if node.op == "binding"}
        for spec in self.ir.bindings:
            if spec.kind != "module" and spec.name not in read:
                continue
            given = [bindings[req][spec.name] for req in env.layout.req_ids]
            if spec.kind == "module":
                if any(module is not given[0] for module in given):
                    raise ValueError(f"Requests batched together must bind the same module to `{spec.name}`")
                env.modules[spec.name] = given[0]
                if spec.module_mode == "span":
                    env.span_modules.add(spec.name)
                continue
            dtype = _DTYPES[spec.dtype] if spec.dtype is not None else None
            tensors = [torch.as_tensor(value, dtype=dtype) for value in given]
            if spec.kind == "token_tensor":
                env.bindings[spec.name] = _token_rows(env.layout, spec.name, tensors).to(env.device)
            else:
                env.bindings[spec.name] = torch.stack(tensors).to(env.device)

    def _gather(self, env: _Env) -> None:
        stored = [self.continuations[req].state for req in env.layout.req_ids]
        env.stored = stored
        for spec in self.ir.states:
            dtype = _DTYPES[spec.dtype]
            rows = [held[spec.name] if spec.name in held else torch.full(spec.shape, spec.init_value, dtype=dtype) for held in stored]
            env.states[spec.name] = torch.stack(rows).to(device=env.device, dtype=dtype)

    def _forward(self, env: _Env, graph: PhaseGraph, input_ids: torch.Tensor, kv: dict) -> tuple:
        driver = _Driver(_program(env, graph))
        handles = _install(self.model, graph, driver)
        try:
            out = self.model(input_ids, env.layout, kv)
        finally:
            for handle in handles:
                handle.remove()
        logits = driver.visit(("", "logits"), out.index_select(0, env.ends - 1))
        samples = driver.visit(("", "samples"), logits.argmax(-1))
        driver.finish("the forward")
        return logits, samples

    def _backward(self, env: _Env) -> None:
        graph = self.ir.backward
        names = list(env.kept)
        tensors = [env.kept[name].data for name in names]
        if not all(tensor.requires_grad for tensor in tensors):
            raise RuntimeError("A kept value does not require grad; the model's parameters must require grad")
        env.values = {}  # the backward graph numbers its nodes afresh
        driver = _Driver(_program(env, graph))
        total = sum(root.sum() for root in env.roots)
        if graph.backward_mode == "standard_dx":
            # Tensor hooks fire in reverse forward order; a hook's return value replaces the gradient.
            handles = [t.register_hook(lambda grad, n=n: driver.visit(("grad", n), grad)) for n, t in zip(names, tensors)]
            try:
                torch.autograd.grad(total, tensors, allow_unused=True)
            finally:
                for handle in handles:
                    handle.remove()
        elif graph.backward_mode == "batched_vjp":
            driver.pump(dict(zip((("grad", n) for n in names), _batched_vjp(env.roots, tensors))))
        else:  # linearized_dx: d(root)/d(t) through a forward that ran under linearized_mode()
            grads = torch.autograd.grad(total, tensors, allow_unused=True)
            zeros = [torch.zeros_like(t) if g is None else g for g, t in zip(grads, tensors)]  # no path to the root
            driver.pump(dict(zip((("grad", n) for n in names), zeros)))
        driver.finish("the backward pass")

    def _commit(self, env: _Env) -> None:
        for g, req in enumerate(env.layout.req_ids):
            old = self.continuations[req]
            state = {**old.state, **{name: t[g].detach() for name, t in (*env.states.items(), *env.acc_out.items())}}
            start, end = env.layout.spans[g]
            self.continuations[req] = msgspec.structs.replace(
                old, step=old.step + 1, computed_tokens=old.computed_tokens + end - start, state=state
            )

    def _collect(self, env: _Env, op: str, values: dict[str, _Val], done: dict) -> dict:
        step_out: dict[str, dict[str, Any]] = {}
        for g, req in enumerate(env.layout.req_ids):
            done.setdefault(req, {})
            if env.active is not None and not bool(env.active[g]):
                step_out[req] = {}
                continue
            mine = {name: _piece(value, env.masks[(op, name)], g, env.layout.spans[g]) for name, value in values.items()}
            step_out[req] = {name: piece for name, (piece, keep) in mine.items() if keep}
            if env.layout.is_decode:
                for name, piece in step_out[req].items():
                    done[req].setdefault(name, []).append(piece)
                continue
            # Prefill chunks: per-token pieces concatenate; a per-request value (and its mask) is taken from the last chunk.
            pending = self._pending[op].setdefault(req, {})
            for name, (piece, keep) in mine.items():
                pending.setdefault(name, []).append((values[name].kind, piece, keep))
            if bool(env.final[g]):
                for name, pieces in self._pending[op].pop(req).items():
                    if pieces[-1][0] is TOKENS and any(keep for _, _, keep in pieces):
                        done[req].setdefault(name, []).append(torch.cat([p for _, p, _ in pieces]))
                    elif pieces[-1][0] is not TOKENS and pieces[-1][2]:
                        done[req].setdefault(name, []).append(pieces[-1][1])
        return step_out


def _check_dims(spec: BindingSpec, *, want: tuple, got: tuple, sizes: dict[str, int]) -> None:
    if len(want) != len(got):
        raise ValueError(f"Binding `{spec.name}` needs shape {want}, got {got}")
    for dim, size in zip(want, got):
        if size != (dim if type(dim) is int else sizes.setdefault(dim, size)):
            raise ValueError(f"Binding `{spec.name}` needs shape {want} (with {sizes}), got {got}")


def _check_binding(spec: BindingSpec, value: Any, *, sizes: dict[str, int], prompt_len: int | None) -> None:
    if spec.kind == "module":
        if not isinstance(value, torch.nn.Module):
            raise ValueError(f"Binding `{spec.name}` takes a torch.nn.Module, got {type(value).__name__}")
        return
    try:
        tensor = torch.as_tensor(value)
    except (TypeError, ValueError, RuntimeError) as error:
        raise ValueError(f"Binding `{spec.name}` takes a tensor, got {type(value).__name__}") from error
    if spec.dtype is not None and not torch.can_cast(tensor.dtype, _DTYPES[spec.dtype]):
        raise ValueError(f"Binding `{spec.name}` is {spec.dtype}; a {tensor.dtype} value does not cast to it safely")
    if spec.kind == "scalar":
        _check_dims(spec, want=(), got=tuple(tensor.shape), sizes=sizes)
        low, high = (None, None) if spec.bounds is None else [sizes.get(b) if isinstance(b, str) else b for b in spec.bounds]
        if (low is not None and tensor < low) or (high is not None and tensor >= high):
            raise ValueError(f"Binding `{spec.name}` = {tensor.item()} is outside [{low}, {high})")
        return
    if spec.kind == "token_tensor":
        if tensor.dim() == 0 or (prompt_len is not None and tensor.shape[0] != prompt_len):
            raise ValueError(f"TokenTensor `{spec.name}` needs one row per prompt token ({prompt_len}), got shape {tuple(tensor.shape)}")
        if spec.shape:
            _check_dims(spec, want=spec.shape, got=tuple(tensor.shape[1:]), sizes=sizes)
    elif spec.shape:  # an unannotated Tensor declares no shape
        _check_dims(spec, want=spec.shape, got=tuple(tensor.shape), sizes=sizes)


def validate_request_bindings(
    ir: ProgramIR, bindings: dict[str, Any], *, schema: ModelSchema | None = None, prompt_len: int | None = None
) -> None:
    """Check one request's bindings on the CPU before it joins a batch; raises ValueError on the first bad one.

    Every declared binding must be given. A module binding
    is a ``torch.nn.Module``; any other converts with ``torch.as_tensor``,
    casts safely to its declared dtype, and has its declared shape: an int
    dim exactly, a named dim the size ``schema.dims`` gives it or, without
    one, the same size everywhere it appears in this request. A TokenTensor
    has ``prompt_len`` rows. A bounded Scalar lies in its ``[low, high)``; a
    named bound the schema does not size is not checked here, and the
    executor clamps any index it feeds.
    """
    missing = sorted(spec.name for spec in ir.bindings if spec.name not in bindings)
    if missing:
        raise ValueError(f"{ir.name} needs bindings {missing}")
    sizes = dict(schema.dims) if schema is not None else {}
    for spec in ir.bindings:
        _check_binding(spec, bindings[spec.name], sizes=sizes, prompt_len=prompt_len)


def _prefill_layout(active: list[str], pieces: list[torch.Tensor], prompts: dict, done: dict) -> BatchLayout:
    ends = torch.tensor([len(piece) for piece in pieces]).cumsum(0).tolist()
    starts = [0, *ends[:-1]]
    return BatchLayout(
        req_ids=tuple(active),
        spans=tuple(zip(starts, ends)),
        prompt_lengths=tuple(len(prompts[req]) for req in active),
        chunk_starts=tuple(done[req] for req in active),
    )


def run_program_on_model(
    model: torch.nn.Module,
    ir: ProgramIR,
    *,
    prompts: dict[str, torch.Tensor],
    bindings: dict[str, dict[str, Any]] | None = None,
    chunk_size: int | None = None,
    max_new_tokens: int = 0,
) -> dict[str, RequestOutput]:
    """Prefill every prompt as one batch (in chunks of ``chunk_size`` when the program allows), then decode greedily.

    A HOLISTIC prefill ignores ``chunk_size`` and runs each prompt whole. A
    request a ``stop_if`` stopped keeps that step's token and decodes no further.
    """
    executor = StepExecutor(model, ir)
    chunk_size = chunk_size if executor.plan is not None else None
    device = next(model.parameters()).device
    req_ids = list(prompts)
    bindings = bindings or {req: {} for req in req_ids}
    for req in req_ids:  # admission: a bad request is refused before it shares a batch
        validate_request_bindings(ir, bindings[req], prompt_len=len(prompts[req]))
    kv: dict = {}
    done = {req: 0 for req in req_ids}
    tokens: dict[str, list[int]] = {req: [] for req in req_ids}
    while any(done[req] < len(prompts[req]) for req in req_ids):
        active = [req for req in req_ids if done[req] < len(prompts[req])]
        pieces = [prompts[req][done[req] : done[req] + (chunk_size or len(prompts[req]))] for req in active]
        layout = _prefill_layout(active, pieces, prompts, done)
        result = executor.step(input_ids=torch.cat(pieces).to(device), layout=layout, bindings=bindings, kv=kv)
        for g, req in enumerate(active):
            done[req] += len(pieces[g])
            if done[req] == len(prompts[req]):
                tokens[req].append(int(result.samples[g]))
    live = [req for req in req_ids if req not in executor.stopped]  # a stop_if ends a request after its step's token
    for step in range(max_new_tokens):
        if not live:
            break
        layout = BatchLayout(
            req_ids=tuple(live),
            spans=tuple((g, g + 1) for g in range(len(live))),
            prompt_lengths=tuple(len(prompts[req]) for req in live),
            chunk_starts=tuple(len(prompts[req]) + step for req in live),
            is_decode=True,
            decode_steps=(step,) * len(live),
        )
        ids = torch.tensor([tokens[req][-1] for req in live], device=device)
        result = executor.step(input_ids=ids, layout=layout, bindings=bindings, kv=kv)
        for g, req in enumerate(live):
            tokens[req].append(int(result.samples[g]))
        live = [req for req in live if req not in result.stopped]
    return {
        req: RequestOutput(
            saves=executor.saves.get(req, {}),
            exports=executor.exports.get(req, {}),
            tokens=tokens[req],
            stopped=req in executor.stopped,
        )
        for req in req_ids
    }
