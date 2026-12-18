"""Symbolic proxy tracer: runs each phase method once on proxies and records a PhaseGraph.

Nothing runs on a model. A proxy stands for one request's value and carries
its `ValueKind`; every torch call, operator, method, site access and
intrinsic on proxies appends one IRNode. A Python branch on a proxy value
(``if h.sum() > 0``, ``float(h)``, ``for row in h``) has no single answer for
a batch, so it aborts the trace with rule ``data_dependent_control_flow`` and
the program falls back to the sandbox.
"""

from __future__ import annotations

import inspect
import os
import sys
from typing import Any, Callable

import msgspec
import torch

from . import dsl
from .dsl import (
    BoundProgram,
    CompiledProgram,
    ModelSchema,
    ModuleHandle,
    ModuleSpec,
    PhaseFn,
    Scalar,
    ScalarSpec,
    State,
    Tensor,
    TensorSpec,
    TokenTensor,
    TraceFallback,
    TraceFallbackError,
)
from .ir import BindingSpec, IRNode, PhaseGraph, ProgramIR, SiteRef, StateSpec, ValueKind, with_hash
from .ops import SEGMENT, TENSOR_METHODS, TORCH_FNS, TUPLE_OUT, TUPLE_WITH_DIM, base_name, dim_of

_SKIP_DIRS = (os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.abspath(torch.__file__)))
_FN_NAMES: dict[Callable, str] = {fn: name for name, fn in TORCH_FNS.items()}
# A real tensor on the left of an operator (``weights @ h``) dispatches the
# tensor method the operator resolves to (``Tensor.matmul``, ``Tensor.__and__``).
_FN_NAMES.update(
    {
        getattr(torch.Tensor, method): f"torch.{fn}"
        for method, fn in {
            "add": "add", "sub": "sub", "mul": "mul", "div": "div", "__floordiv__": "floor_divide", "remainder": "remainder",
            "__pow__": "pow", "matmul": "matmul", "__and__": "bitwise_and", "__or__": "bitwise_or", "__xor__": "bitwise_xor",
            "lt": "lt", "le": "le", "gt": "gt", "ge": "ge", "eq": "eq", "ne": "ne",
        }.items()
    }
)
_RANK = {ValueKind.CONST: 0, ValueKind.REQUESTS: 1, ValueKind.TOKENS: 2}
# The context primitives every engine has; ContextProxy derives the other flags from them.
CTX_FLAGS = ("positions", "prompt_len")


def ctx_kind(flag: str, phase: str) -> ValueKind:
    """``prompt_len`` is per-request; ``positions`` per-token, except in decode, where each request has one row."""
    return ValueKind.TOKENS if flag == "positions" and phase != "decode" else ValueKind.REQUESTS


class _TraceAbort(Exception):
    def __init__(self, *, rule: str, reason: str) -> None:
        super().__init__(reason)
        self.rule = rule
        self.reason = reason
        self.line = _user_line()


def _user_line() -> int:
    frame = sys._getframe(1)
    while frame is not None and frame.f_code.co_filename.startswith(_SKIP_DIRS):
        frame = frame.f_back
    return 0 if frame is None else frame.f_lineno


def _join(path: str, name: str) -> str:
    return f"{path}.{name}" if path else name


def _site(*, module_path: str, port: str, kernel_site: str | None = None, kernel_slice: dict | None = None) -> dict:
    ref = SiteRef(module_path=module_path, port=port, kernel_site=kernel_site, kernel_slice=kernel_slice or {})
    return msgspec.to_builtins(ref)


class _Tracer:
    def __init__(self, *, phase: str, states: dict[str, str], kept: dict[str, ValueKind]) -> None:
        self.phase = phase
        self.states = states  # state object id or name -> declared name
        self.kept = kept
        self.nodes: list[IRNode] = []

    def add(self, op: str, *, kind: ValueKind, inputs: tuple[int, ...] = (), attrs: dict | None = None) -> int:
        node = IRNode(id=len(self.nodes), op=op, inputs=inputs, attrs=attrs or {}, out_kind=kind, source_line=_user_line())
        self.nodes.append(node)
        return node.id

    def proxy(self, node_id: int, kind: ValueKind) -> Proxy:
        return _PROXIES[kind](self, node_id, kind)

    def kind(self, inputs: list[int]) -> ValueKind:
        kinds = [self.nodes[i].out_kind for i in inputs]
        return max(kinds, key=_RANK.__getitem__, default=ValueKind.CONST)

    def operand(self, value: Any) -> int:
        if isinstance(value, Proxy):
            if value._tracer is not self:
                raise _TraceAbort(rule="unsupported_op", reason="A value from another phase was used; pass it through state")
            return value._node
        if isinstance(value, torch.Tensor):
            tensor = value.detach().cpu()
            attrs = {"value": tensor.tolist(), "dtype": str(tensor.dtype).removeprefix("torch."), "shape": list(tensor.shape)}
            return self.add("const", kind=ValueKind.CONST, attrs=attrs)
        if isinstance(value, (bool, int, float)):
            return self.add("const", kind=ValueKind.CONST, attrs={"value": value, "dtype": None, "shape": None})
        raise _TraceAbort(rule="unsupported_op", reason=f"Cannot use a {type(value).__name__} as a program value")

    def encode(self, value: Any, inputs: list[int]) -> Any:
        if isinstance(value, (Proxy, torch.Tensor)):
            inputs.append(self.operand(value))
            return {"$in": len(inputs) - 1}
        if isinstance(value, (list, tuple)):
            return [self.encode(item, inputs) for item in value]
        if isinstance(value, slice):
            return {"$slice": [self.encode(part, inputs) for part in (value.start, value.stop, value.step)]}
        if value is Ellipsis:
            return {"$ellipsis": True}
        if isinstance(value, torch.dtype):
            return {"$dtype": str(value).removeprefix("torch.")}
        if isinstance(value, torch.device):
            return {"$device": str(value)}
        if value is None or isinstance(value, (bool, int, float, str)):
            return value
        raise _TraceAbort(rule="unsupported_op", reason=f"Unsupported argument of type {type(value).__name__}")

    def pair(self, node_id: int, kind: ValueKind) -> tuple[Proxy, Proxy]:
        return tuple(
            self.proxy(self.add("getitem_tuple", kind=kind, inputs=(node_id,), attrs={"index": index}), kind) for index in (0, 1)
        )

    def call(self, fn: str, args: tuple, kwargs: dict) -> Any:
        name = base_name(fn)
        if kwargs.get("out") is not None:
            raise _TraceAbort(rule="unsupported_op", reason=f"`{name}` with out=")
        rest = args[1:]
        second_tensor = any(isinstance(value, (Proxy, torch.Tensor)) for value in (*rest, *kwargs.values()))
        if args and isinstance(args[0], TokensProxy) and name in SEGMENT and not second_tensor:
            dim = dim_of(name, rest, kwargs)
            if dim is None or dim == 0:
                return self.segment(name, args[0], rest, kwargs)
        inputs: list[int] = []
        attrs = {"fn": fn, "args": self.encode(list(args), inputs), "kwargs": {k: self.encode(v, inputs) for k, v in kwargs.items()}}
        kind = self.kind(inputs)
        node_id = self.add("call_torch", kind=kind, inputs=tuple(inputs), attrs=attrs)
        paired = name in TUPLE_OUT or (name in TUPLE_WITH_DIM and not second_tensor and dim_of(name, rest, kwargs) is not None)
        return self.pair(node_id, kind) if paired else self.proxy(node_id, kind)

    def segment(self, name: str, x: Proxy, rest: tuple, kwargs: dict) -> Any:
        positional = ("dim", "unbiased", "keepdim") if name in ("var", "std") else ("dim", "keepdim")
        given = {**dict(zip(positional, rest)), **kwargs}
        if len(rest) > len(positional) or set(given) - {"dim", "keepdim", "unbiased", "correction"} or given.get("keepdim"):
            raise _TraceAbort(rule="unsupported_op", reason=f"`{name}` over the tokens takes only dim (and correction)")
        dim = given.get("dim")
        reduce = {"max": "amax", "min": "amin"}.get(name, name) if dim is None else name
        attrs: dict[str, Any] = {"reduce": reduce, "dim": dim}
        if name in ("var", "std"):
            correction = given.get("correction")
            attrs["correction"] = float((1 if given.get("unbiased", True) else 0) if correction is None else correction)
        node_id = self.add("segment_reduce", kind=ValueKind.REQUESTS, inputs=(x._node,), attrs=attrs)
        if name in TUPLE_WITH_DIM and dim is not None:
            return self.pair(node_id, ValueKind.REQUESTS)
        return self.proxy(node_id, ValueKind.REQUESTS)

    def effect(self, op: str, name: str, value: Any, *, where: Any = None) -> None:
        node_id = self.operand(value)
        inputs = (node_id,) if where is None else (node_id, self.operand(where))
        self.add(op, kind=self.nodes[node_id].out_kind, inputs=inputs, attrs={"name": name})

    def stop_if(self, cond: Any) -> None:
        self.add("stop_if", kind=ValueKind.REQUESTS, inputs=(self.operand(cond),))


def _abort_control_flow(self: Proxy, *args: Any) -> Any:
    raise _TraceAbort(
        rule="data_dependent_control_flow",
        reason="A Python branch, loop or conversion on a traced value; use torch.where for a per-request choice",
    )


class Proxy:
    """A traced value standing for one request's tensor."""

    __slots__ = ("_tracer", "_node", "_kind")
    __hash__ = object.__hash__
    __bool__ = __int__ = __float__ = __index__ = __iter__ = __len__ = _abort_control_flow

    def __init__(self, tracer: _Tracer, node: int, kind: ValueKind) -> None:
        self._tracer = tracer
        self._node = node
        self._kind = kind

    @property
    def kind(self) -> ValueKind:
        """The value's layout over a batch."""
        return self._kind

    @property
    def shape(self) -> Any:
        """Refused: a shape differs between requests."""
        raise _TraceAbort(rule="unsupported_op", reason="`.shape` of a traced value; shapes differ across requests")

    @property
    def T(self) -> Proxy:
        """``tensor.T``."""
        return self._tracer.call("Tensor.T", (self,), {})

    @property
    def mT(self) -> Proxy:
        """``tensor.mT``."""
        return self._tracer.call("Tensor.mT", (self,), {})

    @classmethod
    def __torch_function__(cls, func: Callable, types: Any, args: tuple = (), kwargs: dict | None = None) -> Any:
        if func not in _FN_NAMES:
            raise _TraceAbort(rule="unsupported_op", reason=f"torch function `{func.__name__}` is not in the allowlist")
        tracer = _find_tracer((args, kwargs))
        return tracer.call(_FN_NAMES[func], args, kwargs or {})

    def __setitem__(self, key: Any, value: Any) -> None:
        raise _TraceAbort(rule="unsupported_op", reason="In-place writes into a traced value; assign the site instead")

    def __getitem__(self, key: Any) -> Proxy:
        return self._tracer.call("Tensor.__getitem__", (self, key if isinstance(key, tuple) else (key,)), {})


def _find_tracer(value: Any) -> _Tracer:
    if isinstance(value, Proxy):
        return value._tracer
    items = value.values() if isinstance(value, dict) else value if isinstance(value, (list, tuple)) else ()
    for item in items:
        found = _find_tracer(item)
        if found is not None:
            return found
    return None


class TokensProxy(Proxy):
    """A value with one row per token of each request."""

    __slots__ = ()

    def __getitem__(self, key: Any) -> Proxy:
        key = key if isinstance(key, tuple) else (key,)
        first, rest = key[0], key[1:]
        if first is Ellipsis:
            token, rest = ":", key
        elif type(first) is int and first in (0, -1):
            token = str(first)
        elif isinstance(first, slice) and (first.start, first.stop, first.step) in _TOKEN_SLICES:
            token = _TOKEN_SLICES[(first.start, first.stop, first.step)]
        else:
            raise _TraceAbort(rule="request_isolation", reason=f"Token index {first!r}: only 0, -1, :1, -1: and : are batch-safe")
        inputs: list[int] = [self._node]
        encoded = self._tracer.encode(list(rest), inputs)
        if len(inputs) > 1:
            raise _TraceAbort(rule="data_dependent_control_flow", reason="Indexing with a traced value")
        kind = ValueKind.TOKENS if token == ":" else ValueKind.REQUESTS
        attrs = {"token": token, "rest": encoded}
        return self._tracer.proxy(self._tracer.add("index_tokens", kind=kind, inputs=(self._node,), attrs=attrs), kind)

    def last_prompt(self) -> Proxy:
        """Each request's row at its last prompt token."""
        return self._select("last_prompt")

    def first_prompt(self) -> Proxy:
        """Each request's row at its first prompt token."""
        return self._select("first_prompt")

    def _select(self, which: str) -> Proxy:
        node_id = self._tracer.add("select_flag", kind=ValueKind.REQUESTS, inputs=(self._node,), attrs={"which": which})
        return self._tracer.proxy(node_id, ValueKind.REQUESTS)


_TOKEN_SLICES = {(None, 1, None): ":1", (-1, None, None): "-1:", (None, None, None): ":"}


class RequestsProxy(Proxy):
    """A value with one entry per request."""

    __slots__ = ()


class ConstProxy(Proxy):
    """A value shared by every request."""

    __slots__ = ()


_PROXIES = {ValueKind.TOKENS: TokensProxy, ValueKind.REQUESTS: RequestsProxy, ValueKind.CONST: ConstProxy}


def _method(name: str) -> Callable:
    def method(self: Proxy, *args: Any, **kwargs: Any) -> Any:
        return self._tracer.call(f"Tensor.{name}", (self, *args), kwargs)

    method.__name__ = name
    return method


def _operator(fn: str, *, reflected: bool) -> Callable:
    def run(self: Proxy, other: Any) -> Any:
        return self._tracer.call(fn, (other, self) if reflected else (self, other), {})

    return run


def _unary(fn: str) -> Callable:
    return lambda self: self._tracer.call(fn, (self,), {})


_BINARY = {
    "add": "torch.add", "sub": "torch.sub", "mul": "torch.mul", "truediv": "torch.div", "floordiv": "torch.floor_divide",
    "mod": "torch.remainder", "pow": "torch.pow", "matmul": "torch.matmul", "and": "torch.bitwise_and",
    "or": "torch.bitwise_or", "xor": "torch.bitwise_xor",
}
_COMPARE = {"lt": "torch.lt", "le": "torch.le", "gt": "torch.gt", "ge": "torch.ge", "eq": "torch.eq", "ne": "torch.ne"}

for _stem, _fn in _BINARY.items():
    setattr(Proxy, f"__{_stem}__", _operator(_fn, reflected=False))
    setattr(Proxy, f"__r{_stem}__", _operator(_fn, reflected=True))
for _stem, _fn in _COMPARE.items():
    setattr(Proxy, f"__{_stem}__", _operator(_fn, reflected=False))
for _stem, _fn in {"neg": "torch.neg", "abs": "torch.abs", "invert": "torch.bitwise_not"}.items():
    setattr(Proxy, f"__{_stem}__", _unary(_fn))
for _name in sorted(TENSOR_METHODS - {"__getitem__"}):
    setattr(Proxy, _name, _method(_name))


class ModuleProxy:
    """A module of the model: navigate by attribute or index, read and write its ports, or call it."""

    def __init__(self, tracer: _Tracer, path: str) -> None:
        object.__setattr__(self, "_tracer", tracer)
        object.__setattr__(self, "_path", path)

    def __getattr__(self, name: str) -> ModuleProxy:
        if name.startswith("_"):
            raise AttributeError(name)
        return ModuleProxy(self._tracer, _join(self._path, name))

    def __getitem__(self, index: int) -> ModuleProxy:
        if type(index) is not int:
            raise _TraceAbort(rule="data_dependent_control_flow", reason="A module index must be a Python int")
        return ModuleProxy(self._tracer, _join(self._path, str(index)))

    @property
    def output(self) -> Proxy:
        """Read the module's output."""
        return self._read("output")

    @property
    def input(self) -> Proxy:
        """Read the module's first input."""
        return self._read("input")

    @property
    def kernel(self) -> KernelProxy:
        """The module's kernel-internal sites (``.kernel.probs(heads=[...])``)."""
        return KernelProxy(self._tracer, self._path)

    def _read(self, port: str) -> Proxy:
        kind = ValueKind.REQUESTS if port in ("logits", "samples") else ValueKind.TOKENS
        node_id = self._tracer.add("read_site", kind=kind, attrs={"site": _site(module_path=self._path, port=port)})
        return self._tracer.proxy(node_id, kind)

    def _write(self, op: str, port: str, value: Any) -> None:
        node_id = self._tracer.operand(value)
        attrs = {"site": _site(module_path=self._path, port=port)}
        self._tracer.add(op, kind=self._tracer.nodes[node_id].out_kind, inputs=(node_id,), attrs=attrs)

    def __setattr__(self, name: str, value: Any) -> None:
        if name not in ("output", "input"):
            raise AttributeError(f"Only .output and .input of a module can be assigned, not .{name}")
        self._write("write_site", name, value)

    def skip(self, value: Any) -> None:
        """Skip the module: its output becomes ``value``."""
        self._write("skip_site", "skip", value)

    def __call__(self, value: Any, *args: Any, **kwargs: Any) -> Proxy:
        if args or kwargs:
            raise _TraceAbort(rule="unsupported_op", reason="A module call takes exactly one traced value")
        return _call_module(self._tracer, {"module": self._path}, value)


class ModelProxy(ModuleProxy):
    """The root module, which also has the sampler's ``logits`` and ``samples``."""

    @property
    def logits(self) -> Proxy:
        """Each request's next-token logits."""
        return self._read("logits")

    @property
    def samples(self) -> Proxy:
        """Each request's sampled token."""
        return self._read("samples")

    def __setattr__(self, name: str, value: Any) -> None:
        if name in ("logits", "samples"):
            self._write("write_site", name, value)
        else:
            super().__setattr__(name, value)


def _call_module(tracer: _Tracer, attrs: dict, value: Any) -> Proxy:
    node_id = tracer.operand(value)
    kind = tracer.nodes[node_id].out_kind
    return tracer.proxy(tracer.add("call_module", kind=kind, inputs=(node_id,), attrs=attrs), kind)


class KernelProxy:
    """Kernel-internal sites of a module: ``kernel.probs(heads=[0, 3])`` reads a slice of attention probabilities."""

    def __init__(self, tracer: _Tracer, path: str) -> None:
        object.__setattr__(self, "_tracer", tracer)
        object.__setattr__(self, "_path", path)

    def __setattr__(self, name: str, value: Any) -> None:
        raise _TraceAbort(rule="allowlist", reason=f"Kernel sites are read-only; `.kernel.{name}` cannot be assigned")

    def __getattr__(self, kernel_site: str) -> Callable[..., Proxy]:
        if kernel_site.startswith("_"):
            raise AttributeError(kernel_site)

        def read(**kernel_slice: Any) -> Proxy:
            site = _site(module_path=self._path, port="kernel", kernel_site=kernel_site, kernel_slice=kernel_slice)
            return self._tracer.proxy(self._tracer.add("read_site", kind=ValueKind.TOKENS, attrs={"site": site}), ValueKind.TOKENS)

        return read


class ModuleHandleProxy:
    """A module the request binds (an SAE, a probe); calling it records ``call_module``."""

    def __init__(self, tracer: _Tracer, name: str) -> None:
        self._tracer = tracer
        self._name = name

    def __call__(self, value: Any) -> Proxy:
        return _call_module(self._tracer, {"binding": self._name}, value)


class ContextProxy:
    """Facts about the step: the primitives ``positions`` and ``prompt_len``, and flags derived from them.

    ``positions`` is each token's absolute index (``0..L-1`` in prefill,
    ``L, L+1, ...`` in decode) and ``prompt_len`` each request's prompt length
    ``L``. The derived flags record as expressions over the two.
    """

    def __init__(self, tracer: _Tracer) -> None:
        self._tracer = tracer

    def _flag(self, flag: str) -> Proxy:
        kind = ctx_kind(flag, self._tracer.phase)
        return self._tracer.proxy(self._tracer.add("ctx_flag", kind=kind, attrs={"flag": flag}), kind)

    @property
    def positions(self) -> Proxy:
        """Each token's absolute position."""
        return self._flag("positions")

    @property
    def prompt_len(self) -> Proxy:
        """Each request's prompt length."""
        return self._flag("prompt_len")

    @property
    def is_first_prompt(self) -> Proxy:
        """``positions == 0``."""
        return self.positions == 0

    @property
    def is_last_prompt(self) -> Proxy:
        """``positions == prompt_len - 1``."""
        return self.positions == self.prompt_len - 1

    @property
    def is_generated(self) -> Proxy:
        """``positions >= prompt_len``."""
        return self.positions >= self.prompt_len

    @property
    def decode_step(self) -> Proxy:
        """``positions - prompt_len``: the decode step in decode, negative over the prompt."""
        return self.positions - self.prompt_len

    def __getattr__(self, flag: str) -> Proxy:
        raise _TraceAbort(rule="unsupported_op", reason=f"Unknown context flag ctx.{flag}")


class _Keyed:
    def __init__(self, tracer: _Tracer, read_op: str, write_op: str) -> None:
        self._tracer = tracer
        self._read_op = read_op
        self._write_op = write_op

    def _name(self, key: Any) -> str:
        if isinstance(key, State):
            return self._tracer.states[id(key)]
        if isinstance(key, str):
            return key
        raise _TraceAbort(rule="unsupported_op", reason=f"A state or grad key must be a name or a State, not {key!r}")

    def __setitem__(self, key: Any, value: Any) -> None:
        node_id = self._tracer.operand(value)
        kind = self._tracer.nodes[node_id].out_kind
        self._tracer.add(self._write_op, kind=kind, inputs=(node_id,), attrs={"name": self._name(key)})


class StateProxy(_Keyed):
    """``state[name]`` reads and ``state[name] = value`` writes per-request state."""

    def __getitem__(self, key: Any) -> Proxy:
        node_id = self._tracer.add("read_state", kind=ValueKind.REQUESTS, attrs={"name": self._name(key)})
        return self._tracer.proxy(node_id, ValueKind.REQUESTS)


class GradsProxy(_Keyed):
    """``grads[name]`` reads and ``grads[name] = value`` replaces the gradient of a kept value."""

    def __getitem__(self, key: Any) -> Proxy:
        name = self._name(key)
        kind = self._tracer.kept.get(name, ValueKind.TOKENS)
        return self._tracer.proxy(self._tracer.add("read_grad", kind=kind, attrs={"name": name}), kind)


def binding_kind(spec: BindingSpec) -> ValueKind:
    """The ValueKind a non-module binding reads as: per-token for a TokenTensor, else per-request."""
    return ValueKind.TOKENS if spec.kind == "token_tensor" else ValueKind.REQUESTS


def _binding(name: str, annotation: Any) -> BindingSpec | None:
    if annotation is Tensor:
        annotation = TensorSpec()
    elif annotation is TokenTensor:
        annotation = TensorSpec(per_token=True)
    elif annotation is Scalar:
        annotation = ScalarSpec()
    elif annotation is ModuleHandle:
        annotation = ModuleSpec()
    if isinstance(annotation, TensorSpec):
        kind = "token_tensor" if annotation.per_token else "tensor"
        return BindingSpec(name=name, kind=kind, dtype=annotation.dtype, shape=annotation.shape)
    if isinstance(annotation, ScalarSpec):
        return BindingSpec(name=name, kind="scalar", dtype=annotation.dtype, bounds=annotation.bounds)
    if isinstance(annotation, ModuleSpec):
        return BindingSpec(name=name, kind="module", module_mode=annotation.mode)
    return None  # a plain annotation (``layer: int``) is a compile-time kwarg


def _trace_phase(bound: BoundProgram, *, phase_fn: PhaseFn, phase: str, specs: tuple, kept: dict) -> PhaseGraph:
    template = bound.template
    bindings, states = specs
    tracer = _Tracer(phase=phase, states={**{id(s): n for n, s in states.items()}}, kept=kept)
    instance = template.cls.__new__(template.cls)
    instance.__dict__.update(bound.static)
    for spec in bindings:
        if spec.kind == "module":
            instance.__dict__[spec.name] = ModuleHandleProxy(tracer, spec.name)
        else:
            kind = binding_kind(spec)
            instance.__dict__[spec.name] = tracer.proxy(tracer.add("binding", kind=kind, attrs={"name": spec.name}), kind)
    available = {"model": ModelProxy(tracer, ""), "ctx": ContextProxy(tracer), "state": StateProxy(tracer, "read_state", "write_state")}
    if phase == "backward":
        available["grads"] = GradsProxy(tracer, "read_grad", "write_grad")
    params = list(inspect.signature(phase_fn.fn).parameters)[1:]
    unknown = [param for param in params if param not in available]
    if unknown:
        raise TypeError(f"Phase method parameters {unknown} are not among {sorted(available)}")
    dsl._ACTIVE.append(tracer)
    try:
        phase_fn.fn(instance, **{param: available[param] for param in params})
    finally:
        dsl._ACTIVE.pop()
    return PhaseGraph(
        nodes=tuple(tracer.nodes),
        backward_mode=phase_fn.backward_mode,
        step_window=phase_fn.step_window,
        step_indices=phase_fn.step_indices,
    )


def trace_program(bound: BoundProgram) -> ProgramIR:
    """Trace every phase of ``bound`` into a hashed ProgramIR; raises _TraceAbort on a refused construct."""
    template = bound.template
    bindings = tuple(spec for name, annotation in template.bindings.items() if (spec := _binding(name, annotation)) is not None)
    clash = set(bound.static) & ({spec.name for spec in bindings} | set(template.states) | set(template.phase_fns))
    if clash:
        raise ValueError(f"Compile-time kwargs {sorted(clash)} collide with program members")
    named = {state.name or attr: state for attr, state in template.states.items()}
    states = tuple(StateSpec(name=n, shape=tuple(s.shape), dtype=s.dtype, init_value=s.init) for n, s in named.items())
    by_phase: dict[str, PhaseFn] = {}
    for phase_fn in template.phase_fns.values():
        for phase in phase_fn.phases:
            if phase in by_phase:
                raise ValueError(f"Program {template.name} defines the {phase} phase twice")
            by_phase[phase] = phase_fn
    graphs: dict[str, PhaseGraph] = {}
    kept: dict[str, ValueKind] = {}
    for phase in ("prefill", "decode", "backward"):
        if phase in by_phase:
            graphs[phase] = _trace_phase(bound, phase_fn=by_phase[phase], phase=phase, specs=(bindings, named), kept=kept)
            kept.update({n.attrs["name"]: n.out_kind for n in graphs[phase].nodes if n.op == "keep_for_backward"})
    return with_hash(ProgramIR(name=template.name, bindings=bindings, states=states, **graphs))


def compile_program(
    bound: BoundProgram, *, schema: ModelSchema | None, strict: bool, rewrite: Callable[[ProgramIR], ProgramIR] | None = None
) -> CompiledProgram | TraceFallback:
    """Trace, verify and derive the contract; see ``BoundProgram.trace``."""
    from .policy import derive_contract
    from .verify import verify_program

    try:
        ir = trace_program(bound)
        if rewrite is not None:
            ir = rewrite(ir)
    except _TraceAbort as abort:
        fallback = TraceFallback(reason=abort.reason, rule=abort.rule, source_line=abort.line)
    else:
        result = verify_program(ir, schema=schema)
        if result.ok:
            return CompiledProgram(ir=ir, contract=derive_contract(ir, schema=schema))
        fallback = TraceFallback(reason=result.reason, rule=result.rule, source_line=result.source_line)
    if strict:
        raise TraceFallbackError(fallback)
    return fallback
