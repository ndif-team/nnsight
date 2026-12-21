"""Symbolic tracing: run program phases and user modules once on proxies, record their IR.

Nothing runs on a model. A *proxy* stands for one request's value and carries
its [`ValueKind`][nnsight.program.ir.ValueKind]; every torch call, operator,
method, site access and intrinsic on proxies appends one
[`IRNode`][nnsight.program.ir.IRNode]. A phase body sees ``model`` (a
``ModelProxy``: navigate by attribute or index, read and assign ``.output`` /
``.input``, call a token-wise submodule), ``ctx`` (``positions`` and
``prompt_len``), ``state`` and, in the backward phase, ``grads``.

.. code-block:: python

    ir = trace_program(steer, schema, layer=3)
    mir, tensors = trace_uploaded_module(sae, name="sae", mode="tokenwise")

A Python branch on a proxy (``if h.sum() > 0``, ``float(h)``, ``for row in h``)
has no single answer for a batch, so it aborts the trace with
[`TraceFallbackError`][nnsight.program.dsl.TraceFallbackError]; so does a call outside
the allowlist in ``program/ops.py``.

``trace_uploaded_module`` runs a user ``torch.nn.Module`` (an SAE, a lens, a
probe) the same way on one per-token proxy. Every concrete tensor its forward
touches (a weight, a buffer, a constant it builds) becomes a ``module_tensor``
node naming an entry of a tensor table that is uploaded beside the IR, so the
server never needs the module's Python class. A forward that branches on its
input, writes to the module, or returns something other than one traced
tensor is refused.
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
    ModelSchema,
    ModuleHandle,
    PhaseFn,
    ProgramTemplate,
    Scalar,
    State,
    Tensor,
    TokenTensor,
    TraceFallbackError,
    _ModuleAnnotation,
    _ScalarAnnotation,
    _TensorAnnotation,
)
from .ir import (
    BindingSpec,
    IRNode,
    ModuleIR,
    PhaseGraph,
    ProgramIR,
    SiteRef,
    StateSpec,
    TensorSpec,
    ValueKind,
    compute_ir_hash,
    compute_module_ir_hash,
)
from .ops import SEGMENT, TENSOR_METHODS, TORCH_FNS, TUPLE_OUT, TUPLE_WITH_DIM, base_name, dim_of

_SKIP_DIRS = (os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.abspath(torch.__file__)))
_FN_NAMES: dict[Callable, str] = {fn: name for name, fn in TORCH_FNS.items()}
# A real tensor on the left of an operator (``weights @ h``) dispatches the
# tensor method the operator resolves to (``Tensor.matmul``, ``Tensor.__and__``).
_FN_NAMES.update(
    {
        getattr(torch.Tensor, method): f"torch.{fn}"
        for method, fn in {
            "add": "add", "sub": "sub", "mul": "mul", "div": "div", "__floordiv__": "floor_divide",
            "remainder": "remainder", "__pow__": "pow", "matmul": "matmul", "__and__": "bitwise_and",
            "__or__": "bitwise_or", "__xor__": "bitwise_xor", "lt": "lt", "le": "le", "gt": "gt", "ge": "ge",
            "eq": "eq", "ne": "ne", "__rsub__": "rsub", "__radd__": "add", "__rmul__": "mul",
        }.items()
    }
)
_FN_NAMES.update({getattr(torch.Tensor, name): f"Tensor.{name}" for name in TENSOR_METHODS if name != "__getitem__"})
_RANK = {ValueKind.CONST: 0, ValueKind.REQUESTS: 1, ValueKind.TOKENS: 2}

#: The context primitives; ``ContextProxy`` derives its other flags from them.
CTX_FLAGS = ("positions", "prompt_len")


def ctx_kind(flag: str, phase: str) -> ValueKind:
    """Give a context flag's kind: ``positions`` is per-token (per-request in decode), ``prompt_len`` per-request."""
    return ValueKind.TOKENS if flag == "positions" and phase != "decode" else ValueKind.REQUESTS


class _TraceAbortException(Exception):
    """Control flow: unwinds a trace to its entry point, which raises ``TraceFallbackError``; never surfaces.

    Its ``args`` are ``(rule, line, reason)``; build it with ``_abort``.
    """


def _abort(*, rule: str, reason: str) -> _TraceAbortException:
    return _TraceAbortException(rule, _user_line(), reason)


def _user_line() -> int:
    frame = sys._getframe(1)
    while frame is not None and frame.f_code.co_filename.startswith(_SKIP_DIRS):
        frame = frame.f_back
    return 0 if frame is None else frame.f_lineno


def _fallback(exception: _TraceAbortException) -> TraceFallbackError:
    rule, line, reason = exception.args
    return TraceFallbackError(f"[{rule}] line {line}: {reason}")


def _join(path: str, name: str) -> str:
    return f"{path}.{name}" if path else name


def _site(*, module_path: str, port: str) -> dict:
    return msgspec.to_builtins(SiteRef(module_path=module_path, port=port))


def _dtype_name(dtype: torch.dtype) -> str:
    return str(dtype).removeprefix("torch.")


class _Tracer:
    """The node list of one graph being traced, and how operands become nodes.

    In ``phase == "module"`` a concrete tensor becomes a ``module_tensor`` node
    naming an entry of ``tensors`` (deduplicated by identity); in a program
    phase it becomes a ``const`` node holding its values.
    """

    def __init__(self, *, phase: str, states: dict[int, str], kept: dict[str, ValueKind], schema: ModelSchema | None) -> None:
        self.phase = phase
        self.states = states  # id of a State attribute -> its declared name
        self.kept = kept
        self.schema = schema
        self.nodes: list[IRNode] = []
        self.tensors: dict[str, torch.Tensor] = {}
        self.tensor_ids: dict[int, tuple[str, torch.Tensor]] = {}

    def __repr__(self) -> str:
        return f"<_Tracer {self.phase}: {len(self.nodes)} nodes, {len(self.tensors)} module tensors>"

    def add(self, op: str, *, kind: ValueKind, inputs: tuple[int, ...] = (), attrs: dict | None = None) -> int:
        node = IRNode(id=len(self.nodes), op=op, inputs=inputs, attrs=attrs or {}, kind=kind, source_line=_user_line())
        self.nodes.append(node)
        return node.id

    def proxy(self, node_id: int, kind: ValueKind) -> Proxy:
        return _PROXIES[kind](self, node_id, kind)

    def kind(self, inputs: list[int]) -> ValueKind:
        kinds = [self.nodes[index].kind for index in inputs]
        return max(kinds, key=_RANK.__getitem__, default=ValueKind.CONST)

    def operand(self, value: Any) -> int:
        if isinstance(value, Proxy):
            if value._tracer is not self:
                raise _abort(rule="unsupported_op", reason="A value from another phase was used; pass it through state")
            return value._node
        if isinstance(value, torch.Tensor):
            return self.tensor(value)
        if isinstance(value, (bool, int, float)):
            return self.add("const", kind=ValueKind.CONST, attrs={"value": value, "dtype": None, "shape": None})
        raise _abort(rule="unsupported_op", reason=f"Cannot use a {type(value).__name__} as a program value")

    def tensor(self, value: torch.Tensor) -> int:
        if self.phase != "module":
            tensor = value.detach().cpu()
            attrs = {"value": tensor.tolist(), "dtype": _dtype_name(tensor.dtype), "shape": list(tensor.shape)}
            return self.add("const", kind=ValueKind.CONST, attrs=attrs)
        # The tensor itself is held beside its name: a temporary freed after use could
        # otherwise hand its id to the next temporary, which would then reuse the entry.
        held = self.tensor_ids.get(id(value))
        if held is None or held[1] is not value:
            held = (f"t{len(self.tensors)}", value)
            self.tensor_ids[id(value)] = held
            self.tensors[held[0]] = value.detach()
        name = held[0]
        return self.add("module_tensor", kind=ValueKind.CONST, attrs={"name": name})

    def encode(self, value: Any, inputs: list[int]) -> Any:
        if isinstance(value, (Proxy, torch.Tensor)):
            inputs.append(self.operand(value))
            return {"$in": len(inputs) - 1}
        if isinstance(value, (list, tuple, torch.Size)):
            return [self.encode(item, inputs) for item in value]
        if isinstance(value, slice):
            return {"$slice": [self.encode(part, inputs) for part in (value.start, value.stop, value.step)]}
        if value is Ellipsis:
            return {"$ellipsis": True}
        if isinstance(value, torch.dtype):
            return {"$dtype": _dtype_name(value)}
        if value is None or isinstance(value, (bool, int, float, str)):
            return value
        raise _abort(rule="unsupported_op", reason=f"Unsupported argument of type {type(value).__name__}")

    def pair(self, node_id: int, kind: ValueKind) -> tuple[Proxy, Proxy]:
        return tuple(
            self.proxy(self.add("getitem_tuple", kind=kind, inputs=(node_id,), attrs={"index": index}), kind)
            for index in (0, 1)
        )

    def call(self, fn: str, args: tuple, kwargs: dict) -> Any:
        name = base_name(fn)
        if kwargs.get("out") is not None:
            raise _abort(rule="unsupported_op", reason=f"`{name}` with out=")
        if "device" in kwargs:
            raise _abort(rule="unsupported_op", reason=f"`{name}` cannot choose a device")
        if fn == "Tensor.to":
            rest = args[1:]
            only_dtype = (len(rest) == 1 and isinstance(rest[0], torch.dtype) and set(kwargs) <= {"copy"}) or (
                not rest and isinstance(kwargs.get("dtype"), torch.dtype) and set(kwargs) <= {"dtype", "copy"}
            )
            if not only_dtype:
                raise _abort(rule="unsupported_op", reason="`Tensor.to` converts dtype only, not device")
        rest = args[1:]
        second_tensor = any(isinstance(value, (Proxy, torch.Tensor)) for value in (*rest, *kwargs.values()))
        if args and isinstance(args[0], TokensProxy) and name in SEGMENT and not second_tensor:
            dim = dim_of(name, rest, kwargs)
            if dim is None or dim == 0:
                return self.segment(name, args[0], rest, kwargs)
        inputs: list[int] = []
        attrs = {
            "fn": fn,
            "args": self.encode(list(args), inputs),
            "kwargs": {key: self.encode(value, inputs) for key, value in kwargs.items()},
        }
        kind = self.kind(inputs)
        node_id = self.add("call_torch", kind=kind, inputs=tuple(inputs), attrs=attrs)
        paired = name in TUPLE_OUT or (name in TUPLE_WITH_DIM and not second_tensor and dim_of(name, rest, kwargs) is not None)
        return self.pair(node_id, kind) if paired else self.proxy(node_id, kind)

    def segment(self, name: str, x: Proxy, rest: tuple, kwargs: dict) -> Any:
        positional = ("dim", "unbiased", "keepdim") if name in ("var", "std") else ("dim", "keepdim")
        given = {**dict(zip(positional, rest)), **kwargs}
        extra = set(given) - {"dim", "keepdim", "unbiased", "correction"}
        if len(rest) > len(positional) or extra or given.get("keepdim"):
            raise _abort(rule="unsupported_op", reason=f"`{name}` over the tokens takes only dim (and correction)")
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
        self.add(op, kind=self.nodes[node_id].kind, inputs=inputs, attrs={"name": name})

    def stop_if(self, cond: Any) -> None:
        self.add("stop_if", kind=ValueKind.REQUESTS, inputs=(self.operand(cond),))


def _abort_control_flow(self: Proxy, *args: Any) -> Any:
    raise _abort(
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

    def __repr__(self) -> str:
        return f"<{type(self).__name__} node {self._node}>"

    @property
    def kind(self) -> ValueKind:
        """The value's layout over a batch."""
        return self._kind

    @property
    def shape(self) -> Any:
        """Refused: a shape differs between requests."""
        raise _abort(rule="unsupported_op", reason="`.shape` of a traced value; shapes differ across requests")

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
            name = getattr(func, "__name__", repr(func))  # builtins and partials may lack a __name__
            raise _abort(rule="unsupported_op", reason=f"torch function `{name}` is not in the allowlist")
        tracer = _find_tracer((args, kwargs))
        return tracer.call(_FN_NAMES[func], args, kwargs or {})

    def __setitem__(self, key: Any, value: Any) -> None:
        raise _abort(rule="unsupported_op", reason="In-place writes into a traced value; assign the site instead")

    def __getitem__(self, key: Any) -> Proxy:
        return self._tracer.call("Tensor.__getitem__", (self, key if isinstance(key, tuple) else (key,)), {})


def _find_tracer(value: Any) -> _Tracer | None:
    if isinstance(value, Proxy):
        return value._tracer
    items = value.values() if isinstance(value, dict) else value if isinstance(value, (list, tuple)) else ()
    for item in items:
        found = _find_tracer(item)
        if found is not None:
            return found
    return None


_TOKEN_SLICES = {(None, 1, None): ":1", (-1, None, None): "-1:", (None, None, None): ":"}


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
            raise _abort(rule="request_isolation", reason=f"Token index {first!r}: only 0, -1, :1, -1: and : are batch-safe")
        inputs: list[int] = [self._node]
        encoded = self._tracer.encode(list(rest), inputs)
        if len(inputs) > 1:
            raise _abort(rule="data_dependent_control_flow", reason="Indexing the token axis with a traced value")
        kind = ValueKind.TOKENS if token == ":" else ValueKind.REQUESTS
        node_id = self._tracer.add("index_tokens", kind=kind, inputs=(self._node,), attrs={"token": token, "rest": encoded})
        return self._tracer.proxy(node_id, kind)

    def last_prompt(self) -> Proxy:
        """Each request's row at its last prompt token."""
        return self._select("last_prompt")

    def first_prompt(self) -> Proxy:
        """Each request's row at its first prompt token."""
        return self._select("first_prompt")

    def _select(self, which: str) -> Proxy:
        node_id = self._tracer.add("select_flag", kind=ValueKind.REQUESTS, inputs=(self._node,), attrs={"which": which})
        return self._tracer.proxy(node_id, ValueKind.REQUESTS)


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


# ---------------------------------------------------------------------------
# The model, its context, state and gradients as seen by a phase body
# ---------------------------------------------------------------------------


class ModuleProxy:
    """A module of the model: navigate by attribute or index, read and assign its ports, or call it."""

    def __init__(self, tracer: _Tracer, path: str) -> None:
        object.__setattr__(self, "_tracer", tracer)
        object.__setattr__(self, "_path", path)

    def __repr__(self) -> str:
        return f"<{type(self).__name__} {self._path or 'model'}>"

    def __getattr__(self, name: str) -> ModuleProxy:
        if name.startswith("_"):
            raise AttributeError(name)
        return ModuleProxy(self._tracer, _join(self._path, name))

    def __getitem__(self, index: int) -> ModuleProxy:
        if type(index) is not int:
            raise _abort(rule="data_dependent_control_flow", reason="A module index must be a Python int")
        return ModuleProxy(self._tracer, _join(self._path, str(index)))

    def _canonical(self) -> str:
        schema = self._tracer.schema
        return schema.canonical(self._path) if schema is not None else self._path

    @property
    def output(self) -> Proxy:
        """Read the module's output (its first tensor, when it returns several)."""
        return self._read("output")

    @property
    def input(self) -> Proxy:
        """Read the module's first input."""
        return self._read("input")

    def _read(self, port: str) -> Proxy:
        kind = ValueKind.REQUESTS if port in ("logits", "samples") else ValueKind.TOKENS
        path = self._canonical()
        node_id = self._tracer.add("read_site", kind=kind, attrs={"site": _site(module_path=path, port=port)})
        return self._tracer.proxy(node_id, kind)

    def _write(self, op: str, port: str, value: Any) -> None:
        node_id = self._tracer.operand(value)
        attrs = {"site": _site(module_path=self._canonical(), port=port)}
        self._tracer.add(op, kind=self._tracer.nodes[node_id].kind, inputs=(node_id,), attrs=attrs)

    def __setattr__(self, name: str, value: Any) -> None:
        if name not in ("output", "input"):
            raise AttributeError(f"Only .output and .input of a module can be assigned, not .{name}")
        self._write("write_site", name, value)

    def skip(self, value: Any) -> None:
        """Skip the module: its output becomes ``value``."""
        self._write("skip_site", "skip", value)

    def __call__(self, value: Any, *args: Any, **kwargs: Any) -> Proxy:
        if args or kwargs:
            raise _abort(rule="unsupported_op", reason="A module call takes exactly one traced value")
        path = self._canonical()
        schema = self._tracer.schema
        if schema is None or path not in schema.tokenwise_modules:
            raise _abort(rule="allowlist", reason=f"Module `{path}` is not token-wise; only token-wise submodules can be called")
        return _call(self._tracer, "call_host_module", {"site_path": path}, value)


class ModelProxy(ModuleProxy):
    """The root module, which also has the next-token ``logits`` and greedy ``samples``."""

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


def _call(tracer: _Tracer, op: str, attrs: dict, value: Any) -> Proxy:
    node_id = tracer.operand(value)
    kind = tracer.nodes[node_id].kind
    return tracer.proxy(tracer.add(op, kind=kind, inputs=(node_id,), attrs=attrs), kind)


class ModuleHandleProxy:
    """A module the request binds (an SAE, a probe); calling it records ``call_module``."""

    def __init__(self, tracer: _Tracer, name: str) -> None:
        self._tracer = tracer
        self._name = name

    def __repr__(self) -> str:
        return f"<ModuleHandleProxy {self._name}>"

    def __call__(self, value: Any) -> Proxy:
        return _call(self._tracer, "call_module", {"binding": self._name}, value)


class ContextProxy:
    """Facts about the step: ``positions`` and ``prompt_len``, and flags derived from them.

    ``positions`` is each token's index (``0..L-1`` over the prompt, ``L, L+1,
    ...`` in decode) and ``prompt_len`` each request's prompt length ``L``.
    The derived flags record as expressions over the two.
    """

    def __init__(self, tracer: _Tracer) -> None:
        self._tracer = tracer

    def __repr__(self) -> str:
        return f"<ContextProxy {self._tracer.phase}>"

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
        raise _abort(rule="unsupported_op", reason=f"Unknown context flag ctx.{flag}")


class _Keyed:
    """A name-keyed view (state, gradients) whose item writes record ``write_op``."""

    def __init__(self, tracer: _Tracer, read_op: str, write_op: str) -> None:
        self._tracer = tracer
        self._read_op = read_op
        self._write_op = write_op

    def __repr__(self) -> str:
        return f"<{type(self).__name__} {self._read_op}/{self._write_op}>"

    def _name(self, key: Any) -> str:
        if isinstance(key, State):
            return self._tracer.states[id(key)]
        if isinstance(key, str):
            return key
        raise _abort(rule="unsupported_op", reason=f"A state or grad key must be a name or a State, not {key!r}")

    def __setitem__(self, key: Any, value: Any) -> None:
        node_id = self._tracer.operand(value)
        kind = self._tracer.nodes[node_id].kind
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


# ---------------------------------------------------------------------------
# Tracing a program
# ---------------------------------------------------------------------------


def binding_kind(spec: BindingSpec) -> ValueKind:
    """Give the kind a non-module binding reads as: per-token for a TokenTensor, else per-request."""
    return ValueKind.TOKENS if spec.kind == "token_tensor" else ValueKind.REQUESTS


def _binding(name: str, annotation: Any) -> BindingSpec | None:
    bare = {Tensor: _TensorAnnotation(), TokenTensor: _TensorAnnotation(per_token=True)}
    bare |= {Scalar: _ScalarAnnotation(), ModuleHandle: _ModuleAnnotation()}
    if isinstance(annotation, type) and annotation in bare:
        annotation = bare[annotation]
    if isinstance(annotation, _TensorAnnotation):
        kind = "token_tensor" if annotation.per_token else "tensor"
        return BindingSpec(name=name, kind=kind, dtype=annotation.dtype, shape=annotation.shape)
    if isinstance(annotation, _ScalarAnnotation):
        return BindingSpec(name=name, kind="scalar", dtype=annotation.dtype, bounds=annotation.bounds)
    if isinstance(annotation, _ModuleAnnotation):
        return BindingSpec(name=name, kind="module", module_mode=annotation.mode)
    return None  # a plain annotation (``layer: int``) is a compile-time kwarg


def _trace_phase(bound: BoundProgram, *, phase_fn: PhaseFn, phase: str, specs: tuple, context: tuple) -> PhaseGraph:
    template = bound.template
    bindings, states = specs
    kept, schema = context
    tracer = _Tracer(phase=phase, states={id(state): name for name, state in states.items()}, kept=kept, schema=schema)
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


def _phases(template: ProgramTemplate) -> dict[str, PhaseFn]:
    by_phase: dict[str, PhaseFn] = {}
    for phase_fn in template.phase_fns.values():
        for phase in phase_fn.phases:
            if phase in by_phase:
                raise ValueError(f"Program {template.name} defines the {phase} phase twice")
            by_phase[phase] = phase_fn
    return by_phase


def trace_program(program_def: ProgramTemplate | BoundProgram, schema: ModelSchema | None, **static_params: Any) -> ProgramIR:
    """Trace every phase of ``program_def`` into a hashed ProgramIR.

    ``static_params`` are compile-time kwargs, merged over any the program was
    bound with. Module paths are recorded canonical under ``schema``'s
    aliases, and a token-wise submodule call becomes ``call_host_module``.
    Raises ``TraceFallbackError`` for a construct the IR cannot express.
    """
    bound = program_def if isinstance(program_def, BoundProgram) else program_def()
    bound = BoundProgram(template=bound.template, static={**bound.static, **static_params})
    template = bound.template
    bindings = tuple(spec for name, annotation in template.bindings.items() if (spec := _binding(name, annotation)) is not None)
    clash = set(bound.static) & ({spec.name for spec in bindings} | set(template.states) | set(template.phase_fns))
    if clash:
        raise ValueError(f"Compile-time kwargs {sorted(clash)} collide with program members")
    named = {state.name or attr: state for attr, state in template.states.items()}
    states = tuple(StateSpec(name=name, shape=tuple(s.shape), dtype=s.dtype, init_value=s.init) for name, s in named.items())
    by_phase = _phases(template)
    graphs: dict[str, PhaseGraph] = {}
    kept: dict[str, ValueKind] = {}
    try:
        for phase in ("prefill", "decode", "backward"):
            if phase in by_phase:
                specs, context = (bindings, named), (kept, schema)
                graphs[phase] = _trace_phase(bound, phase_fn=by_phase[phase], phase=phase, specs=specs, context=context)
                kept.update({node.attrs["name"]: node.kind for node in graphs[phase].nodes if node.op == "keep_for_backward"})
    except _TraceAbortException as exception:
        raise _fallback(exception) from None
    ir = ProgramIR(name=template.name, bindings=bindings, states=states, **graphs)
    return msgspec.structs.replace(ir, ir_hash=compute_ir_hash(ir))


# ---------------------------------------------------------------------------
# Tracing an uploaded module
# ---------------------------------------------------------------------------


def _snapshot(module: torch.nn.Module) -> list[tuple[int, dict[str, int]]]:
    # Identity of every attribute, parameter and buffer, to catch a forward that writes to its module.
    state = []
    for sub in module.modules():
        attributes = {key: id(value) for key, value in sub.__dict__.items()}
        attributes |= {f"param:{key}": id(value) for key, value in sub._parameters.items()}
        attributes |= {f"buffer:{key}": id(value) for key, value in sub._buffers.items()}
        state.append((id(sub), attributes))
    return state


def _run_module(module: torch.nn.Module, tracer: _Tracer) -> Any:
    before = _snapshot(module)
    dsl._ACTIVE.append(tracer)
    try:
        out = module(tracer.proxy(tracer.add("module_input", kind=ValueKind.TOKENS), ValueKind.TOKENS))
    except _TraceAbortException:
        raise
    except Exception as error:  # noqa: BLE001 -- arbitrary module code: any failure to trace is a refusal
        raise _abort(rule="unsupported_op", reason=f"{type(error).__name__}: {error}") from error
    finally:
        dsl._ACTIVE.pop()
    if _snapshot(module) != before:
        raise _abort(rule="side_effect", reason="The module's forward assigned to its own attributes")
    if not isinstance(out, Proxy):
        raise _abort(rule="unsupported_op", reason=f"The module's forward returned a {type(out).__name__}, not one traced tensor")
    return out


def trace_uploaded_module(module: torch.nn.Module, *, name: str, mode: str) -> tuple[ModuleIR, dict[str, torch.Tensor]]:
    """Trace ``module`` into a hashed ModuleIR and the tensor table its ``module_tensor`` nodes name.

    The forward runs once, in eval mode and under ``torch.no_grad()``, on a
    per-token proxy. Raises ``TraceFallbackError`` when it branches on its input,
    calls an op outside the allowlist, writes to the module, or does not
    return one traced tensor.
    """
    if mode not in ("tokenwise", "span"):
        raise ValueError(f"module mode must be 'tokenwise' or 'span', got {mode!r}")
    tracer = _Tracer(phase="module", states={}, kept={}, schema=None)
    was_training = module.training
    module.eval()
    try:
        with torch.no_grad():
            out = _run_module(module, tracer)
    except _TraceAbortException as exception:
        raise _fallback(exception) from None
    finally:
        module.train(was_training)
    specs = tuple(
        TensorSpec(name=key, dtype=_dtype_name(tensor.dtype), shape=tuple(tensor.shape)) for key, tensor in tracer.tensors.items()
    )
    mir = ModuleIR(
        name=name, mode=mode, input_kind=ValueKind.TOKENS, output_id=out._node, nodes=tuple(tracer.nodes), tensors=specs
    )
    return msgspec.structs.replace(mir, ir_hash=compute_module_ir_hash(mir)), dict(tracer.tensors)
