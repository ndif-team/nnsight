"""The verifier: what a ProgramIR or ModuleIR must satisfy before it runs on a shared model.

A server runs IR it did not trace, from clients it does not trust, batched
with other clients' requests. ``verify_program`` checks a
[`ProgramIR`][nnsight.program.ir.ProgramIR] against seven static rules, then
runs it once on tiny CPU tensors:

1. ``bounded_work``: each phase is a DAG with ids ``0..n-1`` in order, inputs
   strictly earlier, at most ``max_nodes`` nodes and small constants, and
   every node carries the attrs its op reads; the declared state fits
   ``_MAX_STATE_BYTES`` per request, and the declared bindings are well
   formed. A malformed IR is refused under this rule.
2. ``allowlist``: only allowlisted torch ops (``program/ops.py``), sites of
   modules the model has, declared module bindings, and token-wise host
   modules for ``call_host_module``.
3. ``kind_soundness``: every node's [`ValueKind`][nnsight.program.ir.ValueKind]
   follows from its inputs; a (values, indices) pair is read only through
   ``getitem_tuple``; a span module runs on per-token rows; a TokenTensor
   is read only where prompt rows exist.
4. ``request_isolation``: no op mixes token rows (and so requests); no
   per-token value lands in a per-request slot (logits, samples, state).
5. ``site_order``: forward phases touch sites in the model's forward order;
   the backward phase touches gradients in reverse order.
6. ``causality``: in prefill, a value computed from later tokens (a segment
   reduction, the last prompt token) reaches a token site only through
   ``torch.where(ctx.is_last_prompt, value, other)``.
7. ``state_backward_safety``: state names are declared; gradient reads and
   writes name a ``keep_for_backward`` value and run in the backward phase.

The run on tiny tensors (rule ``shape_bounds``) drives the interpreter
(``program/interpret.py``) over two requests of three tokens with
zero-filled sites shaped from the [`ModelSchema`][nnsight.program.dsl.ModelSchema]:
a shape mismatch, a constant index out of range, an operand that would
broadcast across token rows, or an intermediate over the dry run's byte budget
raises here, on the CPU, rather than on the device. A phase that reads a site,
binding or module call whose shape the schema does not give is not run.

``verify_module_ir`` checks an uploaded module the same way: its hash and
mode, a pure graph of allowlisted ops from one ``module_input``, sound kinds
(a token-wise module keeps one row per token and never mixes them), a bounded
tensor table, and a run on a three-row CPU input. One request's concrete
bindings are checked against the declarations in ``program/bindings.py``.

.. code-block:: python

    verify_program(ir, schema)  # raises VerificationError
    verify_module_ir(mir, expected_mode="tokenwise")
"""

from __future__ import annotations

import math
from typing import Any

import torch

from .dsl import ModelSchema, VerificationError
from .interpret import DTYPES, SITE_OPS, Env, Val, evaluate, run_module_ir, site_of, site_step
from .ir import BindingSpec, IRNode, ModuleIR, PhaseGraph, ProgramIR, SiteRef, StateSpec, TensorSpec, ValueKind, compute_module_ir_hash
from .ops import INPLACE_ARG, SEGMENT, TUPLE_OUT, TUPLE_WITH_DIM, allowed, base_name, dim_of, mixes_token_axis
from .trace import CTX_FLAGS, binding_kind, ctx_kind

_TOKENS, _REQUESTS, _CONST = ValueKind.TOKENS, ValueKind.REQUESTS, ValueKind.CONST
_RANK = {_CONST: 0, _REQUESTS: 1, _TOKENS: 2}
_NONE = type(None)
_NAMED = {"name": (str,)}
_SITE = {"site": (dict,)}
# The attrs each op reads, and their types, so a malformed decoded IR is refused rather than crashing a rule.
_ATTRS: dict[str, dict[str, tuple[type, ...]]] = {
    "binding": _NAMED, "read_state": _NAMED, "write_state": _NAMED, "read_grad": _NAMED, "write_grad": _NAMED,
    "save": _NAMED, "export": _NAMED, "keep_for_backward": _NAMED, "backward_root": _NAMED,
    "module_tensor": _NAMED, "read_site": _SITE, "write_site": _SITE, "skip_site": _SITE,
    "const": {"value": (bool, int, float, list), "dtype": (str, _NONE), "shape": (list, _NONE)},
    "ctx_flag": {"flag": (str,)},
    "select_flag": {"which": (str,)},
    "index_tokens": {"token": (str,), "rest": (list,)},
    "segment_reduce": {"reduce": (str,), "dim": (int, _NONE)},
    "getitem_tuple": {"index": (int,)},
    "call_torch": {"fn": (str,), "args": (list,), "kwargs": (dict,)},
    "call_module": {"binding": (str,)},
    "call_host_module": {"site_path": (str,)},
    "module_input": {},
    "stop_if": {},
}
_ARITY = {
    "binding": 0, "const": 0, "ctx_flag": 0, "read_site": 0, "read_state": 0, "read_grad": 0,
    "module_input": 0, "module_tensor": 0, "write_site": 1, "skip_site": 1, "select_flag": 1,
    "index_tokens": 1, "segment_reduce": 1, "write_state": 1, "save": -1, "export": -1,
    "keep_for_backward": 1, "backward_root": 1, "write_grad": 1, "getitem_tuple": 1, "call_module": 1,
    "call_host_module": 1, "call_torch": -1, "stop_if": 1,
}
_PROGRAM_OPS = frozenset(_ARITY) - {"module_input", "module_tensor"}
_MODULE_OPS = frozenset({"module_input", "module_tensor", "const", "call_torch", "getitem_tuple", "segment_reduce", "index_tokens", "select_flag"})
_TOKEN_SELECTORS = {"0", "-1", ":1", "-1:", ":"}
_FLAG_ROWS = {"last_prompt", "first_prompt"}
_MASKABLE = {"save", "export"}  # (value,) or (value, where-mask)
_TOKEN_PORTS = ("output", "input", "skip")
_ROOT_PORTS = ("logits", "samples")
_MAX_CONST_ELEMENTS = 1 << 16  # a larger constant belongs in a binding, where its bytes are counted
_MAX_MODULE_NODES = 2048
_SMALL_TENSOR = 1 << 20  # module tensors up to this many elements are simulated as real zeros
_MAX_STATE_DIM = 1 << 20
_MAX_STATE_BYTES = 64 * 1024 * 1024  # all declared state of one request
_BINDING_KINDS = ("tensor", "token_tensor", "scalar", "module")
_MODULE_MODES = ("tokenwise", "span")
_DRY_BYTES = 64 * 1024 * 1024  # per tensor and per phase in a run on tiny CPU tensors

#: Two requests of three tokens: the batch the ``shape_bounds`` run uses.
_DRY_SPANS = {"prefill": [(0, 3), (3, 6)], "decode": [(0, 1), (1, 2)]}
_DRY_POSITIONS = {"prefill": [0, 1, 2, 0, 1, 2], "decode": [3, 3]}


def _violation(rule: str, reason: str) -> VerificationError:
    return VerificationError(f"[{rule}] {reason}")


def refs(template: Any) -> list[int]:
    """List the input positions (``{"$in": k}``) a call template refers to."""
    if isinstance(template, dict):
        return [template["$in"]] if "$in" in template else [k for value in template.values() for k in refs(value)]
    if isinstance(template, list):
        return [k for item in template for k in refs(item)]
    return []


# ---------------------------------------------------------------------------
# Rules every graph shares: structure, attrs, allowlisted calls
# ---------------------------------------------------------------------------


def _structure(node: IRNode, index: int, ops: frozenset[str]) -> None:
    if node.id != index:
        raise _violation("bounded_work", f"Node id {node.id} at position {index}: ids must run 0..n-1 in order")
    if any(not 0 <= i < index for i in node.inputs):
        raise _violation("bounded_work", f"Node {index} reads {node.inputs}: inputs must be earlier nodes")
    if node.op not in ops:
        raise _violation("allowlist", f"Op {node.op!r} is not allowed here")
    arity = _ARITY[node.op]
    if arity >= 0 and len(node.inputs) != arity:
        raise _violation("bounded_work", f"`{node.op}` takes {arity} inputs, got {len(node.inputs)}")
    if node.op in _MASKABLE and len(node.inputs) not in (1, 2):
        raise _violation("bounded_work", f"`{node.op}` takes a value and an optional mask, got {len(node.inputs)} inputs")
    for key, types in _ATTRS[node.op].items():
        if key not in node.attrs or not isinstance(node.attrs[key], types):
            raise _violation("bounded_work", f"`{node.op}` needs attr `{key}` of type {' | '.join(t.__name__ for t in types)}")
    if node.op == "call_torch" and any(not 0 <= k < len(node.inputs) for k in refs([node.attrs["args"], node.attrs["kwargs"]])):
        raise _violation("bounded_work", "A call refers to an input it does not have")
    if node.op == "const" and isinstance(node.attrs["value"], list) and _elements(node.attrs["value"]) > _MAX_CONST_ELEMENTS:
        raise _violation("bounded_work", f"A constant of more than {_MAX_CONST_ELEMENTS} elements; pass it as a binding")
    _attr_values(node)


def _elements(value: Any) -> int:
    return sum(_elements(item) for item in value) if isinstance(value, list) else 1


def _scalars(value: Any) -> bool:
    return all(_scalars(item) for item in value) if isinstance(value, list) else type(value) in (bool, int, float)


def _check_const(attrs: dict) -> None:
    # A Python number has no dtype or shape; a tensor constant's nested list of numbers
    # holds exactly prod(shape) of them (a single number for shape []).
    value, dtype, shape = attrs["value"], attrs["dtype"], attrs["shape"]
    if dtype is None:
        consistent = shape is None and type(value) in (bool, int, float)
    else:
        dims = shape is not None and all(type(dim) is int and dim >= 0 for dim in shape)
        consistent = dims and _scalars(value) and _elements(value) == math.prod(shape)
    if not consistent:
        raise _violation("bounded_work", f"A constant of dtype {dtype!r} and shape {shape!r} holds a {type(value).__name__}")


def _attr_values(node: IRNode) -> None:
    attrs = node.attrs
    if node.op == "index_tokens" and (attrs["token"] not in _TOKEN_SELECTORS or refs(attrs["rest"])):
        raise _violation("request_isolation", f"Token index {attrs['token']!r}: only 0, -1, :1, -1: and : are batch-safe")
    if node.op == "segment_reduce" and attrs["reduce"] not in SEGMENT:
        raise _violation("allowlist", f"Unknown segment reduction `{attrs['reduce']}`")
    if node.op == "select_flag" and attrs["which"] not in _FLAG_ROWS:
        raise _violation("allowlist", f"Unknown flag row `{attrs['which']}`")
    if node.op == "getitem_tuple" and attrs["index"] not in (0, 1):
        raise _violation("bounded_work", f"A (values, indices) pair has no item {attrs['index']}")
    if node.op == "const" and attrs["dtype"] is not None and attrs["dtype"] not in DTYPES:
        raise _violation("allowlist", f"Unknown constant dtype {attrs['dtype']!r}")
    if node.op == "const":
        _check_const(attrs)
    if node.op == "call_torch":
        _call_allowed(attrs)


def _call_allowed(attrs: dict) -> None:
    fn = attrs["fn"]
    if not allowed(fn):
        raise _violation("allowlist", f"`{fn}` is not an allowlisted op")
    name, args, kwargs = base_name(fn), attrs["args"], attrs["kwargs"]
    if name in INPLACE_ARG:
        position = INPLACE_ARG[name]
        inplace = kwargs.get("inplace", args[position] if len(args) > position else False)
        if inplace is not False:
            raise _violation("allowlist", f"`{fn}` with inplace={inplace!r}; programs are out-of-place")
    if name == "dropout":
        training = kwargs.get("training", args[2] if len(args) > 2 else True)
        if training is not False:
            raise _violation("allowlist", "`dropout` runs only with training=False")
    if "device" in kwargs:
        raise _violation("allowlist", f"`{fn}` cannot choose a device")
    if fn == "Tensor.to":
        rest = args[1:]
        is_dtype = lambda item: isinstance(item, dict) and set(item) == {"$dtype"}
        only_dtype = (len(rest) == 1 and is_dtype(rest[0]) and set(kwargs) <= {"copy"}) or (
            not rest and is_dtype(kwargs.get("dtype")) and set(kwargs) <= {"dtype", "copy"}
        )
        if not only_dtype or ("copy" in kwargs and not isinstance(kwargs["copy"], bool)):
            raise _violation("allowlist", "`Tensor.to` converts dtype only, not device")
    if any(isinstance(item, dict) and "$dtype" in item and item["$dtype"] not in DTYPES for item in [*args, *kwargs.values()]):
        raise _violation("allowlist", f"`{fn}` names an unknown dtype")


def _mixes_rows(node: IRNode, kinds: list[ValueKind]) -> bool:
    name, args, kwargs = base_name(node.attrs["fn"]), node.attrs["args"], node.attrs["kwargs"]

    def tokens(item: Any) -> bool:
        return isinstance(item, dict) and "$in" in item and kinds[item["$in"]] is _TOKENS

    if name == "__getitem__":
        return True  # indexing token rows is index_tokens; a per-token key gathers across requests
    if name in ("matmul", "linear", "outer"):
        return any(tokens(item) for item in [*args[1:], *kwargs.values()])
    if name == "einsum":
        return not _einsum_rowwise(args[0], [tokens(item) for item in args[1:]])
    if name in ("cat", "concat", "stack"):
        return mixes_token_axis(name, tuple(args[1:]), kwargs, None)
    # Any operand may carry the token axis: ``cosine_similarity(v, h, dim=0)``, ``softmax(input=h, dim=0)``.
    if not any(tokens(item) for item in [*args, *kwargs.values()]):
        return False
    rest = args[1:]
    if name in ("T", "mT"):
        return True
    if name == "permute":
        dims = rest[0] if len(rest) == 1 and isinstance(rest[0], list) else rest
        return not dims or dims[0] != 0
    if name in ("reshape", "view"):
        shape = rest[0] if len(rest) == 1 and isinstance(rest[0], list) else rest
        return not shape or shape[0] != -1 or shape.count(-1) > 1
    if name in ("max", "min") and (any(isinstance(item, dict) for item in rest[:1]) or "other" in kwargs):
        return False  # the elementwise maximum of two tensors
    return mixes_token_axis(name, tuple(rest), kwargs, None)


def _einsum_rowwise(equation: Any, operand_tokens: list[bool]) -> bool:
    if not isinstance(equation, str) or "." in equation:
        return False
    inputs, arrow, output = "".join(equation.split()).partition("->")
    subscripts = inputs.split(",")
    if not arrow:
        joined = "".join(subscripts)
        output = "".join(sorted(letter for letter in set(joined) if joined.count(letter) == 1))
    letters = {sub[:1] for sub, tok in zip(subscripts, operand_tokens) if tok}
    if len(subscripts) != len(operand_tokens) or len(letters) != 1:
        return False
    token = letters.pop()
    if not token or output[:1] != token or output.count(token) != 1:
        return False
    return all(sub.count(token) == 1 if tok else token not in sub for sub, tok in zip(subscripts, operand_tokens))


def _is_pair(node: IRNode) -> bool:
    """Whether ``node`` returns a (values, indices) pair: ``topk``, ``sort``, or ``max`` / ``min`` / ``median`` along a dim."""
    if node.op == "segment_reduce":
        return node.attrs["dim"] is not None and node.attrs["reduce"] in TUPLE_WITH_DIM
    if node.op != "call_torch":
        return False
    name, args, kwargs = base_name(node.attrs["fn"]), node.attrs["args"], node.attrs["kwargs"]
    if name in TUPLE_OUT:
        return True
    return name in TUPLE_WITH_DIM and not refs([args[1:], kwargs]) and dim_of(name, tuple(args[1:]), kwargs) is not None


def _check_pairs(node: IRNode, nodes: tuple[IRNode, ...]) -> None:
    # A pair is read only through getitem_tuple, and getitem_tuple reads only a pair. Indexing a
    # plain batched tensor would index its batch axis and hand one request another's rows; a
    # pair used whole (saved, written, called on) would hold every request's values and
    # indices as one value, whose batch axis is the pair's, not the requests'.
    for index in node.inputs:
        if _is_pair(nodes[index]) == (node.op == "getitem_tuple"):
            continue
        if node.op == "getitem_tuple":
            raise _violation("kind_soundness", f"`getitem_tuple` reads a `{nodes[index].op}` that is not a (values, indices) pair")
        raise _violation("kind_soundness", f"`{node.op}` uses a (values, indices) pair whole; index it with [0] or [1]")


def _pure_kind(node: IRNode, inputs: list[ValueKind], *, phase: str) -> ValueKind | None:
    # The kind of an op every graph shares; None for one only a program has.
    op = node.op
    if op in ("const", "module_tensor"):
        return _CONST
    if op == "module_input":
        return _TOKENS
    if op in ("select_flag", "index_tokens", "segment_reduce"):
        if inputs[0] is not _TOKENS:
            raise _violation("kind_soundness", f"`{op}` selects or reduces token rows; its input is {inputs[0].value}")
        if op == "select_flag" and phase != "prefill":
            raise _violation("kind_soundness", f"`{node.attrs['which']}` has no row outside prefill")
        return _TOKENS if op == "index_tokens" and node.attrs["token"] == ":" else _REQUESTS
    if op == "call_torch":
        return max(inputs, key=_RANK.__getitem__, default=_CONST)
    if op == "getitem_tuple":
        return inputs[0]
    return None


# ---------------------------------------------------------------------------
# The program rules
# ---------------------------------------------------------------------------


class _PhaseChecker:
    """Runs the static rules over one phase graph, node by node."""

    def __init__(self, *, ir: ProgramIR, phase: str, graph: PhaseGraph, schema: ModelSchema, kept: dict) -> None:
        self.ir = ir
        self.phase = phase
        self.graph = graph
        self.schema = schema
        self.kept = kept
        self.states = {state.name for state in ir.states}
        self.modules = {b.name: b for b in ir.bindings if b.kind == "module"}
        self.bindings = {b.name: b for b in ir.bindings if b.kind != "module"}
        self.at = 0
        self.kinds: list[ValueKind] = []
        self.ranks: list[tuple] = []  # latest forward site each value depends on
        self.future: set[int] = set()  # nodes that depend on prompt tokens later than their own row
        self.last_site: tuple | None = None
        self.spans = _module_spans(schema.module_paths)
        # Prompt rows exist in prefill, and in a backward that follows it (no decode root).
        decode_root = ir.decode is not None and any(node.op == "backward_root" for node in ir.decode.nodes)
        self.prompt_rows = phase == "prefill" or (phase == "backward" and not decode_root)

    def __repr__(self) -> str:
        return f"<_PhaseChecker {self.ir.name} {self.phase}: node {self.at} of {len(self.graph.nodes)}>"

    def run(self, *, max_nodes: int) -> None:
        nodes = self.graph.nodes
        if len(nodes) > max_nodes:
            raise _violation("bounded_work", f"{len(nodes)} nodes exceed the limit of {max_nodes}")
        self._steps()
        if self.phase == "backward" and self.graph.backward_mode not in ("standard_dx", "batched_vjp", "linearized_dx"):
            raise _violation("state_backward_safety", f"Unknown backward mode {self.graph.backward_mode!r}")
        forward = [graph for name, graph in self.ir.phases() if name != "backward"]
        if self.phase == "backward" and not any(n.op == "backward_root" for graph in forward for n in graph.nodes):
            raise _violation("state_backward_safety", "A backward phase needs a backward_root in a forward phase")
        for index, node in enumerate(nodes):
            self.at = index
            _structure(node, index, _PROGRAM_OPS)
            _check_pairs(node, nodes)
            self._allowlist(node)
            kind = self._kind(node)
            self._isolation(node, kind)
            self._state(node)
            self._order(node)
            self._causality(node)
            self.kinds.append(kind)

    def _steps(self) -> None:
        window, indices = self.graph.step_window, self.graph.step_indices
        if window is None and indices is None:
            return
        if self.phase != "decode":
            raise _violation("bounded_work", f"Only the decode phase takes a step window, not {self.phase}")
        if window is not None and (indices is not None or window[0] < 0 or (window[1] is not None and window[1] < window[0])):
            raise _violation("bounded_work", f"Step window {window} must be 0 <= start <= stop, without step indices")
        if indices is not None and any(index < 0 for index in indices):
            raise _violation("bounded_work", f"Step indices {indices} must be non-negative")

    def _allowlist(self, node: IRNode) -> None:
        if node.op == "call_module" and node.attrs["binding"] not in self.modules:
            raise _violation("allowlist", f"`{node.attrs['binding']}` is not a declared ModuleHandle binding")
        if node.op == "call_host_module" and node.attrs["site_path"] not in self.schema.tokenwise_modules:
            raise _violation("allowlist", f"Module `{node.attrs['site_path']}` is not a token-wise module of the model")
        if node.op in ("read_site", "write_site", "skip_site"):
            self._site(node, site_of(node))

    def _site(self, node: IRNode, site: SiteRef) -> None:
        root = site.module_path == ""
        if (root and site.port not in _ROOT_PORTS) or (not root and site.port not in _TOKEN_PORTS):
            raise _violation("allowlist", f"Port `{site.port}` of `{site.module_path or 'model'}` does not exist")
        if (node.op == "skip_site") != (site.port == "skip"):
            raise _violation("allowlist", f"`{node.op}` on port `{site.port}`")
        if not root and site.module_path not in self.spans:
            raise _violation("allowlist", f"`{site.module_path}` is not a module of the model")

    def _kind(self, node: IRNode) -> ValueKind:
        inputs = [self.kinds[i] for i in node.inputs]
        expected = _pure_kind(node, inputs, phase=self.phase)
        if expected is None:
            expected = self._program_kind(node, inputs)
        if node.kind != expected:
            raise _violation("kind_soundness", f"`{node.op}` is marked {node.kind.value}, its inputs make it {expected.value}")
        return expected

    def _program_kind(self, node: IRNode, inputs: list[ValueKind]) -> ValueKind:
        op = node.op
        if op == "binding":
            spec = self.bindings.get(node.attrs["name"])
            if spec is None:
                raise _violation("allowlist", f"`{node.attrs['name']}` is not a declared tensor or scalar binding")
            # A TokenTensor holds one row per prompt token; a decode step has no prompt rows.
            if spec.kind == "token_tensor" and not self.prompt_rows and any(node.id in n.inputs for n in self.graph.nodes):
                raise _violation("kind_soundness", f"TokenTensor `{spec.name}` is read in the {self.phase} phase; it has rows only in prefill")
            return binding_kind(spec)
        if op == "read_state":
            return _REQUESTS
        if op == "ctx_flag":
            if node.attrs["flag"] not in CTX_FLAGS:
                raise _violation("kind_soundness", f"Unknown context flag `{node.attrs['flag']}`")
            return ctx_kind(node.attrs["flag"], self.phase)
        if op == "read_site":
            return _REQUESTS if site_of(node).port in _ROOT_PORTS else _TOKENS
        if op == "read_grad":
            return self._kept(node.attrs["name"])[0]
        if op == "call_module" and self.modules[node.attrs["binding"]].module_mode == "span" and inputs[0] is not _TOKENS:
            # A span module sees all the rows it is given together: on a per-request value
            # those rows are every request's.
            raise _violation("kind_soundness", f"Span module `{node.attrs['binding']}` called on a {inputs[0].value} value; it takes per-token rows")
        if op in ("call_module", "call_host_module"):
            return inputs[0]
        self._effect_kind(node, inputs[0])
        if len(inputs) == 2:
            self._mask_kind(node, inputs[0], inputs[1])
        return inputs[0]

    def _mask_kind(self, node: IRNode, kind: ValueKind, mask: ValueKind) -> None:
        if mask not in (_TOKENS, _REQUESTS):
            raise _violation("kind_soundness", f"A `{node.op}` mask is per-token or per-request, got {mask.value}")
        if mask is _TOKENS and kind is not _TOKENS:
            raise _violation("kind_soundness", f"A per-token mask on a {kind.value} `{node.op}` value; use a per-request mask")

    def _effect_kind(self, node: IRNode, kind: ValueKind) -> None:
        if node.op == "stop_if" and kind is not _REQUESTS:
            raise _violation("kind_soundness", f"stop_if takes one bool per request, got {kind.value}")
        if node.op in ("write_site", "skip_site") and site_of(node).port in _TOKEN_PORTS and kind is not _TOKENS:
            raise _violation("kind_soundness", f"A token site takes a per-token value, got {kind.value}")
        if node.op == "backward_root" and kind is not _REQUESTS:
            raise _violation("kind_soundness", f"A backward root is one value per request, got {kind.value}")
        if node.op == "write_grad" and kind is not self._kept(node.attrs["name"])[0]:
            raise _violation("kind_soundness", "A gradient write must have the kept value's kind")

    def _isolation(self, node: IRNode, kind: ValueKind) -> None:
        if node.op == "write_state" and kind is _TOKENS:
            raise _violation("request_isolation", f"Per-token value written to per-request state `{node.attrs['name']}`")
        if node.op == "write_site" and site_of(node).port in _ROOT_PORTS and kind is _TOKENS:
            raise _violation("request_isolation", f"Per-token value written to the per-request `{site_of(node).port}` slot")
        if node.op == "call_torch" and kind is _TOKENS and _mixes_rows(node, [self.kinds[i] for i in node.inputs]):
            raise _violation("request_isolation", f"`{node.attrs['fn']}` mixes token rows, which belong to different requests")

    def _state(self, node: IRNode) -> None:
        if node.op in ("read_state", "write_state") and node.attrs["name"] not in self.states:
            raise _violation("state_backward_safety", f"State `{node.attrs['name']}` is not declared")
        backward = self.phase == "backward"
        if node.op in ("read_grad", "write_grad") and not backward:
            raise _violation("state_backward_safety", f"`{node.op}` outside the backward phase")
        if node.op in ("keep_for_backward", "backward_root", "read_site", "write_site", "skip_site") and backward:
            raise _violation("state_backward_safety", f"`{node.op}` inside the backward phase")
        if node.op == "write_grad" and self.graph.backward_mode != "standard_dx":
            raise _violation("state_backward_safety", "Gradient writes run only in standard_dx mode")
        if node.op == "keep_for_backward":
            name = node.attrs["name"]
            if any(n.op == "keep_for_backward" and n.attrs["name"] == name for n in self.graph.nodes[: node.id]):
                raise _violation("state_backward_safety", f"`{name}` is kept twice in one phase")
            # The forward node id breaks a tie between values derived at one site (`h`, then
            # `sae(h)`): autograd reaches the later one first, so its gradient is read first.
            # One value kept under two names fires its hooks in registration order, first name
            # first; `-node.id` ranks the earlier keep later in forward order, so it is read first.
            source = node.inputs[0]
            self.kept.setdefault(name, (self.kinds[source], (*self.ranks[source], source, -node.id)))

    def _kept(self, name: str) -> tuple:
        if name not in self.kept:
            raise _violation("state_backward_safety", f"`{name}` was not kept with keep_for_backward")
        return self.kept[name]

    def _order(self, node: IRNode) -> None:
        own = self._site_rank(site_of(node)) if node.op in ("read_site", "write_site", "skip_site") else None
        self.ranks.append(max([self.ranks[i] for i in node.inputs] + ([own] if own else []), default=()))
        if node.op in ("read_grad", "write_grad"):
            own = self._kept(node.attrs["name"])[1]
            if self.last_site is not None and own > self.last_site:
                raise _violation("site_order", f"Gradient of `{node.attrs['name']}` read after a later-forward gradient")
        elif own is not None and self.last_site is not None and own < self.last_site:
            raise _violation("site_order", f"`{site_of(node).module_path or 'model'}` runs before a site already touched")
        if own is not None:
            self.last_site = own

    def _site_rank(self, site: SiteRef) -> tuple:
        # A module's input comes before everything under it, its output after; a deeper module's
        # output comes first among outputs that end at the same descendant.
        if site.port in _ROOT_PORTS:
            return (len(self.spans) + 1, 2, _ROOT_PORTS.index(site.port))
        start, end = self.spans[site.module_path]
        if site.port == "input":
            return (start, 0, 0)
        return (end, 1, -site.module_path.count("."))

    def _causality(self, node: IRNode) -> None:
        if self.phase != "prefill" or not _later(node, self.graph.nodes, self.future):
            return
        self.future.add(node.id)
        if node.op in ("write_site", "skip_site") and site_of(node).port in _TOKEN_PORTS:
            raise _violation(
                "causality",
                "A value computed from later prompt tokens is written to every token; gate it with "
                "torch.where(ctx.is_last_prompt, value, other)",
            )


def _module_spans(paths: tuple[str, ...]) -> dict[str, tuple[int, int]]:
    # Each path's pre-order index and the index of its last descendant.
    spans: dict[str, tuple[int, int]] = {}
    for index, path in enumerate(paths):
        end = index
        while end + 1 < len(paths) and paths[end + 1].startswith(path + "."):
            end += 1
        spans[path] = (index, end)
    return spans


def _input(nodes: tuple[IRNode, ...], node: IRNode, arg: Any) -> IRNode | None:
    return nodes[node.inputs[arg["$in"]]] if isinstance(arg, dict) and "$in" in arg else None


def _is_flag(node: IRNode | None, flag: str) -> bool:
    return node is not None and node.op == "ctx_flag" and node.attrs["flag"] == flag


def _is_last_prompt(nodes: tuple[IRNode, ...], node: IRNode | None) -> bool:
    # The gate ctx.is_last_prompt records: torch.eq(positions, torch.sub(prompt_len, 1)), either operand order.
    if node is None or node.op != "call_torch" or node.attrs["fn"] != "torch.eq" or node.attrs["kwargs"] or len(node.attrs["args"]) != 2:
        return False
    sides = [_input(nodes, node, arg) for arg in node.attrs["args"]]
    for pos, less in (sides, sides[::-1]):
        if not _is_flag(pos, "positions") or less is None or less.op != "call_torch" or less.attrs["fn"] != "torch.sub":
            continue
        args = less.attrs["args"]
        prompt_len = len(args) == 2 and _is_flag(_input(nodes, less, args[0]), "prompt_len")
        if not less.attrs["kwargs"] and prompt_len and type(args[1]) is int and args[1] == 1:
            return True
    return False


def _later(node: IRNode, nodes: tuple[IRNode, ...], late: set[int]) -> bool:
    if node.op == "segment_reduce" or (node.op == "select_flag" and node.attrs["which"] == "last_prompt"):
        return True
    if node.op == "index_tokens" and node.attrs["token"] in ("-1", "-1:"):
        return True
    if node.op == "read_state":  # a store of a later-token value read back in the same phase
        name = node.attrs["name"]
        return any(n.op == "write_state" and n.attrs["name"] == name and n.inputs[0] in late for n in nodes[: node.id])
    args = node.attrs["args"] if node.op == "call_torch" else None
    if args is not None and node.attrs["fn"] == "torch.where" and len(args) == 3 and _is_last_prompt(nodes, _input(nodes, node, args[0])):
        # At the last prompt token the whole prompt is known, so only `other` can carry later information.
        return isinstance(args[2], dict) and node.inputs[args[2]["$in"]] in late
    return any(i in late for i in node.inputs)


def _check_states(states: tuple[StateSpec, ...]) -> None:
    # Each request's state is allocated before the first step, so its size is bounded here.
    names: set[str] = set()
    total = 0
    for state in states:
        if not isinstance(state.name, str) or state.name in names:
            raise _violation("bounded_work", f"State {state.name!r} is declared twice or has no name")
        if state.dtype not in DTYPES:
            raise _violation("allowlist", f"State `{state.name}` has unknown dtype {state.dtype!r}")
        if not isinstance(state.shape, tuple) or any(type(dim) is not int or not 0 <= dim <= _MAX_STATE_DIM for dim in state.shape):
            raise _violation("bounded_work", f"State `{state.name}` has shape {state.shape!r}; dims are ints in [0, {_MAX_STATE_DIM}]")
        if type(state.init_value) not in (bool, int, float) or not math.isfinite(state.init_value):
            raise _violation("bounded_work", f"State `{state.name}` starts at {state.init_value!r}, not a finite number")
        names.add(state.name)
        total += math.prod(state.shape) * DTYPES[state.dtype].itemsize
    if total > _MAX_STATE_BYTES:
        raise _violation("bounded_work", f"State holds {total} bytes per request, over the limit of {_MAX_STATE_BYTES}")


def _check_binding_specs(bindings: tuple[BindingSpec, ...]) -> None:
    names: set[str] = set()
    for spec in bindings:
        if not isinstance(spec.name, str) or spec.name in names:
            raise _violation("bounded_work", f"Binding {spec.name!r} is declared twice or has no name")
        names.add(spec.name)
        if spec.kind not in _BINDING_KINDS:
            raise _violation("allowlist", f"Binding `{spec.name}` has unknown kind {spec.kind!r}")
        if spec.dtype is not None and spec.dtype not in DTYPES:
            raise _violation("allowlist", f"Binding `{spec.name}` has unknown dtype {spec.dtype!r}")
        if any(not ((type(dim) is int and dim >= 0) or (isinstance(dim, str) and dim)) for dim in spec.shape):
            raise _violation("bounded_work", f"Binding `{spec.name}` has shape {spec.shape!r}; dims are ints >= 0 or dim names")
        module = spec.kind == "module"
        if (spec.module_mode in _MODULE_MODES) != module or (not module and spec.module_mode is not None):
            raise _violation("kind_soundness", f"Binding `{spec.name}` of kind {spec.kind!r} has module mode {spec.module_mode!r}")
        bounds = spec.bounds
        if bounds is not None and (
            len(bounds) != 2 or any(not (type(bound) is int or (isinstance(bound, str) and bound)) for bound in bounds)
        ):
            raise _violation("bounded_work", f"Binding `{spec.name}` has bounds {bounds!r}; bounds are (low, high) ints or dim names")


def verify_program(ir: ProgramIR, schema: ModelSchema, *, max_nodes: int = 2048) -> None:
    """Check ``ir`` against the rules of the module docstring; raise ``VerificationError`` on the first broken one.

    The message names the rule, the phase and the user source line.
    """
    try:
        _check_states(ir.states)
        _check_binding_specs(ir.bindings)
    except (TypeError, ValueError, OverflowError) as error:
        raise VerificationError(f"[bounded_work] Malformed declarations: {type(error).__name__}: {error}") from error
    # A backward runs after each forward phase that marks a root, on what that phase kept.
    runs = [(phase, graph, {}) for phase, graph in ir.phases() if phase != "backward"]
    rooted = [kept for _, graph, kept in runs if any(node.op == "backward_root" for node in graph.nodes)]
    if ir.backward is not None:
        runs.extend(("backward", ir.backward, kept) for kept in rooted or [{}])
    for phase, graph, kept in runs:
        checker = _PhaseChecker(ir=ir, phase=phase, graph=graph, schema=schema, kept=kept)
        try:
            checker.run(max_nodes=max_nodes)
        except VerificationError as error:
            raise VerificationError(f"{error}{_where(checker)}") from error
        except (KeyError, TypeError, IndexError, ValueError, AttributeError, RecursionError) as error:
            # A malformed value deeper than _ATTRS checks (a site dict, a call template): refuse, never crash.
            raise VerificationError(f"[bounded_work] Malformed IR: {type(error).__name__}: {error}{_where(checker)}") from error
    _shape_bounds(ir, schema)


def _where(checker: _PhaseChecker) -> str:
    nodes = checker.graph.nodes
    line = nodes[checker.at].source_line if checker.at < len(nodes) else 0
    return f" (phase {checker.phase}, line {line})"


# ---------------------------------------------------------------------------
# shape_bounds: one run on tiny CPU tensors
# ---------------------------------------------------------------------------


class _UnsizedException(Exception):
    """Control flow: a value's shape is not in the schema, so the phase is not simulated; never surfaces."""


def _sizes(schema: ModelSchema, shape: tuple[int | str, ...]) -> tuple[int, ...]:
    if any(type(dim) is not int and dim not in schema.dims for dim in shape):
        raise _UnsizedException
    return tuple(dim if type(dim) is int else schema.dims[dim] for dim in shape)


def _row(schema: ModelSchema, site: str) -> tuple[int, ...]:
    if site in schema.site_shapes:
        return _sizes(schema, schema.site_shapes[site])
    if site == "logits":
        return _sizes(schema, ("vocab_size",))
    if site == "samples":
        return ()
    raise _UnsizedException


def _dtype(schema: ModelSchema, site: str) -> torch.dtype:
    name = schema.site_dtypes.get(site, schema.activation_dtype)
    return DTYPES[name] if name in DTYPES else torch.float32


def _site_tensor(*, key: tuple[str, str], env: Env, schema: ModelSchema, mode: str | None) -> torch.Tensor:
    if key[0] == "grad":
        kept = env.kept[key[1]].data
        if mode != "batched_vjp":
            return torch.zeros_like(kept)
        # One gradient per root component, stacked on dim 1, as the executor's batched VJP returns.
        components = sum(max(1, root.reshape(env.size, -1).shape[1]) for root in env.roots)
        return torch.zeros(kept.shape[0], components, *kept.shape[1:], dtype=kept.dtype)
    if key[0] == "":
        dtype = torch.long if key[1] == "samples" else _dtype(schema, "logits")
        return torch.zeros(env.size, *_row(schema, key[1]), dtype=dtype)
    name = f"{key[0]}.{'output' if key[1] == 'skip' else key[1]}"  # a skip replaces the output
    return torch.zeros(len(env.owner), *_row(schema, name), dtype=_dtype(schema, name))


def _dry_binding(node: IRNode, *, env: Env, ir: ProgramIR, schema: ModelSchema) -> Val:
    spec = next(binding for binding in ir.bindings if binding.name == node.attrs["name"])
    if spec.dtype is None or (spec.kind != "scalar" and not spec.shape):
        raise _UnsizedException
    rows = len(env.owner) if spec.kind == "token_tensor" else env.size
    shape = () if spec.kind == "scalar" else _sizes(schema, spec.shape)
    return Val(torch.zeros(rows, *shape, dtype=DTYPES[spec.dtype]), node.kind)


def _dry_host_call(node: IRNode, *, env: Env, schema: ModelSchema) -> Val:
    path, value = node.attrs["site_path"], env.values[node.inputs[0]]
    given = tuple(value.data.shape[1:]) if value.kind is not _CONST else tuple(torch.as_tensor(value.data).shape)
    expected = _row(schema, f"{path}.input")
    if given != expected:
        raise RuntimeError(f"`{path}` takes rows of shape {expected}, got {given}")
    rows = value.data.shape[0] if value.kind is not _CONST else None
    out = torch.zeros(*(() if rows is None else (rows,)), *_row(schema, f"{path}.output"), dtype=_dtype(schema, f"{path}.output"))
    return Val(out, value.kind)


def _dry_node(node: IRNode, *, env: Env, ir: ProgramIR, schema: ModelSchema, mode: str | None) -> Val | None:
    if node.op == "binding":
        return _dry_binding(node, env=env, ir=ir, schema=schema)
    if node.op == "call_module":
        raise _UnsizedException  # a request's module: its output shape is unknown until it is bound
    if node.op == "call_host_module":
        return _dry_host_call(node, env=env, schema=schema)
    if node.op not in SITE_OPS:
        out = evaluate(env, node)
        if node.op == "stop_if" and tuple(env.stops[-1].shape) != (env.size,):
            raise RuntimeError(f"stop_if takes one bool per request, got shape {tuple(env.stops[-1].shape[1:])} per request")
        return out
    program, reply = site_step(env, node), None
    try:
        while True:
            request = program.send(reply)
            expected = _site_tensor(key=request[1], env=env, schema=schema, mode=mode)
            reply = expected if request[0] == "read" else None
            if request[0] == "write" and tuple(torch.as_tensor(request[2]).shape) != tuple(expected.shape):
                got = tuple(torch.as_tensor(request[2]).shape)
                raise RuntimeError(f"A write of shape {got} to a site of shape {tuple(expected.shape)}")
    except StopIteration as exception:
        return exception.value


def _dry_env(phase: str, ir: ProgramIR) -> Env:
    env = Env(
        spans=_DRY_SPANS[phase],
        positions=torch.tensor(_DRY_POSITIONS[phase]),
        prompt_lengths=torch.tensor([3, 3]),
        device=torch.device("cpu"),
        max_bytes=_DRY_BYTES,
        budget=_DRY_BYTES,
    )
    env.states = {s.name: torch.full((env.size, *s.shape), s.init_value, dtype=DTYPES[s.dtype]) for s in ir.states}
    return env


def _shape_bounds(ir: ProgramIR, schema: ModelSchema) -> None:
    for phase, graph in ir.phases():
        if phase == "backward":
            continue  # runs after the forward phase that marks its root
        env = _dry_env(phase, ir)
        runs = [(phase, graph)]
        if ir.backward is not None and any(node.op == "backward_root" for node in graph.nodes):
            runs.append(("backward", ir.backward))
        for name, run in runs:
            env.values = {}  # the backward graph numbers its nodes afresh
            node = None
            try:
                with torch.no_grad():
                    for node in run.nodes:
                        out = _dry_node(node, env=env, ir=ir, schema=schema, mode=run.backward_mode)
                        if out is not None:
                            env.values[node.id] = out
            except _UnsizedException:
                break  # a shape the schema does not give; the runtime guards cover this phase
            except VerificationError as error:  # an allocation over the dry run's budget
                line = node.source_line if node is not None else 0
                raise VerificationError(f"{error} (phase {name}, line {line})") from error
            except Exception as error:  # noqa: BLE001 -- the interpreter would fail here too: refuse
                line = node.source_line if node is not None else 0
                raise VerificationError(f"[shape_bounds] {type(error).__name__}: {error} (phase {name}, line {line})") from error


# ---------------------------------------------------------------------------
# Uploaded modules
# ---------------------------------------------------------------------------


def _module_tensors(mir: ModuleIR, max_bytes: int) -> dict[str, TensorSpec]:
    specs: dict[str, TensorSpec] = {}
    total = 0
    for spec in mir.tensors:
        if spec.name in specs:
            raise _violation("bounded_work", f"Tensor `{spec.name}` is declared twice")
        if spec.dtype not in DTYPES:
            raise _violation("allowlist", f"Tensor `{spec.name}` has unknown dtype {spec.dtype!r}")
        if any(type(dim) is not int or dim < 0 for dim in spec.shape):
            raise _violation("bounded_work", f"Tensor `{spec.name}` has shape {spec.shape}")
        total += math.prod(spec.shape) * DTYPES[spec.dtype].itemsize
        specs[spec.name] = spec
    if total > max_bytes:
        raise _violation("bounded_work", f"Module tensors hold {total} bytes, over the limit of {max_bytes}")
    return specs


def _module_kinds(mir: ModuleIR, specs: dict[str, TensorSpec]) -> list[ValueKind]:
    kinds: list[ValueKind] = []
    for index, node in enumerate(mir.nodes):
        _structure(node, index, _MODULE_OPS)
        _check_pairs(node, mir.nodes)
        if (node.op == "module_input") != (index == 0):
            raise _violation("bounded_work", "A module graph has exactly one module_input, at node 0")
        if node.op == "module_tensor" and node.attrs["name"] not in specs:
            raise _violation("allowlist", f"`module_tensor` names undeclared tensor `{node.attrs['name']}`")
        kind = _pure_kind(node, [kinds[i] for i in node.inputs], phase="prefill")
        if node.kind != kind:
            raise _violation("kind_soundness", f"`{node.op}` is marked {node.kind.value}, its inputs make it {kind.value}")
        tokenwise = mir.mode == "tokenwise"
        if tokenwise and node.op in ("segment_reduce", "select_flag", "index_tokens") and kind is not _TOKENS:
            raise _violation("request_isolation", f"A token-wise module reduces or selects token rows (`{node.op}`)")
        if tokenwise and node.op == "call_torch" and kind is _TOKENS and _mixes_rows(node, [kinds[i] for i in node.inputs]):
            raise _violation("request_isolation", f"`{node.attrs['fn']}` mixes token rows in a token-wise module")
        kinds.append(kind)
    return kinds


def _input_width(mir: ModuleIR, specs: dict[str, TensorSpec]) -> int | None:
    # The input row width the first weight-bearing op fixes: linear's weight [out, in],
    # matmul's right operand [in, out], or a norm's normalized_shape [d].
    for node in mir.nodes:
        if node.op != "call_torch":
            continue
        name, args = base_name(node.attrs["fn"]), node.attrs["args"]
        operands = [mir.nodes[node.inputs[arg["$in"]]] if isinstance(arg, dict) and "$in" in arg else None for arg in args]
        weight = operands[1] if len(operands) > 1 else None
        shape = specs[weight.attrs["name"]].shape if weight is not None and weight.op == "module_tensor" else None
        if name == "linear" and shape is not None and len(shape) == 2:
            return shape[1]
        if name == "matmul" and shape is not None and len(shape) == 2:
            return shape[0]
        if name in ("layer_norm", "rms_norm") and len(args) > 1 and isinstance(args[1], list) and len(args[1]) == 1:
            return args[1][0]
    return None


def _simulate_module(mir: ModuleIR, specs: dict[str, TensorSpec], width: int) -> None:
    # Large weights are zero-strided views (no memory); small ones are real zeros, so a
    # `.view` that is legal on the real weight is legal here too. Weights keep their declared
    # dtype, and the input takes the first float weight's, so a linear needs no cast (which
    # would materialize a zero-strided weight).
    tensors = {}
    for name, spec in specs.items():
        dtype = DTYPES[spec.dtype]
        small = math.prod(spec.shape) <= _SMALL_TENSOR
        tensors[name] = torch.zeros(spec.shape, dtype=dtype) if small else torch.zeros((), dtype=dtype).expand(spec.shape)
    floats = [tensor.dtype for tensor in tensors.values() if tensor.is_floating_point()]
    rows = 3
    try:
        with torch.no_grad():
            x = torch.zeros(rows, width, dtype=floats[0] if floats else torch.float32)
            out = run_module_ir(mir, tensors, x, max_bytes=_DRY_BYTES, budget=_DRY_BYTES)
    except VerificationError:
        raise  # an allocation over the dry run's budget, already named
    except Exception as error:  # noqa: BLE001 -- the module would fail on a device too: refuse
        raise _violation("shape_bounds", f"{type(error).__name__}: {error}") from error
    if not isinstance(out, torch.Tensor) or out.dim() == 0:
        raise _violation("shape_bounds", "The module did not return a tensor with a leading row axis")
    if mir.nodes[mir.output_id].kind is _TOKENS and out.shape[0] != rows:
        raise _violation("shape_bounds", f"The module maps {rows} rows to {out.shape[0]}")


def verify_module_ir(mir: ModuleIR, *, expected_mode: str, max_bytes: int = 512 * 1024 * 1024, width: int | None = None) -> None:
    """Check an uploaded module's IR; raise ``VerificationError`` naming the broken rule.

    ``expected_mode`` is the binding's declared mode; ``width`` (usually the
    schema's ``d_model``) is the input row width to simulate with when no op
    of the module fixes it.
    """
    if mir.ir_hash != compute_module_ir_hash(mir):
        raise _violation("bounded_work", f"ir_hash of module {mir.name!r} does not match its content")
    if mir.mode != expected_mode or mir.mode not in ("tokenwise", "span"):
        raise _violation("kind_soundness", f"Module {mir.name!r} is traced {mir.mode!r}; the binding needs {expected_mode!r}")
    if not mir.nodes or len(mir.nodes) > _MAX_MODULE_NODES:
        raise _violation("bounded_work", f"A module graph has 1 to {_MAX_MODULE_NODES} nodes, got {len(mir.nodes)}")
    if mir.input_kind is not _TOKENS or not 0 <= mir.output_id < len(mir.nodes):
        raise _violation("bounded_work", "A module reads per-token rows and returns one of its nodes")
    specs = _module_tensors(mir, max_bytes)
    try:
        kinds = _module_kinds(mir, specs)
    except (KeyError, TypeError, IndexError, ValueError, AttributeError, RecursionError) as error:
        raise _violation("bounded_work", f"Malformed module IR: {type(error).__name__}: {error}") from error
    # Both modes keep one row per token: the executor splices a span module's rows back per request.
    if kinds[mir.output_id] is not _TOKENS:
        raise _violation("kind_soundness", f"A {mir.mode} module returns {kinds[mir.output_id].value}; it keeps one row per token")
    if _is_pair(mir.nodes[mir.output_id]):
        raise _violation("kind_soundness", "A module returns a (values, indices) pair; return one tensor of it")
    width = _input_width(mir, specs) or width
    if width is not None:
        _simulate_module(mir, specs, width)
