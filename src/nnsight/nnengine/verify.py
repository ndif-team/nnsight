"""Static verifier: eight rules a ProgramIR must pass before it runs batched.

1. ``kind_soundness``: every node's ValueKind follows from its inputs.
2. ``request_isolation``: no op mixes token rows (and so requests); no
   per-token value lands in a per-request slot (logits, samples, state).
3. ``bounded_work``: each phase is a DAG with ids ``0..n-1`` in order, inputs
   strictly earlier, at most ``max_nodes`` nodes, and every node carries
   the attrs its op reads; a malformed IR is refused under this rule.
4. ``site_order``: forward phases touch sites in the model's forward order;
   the backward phase touches gradients in reverse forward order.
5. ``causality``: in prefill, a value computed from later tokens (a segment
   reduction, the last prompt token) or from ``prompt_len`` reaches a token
   site only through ``torch.where(ctx.is_last_prompt, value, other)``, the
   expression ``positions == prompt_len - 1``.
6. ``allowlist``: only allowlisted torch ops, declared token-wise modules,
   module bindings, and known sites.
7. ``state_backward_safety``: state names are declared; gradient reads and
   writes name a ``keep_for_backward`` value and run in the backward phase.
8. ``shape_bounds`` (only when the schema declares ``dims`` or
   ``site_shapes``): shapes agree (broadcasts, matmuls, site writes, state
   writes) and no constant index is out of range. A phase whose bindings,
   module calls or sites have no declared shape is skipped.
"""

from __future__ import annotations

import fnmatch
from typing import Any

import msgspec
import torch

from .dsl import ModelSchema
from .ir import IRNode, PhaseGraph, ProgramIR, SiteRef, ValueKind
from .ops import SEGMENT, allowed, base_name, mixes_token_axis
from .trace import CTX_FLAGS, binding_kind, ctx_kind

TOKENS, REQUESTS, CONST = ValueKind.TOKENS, ValueKind.REQUESTS, ValueKind.CONST
_RANK = {CONST: 0, REQUESTS: 1, TOKENS: 2}
_NONE = type(None)
_NAMED = {"name": (str,)}
_SITE = {"site": (dict,)}
# The attrs each op reads, and their types, so a malformed deserialized IR is refused rather than crashing a rule.
_ATTRS: dict[str, dict[str, tuple[type, ...]]] = {
    "binding": _NAMED, "read_state": _NAMED, "write_state": _NAMED, "read_grad": _NAMED, "write_grad": _NAMED,
    "save": _NAMED, "export": _NAMED, "keep_for_backward": _NAMED, "backward_root": _NAMED,
    "read_site": _SITE, "write_site": _SITE, "skip_site": _SITE,
    "const": {"value": (bool, int, float, list), "dtype": (str, _NONE), "shape": (list, _NONE)},
    "ctx_flag": {"flag": (str,)},
    "select_flag": {"which": (str,)},
    "index_tokens": {"token": (str,), "rest": (list,)},
    "segment_reduce": {"reduce": (str,), "dim": (int, _NONE)},
    "getitem_tuple": {"index": (int,)},
    "call_torch": {"fn": (str,), "args": (list,), "kwargs": (dict,)},
    "call_module": {},
    "stop_if": {},
}
_TOKEN_SELECTORS = {"0", "-1", ":1", "-1:", ":"}
_FLAG_ROWS = {"last_prompt", "first_prompt"}
_ARITY = {
    "binding": 0, "const": 0, "ctx_flag": 0, "read_site": 0, "read_state": 0, "read_grad": 0,
    "write_site": 1, "skip_site": 1, "select_flag": 1, "index_tokens": 1, "segment_reduce": 1,
    "write_state": 1, "save": -1, "export": -1, "keep_for_backward": 1, "backward_root": 1,
    "write_grad": 1, "getitem_tuple": 1, "call_module": 1, "call_torch": -1, "stop_if": 1,
}
_MASKABLE = {"save", "export"}  # (value,) or (value, where-mask)
_EFFECTS = {"write_site", "skip_site", "write_state", "save", "export", "keep_for_backward", "backward_root", "write_grad", "stop_if"}
_TOKEN_PORTS = ("output", "input", "skip", "kernel")
_ROOT_PORTS = ("logits", "samples")


class VerificationResult(msgspec.Struct, frozen=True):
    """The verdict: ``ok``, or the first violated rule with its reason, phase and source line."""

    ok: bool
    rule: str = ""
    reason: str = ""
    source_line: int = 0
    phase: str = ""


class _Violation(Exception):
    def __init__(self, rule: str, reason: str) -> None:
        super().__init__(reason)
        self.rule = rule
        self.reason = reason


def site_of(node: IRNode) -> SiteRef:
    """The SiteRef a site node's attrs hold."""
    return msgspec.convert(node.attrs["site"], SiteRef)


def refs(template: Any) -> list[int]:
    """The input positions (``{"$in": k}``) a call template refers to."""
    if isinstance(template, dict):
        return [template["$in"]] if "$in" in template else [k for value in template.values() for k in refs(value)]
    if isinstance(template, list):
        return [k for item in template for k in refs(item)]
    return []


def verify_program(ir: ProgramIR, *, schema: ModelSchema | None = None, max_nodes: int = 2048) -> VerificationResult:
    """Check ``ir`` against the rules of the module docstring; ``shape_bounds`` only when ``schema`` declares shapes."""
    kept: dict[str, tuple[ValueKind, tuple]] = {}
    for phase, graph in ir.phases():
        checker = _PhaseChecker(ir=ir, phase=phase, graph=graph, schema=schema, kept=kept)
        try:
            checker.run(max_nodes=max_nodes)
        except _Violation as violation:
            rule, reason = violation.rule, violation.reason
        except (KeyError, TypeError, IndexError, ValueError, AttributeError, msgspec.ValidationError) as error:
            # A malformed value deeper than _ATTRS checks (a site dict, a call template): refuse, never crash.
            rule, reason = "bounded_work", f"Malformed IR: {type(error).__name__}: {error}"
        else:
            continue
        line = graph.nodes[checker.at].source_line if checker.at < len(graph.nodes) else 0
        return VerificationResult(ok=False, rule=rule, reason=reason, source_line=line, phase=phase)
    if schema is not None and (schema.dims or schema.site_shapes):
        return _shape_bounds(ir, schema)
    return VerificationResult(ok=True)


# shape_bounds: each phase runs through the executor's own handlers on real CPU tensors of the schema's sizes,
# for a representative batch of two requests with 3- and 4-token prompts. The executor's semantics (row
# broadcasting, vmap over requests, kernel slices, state writes) are checked exactly, and a constant index out
# of range raises IndexError on the CPU. Real tensors, not FakeTensorMode or meta: meta kernels skip the bounds
# of list and tensor indices and have no bincount.
_DRY_LAYOUTS = {
    "prefill": {"req_ids": ("a", "b"), "spans": ((0, 3), (3, 7)), "prompt_lengths": (3, 4), "chunk_starts": (0, 0)},
    "decode": {
        "req_ids": ("a", "b"), "spans": ((0, 1), (1, 2)), "prompt_lengths": (3, 4), "chunk_starts": (3, 4),
        "is_decode": True, "decode_steps": (0, 0),
    },
}
_ROOT_ROWS: dict[str, tuple[int | str, ...]] = {"logits": ("vocab",), "samples": ()}


class _Unsized(Exception):
    pass


def _sizes(schema: ModelSchema, shape: tuple[int | str, ...]) -> tuple[int, ...]:
    if any(type(dim) is not int and dim not in schema.dims for dim in shape):
        raise _Unsized
    return tuple(dim if type(dim) is int else schema.dims[dim] for dim in shape)


def _row(schema: ModelSchema, name: str) -> tuple[int, ...]:
    for pattern, shape in schema.site_shapes.items():
        if fnmatch.fnmatchcase(name, pattern):
            return _sizes(schema, shape)
    if name in _ROOT_ROWS:
        return _sizes(schema, _ROOT_ROWS[name])
    raise _Unsized


def _site_tensor(*, node: IRNode, env: Any, schema: ModelSchema, dtypes: dict) -> torch.Tensor:
    if node.op in ("read_grad", "write_grad"):
        return torch.ones_like(env.kept[node.attrs["name"]].data)
    site = site_of(node)
    if site.port in _ROOT_PORTS:
        dtype = torch.int64 if site.port == "samples" else dtypes[schema.activation_dtype]
        return torch.ones(env.size, *_row(schema, site.port), dtype=dtype)
    port = "output" if site.port == "skip" else f"kernel.{site.kernel_site}" if site.port == "kernel" else site.port
    return torch.ones(len(env.owner), *_row(schema, f"{site.module_path}.{port}"), dtype=dtypes[schema.activation_dtype])


def _dry_node(ex: Any, *, env: Any, node: IRNode, ir: ProgramIR, schema: ModelSchema) -> Any:
    if node.op == "binding":
        spec = next(b for b in ir.bindings if b.name == node.attrs["name"])
        if spec.dtype is None or (spec.kind != "scalar" and not spec.shape):
            raise _Unsized
        rows = len(env.owner) if spec.kind == "token_tensor" else env.size
        shape = () if spec.kind == "scalar" else _sizes(schema, spec.shape)
        return ex._Val(torch.ones(rows, *shape, dtype=ex._DTYPES[spec.dtype]), node.out_kind)
    if node.op == "call_module":
        if "binding" in node.attrs:
            raise _Unsized  # a request's module: its output shape is unknown until it runs
        value = env.values[node.inputs[0]]
        row = _row(schema, f"{node.attrs['module']}.output")
        return ex._Val(torch.ones(value.data.shape[0], *row, dtype=ex._DTYPES[schema.activation_dtype]), value.kind)
    if node.op not in ex._SITE_OPS:
        out = ex._HANDLERS[node.op](env, node)
        if node.op == "stop_if" and tuple(env.stops[-1].shape) != (env.size,):
            raise RuntimeError(f"stop_if takes one bool per request, got shape {tuple(env.stops[-1].shape[1:])} per request")
        return out
    program, reply = ex._site(env, node), None
    try:
        while True:
            request = program.send(reply)
            expected = _site_tensor(node=node, env=env, schema=schema, dtypes=ex._DTYPES)
            if request[0] == "read":
                reply = expected
                continue
            got = tuple(torch.as_tensor(request[2]).shape)
            if got != tuple(expected.shape):
                raise RuntimeError(f"A write of shape {got} to a site of shape {tuple(expected.shape)}")
            reply = None
    except StopIteration as stop:
        return stop.value


def _dry_phase(ex: Any, *, env: Any, graph: PhaseGraph, ir: ProgramIR, schema: ModelSchema) -> tuple[int, str] | None:
    for node in graph.nodes:
        try:
            out = _dry_node(ex, env=env, node=node, ir=ir, schema=schema)
        except _Unsized:
            raise
        except Exception as error:  # the executor would fail here too: refuse
            return node.source_line, f"{type(error).__name__}: {error}"
        if out is not None:
            env.values[node.id] = out
    return None


def _shape_bounds(ir: ProgramIR, schema: ModelSchema) -> VerificationResult:
    from . import executor as ex  # the executor imports this module

    for phase, graph in ir.phases():
        if phase == "backward":
            continue  # runs after the forward phase that marks its root
        env = ex._Env(layout=ex.BatchLayout(**_DRY_LAYOUTS[phase]), device=torch.device("cpu"), model=None, plan=None)
        env.states = {s.name: torch.full((env.size, *s.shape), s.init_value, dtype=ex._DTYPES[s.dtype]) for s in ir.states}
        runs = [(phase, graph)]
        if ir.backward is not None and any(node.op == "backward_root" for node in graph.nodes):
            runs.append(("backward", ir.backward))
        for name, run in runs:
            env.values = {}  # the backward graph numbers its nodes afresh
            try:
                with torch.no_grad():
                    failure = _dry_phase(ex, env=env, graph=run, ir=ir, schema=schema)
            except _Unsized:
                break  # this phase reads a shape the schema does not give; the runtime guards cover it
            if failure is not None:
                return VerificationResult(ok=False, rule="shape_bounds", reason=failure[1], source_line=failure[0], phase=name)
    return VerificationResult(ok=True)


class _PhaseChecker:
    def __init__(self, *, ir: ProgramIR, phase: str, graph: PhaseGraph, schema: ModelSchema | None, kept: dict) -> None:
        self.ir = ir
        self.phase = phase
        self.graph = graph
        self.schema = schema
        self.kept = kept
        self.states = {state.name for state in ir.states}
        self.modules = {b.name for b in ir.bindings if b.kind == "module"}
        self.bindings = {b.name: b for b in ir.bindings if b.kind != "module"}
        self.at = 0
        self.kinds: list[ValueKind] = []
        self.ranks: list[tuple] = []  # latest forward site each value depends on
        self.future: set[int] = set()  # nodes that depend on prompt tokens later than their own row
        self.last_site: tuple | None = None

    def run(self, *, max_nodes: int) -> None:
        nodes = self.graph.nodes
        if len(nodes) > max_nodes:
            raise _Violation("bounded_work", f"{len(nodes)} nodes exceed the limit of {max_nodes}")
        self._steps()
        if self.phase == "backward" and self.graph.backward_mode not in ("standard_dx", "batched_vjp", "linearized_dx"):
            raise _Violation("state_backward_safety", f"Unknown backward mode {self.graph.backward_mode!r}")
        forward = [g for name, g in self.ir.phases() if name != "backward"]
        if self.phase == "backward" and not any(n.op == "backward_root" for g in forward for n in g.nodes):
            raise _Violation("state_backward_safety", "A backward phase needs a backward_root in a forward phase")
        for index, node in enumerate(nodes):
            self.at = index
            self._structure(node, index)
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
            raise _Violation("bounded_work", f"Only the decode phase takes a step window, not {self.phase}")
        if window is not None and (indices is not None or window[0] < 0 or (window[1] is not None and window[1] < window[0])):
            raise _Violation("bounded_work", f"Step window {window} must be 0 <= start <= stop, without step indices")
        if indices is not None and any(index < 0 for index in indices):
            raise _Violation("bounded_work", f"Step indices {indices} must be non-negative")

    def _structure(self, node: IRNode, index: int) -> None:
        if node.id != index:
            raise _Violation("bounded_work", f"Node id {node.id} at position {index}: ids must run 0..n-1 in order")
        if any(not 0 <= i < index for i in node.inputs):
            raise _Violation("bounded_work", f"Node {index} reads {node.inputs}: inputs must be earlier nodes")
        if node.op not in _ARITY:
            raise _Violation("allowlist", f"Unknown op {node.op!r}")
        arity = _ARITY[node.op]
        if arity >= 0 and len(node.inputs) != arity:
            raise _Violation("bounded_work", f"`{node.op}` takes {arity} inputs, got {len(node.inputs)}")
        if node.op in _MASKABLE and len(node.inputs) not in (1, 2):
            raise _Violation("bounded_work", f"`{node.op}` takes a value and an optional mask, got {len(node.inputs)} inputs")
        for key, types in _ATTRS[node.op].items():
            if key not in node.attrs or not isinstance(node.attrs[key], types):
                raise _Violation("bounded_work", f"`{node.op}` needs attr `{key}` of type {' | '.join(t.__name__ for t in types)}")
        if node.op == "call_module" and sum(isinstance(node.attrs.get(key), str) for key in ("binding", "module")) != 1:
            raise _Violation("bounded_work", "`call_module` needs exactly one of the str attrs `binding` and `module`")
        if node.op == "call_torch" and any(not 0 <= k < len(node.inputs) for k in refs([node.attrs["args"], node.attrs["kwargs"]])):
            raise _Violation("bounded_work", "A call refers to an input it does not have")
        self._attr_values(node)

    def _attr_values(self, node: IRNode) -> None:
        attrs = node.attrs
        if node.op == "index_tokens" and (attrs["token"] not in _TOKEN_SELECTORS or refs(attrs["rest"])):
            raise _Violation("request_isolation", f"Token index {attrs['token']!r}: only 0, -1, :1, -1: and : are batch-safe")
        if node.op == "segment_reduce" and attrs["reduce"] not in SEGMENT:
            raise _Violation("allowlist", f"Unknown segment reduction `{attrs['reduce']}`")
        if node.op == "select_flag" and attrs["which"] not in _FLAG_ROWS:
            raise _Violation("allowlist", f"Unknown flag row `{attrs['which']}`")
        if node.op == "getitem_tuple" and attrs["index"] not in (0, 1):
            raise _Violation("bounded_work", f"A (values, indices) pair has no item {attrs['index']}")

    def _allowlist(self, node: IRNode) -> None:
        if node.op == "call_torch" and not allowed(node.attrs["fn"]):
            raise _Violation("allowlist", f"`{node.attrs['fn']}` is not an allowlisted op")
        if node.op == "call_module":
            self._module_call(node.attrs)
        if node.op in ("read_site", "write_site", "skip_site"):
            self._site(node, site_of(node))

    def _module_call(self, attrs: dict) -> None:
        if "binding" in attrs:
            if attrs["binding"] not in self.modules:
                raise _Violation("allowlist", f"`{attrs['binding']}` is not a declared ModuleHandle binding")
            return
        if self.schema is None or attrs["module"] not in self.schema.tokenwise_modules:
            raise _Violation("allowlist", f"Module `{attrs['module']}` is not declared token-wise in the model schema")

    def _site(self, node: IRNode, site: SiteRef) -> None:
        root = site.module_path == ""
        if (root and site.port not in _ROOT_PORTS) or (not root and site.port not in _TOKEN_PORTS):
            raise _Violation("allowlist", f"Port `{site.port}` of `{site.module_path or 'model'}` does not exist")
        if site.port == "kernel" and node.op != "read_site":
            raise _Violation("allowlist", "Kernel sites are read-only")
        if (node.op == "skip_site") != (site.port == "skip"):
            raise _Violation("allowlist", f"`{node.op}` on port `{site.port}`")
        if self.schema is None or root:
            return
        if _layer_index(self.schema, site.module_path) is None:
            raise _Violation("allowlist", f"`{site.module_path}` is not a module of the model schema")
        if site.port == "kernel" and site.kernel_site not in self.schema.kernel_sites.get(site.module_path, ()):
            raise _Violation("allowlist", f"`{site.module_path}` has no kernel site `{site.kernel_site}`")

    def _kind(self, node: IRNode) -> ValueKind:
        inputs = [self.kinds[i] for i in node.inputs]
        expected = self._expected(node, inputs)
        if node.out_kind != expected:
            raise _Violation("kind_soundness", f"`{node.op}` is marked {node.out_kind.value}, its inputs make it {expected.value}")
        return expected

    def _expected(self, node: IRNode, inputs: list[ValueKind]) -> ValueKind:
        op = node.op
        if op == "binding":
            if node.attrs["name"] not in self.bindings:
                raise _Violation("allowlist", f"`{node.attrs['name']}` is not a declared tensor or scalar binding")
            return binding_kind(self.bindings[node.attrs["name"]])
        if op == "read_state":
            return REQUESTS
        if op == "const":
            return CONST
        if op == "ctx_flag":
            if node.attrs["flag"] not in CTX_FLAGS:
                raise _Violation("kind_soundness", f"Unknown context flag `{node.attrs['flag']}`")
            return ctx_kind(node.attrs["flag"], self.phase)
        if op == "read_site":
            return REQUESTS if site_of(node).port in _ROOT_PORTS else TOKENS
        if op == "read_grad":
            return self._kept(node.attrs["name"])[0]
        if op in ("select_flag", "index_tokens", "segment_reduce"):
            if inputs[0] is not TOKENS:
                raise _Violation("kind_soundness", f"`{op}` selects or reduces token rows; its input is {inputs[0].value}")
            if op == "select_flag" and self.phase != "prefill":
                raise _Violation("kind_soundness", f"`{node.attrs['which']}` has no row outside prefill")
            return TOKENS if op == "index_tokens" and node.attrs["token"] == ":" else REQUESTS
        if op == "call_torch":
            return max(inputs, key=_RANK.__getitem__, default=CONST)
        self._effect_kind(node, inputs[0])
        if len(inputs) == 2:
            self._mask_kind(node, inputs[0], inputs[1])
        return inputs[0]

    def _mask_kind(self, node: IRNode, kind: ValueKind, mask: ValueKind) -> None:
        if mask not in (TOKENS, REQUESTS):
            raise _Violation("kind_soundness", f"A `{node.op}` mask is per-token or per-request, got {mask.value}")
        if mask is TOKENS and kind is not TOKENS:
            raise _Violation("kind_soundness", f"A per-token mask on a {kind.value} `{node.op}` value; use a per-request mask")

    def _effect_kind(self, node: IRNode, kind: ValueKind) -> None:
        if node.op == "stop_if" and kind is not REQUESTS:
            raise _Violation("kind_soundness", f"stop_if takes one bool per request, got {kind.value}")
        if node.op in ("write_site", "skip_site") and site_of(node).port in _TOKEN_PORTS and kind is not TOKENS:
            raise _Violation("kind_soundness", f"A token site takes a per-token value, got {kind.value}")
        if node.op == "backward_root" and kind is not REQUESTS:
            raise _Violation("kind_soundness", f"A backward root is one value per request, got {kind.value}")
        if node.op == "write_grad" and kind is not self._kept(node.attrs["name"])[0]:
            raise _Violation("kind_soundness", "A gradient write must have the kept value's kind")

    def _isolation(self, node: IRNode, kind: ValueKind) -> None:
        if node.op in ("write_state",) and kind is TOKENS:
            raise _Violation("request_isolation", f"Per-token value written to per-request state `{node.attrs['name']}`")
        if node.op == "write_site" and site_of(node).port in _ROOT_PORTS and kind is TOKENS:
            raise _Violation("request_isolation", f"Per-token value written to the per-request `{site_of(node).port}` slot")
        if node.op == "call_torch" and kind is TOKENS and _mixes_rows(node, [self.kinds[i] for i in node.inputs]):
            raise _Violation("request_isolation", f"`{node.attrs['fn']}` mixes token rows, which belong to different requests")

    def _state(self, node: IRNode) -> None:
        if node.op in ("read_state", "write_state") and node.attrs["name"] not in self.states:
            raise _Violation("state_backward_safety", f"State `{node.attrs['name']}` is not declared")
        backward = self.phase == "backward"
        if node.op in ("read_grad", "write_grad") and not backward:
            raise _Violation("state_backward_safety", f"`{node.op}` outside the backward phase")
        if node.op in ("keep_for_backward", "backward_root") and backward:
            raise _Violation("state_backward_safety", f"`{node.op}` inside the backward phase")
        if node.op == "write_grad" and self.graph.backward_mode != "standard_dx":
            raise _Violation("state_backward_safety", "Gradient writes run only in standard_dx mode")
        if node.op == "keep_for_backward":
            name = node.attrs["name"]
            if any(n.op == "keep_for_backward" and n.attrs["name"] == name for n in self.graph.nodes[: node.id]):
                raise _Violation("state_backward_safety", f"`{name}` is kept twice in one phase")
            self.kept.setdefault(name, (self.kinds[node.inputs[0]], self.ranks[node.inputs[0]]))

    def _kept(self, name: str) -> tuple:
        if name not in self.kept:
            raise _Violation("state_backward_safety", f"`{name}` was not kept with keep_for_backward")
        return self.kept[name]

    def _order(self, node: IRNode) -> None:
        own = self._site_rank(node) if node.op in ("read_site", "write_site", "skip_site") else None
        self.ranks.append(max([self.ranks[i] for i in node.inputs] + ([own] if own else []), default=()))
        if node.op in ("read_grad", "write_grad"):
            own = self._kept(node.attrs["name"])[1]
            if self.last_site is not None and own > self.last_site:
                raise _Violation("site_order", f"Gradient of `{node.attrs['name']}` read after a later-forward gradient")
        elif own is not None and self.last_site is not None and own < self.last_site:
            raise _Violation("site_order", f"`{site_of(node).module_path}` runs before a site already touched")
        if own is not None:
            self.last_site = own

    def _site_rank(self, node: IRNode) -> tuple:
        site = site_of(node)
        depth = len(self.schema.layer_order) if self.schema is not None else 0
        if site.port in _ROOT_PORTS:
            return (depth + 1, _ROOT_PORTS.index(site.port))
        if self.schema is None:
            return (0, 0)
        layer = _layer_index(self.schema, site.module_path)
        inner = site.module_path != self.schema.layer_order[layer] or site.port == "kernel"
        return (layer + 1, 1 if inner else 0 if site.port == "input" else 2)

    def _causality(self, node: IRNode) -> None:
        if self.phase != "prefill" or not _later(node, self.graph.nodes, self.future):
            return
        self.future.add(node.id)
        if node.op in ("write_site", "skip_site") and site_of(node).port in _TOKEN_PORTS:
            raise _Violation(
                "causality",
                "A value computed from later prompt tokens is written to every token; gate it with "
                "torch.where(ctx.is_last_prompt, value, other), where is_last_prompt is positions == prompt_len - 1",
            )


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
        if not less.attrs["kwargs"] and len(args) == 2 and _is_flag(_input(nodes, less, args[0]), "prompt_len") and type(args[1]) is int and args[1] == 1:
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


def later_token_nodes(nodes: tuple[IRNode, ...]) -> frozenset[int]:
    """Prefill nodes whose value at some row depends on prompt tokens after that row.

    A segment reduction over the prompt and a last-token selection start the
    set; it flows to every consumer except through
    ``torch.where(ctx.is_last_prompt, value, other)``, which is causal at
    every row as long as ``other`` is. In a chunked prefill these values are
    complete only in the chunk holding the last prompt token.
    """
    late: set[int] = set()
    for node in nodes:
        if _later(node, nodes, late):
            late.add(node.id)
    return frozenset(late)


def _layer_index(schema: ModelSchema, path: str) -> int | None:
    best = None
    for index, entry in enumerate(schema.layer_order):
        if (path == entry or path.startswith(entry + ".")) and (best is None or len(entry) > len(schema.layer_order[best])):
            best = index
    return best


def _mixes_rows(node: IRNode, kinds: list[ValueKind]) -> bool:
    name, args, kwargs = base_name(node.attrs["fn"]), node.attrs["args"], node.attrs["kwargs"]

    def tokens(item: Any) -> bool:
        return isinstance(item, dict) and "$in" in item and kinds[item["$in"]] is TOKENS

    if name == "__getitem__":
        return True  # tokens indexing is index_tokens; a per-token key gathers across requests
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
