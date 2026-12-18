"""The program DSL: a class of phase methods, traced symbolically into a ProgramIR.

A program is a class decorated with ``@program``. Its annotations declare
per-request bindings, its ``State`` attributes declare per-request state, and
its methods decorated with ``@prefill``/``@decode``/``@step``/``@backward``
are the phase bodies. A phase method takes ``self`` and any of ``model``,
``ctx``, ``state`` and ``grads`` by name::

    @program
    class Steer:
        vec: Tensor[("d",), "float32"]

        @step
        def body(self, model, ctx):
            h = model.layers[self.layer].output
            model.layers[self.layer].output = h + self.vec

    compiled = Steer(layer=3).trace(schema=schema)

Keyword arguments of the call (``layer=3``) are compile-time constants read
as attributes of ``self``; bindings are read as ``self.<name>``.

A single-phase program can be a plain function instead, decorated with
``@step_program``, ``@prefill_program`` or ``@decode_program``.
"""

from __future__ import annotations

import inspect
from typing import Any, Callable, Iterable

import msgspec

from .ir import ProgramIR


class TensorSpec(msgspec.Struct, frozen=True):
    """The annotation ``Tensor[shape, dtype]``, or ``TokenTensor[row_shape, dtype]`` with ``per_token``."""

    shape: tuple[int | str, ...] = ()
    dtype: str | None = None
    per_token: bool = False


class ScalarSpec(msgspec.Struct, frozen=True):
    """The annotation ``Scalar[dtype]``, or ``Scalar[dtype, low, high]`` for a value in ``[low, high)``."""

    dtype: str | None = None
    bounds: tuple[int | str, int | str] | None = None


class ModuleSpec(msgspec.Struct, frozen=True):
    """The annotation ``ModuleHandle[mode]``."""

    mode: str = "tokenwise"


class Tensor:
    """Binding annotation for a per-request tensor: ``Tensor`` or ``Tensor[("d",), "float32"]``."""

    def __class_getitem__(cls, item: Any) -> TensorSpec:
        shape, dtype = item if isinstance(item, tuple) and len(item) == 2 and isinstance(item[1], str) else (item, None)
        return TensorSpec(shape=tuple(shape) if isinstance(shape, (tuple, list)) else (shape,), dtype=dtype)


class TokenTensor:
    """Binding annotation for one row per prompt token: ``TokenTensor[("d",), "float32"]`` is ``[T_i, d]`` for a ``T_i``-token request.

    The program sees it as a per-token value (like a site read): row ``t`` is
    the request's token at absolute position ``t``, so a chunk sees only its
    own rows.
    """

    def __class_getitem__(cls, item: Any) -> TensorSpec:
        spec = Tensor[item]
        return TensorSpec(shape=spec.shape, dtype=spec.dtype, per_token=True)


class Scalar:
    """Binding annotation for a per-request scalar: ``Scalar``, ``Scalar["float32"]``, or ``Scalar["int64", 0, "vocab"]``.

    The bounded form admits only values in ``[low, high)``; a bound may name a
    dim of the model schema. ``validate_request_bindings`` refuses a request
    whose value is outside them before it joins a batch.
    """

    def __class_getitem__(cls, item: str | tuple) -> ScalarSpec:
        if isinstance(item, str):
            return ScalarSpec(dtype=item)
        dtype, low, high = item
        return ScalarSpec(dtype=dtype, bounds=(low, high))


class ModuleHandle:
    """Binding annotation for a module the request supplies: ``ModuleHandle["tokenwise"]`` or ``["span"]``."""

    def __class_getitem__(cls, mode: str) -> ModuleSpec:
        if mode not in ("tokenwise", "span"):
            raise ValueError(f"ModuleHandle mode must be 'tokenwise' or 'span', got {mode!r}")
        return ModuleSpec(mode=mode)


class State(msgspec.Struct, frozen=True):
    """Per-request state declared as a class attribute; named by the attribute unless ``name`` is set."""

    shape: tuple[int, ...] = ()
    dtype: str = "float32"
    init: float | int | bool = 0
    name: str = ""


class ModelSchema(msgspec.Struct, frozen=True):
    """What the verifier knows about the model: forward order, token-wise modules, kernel sites, and shapes.

    With ``dims`` or ``site_shapes`` set, the verifier also checks shapes and
    constant indices (rule ``shape_bounds``). ``dims`` names sizes
    (``{"d": 4096, "vocab": 128256, "heads": 32}``) that binding shapes, site
    shapes and scalar bounds refer to. ``site_shapes`` maps a site name to its
    per-token row shape: ``"<module>.output"``, ``"<module>.input"``,
    ``"<module>.kernel.<site>"``; keys are ``fnmatch`` patterns, first match
    wins (``"decoder_blocks.*.output": ("d",)``). ``logits`` defaults to
    ``("vocab",)`` and ``samples`` to ``()``. A phase that reads a site, a
    binding or a module call with no resolvable shape is not shape-checked.
    """

    layer_order: tuple[str, ...]
    tokenwise_modules: frozenset[str] = frozenset()
    kernel_sites: dict[str, tuple[str, ...]] = msgspec.field(default_factory=dict)
    default_num_layers: int = 32
    dims: dict[str, int] = msgspec.field(default_factory=dict)
    site_shapes: dict[str, tuple[int | str, ...]] = msgspec.field(default_factory=dict)
    activation_dtype: str = "float32"


class TraceFallback(msgspec.Struct, frozen=True):
    """Why a program cannot run as a verified batched program; it runs in the sandbox instead."""

    reason: str
    rule: str
    source_line: int


class TraceFallbackError(Exception):
    """Raised by ``trace(strict=True)`` in place of returning a TraceFallback."""

    def __init__(self, fallback: TraceFallback) -> None:
        super().__init__(f"[{fallback.rule}] line {fallback.source_line}: {fallback.reason}")
        self.fallback = fallback


class PhaseFn(msgspec.Struct, frozen=True):
    """A phase method and the phases it is traced into."""

    fn: Callable
    phases: tuple[str, ...]
    backward_mode: str | None = None
    step_window: tuple[int, int | None] | None = None
    step_indices: tuple[int, ...] | None = None


def prefill(fn: Callable) -> PhaseFn:
    """Trace ``fn`` as the prefill phase."""
    return PhaseFn(fn=fn, phases=("prefill",))


def _steps(steps: slice | Iterable[int] | None) -> dict[str, Any]:
    if steps is None:
        return {}
    if isinstance(steps, slice):
        start = 0 if steps.start is None else steps.start
        if steps.step not in (None, 1) or start < 0 or (steps.stop is not None and steps.stop < start):
            raise ValueError(f"steps={steps!r}: a window is slice(start, stop) with 0 <= start <= stop")
        return {"step_window": (start, steps.stop)}
    indices = tuple(sorted(set(steps)))
    if any(type(index) is not int or index < 0 for index in indices):
        raise ValueError(f"steps={steps!r}: decode steps are non-negative ints")
    return {"step_indices": indices}


def decode(fn: Callable | None = None, *, steps: slice | Iterable[int] | None = None) -> Any:
    """Trace ``fn`` as the decode phase; ``@decode(steps=slice(0, 10))`` or ``steps=(0, 2, 4)`` runs it on those steps only."""
    window = _steps(steps)
    if fn is None:
        return lambda inner: PhaseFn(fn=inner, phases=("decode",), **window)
    return PhaseFn(fn=fn, phases=("decode",), **window)


def step(fn: Callable) -> PhaseFn:
    """Trace ``fn`` into both the prefill and the decode phase."""
    return PhaseFn(fn=fn, phases=("prefill", "decode"))


_BACKWARD_MODES = ("standard_dx", "batched_vjp", "linearized_dx")


def backward(*, mode: str = "standard_dx") -> Callable[[Callable], PhaseFn]:
    """Trace the decorated function as the backward phase, run after the forward with ``mode``."""
    if mode not in _BACKWARD_MODES:
        raise ValueError(f"backward mode must be one of {_BACKWARD_MODES}, got {mode!r}")
    return lambda fn: PhaseFn(fn=fn, phases=("backward",), backward_mode=mode)


class CompiledProgram(msgspec.Struct, frozen=True):
    """A traced, verified program and the execution contract derived from it."""

    ir: ProgramIR
    contract: Any  # policy.ExecutionContract


class ProgramTemplate:
    """A decorated program class; call it with compile-time kwargs to bind them."""

    def __init__(self, cls: type) -> None:
        self.cls = cls
        self.name = cls.__name__
        self.bindings = dict(inspect.get_annotations(cls, eval_str=True))
        self.states = {key: value for key, value in vars(cls).items() if isinstance(value, State)}
        self.phase_fns = {key: value for key, value in vars(cls).items() if isinstance(value, PhaseFn)}

    def __call__(self, **static: Any) -> BoundProgram:
        return BoundProgram(template=self, static=static)


class BoundProgram:
    """A program with its compile-time kwargs bound, ready to trace."""

    def __init__(self, *, template: ProgramTemplate, static: dict[str, Any]) -> None:
        self.template = template
        self.static = static

    def trace(
        self, *, schema: ModelSchema | None = None, strict: bool = False, rewrite: Callable[[ProgramIR], ProgramIR] | None = None
    ) -> CompiledProgram | TraceFallback:
        """Trace, verify and classify; a refusal is a TraceFallback (raised as TraceFallbackError if ``strict``).

        ``rewrite`` maps the traced IR before it is verified (an engine renames alias module paths to its own).
        """
        from .trace import compile_program  # trace imports this module

        return compile_program(self, schema=schema, strict=strict, rewrite=rewrite)


def program(cls: type) -> ProgramTemplate:
    """Declare a program class (see the module docstring)."""
    return ProgramTemplate(cls)


_INJECTED = ("model", "ctx", "state", "grads")


def _flat(fn: Callable, phases: tuple[str, ...], **window: Any) -> ProgramTemplate:
    params = inspect.signature(fn).parameters
    annotations = inspect.get_annotations(fn, eval_str=True)
    # Positional parameters other than model/ctx/state/grads are bindings; keyword-only ones are compile-time kwargs.
    bindings = {
        name: annotations[name]
        for name, param in params.items()
        if name not in _INJECTED and param.kind is not param.KEYWORD_ONLY and name in annotations
    }

    def body(self: Any, **available: Any) -> None:
        fn(**available, **vars(self))

    body.__signature__ = inspect.Signature(
        [inspect.Parameter(name, inspect.Parameter.POSITIONAL_OR_KEYWORD) for name in ("self", *(n for n in params if n in _INJECTED))]
    )
    namespace = {"__annotations__": bindings, "__doc__": fn.__doc__, "body": PhaseFn(fn=body, phases=phases, **window)}
    return ProgramTemplate(type(fn.__name__, (), namespace))


def step_program(fn: Callable) -> ProgramTemplate:
    """A single-phase program from a function, traced into both prefill and decode.

    The function takes ``model`` (and ``ctx``/``state``) by name, its bindings
    as annotated positional parameters, and its compile-time kwargs as
    keyword-only parameters::

        @step_program
        def steer(model, direction: Tensor[("d",), "bf16"], alpha: Scalar["fp32"], *, layer: int = 0):
            h = model.decoder_blocks[layer].output
            model.decoder_blocks[layer].output = h + alpha * direction

        compiled = steer(layer=2).trace(schema=schema)

    A default on a binding parameter is not used: every request supplies its bindings.
    """
    return _flat(fn, ("prefill", "decode"))


def prefill_program(fn: Callable) -> ProgramTemplate:
    """A single-phase program from a function, traced as the prefill phase (see ``step_program``)."""
    return _flat(fn, ("prefill",))


def decode_program(fn: Callable | None = None, *, steps: slice | Iterable[int] | None = None) -> Any:
    """A single-phase program from a function, traced as the decode phase; ``steps`` as in ``@decode(steps=...)``."""
    window = _steps(steps)
    if fn is None:
        return lambda inner: _flat(inner, ("decode",), **window)
    return _flat(fn, ("decode",), **window)


# The tracer recording the phase being traced; intrinsics append to it.
_ACTIVE: list = []


def _tracer() -> Any:
    if not _ACTIVE:
        raise RuntimeError("save/export/keep_for_backward/backward_root/stop_if are only valid inside a traced phase")
    return _ACTIVE[-1]


def save(name: str, value: Any, *, where: Any = None) -> None:
    """Return ``value`` to the user under ``name`` (one entry per request, per step).

    ``where`` (a per-request or per-token bool) keeps only the flagged
    requests, or the flagged rows of a per-token value; a request with
    nothing flagged gets no entry for that step.
    """
    _tracer().effect("save", name, value, where=where)


def export(name: str, value: Any, *, where: Any = None) -> None:
    """Send ``value`` to the export sink under ``name``; ``where`` as in ``save``."""
    _tracer().effect("export", name, value, where=where)


def stop_if(cond: Any) -> None:
    """End generation for each request whose per-request bool ``cond`` is true after this step."""
    _tracer().stop_if(cond)


def keep_for_backward(name: str, value: Any) -> None:
    """Keep ``value`` so the backward phase can read and write its gradient as ``grads[name]``."""
    _tracer().effect("keep_for_backward", name, value)


def backward_root(name: str, value: Any) -> None:
    """Mark a per-request value the backward phase differentiates."""
    _tracer().effect("backward_root", name, value)
