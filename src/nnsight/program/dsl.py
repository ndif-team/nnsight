"""The program DSL: interpretability code written once, traced into a ProgramIR.

A ``with model.trace(...)`` block is arbitrary Python, so a server has to run
it as Python. A *program* is the restricted form of the same idea: a class (or
a function) whose phase bodies read and write the model's sites with ordinary
tensor code, but which is traced symbolically, once, into a
[`ProgramIR`][nnsight.program.ir.ProgramIR] that a server can verify and run
without executing any of your code.

A program class is decorated with ``@program``. Its annotations declare the
values each request supplies (*bindings*), its ``State`` attributes declare
per-request state, and its methods decorated with ``@prefill`` / ``@decode`` /
``@step`` / ``@backward(mode=...)`` are the phase bodies. A phase method takes
``self`` and any of ``model``, ``ctx``, ``state`` and ``grads`` by name:

.. code-block:: python

    @program
    class Steer:
        vec: Tensor[("d_model",), "float32"]

        @step
        def body(self, model, ctx):
            h = model.transformer.h[self.layer].output
            model.transformer.h[self.layer].output = h + self.vec
            save("last", h[-1])

    out = model.run_program(Steer, "Hello", params={"layer": 3}, bindings={"vec": v})

Keyword arguments of the program (``layer=3``) are compile-time constants read
as attributes of ``self``; bindings are read as ``self.<name>``. A
single-phase program can be a plain function instead, decorated with
``@step_program``, ``@prefill_program`` or ``@decode_program(steps=...)``.

Inside a phase a value stands for *one request's* tensor: a site read is that
request's ``[T, ...]`` token rows, ``h[-1]`` its last token. A Python branch on
a traced value has no single answer for a batch, so it raises
[`TraceFallbackError`][nnsight.program.dsl.TraceFallbackError] at trace time; a
refused IR raises [`VerificationError`][nnsight.program.dsl.VerificationError].

[`build_schema`][nnsight.program.dsl.build_schema] describes a model to the
tracer and the verifier: its module paths in forward order, the aliases a
``rename=`` adds, which modules are token-wise, and the sizes it can infer.
"""

from __future__ import annotations

import contextlib
import inspect
import threading
from typing import TYPE_CHECKING, Any, Callable, Iterable, Iterator

import msgspec
import torch

from ..intervention import aliasing
from ..intervention.source import STATE, _framework_forward, run_body

if TYPE_CHECKING:
    from ..intervention.envoy import Envoy


class TraceFallbackError(Exception):
    """A program (or an uploaded module) uses a construct that cannot be traced into IR.

    The message names the refused rule and the user source line. Run the code
    as an ordinary ``model.trace(...)`` block instead.
    """


#: A second name for [`TraceFallbackError`][nnsight.program.dsl.TraceFallbackError], which callers may import.
TraceFallback = TraceFallbackError


class VerificationError(Exception):
    """A ProgramIR or ModuleIR broke a verifier rule; the message names the rule, phase and line."""


# ---------------------------------------------------------------------------
# Binding annotations
# ---------------------------------------------------------------------------


class _TensorAnnotation(msgspec.Struct, frozen=True):
    shape: tuple[int | str, ...] = ()
    dtype: str | None = None
    per_token: bool = False


class _ScalarAnnotation(msgspec.Struct, frozen=True):
    dtype: str | None = None
    bounds: tuple[int | str, int | str] | None = None


class _ModuleAnnotation(msgspec.Struct, frozen=True):
    mode: str = "tokenwise"


class Tensor:
    """Binding annotation for a per-request tensor: ``Tensor`` or ``Tensor[("d_model",), "float32"]``.

    A shape entry is an int or a name from the model schema's ``dims``.
    """

    def __class_getitem__(cls, item: Any) -> _TensorAnnotation:
        typed = isinstance(item, tuple) and len(item) == 2 and isinstance(item[1], str)
        shape, dtype = item if typed else (item, None)
        return _TensorAnnotation(shape=tuple(shape) if isinstance(shape, (tuple, list)) else (shape,), dtype=dtype)


class TokenTensor:
    """Binding annotation for one row per prompt token: ``TokenTensor[("d_model",), "float32"]``.

    The program reads it as a per-token value, like a site read: row ``t`` is
    the request's prompt token ``t``.
    """

    def __class_getitem__(cls, item: Any) -> _TensorAnnotation:
        spec = Tensor[item]
        return _TensorAnnotation(shape=spec.shape, dtype=spec.dtype, per_token=True)


class Scalar:
    """Binding annotation for a per-request scalar: ``Scalar``, ``Scalar["float32"]``, ``Scalar["int64", 0, "vocab_size"]``.

    The bounded form admits only values in ``[low, high)``; a bound may name a
    dim of the model schema.
    """

    def __class_getitem__(cls, item: str | tuple) -> _ScalarAnnotation:
        if isinstance(item, str):
            return _ScalarAnnotation(dtype=item)
        dtype, low, high = item
        return _ScalarAnnotation(dtype=dtype, bounds=(low, high))


class ModuleHandle:
    """Binding annotation for a module the request supplies: ``ModuleHandle["tokenwise"]`` or ``["span"]``.

    The module is a submodule of the model (called in place, nothing
    uploaded) or any other ``torch.nn.Module`` (traced into a
    [`ModuleIR`][nnsight.program.ir.ModuleIR] and uploaded with its weights).
    """

    def __class_getitem__(cls, mode: str) -> _ModuleAnnotation:
        if mode not in ("tokenwise", "span"):
            raise ValueError(f"ModuleHandle mode must be 'tokenwise' or 'span', got {mode!r}")
        return _ModuleAnnotation(mode=mode)


class State(msgspec.Struct, frozen=True):
    """Per-request state declared as a class attribute; named by the attribute unless ``name`` is set."""

    shape: tuple[int, ...] = ()
    dtype: str = "float32"
    init: float | int | bool = 0
    name: str = ""


# ---------------------------------------------------------------------------
# Phases and programs
# ---------------------------------------------------------------------------


class PhaseFn(msgspec.Struct, frozen=True):
    """A phase method and the phases it is traced into."""

    fn: Any
    phases: tuple[str, ...]
    backward_mode: str | None = None
    step_window: tuple[int, int | None] | None = None
    step_indices: tuple[int, ...] | None = None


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


def prefill(fn: Callable) -> PhaseFn:
    """Trace ``fn`` as the prefill phase (one forward over each whole prompt)."""
    return PhaseFn(fn=fn, phases=("prefill",))


def decode(fn: Callable | None = None, *, steps: slice | Iterable[int] | None = None) -> Any:
    """Trace ``fn`` as the decode phase; ``steps=slice(0, 4)`` or ``steps=(0, 2)`` limits it to those steps."""
    window = _steps(steps)
    if fn is None:
        return lambda inner: PhaseFn(fn=inner, phases=("decode",), **window)
    return PhaseFn(fn=fn, phases=("decode",), **window)


def step(fn: Callable) -> PhaseFn:
    """Trace ``fn`` into both the prefill and the decode phase."""
    return PhaseFn(fn=fn, phases=("prefill", "decode"))


_BACKWARD_MODES = ("standard_dx", "batched_vjp", "linearized_dx")


def backward(*, mode: str = "standard_dx") -> Callable[[Callable], PhaseFn]:
    """Trace the decorated function as the backward phase, run after the forward with ``mode``.

    ``standard_dx`` reads (and may replace) each kept value's gradient as
    autograd reaches it; ``batched_vjp`` reads one gradient per component of
    the root; ``linearized_dx`` runs the forward with normalization scales and
    softmax weights treated as constants.
    """
    if mode not in _BACKWARD_MODES:
        raise ValueError(f"backward mode must be one of {_BACKWARD_MODES}, got {mode!r}")
    return lambda fn: PhaseFn(fn=fn, phases=("backward",), backward_mode=mode)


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

    def __repr__(self) -> str:
        return f"<program {self.name}>"


class BoundProgram:
    """A program with its compile-time kwargs bound, ready to trace."""

    def __init__(self, *, template: ProgramTemplate, static: dict[str, Any]) -> None:
        self.template = template
        self.static = static

    def __repr__(self) -> str:
        return f"<program {self.template.name}({self.static})>"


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
    defaults = {name: param.default for name, param in params.items() if param.kind is param.KEYWORD_ONLY}

    def body(self: Any, **available: Any) -> None:
        static = {name: value for name, value in defaults.items() if value is not inspect.Parameter.empty}
        fn(**available, **{**static, **vars(self)})

    body.__signature__ = inspect.Signature(
        [
            inspect.Parameter(name, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            for name in ("self", *(name for name in params if name in _INJECTED))
        ]
    )
    namespace = {"__annotations__": bindings, "__doc__": fn.__doc__, "body": PhaseFn(fn=body, phases=phases, **window)}
    return ProgramTemplate(type(fn.__name__, (), namespace))


def step_program(fn: Callable) -> ProgramTemplate:
    """Make a single-phase program from a function, traced into both prefill and decode.

    The function takes ``model`` (and ``ctx`` / ``state``) by name, its
    bindings as annotated positional parameters, and its compile-time kwargs
    as keyword-only parameters::

        @step_program
        def steer(model, direction: Tensor[("d_model",), "float32"], *, layer: int = 0):
            h = model.transformer.h[layer].output
            model.transformer.h[layer].output = h + direction
    """
    return _flat(fn, ("prefill", "decode"))


def prefill_program(fn: Callable) -> ProgramTemplate:
    """Make a single-phase program from a function, traced as the prefill phase (see ``step_program``)."""
    return _flat(fn, ("prefill",))


def decode_program(fn: Callable | None = None, *, steps: slice | Iterable[int] | None = None) -> Any:
    """Make a single-phase program from a function, traced as the decode phase; ``steps`` as in ``decode``."""
    window = _steps(steps)
    if fn is None:
        return lambda inner: _flat(inner, ("decode",), **window)
    return _flat(fn, ("decode",), **window)


# ---------------------------------------------------------------------------
# Intrinsics: effects a phase body records
# ---------------------------------------------------------------------------

# The tracers of the phases being traced, innermost last; intrinsics record on the last.
_ACTIVE: list = []


def _tracer() -> Any:
    if not _ACTIVE:
        raise RuntimeError("save/export/keep_for_backward/backward_root/stop_if are only valid inside a traced phase")
    return _ACTIVE[-1]


def save(name: str, value: Any, *, where: Any = None) -> None:
    """Return ``value`` to the caller under ``name``, one entry per request per step.

    ``where`` (a per-request or per-token bool) keeps only the flagged
    requests, or the flagged rows of a per-token value; a request with nothing
    flagged gets no entry for that step.
    """
    _tracer().effect("save", name, value, where=where)


def export(name: str, value: Any, *, where: Any = None) -> None:
    """Send ``value`` to the export stream under ``name``; ``where`` as in ``save``."""
    _tracer().effect("export", name, value, where=where)


def stop_if(cond: Any) -> None:
    """End generation for each request whose per-request bool ``cond`` is true after this step."""
    _tracer().stop_if(cond)


def keep_for_backward(name: str, value: Any) -> None:
    """Keep ``value`` so the backward phase can read and replace its gradient as ``grads[name]``."""
    _tracer().effect("keep_for_backward", name, value)


def backward_root(name: str, value: Any) -> None:
    """Mark a per-request value the backward phase differentiates."""
    _tracer().effect("backward_root", name, value)


# ---------------------------------------------------------------------------
# What a program returns
# ---------------------------------------------------------------------------


class ProgramOutput(msgspec.Struct, frozen=True):
    """Everything one request returned.

    ``saves`` / ``exports`` map a name to one entry per step that recorded it
    (the prefill is one step). ``tokens`` holds the greedy next token after
    the prompt and one more per decode step; it is empty when the run neither
    decodes nor reads or writes ``model.logits`` / ``model.samples``, since
    the model's logits are then never taken (an encoder has none).
    ``stopped`` is whether a ``stop_if`` ended the request.
    """

    saves: dict[str, list[Any]]
    exports: dict[str, list[Any]]
    tokens: list[int] = msgspec.field(default_factory=list)
    stopped: bool = False


# ---------------------------------------------------------------------------
# Describing a model to the tracer and the verifier
# ---------------------------------------------------------------------------


class ModelSchema(msgspec.Struct, frozen=True):
    """What the tracer and verifier know about a model.

    ``module_paths`` lists every module path in registration (pre-)order, the
    root excluded; a module's forward encloses its descendants', which is how
    the verifier orders sites. ``aliases`` maps each ``rename=`` spelling to
    its canonical path. ``dims`` names sizes (``"d_model"``, ``"vocab_size"``)
    that binding shapes and scalar bounds may refer to. ``site_shapes`` maps a
    site (``"transformer.h.0.output"``) to its per-token row shape, and
    ``site_dtypes`` to its dtype, where the schema could infer them;
    ``site_shapes["logits"]`` is one request's ``model.logits`` row.
    """

    module_paths: tuple[str, ...]
    aliases: dict[str, str] = msgspec.field(default_factory=dict)
    tokenwise_modules: frozenset[str] = frozenset()
    dims: dict[str, int] = msgspec.field(default_factory=dict)
    site_shapes: dict[str, tuple[int | str, ...]] = msgspec.field(default_factory=dict)
    site_dtypes: dict[str, str] = msgspec.field(default_factory=dict)
    activation_dtype: str = "float32"

    def canonical(self, path: str) -> str:
        """Map a (possibly aliased) module path to the path the model registers it under."""
        return self.aliases.get(path, path)


_TOKENWISE_TYPES = (torch.nn.Linear, torch.nn.LayerNorm, torch.nn.RMSNorm)
_TOKENWISE_SUFFIXES = ("RMSNorm", "LayerNorm", "Linear")
# Config attribute -> the dim names it fills, first present attribute wins per name.
_CONFIG_DIMS = (
    ("hidden_size", ("d_model", "hidden_size")),
    ("n_embd", ("d_model", "hidden_size")),
    ("d_model", ("d_model", "hidden_size")),  # T5, BART
    ("vocab_size", ("vocab_size", "V")),
    ("num_hidden_layers", ("num_layers",)),
    ("n_layer", ("num_layers",)),
    ("num_layers", ("num_layers",)),  # T5, BART
)
_PROBE_TOKENS = 3  # sequence length of the meta forward that infers site shapes

#: Held while a program run arms a model's interleaver or a schema probe installs recorders in
#: shared modules' ``__dict__``, so two threads never route into each other. Re-entrant: a run
#: may build the schema it needs. One lock for every model in the process.
_FORWARD_LOCK = threading.RLock()


class _PassThroughHook:
    """Stands in for accelerate's ``_hf_hook`` during the meta probe: inputs and outputs stay on ``meta``.

    accelerate's hooked ``forward`` looks ``module._hf_hook`` up on every call,
    so swapping this in stops its ``AlignDevicesHook`` from moving the probe's
    meta tensors to a GPU (which raises) without touching ``forward`` itself.
    """

    no_grad = False

    def __repr__(self) -> str:
        return "<_PassThroughHook>"

    def pre_forward(self, module: torch.nn.Module, *args: Any, **kwargs: Any) -> tuple[tuple, dict]:
        return args, kwargs

    def post_forward(self, module: torch.nn.Module, output: Any) -> Any:
        return output


def _is_tokenwise(module: torch.nn.Module) -> bool:
    return isinstance(module, _TOKENWISE_TYPES) or type(module).__name__.endswith(_TOKENWISE_SUFFIXES)


def _config_dims(module: torch.nn.Module) -> dict[str, int]:
    # A model without a config (a plain nn.Module) names no dims.
    config = getattr(module, "config", None)
    dims: dict[str, int] = {}
    for attribute, names in _CONFIG_DIMS:
        value = getattr(config, attribute, None) if config is not None else None
        if type(value) is int:
            for name in names:
                dims.setdefault(name, value)
    return dims


def _primary(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value
    if isinstance(value, (tuple, list)) and value:
        return _primary(value[0])
    return None


def _make_recorder(*, path: str, prior: Callable, shapes: dict, dtypes: dict) -> Callable:
    def record(name: str, value: Any) -> None:
        tensor = _primary(value)
        if tensor is not None and tensor.dim() >= 2 and tuple(tensor.shape[:2]) == (1, _PROBE_TOKENS):
            shapes[f"{path}.{name}"] = tuple(tensor.shape[2:])
            dtypes[f"{path}.{name}"] = str(tensor.dtype).removeprefix("torch.")

    def forward(*args: Any, **kwargs: Any) -> Any:
        record("input", args[0] if args else next(iter(kwargs.values()), None))
        out = prior(*args, **kwargs)
        record("output", out)
        return out

    return forward


@contextlib.contextmanager
def _wrapped_forwards(modules: dict[str, torch.nn.Module], make: Callable[[str, Callable], Callable]) -> Iterator[None]:
    """Install ``make(path, prior_forward)`` as each module's ``forward`` inside the block.

    The wrapper goes in the instance ``__dict__``, over whatever ``forward``
    resolves to now (nnsight's controller, usually), the way nnsight
    instruments modules: no forward hooks, so a module keeps PyTorch's fast
    path. The prior ``__dict__`` state is put back on exit, in reverse, so a
    module reached by two paths unwinds to what it held before. Callers hold
    ``_FORWARD_LOCK``: the modules are shared.
    """
    installed: list[tuple[torch.nn.Module, bool, Any]] = []
    try:
        for path, module in modules.items():
            installed.append((module, "forward" in module.__dict__, module.__dict__.get("forward")))
            module.__dict__["forward"] = make(path, module.forward)
        yield
    finally:
        for module, had, prior in reversed(installed):
            if had:
                module.__dict__["forward"] = prior
            else:
                del module.__dict__["forward"]


def _probe_sites(module: torch.nn.Module) -> tuple[dict[str, tuple[int, ...]], dict[str, str]]:
    """Run one ``[1, 3]``-token forward on meta copies of the weights; record each module's row shapes.

    Works the same on a meta (``dispatch=False``) and a live model: the
    weights are swapped for meta tensors with ``torch.func.functional_call``,
    so nothing is computed or allocated. A model dispatched over devices with
    ``device_map`` carries accelerate hooks that would move the meta inputs to
    a GPU; they pass through while the probe runs. On a tensor-parallel model
    the meta weights take the whole shapes and each module runs its body
    without the TP wrapper, so the probe makes no collective and every rank
    records what one device would. The root's output gives the
    ``"logits"`` row: ``[V]`` from ``[1, 3, V]``, or ``[C]`` from a
    classifier's ``[1, C]``. A forward that cannot run on meta (a
    data-dependent branch, an input that is not token ids) leaves the shapes
    unknown, and the verifier then skips the phases that read those sites.
    """
    shapes: dict[str, tuple[int, ...]] = {}
    dtypes: dict[str, str] = {}
    # `empty`, not `empty_like`: a tensor-parallel weight is a DTensor, whose `.shape` is
    # already the whole one but whose `empty_like` dispatches through its mesh.
    meta = {
        name: torch.empty(t.shape, dtype=t.dtype, device="meta")
        for name, t in (*module.named_parameters(), *module.named_buffers())
    }
    submodules = {path: sub for path, sub in module.named_modules() if path}
    hooked = [sub for sub in module.modules() if "_hf_hook" in sub.__dict__]

    def make(path: str, prior: Callable) -> Callable:
        sub = submodules[path]
        state = sub.__dict__.get(STATE)
        if state is not None and _framework_forward(sub):
            # A framework's wrapper sits around the controller (transformers' TP style,
            # whose transforms are collectives) or is re-applied by it (accelerate). The
            # probe runs the body on meta weights of the whole shapes, so it runs the body
            # alone, as one unsharded device would: no collectives, and the same shapes on
            # every rank as on a single device.
            def prior(*args: Any, **kwargs: Any) -> Any:
                return run_body(state, sub, args, kwargs)

        return _make_recorder(path=path, prior=prior, shapes=shapes, dtypes=dtypes)

    ids = torch.zeros(1, _PROBE_TOKENS, dtype=torch.long, device="meta")
    with _FORWARD_LOCK:
        hooks = [sub.__dict__["_hf_hook"] for sub in hooked]
        try:
            for sub in hooked:
                sub.__dict__["_hf_hook"] = _PassThroughHook()
            with _wrapped_forwards(submodules, make), torch.no_grad():
                out = torch.func.functional_call(module, meta, (ids,))
            _record_root(out, shapes)
        except Exception:  # noqa: BLE001 -- an unprobeable forward leaves shapes unknown (see docstring)
            pass
        finally:
            for sub, hook in zip(hooked, hooks):
                sub.__dict__["_hf_hook"] = hook
    return shapes, dtypes


def _record_root(out: Any, shapes: dict) -> None:
    logits = out["logits"] if isinstance(out, dict) and "logits" in out else _primary(out)
    if not isinstance(logits, torch.Tensor):
        return
    if logits.dim() == 3 and tuple(logits.shape[:2]) == (1, _PROBE_TOKENS):
        shapes["logits"] = tuple(logits.shape[2:])
    elif logits.dim() == 2 and logits.shape[0] == 1:
        shapes["logits"] = tuple(logits.shape[1:])


def build_schema(model: Envoy) -> ModelSchema:
    """Describe ``model`` for the tracer and verifier (see [`ModelSchema`][nnsight.program.dsl.ModelSchema]).

    Paths drop the root's ``"model."`` prefix. The result is the same for a
    model built on meta (``dispatch=False``) and its dispatched copy.
    """
    module = model._module
    paths = tuple(path for path, _ in module.named_modules() if path)
    aliases: dict[str, str] = {}
    for envoy in model.modules():
        canonical = envoy.path.removeprefix("model").removeprefix(".")
        for spelling in aliasing.spellings(model._rename, envoy.path, envoy._module):
            alias = spelling.removeprefix("model").removeprefix(".")
            if alias and alias != canonical:
                aliases[alias] = canonical
    tokenwise = frozenset(path for path, sub in module.named_modules() if path and _is_tokenwise(sub))
    shapes, dtypes = _probe_sites(module)
    parameter = next(module.parameters(), None)
    activation = str(parameter.dtype).removeprefix("torch.") if parameter is not None else "float32"
    return ModelSchema(
        module_paths=paths,
        aliases=aliases,
        tokenwise_modules=tokenwise,
        dims=_config_dims(module),
        site_shapes=shapes,
        site_dtypes=dtypes,
        activation_dtype=activation,
    )
