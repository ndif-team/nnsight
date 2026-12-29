"""The client side of a program run: compile, bind, and route to where it runs.

[`Envoy.run_program`][nnsight.intervention.envoy.Envoy.run_program] (and its
``remote=`` form on [`Remotable`][nnsight.modeling.mixins.remotable.Remotable])
land here. A run goes through the same steps wherever it executes:

1. **Compile.** The program is traced against the model's
   [`ModelSchema`][nnsight.program.dsl.ModelSchema] and verified; the IR is
   cached on the model by program and compile-time params.
2. **Bind.** A module binding that is a submodule of the model binds by its
   canonical path (nothing uploaded, the server calls its own copy). Any other
   ``torch.nn.Module`` is traced into a
   [`ModuleIR`][nnsight.program.ir.ModuleIR] plus its weight table, so the
   server never needs your module's Python class.
3. **Route.** ``remote=False`` runs here. ``remote="local"`` encodes the full
   wire payload, hides your local modules from ``sys.modules`` as a server
   would not have them, runs the server entry point on the bytes, and decodes
   the result frame. ``remote=True`` (or a host URL) posts the same bytes to
   NDIF with ``format="program_ir"``, and hands the backend
   ``make_result_decoder``, so the result is decoded as a frame (never
   unpickled) without ``intervention/backends/remote.py`` importing this
   package.

.. code-block:: python

    out = model.run_program(LogitLens, "The Eiffel Tower is in", params={"layer": 6})
    out = model.run_program(Encode, ["a", "b"], bindings={"sae": LocalSAE()}, remote="local")

A construct the tracer refuses raises
[`TraceFallbackError`][nnsight.program.dsl.TraceFallbackError]
(``fallback="raise"``); ``fallback="trace"`` raises it with a pointer to
``model.trace``, and a callable ``fallback`` is called with the inputs instead.
"""

from __future__ import annotations

from typing import Any, Callable

import torch

from ..intervention.envoy import Envoy
from .bindings import validate_request_bindings
from .codec import decode_result_frame, decompress, encode_payload
from .dsl import BoundProgram, ProgramOutput, ProgramTemplate, TraceFallbackError
from .hf_executor import execute_program_payload, run_hf_program
from .ir import ModuleIR, ProgramIR
from .trace import trace_program, trace_uploaded_module
from .verify import verify_module_ir, verify_program

_Uploads = dict[str, tuple[ModuleIR, dict[str, torch.Tensor]]]


def _template(prog: ProgramTemplate | BoundProgram) -> tuple[ProgramTemplate, dict[str, Any]]:
    if isinstance(prog, BoundProgram):
        return prog.template, dict(prog.static)
    if isinstance(prog, ProgramTemplate):
        return prog, {}
    raise TypeError(f"run_program takes a @program or @*_program, got {type(prog).__name__}")


def compile_program(model: Envoy, prog: ProgramTemplate | BoundProgram, params: dict[str, Any] | None) -> ProgramIR:
    """Trace and verify ``prog`` for ``model``, reusing the IR compiled for the same params."""
    template, static = _template(prog)
    static = {**static, **(params or {})}
    schema = model.schema()
    try:
        key = (template, tuple(sorted(static.items())))
        hash(key)
    except TypeError:
        key = None  # unhashable params: compile every time
    # An entry compiled against an older schema (the model was re-dispatched or re-aliased) is stale.
    if key is not None and key in model._programs and model._programs[key][0] is schema:
        return model._programs[key][1]
    ir = trace_program(template, schema, **static)
    verify_program(ir, schema)
    if key is not None:
        # Never evicted: it holds one IR per distinct (program, params) pair the session runs.
        model._programs[key] = (schema, ir)
    return ir


def _host_path(model: Envoy, value: Any) -> str | None:
    module = value._module if isinstance(value, Envoy) else value
    if not isinstance(module, torch.nn.Module):
        return None
    for path, candidate in model._module.named_modules():
        if candidate is module and path:
            return path
    return None


def split_bindings(
    model: Envoy, ir: ProgramIR, bindings: dict[str, Any] | list[dict[str, Any]]
) -> tuple[dict[str, Any] | list[dict[str, Any]], _Uploads]:
    """Replace module bindings with a host path or an upload; return the bindings and the uploads.

    A module bound to the same object in every request is traced once.
    """
    modes = {spec.name: spec.module_mode for spec in ir.bindings if spec.kind == "module"}
    uploads: _Uploads = {}
    traced: dict[tuple[int, str], tuple[ModuleIR, dict[str, torch.Tensor]]] = {}

    def convert(request: dict[str, Any]) -> dict[str, Any]:
        out = dict(request)
        for name, mode in modes.items():
            if name not in request or isinstance(request[name], str):
                continue
            path = _host_path(model, request[name])
            if path is not None:
                out[name] = path
                continue
            if not isinstance(request[name], torch.nn.Module):
                raise TypeError(f"Module binding `{name}` takes a torch.nn.Module, got {type(request[name]).__name__}")
            key = (id(request[name]), mode)
            if key not in traced:
                traced[key] = trace_uploaded_module(request[name], name=name, mode=mode)
            if name in uploads and uploads[name] is not traced[key]:
                raise ValueError(f"Requests batched together upload one module to `{name}`")
            uploads[name] = traced[key]
            del out[name]
        return out

    if isinstance(bindings, list):
        return [convert(request) for request in bindings], uploads
    return convert(bindings), uploads


def _run_here(model: Envoy, ir: ProgramIR, inputs: Any, *, bindings: Any, uploads: _Uploads, max_new_tokens: int) -> Any:
    schema = model.schema()
    modes = {spec.name: spec.module_mode for spec in ir.bindings if spec.kind == "module"}
    for name, (mir, _) in uploads.items():
        verify_module_ir(mir, expected_mode=modes[name], width=schema.dims.get("d_model"))
    for request in bindings if isinstance(bindings, list) else [bindings]:
        validate_request_bindings(ir, request, schema=schema, uploaded_modules=uploads)
    return run_hf_program(model, ir, inputs, bindings=bindings, uploaded_modules=uploads, max_new_tokens=max_new_tokens)


def _run_simulated(model: Envoy, blob: bytes, *, verbose: bool) -> Any:
    from ..intervention.backends.local import LocalSimulationBackend  # lazy: only remote="local" needs it

    simulation = LocalSimulationBackend(model, verbose=verbose)
    hidden = simulation._hide_local_modules()
    try:
        frame = execute_program_payload(model, blob)
    finally:
        simulation._restore(hidden)
    if verbose:
        print(f"[local] program payload: {len(blob):,} bytes, result: {len(frame):,} bytes")
    return decode_result_frame(frame)


def make_result_decoder(compress: bool) -> Callable[[bytes], ProgramOutput | list[ProgramOutput]]:
    """Make the decoder a ``RemoteBackend`` runs on a program job's result bytes.

    It inflates a compressed result with the same cap a server applies to a
    payload, then decodes the frame; anything that is not a program frame is
    refused, never unpickled.
    """

    def decode(blob: bytes) -> ProgramOutput | list[ProgramOutput]:
        return decode_result_frame(decompress(blob) if compress else blob)

    return decode


def _run_remote(model: Any, blob: bytes, *, backend: Any) -> Any:
    from ..schema.request import RequestModel  # lazy: only remote runs build an envelope

    request = RequestModel(
        model_key=model.to_model_key(), compress=backend.compress, env=model._remoteable_get_env(), format="program_ir"
    )
    if backend.compress:
        import zstandard  # lazy: only compressed payloads need it

        blob = zstandard.ZstdCompressor(level=6).compress(blob)
    if not backend.blocking:
        backend.submit_bytes(request, blob)
        return backend
    return backend.request_bytes(request, blob)


def _merged(bindings: dict[str, Any] | list[dict[str, Any]] | None, named: dict[str, Any]) -> Any:
    if isinstance(bindings, list):
        return [{**request, **named} for request in bindings]
    return {**(bindings or {}), **named}


def run_program(
    model: Envoy,
    prog: ProgramTemplate | BoundProgram,
    inputs: tuple,
    *,
    bindings: dict[str, Any] | list[dict[str, Any]] | None,
    named: dict[str, Any],
    params: dict[str, Any] | None,
    max_new_tokens: int,
    fallback: str | Callable[..., Any],
    remote: bool | str = False,
    backend: Any = None,
    verbose: bool = False,
) -> ProgramOutput | list[ProgramOutput] | Any:
    """Compile, bind and run ``prog`` on ``model`` where ``remote`` says (see the module docstring).

    ``inputs`` are the positional inputs of ``run_program``: one is the input
    itself, several are a batch of prompts. ``named`` bindings are shared by
    every request, over ``bindings``.
    """
    if fallback not in ("raise", "trace") and not callable(fallback):
        raise ValueError(f"fallback must be 'raise', 'trace' or a callable, got {fallback!r}")
    if not inputs:
        raise ValueError("run_program needs an input")
    inputs = inputs[0] if len(inputs) == 1 else list(inputs)
    try:
        ir = compile_program(model, prog, params)
        bindings, uploads = split_bindings(model, ir, _merged(bindings, named))
    except TraceFallbackError as error:
        if callable(fallback):
            return fallback(inputs)
        if fallback == "trace":
            raise TraceFallbackError(f"{error}; write this program as a model.trace(...) block instead") from error
        raise
    if not remote:
        return _run_here(model, ir, inputs, bindings=bindings, uploads=uploads, max_new_tokens=max_new_tokens)
    wire = [{**request, **uploads} for request in bindings] if isinstance(bindings, list) else {**bindings, **uploads}
    blob = encode_payload(ir=ir, inputs=inputs, bindings=wire, static_params=params, max_new_tokens=max_new_tokens)
    if remote == "local":
        return _run_simulated(model, blob, verbose=verbose)
    return _run_remote(model, blob, backend=backend)
