"""A local HTTP server that runs nnsight traces on a vLLM engine.

The server holds one dispatched async [`VLLM`][nnsight.modeling.vllm.vllm.VLLM].
When a client with a meta-device model (no GPU) runs ``model.trace(..., serve=url)``,
[`LocalServeBackend`][nnsight.modeling.vllm.serve.backend.LocalServeBackend] prepares
one engine request per invoke on the client, with that invoke's serialized
[`Mediator`][nnsight.intervention.interleaver.Mediator] stored as ``bytes`` in
``SamplingParams.extra_args["nnsight_mediator"]``, and sends a pickle of
``(prompts, params, lora_requests)`` to ``POST /v1/nnsight/generate``. This server
unpickles the request tuple, submits each invoke to ``model.vllm_entrypoint.generate``,
collects the saved values from the workers with
[`acollect`][nnsight.modeling.vllm.engines.engine.acollect], and returns them. The
serialized ``Mediator`` bytes in ``extra_args`` pass through this process untouched
and are unpickled by [`NNsightGPUModelRunner`][nnsight.modeling.vllm.model_runners.GPUModelRunner.NNsightGPUModelRunner]
in the worker processes.
"""

from __future__ import annotations

import asyncio
import logging
import pickle
import uuid
from typing import TYPE_CHECKING, Any, Optional

from fastapi import FastAPI, HTTPException, Request, Response
from vllm.sampling_params import RequestOutputKind

from ..collect import merge_run_saves
from ..engines.engine import acollect
from ..wire import frame, pack

if TYPE_CHECKING:
    from ..vllm import VLLM

logger = logging.getLogger("nnsight.serve")

app = FastAPI(title="nnsight-vllm-serve")

# Set by the CLI once the engine is up.
_model: Optional["VLLM"] = None

# Strong references to fire-and-forget worker-cleanup tasks, so the loop doesn't
# garbage-collect them mid-flight (asyncio tracks tasks weakly).
_cleanups: set = set()


def _payload(saves: dict, error: Optional[dict]) -> Response:
    """A generate response: ``{"saves": {...}, "error": <deferred>}`` as a wire frame."""
    return Response(content=frame(*pack({"saves": saves, "error": error})), media_type="application/octet-stream")


def set_model(model: "VLLM") -> None:
    """Register the dispatched engine the server runs traces on."""
    global _model
    _model = model


def _ready() -> "VLLM":
    """The dispatched engine, or a 503 — what every endpoint needs before it starts.

    Both halves matter: `set_model` runs before the engine is built, so a request
    arriving in between finds a model whose ``vllm_entrypoint`` is still None.
    """
    if _model is None or _model.vllm_entrypoint is None:
        raise HTTPException(status_code=503, detail="Engine not ready")
    return _model


@app.get("/health")
async def health() -> dict:
    _ready()
    return {"status": "ok"}


@app.post("/v1/nnsight/register/{registration_id}")
async def register(
    registration_id: str, request: Request, name: Optional[str] = None, form: str = "auto"
) -> dict:
    """Install a block on this server's engine, to run for every request it handles.

    Body: the serialized block ``model.edit(serve=url)`` prepared on the client.
    The client has no engine, so the install comes over HTTP and runs here as
    the in-process form runs it (`Registration.aput`): on every rank, and for a
    vectorized edit followed by the check on this engine, which falls back to
    once per request for a block outside the form. What the block saves rides
    the output of the request it ran on, so a serve client reads it through
    ``tracer.result``. ``?name=`` is the name requests may address the edit by
    (``trace(..., edits=[name])``); without it the edit runs for every request.
    ``?form=`` is a key of `FORMS`.

    Response: ``{"vectorized": bool, "refusal": <deferred or None>, "error":
    <deferred or None>}``, ``refusal`` being the `NotVectorizable` error an
    ``auto`` edit fell back on and ``error`` what stopped the install.
    """
    from ....intervention.errors import capture_exception
    from ..registration import FORMS, Registration

    model = _ready()
    if form not in FORMS:
        raise HTTPException(status_code=400, detail=f"form={form!r} is not one of {sorted(FORMS)}")

    # No prefix-caching check: every request this server runs is a trace, which
    # recomputes its whole prompt under a salt of its own (`VLLM._salted`).
    registration = Registration(model, registration_id, name=name, form=form)
    try:
        refusal = await registration.aput(await request.body())
    except Exception as exception:
        logger.exception("Failed to install edit %s", registration_id)
        return {"vectorized": False, "refusal": None, "error": capture_exception(exception)}
    return {"vectorized": registration.vectorized, "refusal": refusal, "error": None}


@app.post("/v1/nnsight/register/{registration_id}/clear")
async def clear_registration(registration_id: str) -> dict:
    """Stop running an installed block. Unknown ids are a no-op, so clearing twice is safe."""
    model = _ready()
    for registration in list(model._installed_edits):
        if registration.id == registration_id:
            await registration.aclear()
    return {"status": "ok", "id": registration_id}


@app.post("/v1/nnsight/attach/{name}")
async def attach(name: str, request: Request, rows: Optional[str] = None) -> dict:
    """Add a module to this server's model as ``model.<name>`` (`VLLM.aattach`).

    Body: the module as ``model.attach(..., serve=url)`` serialized it on the
    client, weights included. Response: ``{"error": <deferred or None>}``, the
    error being what stopped the attach (a name already taken, a bad ``rows``).
    """
    from ....intervention.errors import capture_exception
    from ....intervention.serialization import loads

    model = _ready()
    try:
        await model.aattach(name, loads(await request.body()), rows)
    except Exception as exception:
        logger.exception("Failed to attach %s", name)
        return {"error": capture_exception(exception)}
    return {"error": None}


@app.post("/v1/nnsight/export/flush")
async def export_flush() -> dict:
    """Return once every tensor a block exported is in its file on this host (`VLLM.aexport_flush`)."""
    await _ready().aexport_flush()
    return {"status": "ok"}


@app.post("/v1/nnsight/generate")
async def generate(request: Request) -> Response:
    """Run a trace's requests and return their saved values.

    Body: a pickle of ``(prompts, params, lora_requests)``, one entry per invoke,
    produced by [`LocalServeBackend`][nnsight.modeling.vllm.serve.backend.LocalServeBackend]
    with each invoke's serialized [`Mediator`][nnsight.intervention.interleaver.Mediator]
    in ``SamplingParams.extra_args["nnsight_mediator"]``. Response: a ``wire.frame`` of
    ``{"saves": {name: value}, "error": <deferred error or None>}``. Only saved values
    are returned, and none when ``error`` is set, so read generated tokens by saving
    ``tracer.result``. An exception unpickling the request body, an engine error
    during generation, or an intervention error in the worker is captured in
    ``error`` so [`raise_deferred`][nnsight.intervention.errors.raise_deferred] on the
    client re-raises the exception with its original type name and traceback.
    """
    from ....intervention.errors import capture_exception

    model = _ready()

    try:
        prompts, params, lora_requests = pickle.loads(await request.body())
    except Exception as exception:
        logger.exception("Failed to read the trace's requests")
        return _payload({}, capture_exception(exception))

    engine = model.vllm_entrypoint

    async def run_invoke(prompt: Any, param: Any, lora_request: Any) -> Optional[dict]:
        request_id = str(uuid.uuid4())
        collected = False
        try:
            # The last streamed output is the finished ``RequestOutput``; the
            # worker cannot build it and needs it to serve ``tracer.result``, so
            # keep it and hand it back on the collect.
            # As the synchronous engine does. Streamed, the last output lacks
            # the sampled sequences (`n`) that ended before the final step.
            param.output_kind = RequestOutputKind.FINAL_ONLY
            output = None
            async for output in engine.generate(
                prompt, param, request_id, lora_request=lora_request
            ):
                pass

            # On the host: the response is bytes, and a value restored to a
            # device here would be copied straight back off it.
            entry = await acollect(engine, request_id, output, device="cpu")
            collected = True
            return entry
        finally:
            # If this task is cancelled mid-generation (server shutdown, or a
            # disconnect the server is configured to propagate), the request is never
            # collected and its worker would leak. Free it best-effort: fire the collect
            # as a task kept alive by `_cleanups`, and shield the await from the
            # cancellation. Stock uvicorn does not cancel a handler on client
            # disconnect, so under it this path simply does not run.
            if not collected:
                cleanup = asyncio.ensure_future(acollect(engine, request_id))
                _cleanups.add(cleanup)
                cleanup.add_done_callback(_cleanups.discard)
                await asyncio.shield(cleanup)

    tasks = [
        run_invoke(prompt, param, lora_requests[index] if lora_requests else None)
        for index, (prompt, param) in enumerate(zip(prompts, params))
    ]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    # Every run's saves, in order, merged as the local push merges them. Capture any
    # exception from `run_invoke` as the deferred error alongside worker intervention
    # errors.
    runs: list = []
    first_error = None
    for result in results:
        if isinstance(result, BaseException):
            logger.exception("Generation failed", exc_info=result)
            if first_error is None:
                first_error = capture_exception(result)
            continue
        if result is None:
            continue
        sequences = result["sequences"]
        runs.extend(sequences[index]["saves"] for index in sorted(sequences))
        # Skip a stop: the client does not raise it, so it would hide a real error.
        error = result["error"]
        if error is not None and not error["is_control_flow"] and first_error is None:
            first_error = error

    # The client raises before binding, so send no saves.
    return _payload({} if first_error else merge_run_saves(runs), first_error)
