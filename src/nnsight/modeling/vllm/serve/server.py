"""A local HTTP server that runs nnsight traces on a vLLM engine.

The server holds one dispatched async [`VLLM`][nnsight.modeling.vllm.vllm.VLLM].
A client with only a meta model (no GPU) writes a trace as usual and sends it here
with ``model.trace(..., serve=url)``; the server deserializes it, builds and submits
the request to its engine, collects the saved values, and returns them. The trace
is authored on the client and *run* on the server — the same serialized-trace format
the remote (NDIF) path uses, so the client needs no weights.

The request handler builds its workers synchronously (deserialize → prepare →
attach), all before the first ``await``, so concurrent requests never interleave
while sharing the model's one interleaver.
"""

from __future__ import annotations

import ast
import asyncio
import logging
import uuid
import warnings
from typing import TYPE_CHECKING, Any, Optional

from fastapi import FastAPI, HTTPException, Request, Response
from vllm.sampling_params import RequestOutputKind

from ....tracing.globals import block_scope
from ..collect import merge_run_saves
from ..engines.engine import acollect
from ..wire import frame, pack

if TYPE_CHECKING:
    from ..vllm import VLLM

logger = logging.getLogger("nnsight.serve")

app = FastAPI(title="nnsight-vllm-serve")

# Set by the CLI once the engine is up.
_model: Optional["VLLM"] = None
_persistent_objects: Optional[dict] = None

# Strong references to fire-and-forget worker-cleanup tasks, so the loop doesn't
# garbage-collect them mid-flight (asyncio tracks tasks weakly).
_cleanups: set = set()


def _payload(saves: dict, error: Optional[dict]) -> Response:
    """A generate response: ``{"saves": {...}, "error": <deferred>}`` as a wire frame."""
    return Response(content=frame(*pack({"saves": saves, "error": error})), media_type="application/octet-stream")


def set_model(model: "VLLM") -> None:
    """Register the dispatched engine the server runs traces on."""
    global _model, _persistent_objects
    _model = model
    # Edits reach this engine over HTTP, not through model.edit(), so the
    # client-side edit-name check has nothing to consult here; the worker checks.
    model._serving = True
    _persistent_objects = model._remoteable_persistent_objects()


def _build_tracer(body: bytes, compress: bool) -> Any:
    """Rebuild a runnable tracer from a serialized trace, bound to this model.

    [`RequestModel.deserialize`][nnsight.schema.request.RequestModel.deserialize]
    does the work — recompile the block from its source onto the tracer — and this
    adds the one thing it drops: the AST node. Server-side mediators normally just
    run in place, so deserialize has no use for it, but here they are re-serialized
    onto the engine's requests, which does; parsing the shipped source back gives
    an equivalent node whose ``body`` reduces the same way.

    Note that deserialize registers the source in ``linecache`` under the client's
    filename (e.g. ``"<stdin>"``), so requests from different clients collide on
    that process-global cache. The caller runs the whole build under
    [`block_scope`][nnsight.tracing.globals.block_scope], which undoes that
    afterwards, and without an await (see the module docstring): no two builds
    interleave, so the source read back here is always the one just written. An
    await added to the build path would break both.
    """
    import linecache

    from ....schema.request import RequestModel

    tracer = RequestModel.deserialize(body, _persistent_objects, compress=compress)
    source = "".join(linecache.cache[tracer.info.frame.f_code.co_filename][2])
    tracer.node = ast.parse(source)
    return tracer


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
    registration_id: str, request: Request, name: Optional[str] = None
) -> dict:
    """Install a block on this server's engine, to run for every request it handles.

    Body: the serialized block ``model.edit(serve=url)`` prepared on the client.
    The client has no engine to ``collective_rpc`` into, so the install comes
    over HTTP and this hands it to every rank — the same call the in-process form
    makes. What the block saves rides the output of the request it ran on, so a
    serve client reads it through ``tracer.result``. ``?name=`` is the name
    requests may address the edit by (``trace(..., edits=[name])``); without it
    the edit runs for every request.
    """
    model = _ready()

    # The client cannot check this — it has no engine — so the server does.
    from ..registration import _warn_if_prefix_caching

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _warn_if_prefix_caching(model)
    for warning in caught:
        logger.warning(str(warning.message))

    payload = await request.body()
    try:
        await model.vllm_entrypoint.collective_rpc(
            "nnsight_register", args=(registration_id, payload, name)
        )
    except Exception as exception:
        logger.exception("Failed to install edit %s", registration_id)
        raise HTTPException(status_code=400, detail=str(exception))
    return {"status": "ok", "id": registration_id, "name": name}


@app.post("/v1/nnsight/register/{registration_id}/clear")
async def clear_registration(registration_id: str) -> dict:
    """Stop running an installed block. Unknown ids are a no-op, so clearing twice is safe."""
    await _ready().vllm_entrypoint.collective_rpc(
        "nnsight_clear_registered", args=(registration_id,)
    )
    return {"status": "ok", "id": registration_id}


@app.post("/v1/nnsight/generate")
async def generate(request: Request) -> Response:
    """Run a serialized trace and return its saved values.

    Body: ``RequestModel.serialize(tracer)`` bytes. Response: a ``wire.frame`` of
    ``{"saves": {name: value}, "error": <deferred error or None>}`` — saved values
    only (none with an error), so read generated tokens by saving ``tracer.result``, which is served here
    like anywhere else. A build error (a corrupt/incompatible trace) or a runtime
    intervention error both come back as the deferred ``error`` so the client re-raises
    the real exception type with its traceback, rather than an opaque HTTP error.
    """
    from ....intervention.errors import capture_exception

    model = _ready()

    body = await request.body()
    compress = request.headers.get("nnsight-compress", "False").lower() == "true"

    try:
        # The rebuilt tracer is a VLLMTracer whose interleaver resolves to this
        # server's — so building its workers puts them on this model. What the
        # build registers of the client's source goes when it is done.
        with block_scope():
            tracer = _build_tracer(body, compress)
            _, (prompts, params, lora_requests), forward_kwargs = tracer.prepare(
                tracer.info.code
            )
            model._attach_mediators(params, lora_requests, **forward_kwargs)
    except Exception as exception:
        logger.exception("Failed to build trace")
        return _payload({}, capture_exception(exception))
    finally:
        # prepare appends this request's workers onto the shared interleaver; clear
        # them whether the build succeeded (they are serialized onto the request now)
        # or failed (or they would bleed into the next request's build).
        model.interleaver.cancel()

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

    # Every run's saves, in order, merged as the local push merges them. A
    # generation failure surfaces as the deferred error, like a build error.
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
