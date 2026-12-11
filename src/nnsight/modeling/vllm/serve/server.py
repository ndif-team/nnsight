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
import base64
import copy
import hashlib
import hmac
import json
import logging
import pickle
import secrets
import time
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

# Owners. Every request carries an owner key (``nnsight-owner``, `VLLM.owner`),
# and an edit or module a client installs belongs to its key: only requests with
# that key run the edit or reach the module, and only that key may remove it.
# A request with the operator's ``--admin-key`` as its API key acts as the
# operator, whose edits and modules are published: shared by every owner and
# never expired. An owner the server has not heard from for `_owner_ttl`
# seconds loses its edits and modules.
_admin_key: Optional[str] = None
_owner_ttl: float = 300.0
_seen: dict[str, float] = {}  # owner -> when it was last heard from
_held: dict[str, tuple[Optional[str], str]] = {}  # held name -> (owner or None if published, name it was attached as)
_published: dict[str, bytes] = {}  # published module name -> its structure, on the meta device
# owner -> the export records returned to it, whose space goes when it expires.
_exports: dict[str, list[dict]] = {}
# Signs the export records a trace returns, so a record edited by a client is not read.
_secret: bytes = secrets.token_bytes(32)


def configure(admin_key: Optional[str] = None, owner_ttl: float = 300.0) -> None:
    """Set the operator's key and how long an owner may go unheard before its objects are removed."""
    global _admin_key, _owner_ttl
    _admin_key, _owner_ttl = admin_key, owner_ttl


def _caller(request: Request) -> Optional[str]:
    """The owner a request acts for: ``None`` for the operator, else its owner key."""
    if _admin_key is not None and request.headers.get("ndif-api-key") == _admin_key:
        return None
    owner = request.headers.get("nnsight-owner")
    if not owner:
        raise HTTPException(status_code=400, detail="send an nnsight-owner header (VLLM.owner)")
    _seen[owner] = time.monotonic()
    return owner


def _aliases(owner: Optional[str]) -> dict:
    """The names ``owner`` attached modules under -> the names the engine holds them under."""
    return {name: held for held, (by, name) in _held.items() if by == owner and held != name}


def _may_change(caller: Optional[str], owner: Optional[str], what: str) -> None:
    """Refuse a change to an object the caller does not own; the operator may change any."""
    if caller is not None and caller != owner:
        raise HTTPException(status_code=403, detail=f"{what} belongs to another owner")


def _signature(record: dict) -> str:
    body = json.dumps({key: value for key, value in record.items() if key != "sig"}, sort_keys=True, default=str)
    return hmac.new(_secret, body.encode(), hashlib.sha256).hexdigest()


def _sign(value: Any, owner: Optional[str]) -> None:
    """Stamp every export record in ``value`` with ``owner`` and the server's signature, in place."""
    from vllm.outputs import CompletionOutput, RequestOutput

    if isinstance(value, dict):
        # A record names a file and offset; a handle names a key (a list), with
        # its shape and dtype under tensor parallelism and alone under pipeline
        # parallelism (`pp_interleaver`).
        if ("file" in value and "offset" in value) or isinstance(value.get("key"), list):
            if owner is not None:
                _exports.setdefault(owner, []).append(dict(value))
            value["owner"] = owner
            value["sig"] = _signature(value)
            return
        for item in value.values():
            _sign(item, owner)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _sign(item, owner)
    elif isinstance(value, (RequestOutput, CompletionOutput)):
        # Set by the engine only on an output whose request saved something.
        _sign(getattr(value, "saves", None), owner)
        if isinstance(value, RequestOutput):
            _sign(value.outputs, owner)


async def expire(before: float) -> None:
    """Remove the edits and modules of every owner last heard from before ``before``."""
    model = _model
    gone = {owner for owner, seen in _seen.items() if seen < before}
    if not gone or model is None or model.vllm_entrypoint is None:
        return
    for owner in gone:
        del _seen[owner]
    # Edits first: one may call a module about to go.
    for registration in list(model._installed_edits):
        if registration.owner in gone:
            try:
                await registration.aclear()
            except Exception:
                logger.exception("Failed to clear expired edit %s", registration.id)
    for held, (owner, _) in list(_held.items()):
        if owner in gone:
            try:
                await model.adetach(held)
            except Exception:
                logger.exception("Failed to detach expired module %s", held)
            del _held[held]
    # Their exports' space: after a flush, so no write into it is still pending.
    released = [record for owner in gone for record in _exports.pop(owner, ())]
    if released and model._export_dir is not None:
        from ..registration import arpc

        try:
            await model.aexport_flush()
            freed = await arpc(model, "nnsight_export_release", released)
            logger.info("Freed %d bytes of expired exports", sum(freed))
        except Exception:
            logger.exception("Failed to free expired exports")


async def _expire_forever() -> None:
    while True:
        await asyncio.sleep(_owner_ttl / 4)
        await expire(time.monotonic() - _owner_ttl)


@app.on_event("startup")
async def _start_expiry() -> None:
    task = asyncio.ensure_future(_expire_forever())
    _cleanups.add(task)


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


@app.post("/v1/nnsight/owner/heartbeat")
async def heartbeat(request: Request) -> dict:
    """Mark the caller's owner key as alive; reply how long it may go unheard."""
    _caller(request)
    return {"ttl": _owner_ttl}


@app.post("/v1/nnsight/published")
async def published() -> dict:
    """The operator's published modules, by name, as base64 pickles of their structure on the meta device."""
    _ready()
    return {"modules": {name: base64.b64encode(payload).decode() for name, payload in _published.items()}}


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
    caller = _caller(request)
    if form not in FORMS:
        raise HTTPException(status_code=400, detail=f"form={form!r} is not one of {sorted(FORMS)}")

    # No prefix-caching check: every request this server runs is a trace, which
    # recomputes its whole prompt under a salt of its own (`VLLM._salted`).
    registration = Registration(model, registration_id, name=name, form=form)
    registration.owner = caller
    registration.aliases = _aliases(caller)
    try:
        refusal = await registration.aput(await request.body())
    except Exception as exception:
        logger.exception("Failed to install edit %s", registration_id)
        return {"vectorized": False, "refusal": None, "error": capture_exception(exception)}
    return {"vectorized": registration.vectorized, "refusal": refusal, "error": None}


@app.post("/v1/nnsight/register/{registration_id}/clear")
async def clear_registration(registration_id: str, request: Request) -> dict:
    """Stop running an installed block. Unknown ids are a no-op, so clearing twice is safe."""
    model = _ready()
    caller = _caller(request)
    for registration in list(model._installed_edits):
        if registration.id == registration_id:
            _may_change(caller, registration.owner, f"edit {registration_id}")
            await registration.aclear()
    return {"status": "ok", "id": registration_id}


@app.post("/v1/nnsight/attach/{name}")
async def attach(name: str, request: Request, rows: Optional[str] = None) -> dict:
    """Add a module to this server's model as ``model.<name>`` (`VLLM.aattach`).

    Body: the module as ``model.attach(..., serve=url)`` serialized it on the
    client, weights included. The operator's module is published as ``name``;
    an owner's is held under ``name`` and a random suffix, so owners never
    collide and none can reach another's by guessing. Response: ``{"name":
    <the name it is held under>, "error": <deferred or None>}``, the error
    being what stopped the attach (a name already taken, a bad ``rows``).
    """
    from ....intervention.errors import capture_exception
    from ....intervention.serialization import dumps, loads

    model = _ready()
    caller = _caller(request)
    held = name if caller is None else f"{name}_{secrets.token_hex(8)}"
    try:
        module = loads(await request.body())
        structure = dumps(copy.deepcopy(module).to("meta")) if caller is None else None
        await model.aattach(held, module, rows)
    except Exception as exception:
        logger.exception("Failed to attach %s", held)
        return {"name": held, "error": capture_exception(exception)}
    _held[held] = (caller, name)
    if structure is not None:
        _published[held] = structure
    return {"name": held, "error": None}


@app.post("/v1/nnsight/attach/{name}/detach")
async def detach(name: str, request: Request) -> dict:
    """Take out a module attached as ``name`` (the name it is held under)."""
    model = _ready()
    caller = _caller(request)
    if name not in _held:
        raise HTTPException(status_code=404, detail=f"no module is attached as {name!r}")
    _may_change(caller, _held[name][0], f"module {name!r}")
    await model.adetach(name)
    del _held[name]
    _published.pop(name, None)
    return {"status": "ok"}


@app.post("/v1/nnsight/export/flush")
async def export_flush() -> dict:
    """Return once every tensor a block exported is in its file on this host (`VLLM.aexport_flush`)."""
    await _ready().aexport_flush()
    return {"status": "ok"}


@app.post("/v1/nnsight/export/read")
async def export_read(request: Request) -> Response:
    """Read the tensor an export record points at, for the owner it was returned to.

    Body: the record as JSON, as a trace on this server returned it. Only a
    record carrying this server's signature over its fields, the owner's
    included, is read, and only for that owner: a record edited to name another
    offset, file or key is refused. Response: a wire frame of ``{"value":
    tensor, "error": <deferred or None>}``.
    """
    from ....intervention.errors import capture_exception
    from ..store import read

    model = _ready()
    caller = _caller(request)
    where = json.loads(await request.body())
    if not hmac.compare_digest(str(where.get("sig")), _signature(where)):
        raise HTTPException(status_code=403, detail="this record does not carry this server's signature")
    _may_change(caller, where["owner"], "this export")
    record = {key: value for key, value in where.items() if key not in ("sig", "owner")}
    try:
        value = await asyncio.to_thread(read, record, model._export_dir)
    except Exception as exception:
        return Response(
            content=frame(*pack({"value": None, "error": capture_exception(exception)})),
            media_type="application/octet-stream",
        )
    return Response(content=frame(*pack({"value": value, "error": None})), media_type="application/octet-stream")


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
    from ..registration import bind_edits

    model = _ready()
    owner = _caller(request)
    # The edits this owner's requests run: its own and the operator's.
    visible = [edit for edit in model._installed_edits if edit.owner is None or edit.owner == owner]
    names = {edit.name for edit in visible if edit.name is not None}
    aliases = _aliases(owner)

    try:
        prompts, params, lora_requests = pickle.loads(await request.body())
    except Exception as exception:
        logger.exception("Failed to read the trace's requests")
        return _payload({}, capture_exception(exception))

    engine = model.vllm_entrypoint

    async def run_invoke(prompt: Any, param: Any, lora_request: Any) -> Optional[dict]:
        request_id = str(uuid.uuid4())
        collected = False
        wanted = (param.extra_args or {}).get("nnsight_edits")
        unknown = [name for name in wanted or () if name not in names]
        if unknown:
            raise ValueError(
                f"edits={list(wanted)!r} names {unknown!r}, but no edit is installed under that "
                f"name for this owner or the operator (installed: {sorted(names)!r})."
            )
        # Which edits run is fixed here, from this owner's view, not left to the
        # worker, which would run every unnamed edit on the engine.
        prompt, param = bind_edits(prompt, param, visible)
        param.extra_args["nnsight_aliases"] = aliases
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
    saves = {} if first_error else merge_run_saves(runs)
    _sign(saves, owner)
    return _payload(saves, first_error)
