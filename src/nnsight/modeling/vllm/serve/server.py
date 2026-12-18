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
import collections
import copy
import hashlib
import json
import logging
import pickle
import re
import secrets
import time
import uuid
from typing import TYPE_CHECKING, Any, Callable, Optional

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
# seconds, with no request running, loses its edits and modules.
_admin_key: Optional[str] = None
_owner_ttl: float = 300.0
_identify: Optional[Callable[[Request], Optional[str]]] = None
_seen: dict[str, float] = {}  # owner -> when it was last heard from
_busy: collections.Counter = collections.Counter()  # owner -> its requests running now
_held: dict[str, tuple[Optional[str], str]] = {}  # held name -> (owner or None if published, name it was attached as)
_published: dict[str, bytes] = {}  # published module name -> its structure, on the meta device
# Held while the owner tables and the engine's modules change, so expiry and
# the attach and detach routes never act on a half-made change.
_lock = asyncio.Lock()

# Exports. Every invoke is sent with a target, ``<owner prefix>/<uuid>``
# (``extra_args["nnsight_export"]``). When the request ends, each worker that
# wrote its exports uploads them to the sink (`nnsight.sink`) as one object
# under ``<target>/<sequence>/`` and frees its local files (``store.settle``).
# The server only turns the records a trace returns into handles: a handle
# names ``<target>/<sequence>`` and the tensor. The prefix (`_prefix`) is how
# the server tells whose an object is. Objects go `_grace` seconds after their
# owner acknowledges them, and `_expiry` seconds after they were written in any case.
_sink: Any = None
_grace: float = 600.0
_expiry: float = 86400.0
_acked: dict[str, float] = {}  # handle object -> when to delete its objects


def configure(
    admin_key: Optional[str] = None,
    owner_ttl: float = 300.0,
    sink: Any = None,
    grace: float = 600.0,
    expiry: float = 86400.0,
    identify: Optional[Callable[[Request], Optional[str]]] = None,
) -> None:
    """Set the operator's key, the owner TTL, where exports go and for how long, and who a request is.

    ``identify(request)``, when given, names the owner a request acts for
    (``None`` for the operator) in place of the ``nnsight-owner`` header, so a
    deployment derives owners from its own accounts.
    """
    global _admin_key, _owner_ttl, _sink, _grace, _expiry, _identify
    _admin_key, _owner_ttl, _sink, _grace, _expiry, _identify = admin_key, owner_ttl, sink, grace, expiry, identify


def _caller(request: Request) -> Optional[str]:
    """The owner a request acts for: ``None`` for the operator, else its owner key."""
    if _identify is not None:
        owner = _identify(request)
    else:
        owner = request.headers.get("nnsight-owner")
        if _admin_key is not None and request.headers.get("ndif-api-key") == _admin_key:
            # The operator's own process still keeps its owner key alive.
            if owner:
                _seen[owner] = time.monotonic()
            return None
        if not owner:
            raise HTTPException(status_code=400, detail="send an nnsight-owner header (VLLM.owner)")
    if owner is not None:
        _seen[owner] = time.monotonic()
    return owner


def _aliases(owner: Optional[str]) -> dict:
    """The names ``owner`` attached modules under -> the names the engine holds them under."""
    return {name: held for held, (by, name) in _held.items() if by == owner and held != name}


def _may_change(caller: Optional[str], owner: Optional[str], what: str) -> None:
    """Refuse a change to an object the caller does not own; the operator may change any."""
    if caller is not None and caller != owner:
        raise HTTPException(status_code=403, detail=f"{what} belongs to another owner")


def _prefix(owner: Optional[str]) -> str:
    """The key prefix of ``owner``'s objects: a hash, so a URL that names an object does not reveal the owner key."""
    return "operator" if owner is None else hashlib.sha256(owner.encode()).hexdigest()[:32]


# What a handle names (``<prefix>/<uuid>/<sequence>``), and an object under it
# (`store.object_key`): exactly the forms the server and workers make, so no
# other path inside the sink passes.
_HANDLE = re.compile(r"(operator|[0-9a-f]{32})/[0-9a-f]{32}/[0-9]+")
_OBJECT = re.compile(_HANDLE.pattern + r"/[0-9a-f]{16}\.safetensors")


def _may_read(caller: Optional[str], key: str, form: re.Pattern = _HANDLE) -> None:
    if not isinstance(key, str) or not form.fullmatch(key) or (caller is not None and key.split("/")[0] != _prefix(caller)):
        raise HTTPException(status_code=403, detail="this export belongs to another owner")


def _handles(value: Any, target: str) -> None:
    """Replace every export record in ``value`` with a handle on its tensor in ``target``'s objects, in place."""
    from vllm.outputs import CompletionOutput, RequestOutput

    from ..store import tensor_name

    if isinstance(value, dict):
        # A record names a file and offset, a handle on another rank's or
        # stage's write names it by key (`store.put`, `pp_interleaver`); both
        # have the key that names the tensor in the workers' objects.
        if isinstance(value.get("key"), list):
            name = tensor_name(value)
            tags = {k: v for k, v in value.items() if k not in ("file", "offset", "key", "rows", "rank", "shape", "dtype")}
            value.clear()
            value.update({"object": target, "tensor": name, **tags})
            return
        for item in value.values():
            _handles(item, target)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _handles(item, target)
    elif isinstance(value, (RequestOutput, CompletionOutput)):
        # Set by the engine only on an output whose request saved something.
        _handles(getattr(value, "saves", None), target)
        if isinstance(value, RequestOutput):
            _handles(value.outputs, target)


async def expire(before: float) -> None:
    """Remove the edits and modules of every owner last heard from before ``before`` and running nothing."""
    model = _model
    if model is None or model.vllm_entrypoint is None:
        return
    async with _lock:
        for owner in [owner for owner, seen in _seen.items() if seen < before and not _busy[owner]]:
            del _seen[owner]

        def alive(owner: Optional[str]) -> bool:
            return owner is None or owner in _seen

        # Edits first: one may call a module about to go. What fails stays in
        # the tables, so the next pass tries it again.
        for registration in list(model._installed_edits):
            if not alive(registration.owner):
                try:
                    await registration.aclear()
                except Exception:
                    logger.exception("Failed to clear expired edit %s", registration.id)
        for held, (owner, _) in list(_held.items()):
            if not alive(owner):
                try:
                    await model.adetach(held)
                except Exception:
                    logger.exception("Failed to detach expired module %s", held)
                    continue
                del _held[held]


async def _sweep(now: float) -> None:
    """Delete the objects acknowledged more than `_grace` ago, and every object older than `_expiry`."""
    for key, written in await asyncio.to_thread(_sink.listing):
        if written < now - _expiry or _acked.get(key.rsplit("/", 1)[0], now + 1) <= now:
            await asyncio.to_thread(_sink.delete, key)
    for handle in [handle for handle, deadline in _acked.items() if deadline <= now]:
        del _acked[handle]


async def _forever(every: float, step: Callable[[], Any]) -> None:
    while True:
        await asyncio.sleep(every)
        try:
            await step()
        except Exception:
            logger.exception("Background %s failed; trying again in %.0f s", step.__name__, every)


@app.on_event("startup")
async def _start_background() -> None:
    async def owners() -> None:
        await expire(time.monotonic() - _owner_ttl)

    async def sweep() -> None:
        await _sweep(time.time())

    tasks = [_forever(_owner_ttl / 4, owners)]
    if _sink is not None:
        from ....sink import LocalSink

        # Each worker uploads what a previous run on its host left listed.
        hosts = set(await _model.vllm_entrypoint.collective_rpc("nnsight_export_start"))
        if isinstance(_sink, LocalSink) and len(hosts) > 1:
            raise RuntimeError(
                f"the engine's workers run on several hosts ({sorted(hosts)}), and each uploads its own "
                "exports: a directory sink is on one host. Pass --export-bucket."
            )
        tasks.append(_forever(min(60.0, _grace / 4, _expiry / 4), sweep))
    for task in tasks:
        _cleanups.add(asyncio.ensure_future(task))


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
        async with _lock:
            await model.aattach(held, module, rows)
            _held[held] = (caller, name)
    except Exception as exception:
        logger.exception("Failed to attach %s", held)
        return {"name": held, "error": capture_exception(exception)}
    if structure is not None:
        _published[held] = structure
    return {"name": held, "error": None}


@app.post("/v1/nnsight/attach/{name}/detach")
async def detach(name: str, request: Request) -> dict:
    """Take out a module attached as ``name`` (the name it is held under)."""
    model = _ready()
    caller = _caller(request)
    async with _lock:
        if name not in _held:
            raise HTTPException(status_code=404, detail=f"no module is attached as {name!r}")
        _may_change(caller, _held[name][0], f"module {name!r}")
        await model.adetach(name)
        del _held[name]
        _published.pop(name, None)
    return {"status": "ok"}


def _objects(body: bytes, caller: Optional[str]) -> list[str]:
    """The handle objects a request names, refused unless every one is the caller's."""
    keys = json.loads(body)["objects"]
    for key in keys:
        _may_read(caller, key)
    return keys


def _need_sink() -> None:
    if _sink is None:
        raise HTTPException(status_code=404, detail="this server was started without --export-dir")


@app.post("/v1/nnsight/export/flush")
async def export_flush(request: Request) -> dict:
    """Return once the exports of every finished request are in the sink (or, without one, in the workers' files)."""
    model = _ready()
    _caller(request)
    await model.aexport_flush()
    return {"status": "ok"}


@app.post("/v1/nnsight/export/locate")
async def export_locate(request: Request) -> dict:
    """Where to download the objects under handles from. Body: ``{"objects": [handle object, ...]}``.

    Response: ``{"objects": {handle object: [[key, presigned GET URL, or None
    to read through ``/v1/nnsight/export/range``], ...]}}``, one object per
    worker that wrote the request's exports. Only the caller's own are located.
    """
    _ready()
    _need_sink()
    handles = _objects(await request.body(), _caller(request))
    found = {}
    for handle in handles:
        keys = [key for key, _ in await asyncio.to_thread(_sink.listing, handle + "/")]
        found[handle] = [[key, _sink.url(key)] for key in sorted(keys)]
    return {"objects": found}


@app.post("/v1/nnsight/export/range")
async def export_range(request: Request) -> Response:
    """Bytes of one object. Body: ``{"object": key, "start": int, "length": int}``."""
    _ready()
    _need_sink()
    caller = _caller(request)
    body = json.loads(await request.body())
    _may_read(caller, body["object"], _OBJECT)
    try:
        data = await asyncio.to_thread(_sink.read, body["object"], int(body["start"]), int(body["length"]))
    except KeyError:
        raise HTTPException(status_code=410, detail="this export is gone: it expired, or was acknowledged and deleted")
    return Response(content=data, media_type="application/octet-stream")


@app.post("/v1/nnsight/export/ack")
async def export_ack(request: Request) -> dict:
    """Mark handles' objects downloaded: they are deleted `_grace` seconds from now. Body: ``{"objects": [handle object, ...]}``."""
    _ready()
    _need_sink()
    for handle in _objects(await request.body(), _caller(request)):
        _acked[handle] = time.time() + _grace
    return {"grace": _grace}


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
    published = [held for held, (by, _) in _held.items() if by is None]

    try:
        prompts, params, lora_requests = pickle.loads(await request.body())
    except Exception as exception:
        logger.exception("Failed to read the trace's requests")
        return _payload({}, capture_exception(exception))

    engine = model.vllm_entrypoint

    # Where each invoke's exports go: set here, over anything the client sent.
    targets = [f"{_prefix(owner)}/{uuid.uuid4().hex}" for _ in prompts]

    async def run_invoke(prompt: Any, param: Any, lora_request: Any, target: str) -> Optional[dict]:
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
        # With the aliases, the only module names an nnengine program request may bind (`NNEngineRunnerBridge._modules`).
        param.extra_args["nnsight_published"] = published
        if _sink is not None:
            param.extra_args["nnsight_export"] = target
        else:
            param.extra_args.pop("nnsight_export", None)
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
        run_invoke(prompt, param, lora_requests[index] if lora_requests else None, targets[index])
        for index, (prompt, param) in enumerate(zip(prompts, params))
    ]
    # A running request holds its owner's lease: expiry leaves its edits and modules be.
    _busy[owner] += 1
    try:
        results = await asyncio.gather(*tasks, return_exceptions=True)
    finally:
        _busy[owner] -= 1
        if not _busy[owner]:
            del _busy[owner]
        if owner is not None:
            _seen[owner] = time.monotonic()

    # Every run's saves, in order, merged as the local push merges them. Capture any
    # exception from `run_invoke` as the deferred error alongside worker intervention
    # errors.
    runs: list = []
    first_error = None
    for result, target in zip(results, targets):
        if isinstance(result, BaseException):
            logger.exception("Generation failed", exc_info=result)
            if first_error is None:
                first_error = capture_exception(result)
            continue
        if result is None:
            continue
        sequences = result["sequences"]
        for index in sorted(sequences):
            if _sink is not None:
                _handles(sequences[index]["saves"], f"{target}/{index}")
            runs.append(sequences[index]["saves"])
        # Skip a stop: the client does not raise it, so it would hide a real error.
        error = result["error"]
        if error is not None and not error["is_control_flow"] and first_error is None:
            first_error = error

    # The client raises before binding, so send no saves.
    saves = {} if first_error else merge_run_saves(runs)
    return _payload(saves, first_error)
