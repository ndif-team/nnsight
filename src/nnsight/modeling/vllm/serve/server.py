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
import os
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

# Exports. A trace's export records name bytes in the workers' local files; the
# server hands the client a handle instead and adds the record to its owner's
# open batch, which `_pack` writes into one object of the sink (`nnsight.sink`)
# and then frees from the local files. A handle names its object and tensor;
# the object's key starts with its owner's prefix (`_prefix`), which is how
# the server tells whose it is. An object goes `_grace` seconds after its owner
# acknowledges it, and `_expiry` seconds after it was written in any case.
_sink: Any = None
_grace: float = 600.0
_expiry: float = 86400.0
_pack_every: float = 30.0
_batches: dict[Optional[str], dict] = {}  # owner -> {"key": object key, "records": [[name, record]]}
_acked: dict[str, float] = {}  # object key -> when to delete it
_packing = asyncio.Lock()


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


_KEY = re.compile(r"(operator|[0-9a-f]{32})/[0-9a-f]{32}\.safetensors")


def _may_read(caller: Optional[str], key: str) -> None:
    # A key of exactly the form `_issue` makes: no other path inside the sink passes.
    if not isinstance(key, str) or not _KEY.fullmatch(key) or (caller is not None and key.split("/")[0] != _prefix(caller)):
        raise HTTPException(status_code=403, detail="this export belongs to another owner")


def _pending(key: str) -> str:
    """The file that lists an open batch's records, so a restarted server still packs them."""
    return os.path.join(_model._export_dir, "pending", key + ".jsonl")


def _issue(value: Any, owner: Optional[str]) -> None:
    """Replace every export record in ``value`` with a handle to it, in place, and add the record to ``owner``'s batch."""
    from vllm.outputs import CompletionOutput, RequestOutput

    if isinstance(value, dict):
        # A record names a file and offset; a handle names a key (a list), with
        # its shape and dtype under tensor parallelism and alone under pipeline
        # parallelism (`pp_interleaver`).
        if ("file" in value and "offset" in value) or isinstance(value.get("key"), list):
            batch = _batches.get(owner)
            if batch is None:
                batch = _batches[owner] = {"key": f"{_prefix(owner)}/{uuid.uuid4().hex}.safetensors", "records": []}
                os.makedirs(os.path.dirname(_pending(batch["key"])), exist_ok=True)
            name = f"t{len(batch['records'])}"
            batch["records"].append([name, dict(value)])
            with open(_pending(batch["key"]), "a") as pending:
                pending.write(json.dumps([name, value]) + "\n")
            tags = {k: v for k, v in value.items() if k not in ("file", "offset", "key", "rows", "rank", "shape", "dtype")}
            value.clear()
            value.update({"object": batch["key"], "tensor": name, **tags})
            return
        for item in value.values():
            _issue(item, owner)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _issue(item, owner)
    elif isinstance(value, (RequestOutput, CompletionOutput)):
        # Set by the engine only on an output whose request saved something.
        _issue(getattr(value, "saves", None), owner)
        if isinstance(value, RequestOutput):
            _issue(value.outputs, owner)


def _upload(key: str, records: list) -> None:
    """Write one batch's tensors from the local files into a sink object, then free them locally."""
    from ....sink import tensors_object
    from ..store import free, pieces

    tensors, extents = [], []
    for name, record in records:
        try:
            found, many = pieces(record, _model._export_dir)
        except (KeyError, ValueError):
            logger.exception("Export %s of %s was never written; leaving it out", name, key)
            continue
        for index, (path, offset, length, shape, dtype) in enumerate(found):
            tensors.append((f"{name}.{index}" if many else name, (path, offset, length), shape, dtype))
            extents.append((path, offset, length))
    stream, size = tensors_object(tensors)
    with stream:
        _sink.put(key, stream, size)
    free(extents)
    os.unlink(_pending(key))


async def _pack(owners: Optional[list] = None) -> None:
    """Write the open batches of ``owners`` (every owner by default) into the sink."""
    async with _packing:
        taken = [_batches.pop(owner) for owner in (list(_batches) if owners is None else owners) if owner in _batches]
        if not taken:
            return
        # Taken before the flush: every record in them came from a finished
        # request, whose writes the flush waits for.
        await _model.aexport_flush()
        for batch in taken:
            await asyncio.to_thread(_upload, batch["key"], batch["records"])


async def _pack_for(key: str) -> None:
    """Pack the batch ``key`` names if it is still open."""
    for owner, batch in list(_batches.items()):
        if batch["key"] == key:
            await _pack([owner])


def _recover() -> None:
    """Pack the batches a previous server process left open."""
    directory = os.path.join(_model._export_dir, "pending")
    for root, _, files in os.walk(directory):
        for name in files:
            path = os.path.join(root, name)
            key = os.path.relpath(path, directory).removesuffix(".jsonl")
            with open(path) as pending:
                records = [json.loads(line) for line in pending if line.endswith("\n")]
            try:
                _upload(key, records)
            except Exception:
                logger.exception("Failed to pack the export batch %s left by a previous run", key)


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
        if written < now - _expiry or _acked.get(key, now + 1) <= now:
            await asyncio.to_thread(_sink.delete, key)
            _acked.pop(key, None)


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
        await asyncio.to_thread(_recover)
        tasks += [_forever(_pack_every, _pack), _forever(min(60.0, _grace / 4, _expiry / 4), sweep)]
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
    keys = json.loads(body)["objects"]
    for key in keys:
        _may_read(caller, key)
    return keys


def _need_sink() -> None:
    if _sink is None:
        raise HTTPException(status_code=404, detail="this server was started without --export-dir")


@app.post("/v1/nnsight/export/flush")
async def export_flush(request: Request) -> dict:
    """Return once the caller's exports are in the sink, readable by their handles."""
    model = _ready()
    caller = _caller(request)
    if _sink is None:
        await model.aexport_flush()
    else:
        await _pack([caller])
    return {"status": "ok"}


@app.post("/v1/nnsight/export/locate")
async def export_locate(request: Request) -> dict:
    """Where to download objects from. Body: ``{"objects": [key, ...]}``.

    Response: ``{"urls": {key: presigned GET URL, or None to read through
    ``/v1/nnsight/export/range``}}``. Only the objects of the caller's owner
    are located; one still open is packed first.
    """
    _ready()
    _need_sink()
    keys = _objects(await request.body(), _caller(request))
    for key in keys:
        await _pack_for(key)
    return {"urls": {key: _sink.url(key) for key in keys}}


@app.post("/v1/nnsight/export/range")
async def export_range(request: Request) -> Response:
    """Bytes of one object. Body: ``{"object": key, "start": int, "length": int}``."""
    _ready()
    _need_sink()
    caller = _caller(request)
    body = json.loads(await request.body())
    _may_read(caller, body["object"])
    await _pack_for(body["object"])
    try:
        data = await asyncio.to_thread(_sink.read, body["object"], int(body["start"]), int(body["length"]))
    except KeyError:
        raise HTTPException(status_code=410, detail="this export is gone: it expired, or was acknowledged and deleted")
    return Response(content=data, media_type="application/octet-stream")


@app.post("/v1/nnsight/export/ack")
async def export_ack(request: Request) -> dict:
    """Mark objects downloaded: each is deleted `_grace` seconds from now. Body: ``{"objects": [key, ...]}``."""
    _ready()
    _need_sink()
    keys = _objects(await request.body(), _caller(request))
    for key in keys:
        await _pack_for(key)
        _acked[key] = time.time() + _grace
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
    if _sink is not None:
        _issue(saves, owner)
    return _payload(saves, first_error)
