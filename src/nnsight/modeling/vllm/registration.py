"""Interventions that stay on the engine and run for every request.

A trace ships its block to the worker on the request it rides, so a sweep of a
thousand prompts serializes and deserializes the same block a thousand times, and
only requests that *are* nnsight traces are touched at all.

A registration inverts that. The block goes to the worker once and stays there;
from then on every request the engine runs gets its own copy of it — including
requests submitted by something that has never heard of nnsight, an OpenAI-API
client on the same server. Each copy keeps its own scope, so what it saves is
that request's own, and it comes back on that request's ``RequestOutput`` —
``output.saves`` — by the same collect a traced value uses, then is dropped.

Example:
    >>> model = VLLM("meta-llama/Llama-3.1-8B", dispatch=True)
    >>>
    >>> with model.edit() as (tracer, edit):                    # doctest: +SKIP
    ...     hidden = model.model.layers[16].output[0].save()
    >>>
    >>> outputs = model.vllm_entrypoint.generate(prompts, sampling)  # doctest: +SKIP
    >>> outputs[5].saves["hidden"].shape                        # doctest: +SKIP
    >>>
    >>> edit.clear()                                            # doctest: +SKIP

The block is written exactly like a trace body — the same envoy tree, the same
``.save()``. What it cannot do is anything that belongs to one particular
request: there is no prompt to invoke, so ``tracer.invoke(...)`` has no meaning
here, and the block applies to whatever the engine happens to run.

Prefix caching
--------------
nnsight builds its engines with ``enable_prefix_caching=False``. With it on, two
things follow for a registered block, and `bind_edits` answers the first:

* The key/value blocks a request fills hold whatever the edits it ran wrote. So
  a request is given a ``cache_salt`` derived from the set of edits it runs:
  requests running the same set share cached blocks, and no request is served
  blocks filled under a different set, or under none.
* A token served from the cache has no forward pass, so the block sees only the
  rows after the cached prefix: at least the prompt's last token, and every
  generated token.

Sharing the cache is therefore sound for a block that

* writes to each token as a function of that token's own prefix and position,
  the same way in the prefill and in every generation step (a steering vector
  added to every token, a direction removed from every token), and
* reads only rows that run (the prompt's last token, the generated tokens).

A block outside that takes ``model.edit(cache=False)``: a request running it
recomputes its whole prompt and shares its blocks with no other request. That
is the case for a block that reads an absolute prompt position or reduces over
the whole prompt, and for one that writes only at the prompt's last token or
only while generating, when a later request may continue the same conversation.

The salt is attached where nnsight submits the request: the synchronous engine
(every request it runs) and ``model.generate`` on an async engine. A request
handed directly to an async engine's ``vllm_entrypoint.generate`` is not salted.
"""

from __future__ import annotations

import copy
import hashlib
import inspect
import json
import secrets
import uuid
import warnings
from collections.abc import Mapping
from types import CodeType
from typing import TYPE_CHECKING, Any

from ...intervention.errors import raise_deferred
from ...intervention.interleaver import Mediator
from ...intervention.serialization import dumps
from ...tracing.backend import Backend
from ...tracing.tracer import skip_context, skippable
from .tracer import VLLMTracer

if TYPE_CHECKING:
    from .vllm import VLLM

#: Prompts `Registration.check` runs a vectorized edit on: unequal lengths, so one step holds requests of different sizes.
_CHECK_PROMPTS = ["a", "a b c d", "a b c d e f g"]

#: How an edit runs, `VLLM.edit`'s private ``_form``, as ``(batched, vectorized, fallback)``.
#: ``auto`` (the default) runs the block vectorized when it is in the fixed form and
#: once per request otherwise; the other three force one way, for measuring them apart.
FORMS = {
    "auto": (False, True, True),
    "request": (False, False, False),
    "vectorized": (False, True, False),
    "batched": (True, False, False),
}


def _refusal(outputs: Any) -> dict | None:
    """The `NotVectorizable` error among a check's outputs, raising any other error they carry."""
    for output in outputs:
        # Set by the engine only on a request whose blocks left a save or an error.
        error = getattr(output, "nnsight_error", None)
        if error and error["type_name"] == "NotVectorizable":
            return error
        raise_deferred(error)
    return None


def _warn_per_request(error: dict) -> None:
    """Say that an edit fell back to running once per request, and which line made it."""
    warnings.warn(
        f"this edit runs once per request, because it is outside the vectorized form: {error['message']}\n"
        f"{error['traceback']}",
        stacklevel=3,
    )


def bind_edits(prompt: Any, params: Any, installed: list["Registration"]) -> tuple[Any, Any]:
    """Fix which installed edits a request runs, and salt its prefix-cache hashes by them.

    Returns ``(prompt, params)`` to submit in place of the ones given:

    * ``params.extra_args["nnsight_registrations"]`` lists the ids of the edits
      the request runs, resolved here from ``installed`` and the names the
      request asked for (``extra_args["nnsight_edits"]``), or kept from the
      request's own list of ids when it brings one (`Registration.check`, which
      runs one edit alone), less any no longer installed. The worker runs
      exactly those, so an edit installed or cleared between submission and
      scheduling cannot make the request run a set its salt does not name.
    * With at least one edit, ``prompt["cache_salt"]`` is a hash of those ids and
      of any salt the caller set. vLLM mixes it into the request's block hashes
      (see the module docstring).
    * With an edit installed ``cache=False`` among them, the salt is unique to
      this request and the request does not read the prefix cache.

    A request with no sampling params (a pooling request) carries no
    ``extra_args`` and is returned as given.
    """
    from vllm import SamplingParams

    if not isinstance(params, SamplingParams):
        return prompt, params
    extra_args = params.extra_args or {}
    wanted = extra_args.get("nnsight_edits")
    chosen = extra_args.get("nnsight_registrations")
    active = [
        edit for edit in installed
        if (edit.id in chosen if chosen is not None else edit.name is None or wanted is None or edit.name in wanted)
    ]
    # A copy: the caller may submit the same params again under other edits.
    params = copy.copy(params)
    params.extra_args = {**extra_args, "nnsight_registrations": [edit.id for edit in active]}
    if not active:
        return prompt, params

    if isinstance(prompt, str):
        prompt = {"prompt": prompt}
    if not isinstance(prompt, Mapping):
        raise TypeError(
            f"cannot salt a {type(prompt).__name__} prompt for the installed edits; "
            "pass a string or one of vLLM's prompt dicts."
        )
    parts = {"edits": sorted(edit.id for edit in active), "salt": prompt.get("cache_salt")}
    if not all(edit.cache for edit in active):
        parts["request"] = secrets.token_hex(16)
        params.skip_reading_prefix_cache = True
    salt = hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()
    return {**prompt, "cache_salt": salt}, params


def _warn_if_prefix_caching(model: "VLLM") -> None:
    """Say so if the engine will serve some tokens without a forward pass.

    A prefix-cached token never runs, so no hook fires for it and a registered
    block sees only the rows after the cached prefix, with no error. That is
    what a block reading the last prompt token or the generated tokens needs,
    and wrong for one that reads earlier positions; the second kind takes
    ``cache=False`` (see the module docstring). Said when an edit is installed
    to share the cache on an engine built with caching on.
    """
    engine = model.vllm_entrypoint
    if engine is None:
        return
    try:
        core = getattr(engine, "llm_engine", engine)
        cache_config = core.vllm_config.cache_config
    except AttributeError:
        return
    if getattr(cache_config, "enable_prefix_caching", False):
        warnings.warn(
            "This engine was built with prefix caching on, so tokens served from "
            "the cache never run a forward pass and this edit sees only the rows "
            "after a cached prefix (always the prompt's last token and the "
            "generated tokens), with no error. If it reads earlier prompt "
            "positions, or writes only at some positions or steps, install it "
            "with model.edit(cache=False).",
            # execute -> Backend.__call__ -> Tracer.__exit__ -> this exit -> caller.
            stacklevel=6,
        )


def collective(model: "VLLM", method: str, args: tuple) -> Any:
    """Call ``method`` on every worker of ``model``'s engine, however it reaches them."""
    engine = model.vllm_entrypoint
    # The sync entrypoint keeps the engine one level down; the async one is
    # already the engine.
    core = getattr(engine, "llm_engine", engine)
    return core.collective_rpc(method, args=args)


def rpc(model: "VLLM", method: str, *args: Any) -> list:
    """Reach every worker from an ordinary statement.

    The async engine's ``collective_rpc`` is a coroutine instead, and there is
    no safe way to finish one from here: driving it on a loop of our own
    deadlocks against the loop the engine is already running on. So this
    refuses rather than returning a coroutine nobody awaits, which would leave
    the call unmade with nothing saying so.
    """
    result = collective(model, method, args)
    if inspect.iscoroutine(result):
        result.close()
        raise NotImplementedError(
            f"{method} has to reach the engine's workers, and on an async "
            "engine (mode='async') that call is a coroutine, which can only "
            "be awaited from inside the loop the engine already runs on. Use "
            "the awaited forms there: `async with model.edit()`, "
            "`await edit.aclear()`, `await model.aclear_edits()`, "
            "`await model.aattach(...)`."
        )
    return result


async def arpc(model: "VLLM", method: str, *args: Any) -> list:
    """`rpc` from inside a running event loop, where awaiting is possible.

    Which is the only place it is: the engine's machinery binds to whichever
    loop first drives it, so a loop of our own on another thread never gets an
    answer (``run_coroutine_threadsafe`` times out), and the engine exposes no
    loop to target instead.
    """
    result = collective(model, method, args)
    if inspect.isawaitable(result):
        return await result
    return result


class Registration:
    """A handle on a block the engine is running for every request.

    Returned by [`VLLM.edit`][nnsight.modeling.vllm.vllm.VLLM.edit] and live
    until `clear`.

    There is nothing to read here. What a registered block saves comes back on
    the ``RequestOutput`` of the request it ran on, as ``output.saves``, by the
    same collect that carries a traced value — so the values arrive where the
    request that produced them already is, and are dropped as they go. Nothing
    accumulates for as long as somebody is reading the outputs, which on the
    synchronous engine is every request there is.

    A plain ``with`` is synchronous-engine only: installing the block is a
    ``collective_rpc``, which on ``mode="async"`` is a coroutine there is no safe
    way to finish from a plain statement, so the exit raises there rather than
    silently not installing it. On an async engine use ``async with`` and
    `aclear`, which can await that trip from inside the loop it is already on.

    Attributes:
        model: The engine this is registered on.
        id: The engine-wide id for this registration, used to address it in the
            worker.
        name: The name it was installed under, or ``None``. A request that asks
            for particular edits (``edits=[...]``) runs the named ones it lists
            and every unnamed one; a request that asks for none runs them all.
        cache: Whether a request running this edit shares prefix-cached blocks
            with other requests running the same edits (see `bind_edits`).
        form: How the engine runs it, a key of `FORMS`.
        batched: Whether the engine runs it once per step over its requests
            rather than once per request (see ``batched``).
        vectorized: Whether it is a block written for one request that the
            engine runs once per step over its requests (see ``vectorized``).
            Set to ``False`` when an ``auto`` edit falls back to once per request.
    """

    def __init__(
        self,
        model: "VLLM",
        id: str,
        name: str | None = None,
        cache: bool = True,
        form: str = "auto",
    ) -> None:
        self.model = model
        self.id = id
        self.name = name
        self.cache = cache
        self.form = form
        self.batched, self.vectorized, self._fallback = FORMS[form]
        self.cleared = False
        # The owner key it was installed under on an nnsight-serve server; None
        # when the operator published it, or on an engine without a server.
        self.owner: str | None = None
        # That owner's attached names -> the names the engine holds them under.
        self.aliases: dict | None = None

    def put(self, payload: bytes) -> dict | None:
        """Install the block and, when vectorized, check it on the engine (see `check`).

        A block outside the vectorized form is installed again to run once per
        request when the form is ``auto``, and refused otherwise. Returns the
        refusal it fell back on, or ``None``.
        """
        self.install(payload)
        self.model._installed_edits.append(self)
        if not self.vectorized:
            return None
        refusal = self.check()
        if refusal is not None:
            self._per_request(refusal)
            self.install(payload)
            self.model._installed_edits.append(self)
        return refusal

    async def aput(self, payload: bytes) -> dict | None:
        """`put`, awaited."""
        await self.ainstall(payload)
        self.model._installed_edits.append(self)
        if not self.vectorized:
            return None
        refusal = await self.acheck()
        if refusal is not None:
            self._per_request(refusal)
            await self.ainstall(payload)
            self.model._installed_edits.append(self)
        return refusal

    def outside(self, refusal: dict) -> None:
        """Install a block whose source is outside the vectorized form once per request, or refuse it.

        A refused block was never installed, so it is cleared already: nothing of it runs.
        """
        if not self._fallback:
            self._forget()
        self._per_request(refusal)
        self.form = "request"

    def _per_request(self, refusal: dict) -> None:
        """Turn a refused vectorized edit, already taken off the engine, into a once-per-request one."""
        if not self._fallback:
            raise_deferred(refusal)
        self.vectorized = False
        self.cleared = False

    def install(self, payload: bytes) -> None:
        """Put the block on the engine. The seam a serve client replaces."""
        rpc(self.model, "nnsight_register", self.id, payload, self.name, self.batched, self.vectorized, self.aliases)

    async def ainstall(self, payload: bytes) -> None:
        """`install`, awaited."""
        await arpc(
            self.model, "nnsight_register", self.id, payload, self.name, self.batched, self.vectorized, self.aliases
        )

    def check(self) -> dict | None:
        """Run a vectorized edit on the engine once, before any request of the user's does.

        Three prompts of different lengths, two tokens each (``ignore_eos``,
        so an end-of-sequence token cannot skip the decode step): a prefill and
        a decode step with requests of unequal length in one worker. They run
        this edit alone, so the other installed edits neither run on them nor
        fail this one. A block in the fixed form is straight-line code, so this
        run makes every call any later run makes. A block outside the form is
        taken off the engine again and its `NotVectorizable` error returned;
        any other error takes it off and is raised where the edit was written.
        """
        try:
            refusal = _refusal(self.model.generate(_CHECK_PROMPTS, **self._check_params()))
        except Exception:
            self.clear()
            raise
        if refusal is not None:
            self.clear()
        return refusal

    async def acheck(self) -> dict | None:
        """`check`, awaited."""
        try:
            refusal = _refusal(await self.model.generate(_CHECK_PROMPTS, **self._check_params()))
        except Exception:
            await self.aclear()
            raise
        if refusal is not None:
            await self.aclear()
        return refusal

    def _check_params(self) -> dict:
        """The sampling settings of `check`'s requests; the ids they carry are the edits they run (see `bind_edits`)."""
        # No one reads what the check exports: the worker frees it when the prompt ends.
        return dict(
            max_tokens=2, temperature=0.0, ignore_eos=True,
            extra_args={"nnsight_registrations": [self.id], "nnsight_export": None},
        )

    def uninstall(self) -> None:
        """Take the block off the engine. The other half of the seam."""
        rpc(self.model, "nnsight_clear_registered", self.id)

    async def auninstall(self) -> None:
        """`uninstall`, awaited."""
        await arpc(self.model, "nnsight_clear_registered", self.id)

    def clear(self) -> None:
        """Stop running the block and drop anything it has not handed back.

        Use `aclear` on an async engine, whose workers can only be reached from
        inside the loop.
        """
        if self.cleared:
            return
        self.uninstall()
        self._forget()

    async def aclear(self) -> None:
        """`clear`, awaited — the async engine's form."""
        if self.cleared:
            return
        await self.auninstall()
        self._forget()

    def _forget(self) -> None:
        """Mark this cleared and drop it from the model's list of installed edits."""
        self.cleared = True
        if self in self.model._installed_edits:
            self.model._installed_edits.remove(self)

    def __repr__(self) -> str:
        state = "cleared" if self.cleared else "active"
        name = f" {self.name!r}" if self.name is not None else ""
        return f"<Registration{name} {self.id} ({state})>"


class ServeRegistration(Registration):
    """A block installed on an [nnsight-serve][nnsight.modeling.vllm.serve.server] engine.

    The same handle, over HTTP: the client has no engine to ``collective_rpc``
    into — it holds a meta model and no weights — so the block goes to the
    server, which installs it on the engine it holds. What it saves rides the
    request it ran on, which for a serve client means ``tracer.result.saves`` of
    a trace sent to that same server.
    """

    def __init__(
        self,
        model: "VLLM",
        id: str,
        host: str,
        api_key: str | None = None,
        name: str | None = None,
        form: str = "auto",
    ) -> None:
        super().__init__(model, id, name=name, form=form)
        self.host = host.rstrip("/")
        self.api_key = api_key

    def _register_path(self) -> str:
        """The install route, carrying the form, and the name when there is one, as query parameters."""
        from urllib.parse import urlencode

        query = {"form": self.form}
        if self.name is not None:
            query["name"] = self.name
        return f"/v1/nnsight/register/{self.id}?{urlencode(query)}"

    def _post(self, path: str, content: bytes = b"") -> dict:
        from .serve import http

        http.keep_alive(self.host, self.model.owner, self.api_key)
        return http.post(self.host, path, content, self.api_key, self.model.owner)

    async def _apost(self, path: str, content: bytes = b"") -> dict:
        from .serve import http

        http.keep_alive(self.host, self.model.owner, self.api_key)
        return await http.apost(self.host, path, content, self.api_key, self.model.owner)

    def put(self, payload: bytes) -> dict | None:
        """Install on the server, which checks a vectorized edit on its engine (`Registration.put`)."""
        return self._settled(self._post(self._register_path(), payload))

    async def aput(self, payload: bytes) -> dict | None:
        """`put`, awaited."""
        return self._settled(await self._apost(self._register_path(), payload))

    def _settled(self, reply: dict) -> dict | None:
        """Raise the server's install error, or record the install and return the refusal it fell back on."""
        raise_deferred(reply["error"])
        self.vectorized = reply["vectorized"]
        self.model._installed_edits.append(self)
        return reply["refusal"]

    def uninstall(self) -> None:
        self._post(f"/v1/nnsight/register/{self.id}/clear")

    async def auninstall(self) -> None:
        await self._apost(f"/v1/nnsight/register/{self.id}/clear")

    def __repr__(self) -> str:
        state = "cleared" if self.cleared else "active"
        name = f" {self.name!r}" if self.name is not None else ""
        return f"<Registration{name} {self.id} on {self.host} ({state})>"


class RegisteringTracer(VLLMTracer):
    """Capture a block and leave it on the engine instead of running it once.

    The counterpart of [`EditingTracer`][nnsight.intervention.editing.EditingTracer]
    for a runtime whose model lives in another process: an edit is replayed by
    the envoy that stores it, which on vLLM would leave it in the client, where
    there are no weights. This sends the block across instead, and hands back a
    [`Registration`][nnsight.modeling.vllm.registration.Registration] to switch it
    off again with.
    """

    def __init__(
        self,
        model: "VLLM",
        *,
        backend: Backend | None = None,
        serve: str | None = None,
        api_key: str | None = None,
        name: str | None = None,
        cache: bool = True,
        form: str = "auto",
    ) -> None:
        super().__init__(model, "__call__", backend=backend)
        # How the engine runs the block, a key of `FORMS`. See `VLLM.edit`.
        self._form = form
        self._model = model
        # Where the block goes: this process's engine, or an nnsight-serve one.
        self._serve = serve
        self._api_key = api_key
        # What requests address it by, if anything. See `VLLM.edit`.
        self._name = name
        # Whether its requests share prefix-cached blocks. See `bind_edits`.
        self._cache = cache
        self.registration: Registration | None = None
        # Set by `execute`, sent by whichever exit ran.
        self._payload: bytes | None = None
        # Set by `execute`: why the block's source is outside the vectorized form, if it is.
        self._refusal: dict | None = None

    def _handle(self) -> Registration:
        """The handle for this install, addressed at whatever holds the engine."""
        # Not id(self): this tracer is a temporary, so the next edit() can be
        # allocated at the same address and collide with this one — which the
        # worker would read as a re-registration, overwriting the first block and
        # handing both handles the same values.
        id = f"registration-{uuid.uuid4().hex}"
        if self._serve is not None:
            return ServeRegistration(
                self._model, id, self._serve, api_key=self._api_key, name=self._name, form=self._form
            )
        return Registration(self._model, id, name=self._name, cache=self._cache, form=self._form)

    def __enter__(self) -> tuple["RegisteringTracer", Registration]:
        """Enter the block, binding the tracer and the handle that ends it.

        Both, the way [`Envoy.edit`][nnsight.intervention.envoy.Envoy.edit] binds
        ``(tracer, edited)``: a registered block is still a trace body, and the
        tracer is what carries ``iter``/``all``, without which the block could
        only ever see a request's first forward — its prefill — and never the
        steps it generates::

            with model.edit() as (tracer, edit):
                readouts = nnsight.save([])
                for step in tracer.all():
                    readouts.append(model.model.layers[16].output[0][-1])
        """
        # Mirror Tracer.__enter__ directly (not via super()) so capture and the
        # skip guard see the user's frame at the same depth, as EditingTracer does.
        self.capture()
        if skippable(self.node):
            skip_context(self)
        self.registration = self._handle()
        return self, self.registration

    async def __aenter__(self) -> tuple["RegisteringTracer", Registration]:
        """`__enter__`, for ``async with`` — the form an async engine needs.

        Spelled out rather than delegating to `__enter__`: both `capture` and the
        skip guard read the caller's frame at a fixed depth, so going through
        another call would hand them this method's frame — `capture` would find no
        ``with`` block at all, and `skip_context` would arm the wrong frame and
        let the body run here as well as on the workers.
        """
        self.capture()
        if skippable(self.node):
            skip_context(self)
        self.registration = self._handle()
        return self, self.registration

    def __exit__(self, *exception: Any) -> bool:
        handled = super().__exit__(*exception)
        if self._payload is not None:
            payload, self._payload = self._payload, None
            refusal = self._outside()
            refusal = self.registration.put(payload) or refusal
            if refusal is not None:
                _warn_per_request(refusal)
        return handled

    def _outside(self) -> dict | None:
        """A vectorized edit whose source `execute` found outside the form runs once per request."""
        refusal, self._refusal = self._refusal, None
        if refusal is not None and self.registration.vectorized:
            self.registration.outside(refusal)
            return refusal
        return None

    async def __aexit__(self, *exception: Any) -> bool:
        """Capture as usual, then await the send.

        The block is prepared by `execute` either way; only the trip to the
        workers differs, and on an async engine that trip has to be awaited from
        inside the loop.
        """
        handled = super().__exit__(*exception)
        if self._payload is not None:
            payload, self._payload = self._payload, None
            refusal = self._outside()
            refusal = await self.registration.aput(payload) or refusal
            if refusal is not None:
                _warn_per_request(refusal)
        return handled

    def execute(self, code: CodeType) -> None:
        """Prepare the block for the workers rather than running it here.

        Only prepared: the send happens in ``__exit__``/``__aexit__``, because
        whether it can be awaited depends on which of the two ran.

        It goes to every rank, so each builds the same per-request copies and
        their reads stay in step — which is what a sharded model's gathers need.

        ``copy`` is left off: the worker builds a fresh mediator per request from
        this template, so each request already has a scope of its own, and the
        block's saves have to land in it for the collect to find them.
        """
        model = self._model
        # A serve client has no engine of its own — a meta model and no weights —
        # and the block is going to the server's. Dispatching here would build one.
        if self._serve is None and not model.dispatched:
            model.dispatch()
        if self._cache:
            _warn_if_prefix_caching(model)

        template = Mediator(
            code,
            self.info.frame.f_globals,
            dict(self.info.frame.f_locals),
            node=self.node,
        )
        self._payload = dumps(template, tree=model)
        from .form import outside_form

        # Read while the caller's frame is live: which names come from outside the block.
        self._refusal = outside_form(self.node, self.info.frame)
