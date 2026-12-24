"""Run interventions inside vLLM's worker, against the real weights.

This is where a trace written in another process actually happens. The runner
builds its own [`VLLM`][nnsight.modeling.vllm.vllm.VLLM] over the module vLLM
loaded, so the module tree here has the same paths the client wrote against; a
worker arriving on a request then resolves straight onto the real modules.

Three points on vLLM's own path carry it:

* ``prepare_inputs`` — vLLM has just laid out this step's batch, so new requests
  hand over their workers and every worker's token span is recomputed.
* ``execute_model`` — the forward, run with the interleaver open so hooks serve
  the parked workers.
* ``sample`` — the logits and the sampled ids, one row per request. Neither
  passes through a module, so they are offered to workers directly by location.

Workers run as greenlets on this thread. ``prepare_inputs`` is called from
``execute_model``, and hooks fire on whichever thread runs the forward, so the
worker and the model take strict turns on one thread — there is nothing to
synchronize *during the forward*. Collection (``collect_nnsight``) runs on that
thread too, between steps, which is what lets it resume a worker to serve
``tracer.result`` or unwind it.
"""

from __future__ import annotations

import collections
import copy
import re
import warnings
from typing import TYPE_CHECKING, Any, Callable, Optional

import torch
from vllm import envs
from vllm.distributed.parallel_state import get_pp_group, get_tp_group
from vllm.tokenizers import cached_tokenizer_from_config
from vllm.v1.worker.gpu.model_runner import GPUModelRunner
from vllm.v1.worker.gpu.sample.sampler import Sampler

from ....intervention.errors import capture_exception
from ....intervention.interleaver import Mediator, OutOfOrderError, dangling_unwind
from ....intervention.serialization import loads
from ....tracing.tracer import _local, inc
from ..batched import BatchContext, GroupMediator, span_of
from ..vectorized import VectorMediator, _StepItems, split
from ..batching import VLLMBatcher
from ....intervention.coalesce import Coalescer
from ..coalesce import COALESCE, coalesce_enabled, tokenwise
from ..store import EXPORTS, begin_step, object_key, settle
from ..fragments import VLLMFragments
from ..interleaver import VLLMInterleaver
from ..kernel import register_kernels
from ..wire import has_device_tensor, pack, raw
from ..vllm import VLLM

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import NewRequestData, SchedulerOutput
    from vllm.v1.worker.gpu.input_batch import InputBatch


class Request:
    """What this engine carries for one of its requests.

    vLLM names a request ``"{external}-{8 hex}"`` on the way in and an ``n > 1``
    child ``"{index}_{parent}"``, while the engine asks about — and returns —
    the external id; both spellings are parsed here once. ``mediator`` is the
    traced worker, if the request is an nnsight trace; ``copies`` are the
    registered blocks' per-request workers, moved to ``harvested`` once the
    request is over; ``error`` is a payload that failed to deserialize; ``eos``
    is the token id that ends the request (see ``_finish_erred``). ``tracked``
    says the request came with ``extra_args["nnsight_export"]``, the sink object
    its exports go to (``target``; ``None`` to drop them), and ``failed`` that it
    ended with an error the client raises, so its exports are dropped too.
    """

    __slots__ = (
        "id", "stem", "engine_id", "index", "mediator", "copies", "harvested", "error", "eos", "groups", "shelf",
        "tracked", "target", "failed", "eager",
    )

    def __init__(self, request_id: str) -> None:
        self.id = request_id
        # vLLM's suffix is eight hex digits after a dash, and is not added at all
        # under VLLM_DISABLE_REQUEST_ID_RANDOMIZATION; anything else after a dash
        # is the caller's own id.
        suffix = (
            None
            if envs.VLLM_DISABLE_REQUEST_ID_RANDOMIZATION
            else re.search(r"-[0-9a-f]{8}$", request_id)
        )
        self.stem = request_id[: suffix.start()] if suffix else request_id
        index, _, parent = self.stem.partition("_")
        self.engine_id, self.index = (parent, int(index)) if parent and index.isdigit() else (self.stem, 0)
        self.mediator: Any = None
        self.copies: dict[str, Any] = {}
        self.harvested: dict[str, dict] = {}
        self.error: dict | None = None
        self.eos: int | None = None
        # The batched edits it runs (registration ids), which run in a step's
        # group worker rather than a copy of their own, and what they sent it.
        self.groups: list[str] = []
        self.shelf: dict[str, dict] = {}
        self.tracked, self.target, self.failed = False, None, False
        # Asked for eager steps (``eager=True``): on a tapped engine its steps
        # run with no CUDA graph and its workers are served every location.
        self.eager = False

    def __repr__(self) -> str:
        return self.id

    def named(self, ids) -> bool:
        """Whether ``ids`` (the engine's, or the scheduler's) name this request."""
        return self.engine_id in ids or self.stem in ids or self.id in ids

    def key(self, ids) -> tuple[str, int]:
        """``(engine_id, sequence index)`` as the engine that asked about ``ids`` knows it.

        The child reading is taken only when the parent it names is one the engine
        asked about, so an id that merely starts with digits and an underscore is
        not mistaken for somebody's second sequence.
        """
        return (self.engine_id, self.index) if self.engine_id in ids else (self.stem, 0)

    def workers(self) -> list:
        """Registered copies first, so a trace reads what they left behind."""
        return list(self.copies.values()) + ([self.mediator] if self.mediator is not None else [])

    def saves(self) -> dict:
        """The trace's block-scope values that were marked with ``.save()``."""
        return {} if self.mediator is None else _saved(self.mediator)

    def deferred(self) -> dict | None:
        """The request's deferred error, captured for the client, or None.

        The request's own error first — a block that failed to deserialize, or an
        ``edits=`` name nothing is installed under — then the traced block's.
        """
        if self.error is not None:
            return self.error
        return None if self.mediator is None else _error(self.mediator)


def _saved(mediator: Any) -> dict:
    """A worker's block-scope values marked with ``.save()``, here or before it was sent (``presaved``)."""
    marked = mediator.saves or ()
    return {
        name: value
        for name, value in mediator.lcls.items()
        if id(value) in marked or name in mediator.presaved
    }


def _error(mediator: Any) -> dict | None:
    """A worker's exception, captured for the client, or None."""
    return None if mediator.exception is None else capture_exception(mediator.exception)


def owned(persistent_objects: dict, root: Any, aliases: Optional[dict]) -> Any:
    """``persistent_objects`` as one nnsight-serve owner's blocks see them.

    ``aliases`` maps the name an owner attached a module under to the name the
    engine holds it under (``probe`` -> ``probe_<suffix>``; see the server's
    attach route). A block that writes ``model.probe``, or that sent an envoy
    or module under ``model.probe`` by path, reaches the held module. The root
    is a shallow view of the model's envoy with those names added, so the
    model's own envoy is left as every other request sees it.
    """
    if not aliases:
        return persistent_objects
    view = object.__new__(type(root))
    view.__dict__.update(root.__dict__)
    overlay = {f"Envoy:{root.path}": view}
    for name, held in aliases.items():
        envoy = root.__dict__[held]
        view.__dict__[name] = envoy
        for part in envoy.modules():
            path = f"{root.path}.{name}{part.path[len(envoy.path):]}"
            overlay[f"Envoy:{path}"] = part
            overlay[f"Module:{path}"] = part._module
    return collections.ChainMap(overlay, persistent_objects)


class Requests:
    """The workers riding this engine's in-flight requests.

    Two kinds of worker run here. A *traced* one arrives on its request, one per
    request, and goes home when that request finishes. A *registered* one is a
    block left on the engine ahead of time (see
    [`nnsight.modeling.vllm.registration`][nnsight.modeling.vllm.registration]):
    the template is deserialized once, and every request that arrives afterwards
    — whether or not it is an nnsight trace at all — gets a fresh copy with a
    scope of its own, whose saves are kept here until they are collected.

    Attributes:
        requests: Request id -> `Request`, for as long as anything of it is
            still wanted.
        templates: Registration id -> the deserialized block each request's copy
            is built from, so the source is compiled once rather than per request.
        names: Registration id -> the name it was installed under, or ``None``.
            A request that names the edits it wants (``extra_args["nnsight_edits"]``)
            gets copies of those and of every unnamed one; a request that names
            none gets copies of them all.
        release: Called with a request's id when it stops being tracked (see
            `retire`), for what the runner keeps per request outside this table:
            a pipeline stage's round counts and link state. ``None`` when there
            is nothing else to let go of.
        serve: Called with the group workers about to be closed, so a pipeline
            stage hands them the other stages' values that have already
            arrived for their step before they are unwound. ``None`` without
            pipeline parallelism.
        reports: Whether a registered worker's saves go home from this stage
            (`NNsightGPUModelRunner._reports_saves`), so a value is sent once
            however many stages ran the block. ``None`` without pipeline
            parallelism, where every worker's do.
    """

    def __init__(
        self,
        release: Optional[Callable[[str], None]] = None,
        enrol: Optional[Callable[[Any, str, int], None]] = None,
        device: Any = "cpu",
        serve: Callable[[list], None] | None = None,
        reports: Callable[[Any], bool] | None = None,
    ) -> None:
        self.release = release
        self.serve = serve
        self.reports = reports
        #: Told each worker of a new request, with its request id and its place among the request's workers.
        self.enrol = enrol
        self.requests: dict[str, Request] = {}
        # The model's root envoy, for `owned`; set by the runner.
        self.root: Any = None
        self.templates: dict[str, Any] = {}
        self.names: dict[str, str | None] = {}
        # Batched edits (see `..batched`): registration id -> request id -> the
        # block's `batch.state` for that request. The step's group workers, open
        # until the next step is scoped or one of their requests finishes; how
        # many steps have formed groups, which names a group the same on every
        # pipeline stage; where the group's index tensors go.
        self.state: dict[str, dict] = {}
        # Vectorized edits (see `..vectorized`), which are batched edits too:
        # registration id -> whether the block loops over the steps, learned
        # from its first run. Their `state` counts each request's steps.
        self.vectorized: dict[str, bool] = {}
        # The vectorized edits whose `looped` a run has settled: one that ended
        # without an error, or looped before it raised. A stage before the
        # last needs the later stages' values for an edit's run only until then.
        self.learned: set[str] = set()
        self.groups: list = []
        self.serial = 0
        self.device = device
        # Workers whose request is out of the batch (preempted, or waiting for its
        # turn under pipeline parallelism), and the interleaver's counts when that
        # was last noted, so the visits they sit out are kept out of their own
        # count (see `exclude_missed_steps`).
        self.out: set = set()
        self.counts: dict[str, int] = {}
        # Rows in this step's batch, for `unflatten`.
        self.nrows = 0

    def register(
        self,
        registration_id: str,
        payload: bytes,
        persistent_objects: dict,
        name: str | None = None,
        batched: bool = False,
        vectorized: bool = False,
        aliases: Optional[dict] = None,
    ) -> None:
        """Take a block the engine should run for every request from now on.

        ``batched`` runs it once per step over its requests (see ``..batched``)
        rather than once per request. ``vectorized`` does too, for a block
        written for one request (see ``..vectorized``). ``aliases`` are its
        owner's attached names (see `owned`).
        """
        objects = owned(persistent_objects, self.root, aliases)
        self.templates[registration_id] = loads(payload, persistent_objects=objects)
        self.names[registration_id] = name
        if batched or vectorized:
            self.state[registration_id] = {}
        if vectorized:
            self.vectorized[registration_id] = False

    def unregister(self, registration_id: str) -> None:
        """Stop running a block and forget anything it has not handed back."""
        self.templates.pop(registration_id, None)
        self.names.pop(registration_id, None)
        self.close([group for group in self.groups if group.registration == registration_id])
        self.state.pop(registration_id, None)
        self.vectorized.pop(registration_id, None)
        self.learned.discard(registration_id)
        for request in self.requests.values():
            if registration_id in request.groups:
                request.groups.remove(registration_id)
            request.shelf.pop(registration_id, None)
            # A copy may be parked mid-request; dropped without an unwind, it stays.
            self.finish_dangling(request.copies.pop(registration_id, None), quiet=True)
            request.harvested.pop(registration_id, None)

    def add(self, new_requests: list["NewRequestData"], persistent_objects: dict) -> None:
        """Take the worker off each new request that carries one.

        A request with no nnsight payload is another tenant of the same engine and
        runs only the registered blocks — it still occupies tokens in the batch,
        so [`scope`][nnsight.modeling.vllm.model_runners.GPUModelRunner.Requests.scope]
        counts it. A payload that fails to deserialize is recorded as that
        request's error and surfaced at collect, rather than raised inside
        ``execute_model`` where it would take the engine every tenant shares down.

        A request this engine already carries is one vLLM preempted and is
        resuming; its workers continue (the engine replays the tokens they already
        saw inside one recompute step, so a fresh block would be short by exactly
        those steps — `scope` keeps the steps they sat out off their count).
        """
        for data in new_requests:
            if data.req_id in self.requests:
                continue
            request = self.requests[data.req_id] = Request(data.req_id)
            params = data.sampling_params
            request.eos = None if params is None else params.eos_token_id
            extra_args = getattr(params, "extra_args", None) or {}
            # Which installed blocks this request runs: all of them, unless it
            # named the ones it wants — then those, plus every block installed
            # without a name. A name nothing is installed under is the request's
            # error rather than a silent no-op, surfaced at collect like any other.
            wanted = extra_args.get("nnsight_edits")
            if wanted is not None:
                installed = {name for name in self.names.values() if name is not None}
                unknown = [name for name in wanted if name not in installed]
                if unknown:
                    request.error = capture_exception(
                        ValueError(
                            f"edits={list(wanted)!r} names {unknown!r}, but no edit "
                            f"is installed under that name (installed: "
                            f"{sorted(installed)!r}). Install it with "
                            "model.edit(name=...), or drop it from the list."
                        )
                    )
            # The ids the submitter resolved, when it sent them (see
            # `registration.bind_edits`): the request's prefix-cache salt names
            # exactly that set, so it is the set that runs. One cleared since is
            # skipped; one installed since does not run.
            chosen = extra_args.get("nnsight_registrations")
            for registration_id, template in self.templates.items():
                name = self.names.get(registration_id)
                if chosen is not None:
                    if registration_id not in chosen:
                        continue
                elif wanted is not None and name is not None and name not in wanted:
                    continue
                if registration_id in self.state:
                    # Batched: run by each step's group worker (see `scope`).
                    request.groups.append(registration_id)
                    request.shelf[registration_id] = {"saves": {}, "error": None}
                    continue
                # A scope of its own, down to the containers bound outside the
                # block: otherwise every request appends to one list, and each
                # output carries every earlier request's values too.
                scope = {
                    name: value.copy() if isinstance(value, (list, dict, set)) else value
                    for name, value in template.lcls.items()
                }
                copy = Mediator(template.code, template.glbls, scope)
                copy.presaved = set(template.presaved)
                request.copies[registration_id] = copy
            if "nnsight_mediator" in extra_args:
                try:
                    objects = owned(persistent_objects, self.root, extra_args.get("nnsight_aliases"))
                    request.mediator = loads(extra_args["nnsight_mediator"], persistent_objects=objects)
                except Exception as exception:
                    request.error = capture_exception(exception)
            # Where its exports go when it ends (`store.settle`).
            request.eager = bool(extra_args.get("nnsight_eager"))
            request.tracked = "nnsight_export" in extra_args
            request.target = extra_args.get("nnsight_export")
            for mediator in request.workers():
                mediator.export_requests = (request,)
            # Which request a worker rides and which of its workers it is: the
            # same on every pipeline stage, since every stage builds the same
            # copies in the same order, so the stages can name a worker to each
            # other.
            if self.enrol is not None:
                for ordinal, mediator in enumerate(request.workers()):
                    self.enrol(mediator, data.req_id, ordinal)

    def refuse_chunked(self, batch: "InputBatch") -> None:
        """Give a request whose prompt this step only partly prefills its error, not a worker.

        Chunked prefill (off by default on an nnsight engine) splits a prompt
        across steps: a block would see a slice of its prompt now and the rest
        later, and the sample of every chunk but the last is one vLLM discards.
        ``batch`` knows, per row, the prompt's length and how much of it is
        computed before this step.
        """
        for row, request_id in enumerate(batch.req_ids):
            request = self.requests.get(request_id)
            if request is None or request.mediator is None:
                continue
            scheduled = int(batch.num_scheduled_tokens[row])
            prompt = int(batch.prefill_len_np[row])
            if batch.num_computed_prefill_tokens_np[row] + scheduled >= prompt:
                continue
            request.error = capture_exception(
                RuntimeError(
                    f"This request's {prompt}-token prompt was split "
                    f"across steps by chunked prefill ({scheduled} tokens this step), "
                    "so no block could see it whole. nnsight engines disable chunked "
                    "prefill by default; drop enable_chunked_prefill=True, or raise "
                    "max_num_batched_tokens past the prompt length."
                )
            )
            request.mediator = None
            request.copies = {}
            request.groups = []

    def workers(self) -> list:
        """Every worker this engine is carrying, traced and registered alike."""
        return [mediator for request in self.requests.values() for mediator in request.workers()]

    def exclude_missed_steps(self, counts: dict[str, int]) -> None:
        """Keep the visits of the last step out of the count of each worker whose request was not in it.

        The interleaver counts every visit, whichever requests ran; a worker's
        count is meant to be the visits of the steps its own request ran
        (preempted, or under pipeline parallelism waiting for its turn, it ran
        none in that step). So the visits since `scope` noted the counts are
        added to the worker's start. Called at the start of each step, before
        any parked worker is resumed: a resumed worker's next request is
        tagged with its count.
        """
        for mediator in self.out:
            for location, count in counts.items():
                mediator.counts_at_start[location] = mediator.counts_at_start.get(location, 0) + count - self.counts.get(location, 0)
        # Noted again: a step that `scope` does not reach leaves `out` as it is,
        # and the next call then covers that step's visits too.
        if self.out:
            self.counts = dict(counts)

    def scope(self, model: "VLLM", spans: list[tuple[str, int]]) -> None:
        """Point every worker at its own tokens within this step's batch.

        ``spans`` is each scheduled request and its token count, in the order the
        forward's tensors follow. A worker's span is only meaningful for the step
        it was computed in, so every worker's is recomputed: workers whose request
        isn't running now report no group and are dropped from the interleaver, and
        a block that already ran to completion is dropped too, since the
        interleaver starts anything not alive and a finished block must not run a
        second time.
        """
        # Group workers are the previous step's; this step builds its own.
        self.close(list(self.groups))
        workers = self.workers()
        for mediator in workers:
            mediator.batch_group = None

        interleaver = model.interleaver
        scheduled = []
        start = 0

        def take(mediator: Any, row: int | None, group: Any) -> None:
            """Give one worker this request's span, starting it the first time."""
            # A finished block is dropped — its work is done and it must not run
            # again — unless it holds open caches (tracer.cache() observes every
            # step until the request ends). `worker is not None` means started;
            # started-but-not-alive means finished.
            started = mediator.worker is not None
            finished = started and not mediator.alive
            if finished and not mediator.caches:
                return
            mediator.batch_group = group
            mediator.row = row
            scheduled.append(mediator)
            # Which requests run is only settled here, once the forward has
            # already begun, so a worker is started the moment its request is
            # first scheduled rather than on the way into the interleaver.
            if not started:
                # Its saves are marked in a set of its own: the thread's is shared
                # by every request on the engine and never cleared by a trace exit.
                mediator.saves = set()
                try:
                    mediator.start(interleaver)
                    interleaver.started(mediator)
                except Exception as exception:
                    # A block that errors before it first parks (a bad line at
                    # the top) is deferred like one that errors mid-run; the
                    # runner's _finish_erred ends it.
                    if not interleaver.defer_exceptions:
                        raise
                    mediator.exception = exception

        def group(registration_id: str, members: list) -> None:
            """Start one batched edit's worker for this step over ``members`` (request, row, start, tokens, step).

            ``step`` is the step of its own generation a member of a vectorized edit is at.
            """
            spans, offset = [], 0
            for _, _, _, tokens, _ in members:
                spans.append((offset, tokens))
                offset += tokens
            requests = [request for request, *_ in members]
            batch = BatchContext(registration_id, requests, spans, self.state[registration_id], self.device)
            given = (self.templates[registration_id], registration_id, requests, batch)
            rows = span_of([(row, 1) for _, row, _, _, _ in members], self.device)
            name = f"batch-{requests[0].id}-{self.serial}-{len(self.groups)}"
            if registration_id in self.vectorized:
                mediator = VectorMediator(*given, rows=rows, name=name, steps=[step for *_, step in members])
            else:
                mediator = GroupMediator(*given, rows=rows, name=name)
            mediator.export_requests = tuple(requests)
            self.groups.append(mediator)
            if self.enrol is not None:
                self.enrol(mediator, mediator.name, 0)
            take(mediator, None, span_of([(first, tokens) for _, _, first, tokens, _ in members], self.device))

        # A vectorized edit's one worker takes every request that runs it,
        # whatever else the request runs and whatever step of its own
        # generation it is at. A batched edit's takes the requests that run it
        # and nothing else; a request that also runs something else (a trace,
        # another edit) gets a worker of its own for it. Group workers go ahead
        # of the requests' own workers, in the order the edits were installed,
        # so each worker reads what the ones before it left.
        pooled: dict[tuple, list] = {}
        own: list = []
        for row, (request_id, tokens) in enumerate(spans):
            request = self.requests.get(request_id)
            if request is not None:
                alone = len(request.groups) == 1 and not request.copies and request.mediator is None
                for registration_id in request.groups:
                    step = None
                    if registration_id in self.vectorized:
                        steps = self.state[registration_id]
                        step = steps.get(request.id, 0)
                        steps[request.id] = step + 1
                        # A block that does not loop over the steps runs a
                        # request's first step only, as it does on one request.
                        if step > 0 and not self.vectorized[registration_id]:
                            continue
                    key = (registration_id, None if alone or step is not None else request.id)
                    pooled.setdefault(key, []).append((request, row, start, tokens, step))
                own.append((request, row, start, tokens))
            start += tokens
        for registration_id in self.templates:
            for (owner, _), members in pooled.items():
                if owner == registration_id:
                    group(registration_id, members)
        for request, row, first, tokens in own:
            for mediator in request.workers():
                take(mediator, row, [first, tokens])
        if self.groups:
            self.serial += 1

        # Note who is out of this step, and the counts now, for
        # `exclude_missed_steps` at the start of the next step.
        self.out = {m for m in workers if m.worker is not None and m.batch_group is None and m.alive}
        if self.out:
            self.counts = dict(interleaver.counts)

        # Every scheduled request's tokens, nnsight's or not — the leading dim of
        # the activations a worker will be narrowed out of.
        interleaver.batcher.total = start
        interleaver.mediators = scheduled
        interleaver.reindex()  # swapped mid-run: the indexes and `busy` follow the new list
        self.nrows = len(spans)
        # A block can call a module before its first read, so the workers
        # started above may be parked on calls.
        interleaver.settle(scheduled)

    def unflatten(self, model: "VLLM") -> None:
        """Re-point each worker from its tokens to its row.

        Logits and sampled ids carry one row per *request*, not per token, so the
        spans that scoped the forward would select the wrong thing.
        """
        for mediator in model.interleaver.mediators:
            mediator.batch_group = mediator.rows if isinstance(mediator, GroupMediator) else [mediator.row, 1]
        model.interleaver.batcher.total = self.nrows

    def harvest(self, finished: set[str]) -> None:
        """Shelve finished requests' registered values until they are collected.

        Driven by the scheduler's own finished set, and again by a collect that
        finds a request not yet harvested — the scheduler's pass happens at the
        top of the *next* step, which on the async path may come after the
        collect, or (for the last request in flight) never. Off the scheduler
        rather than only off a collect so a registration works for requests
        nobody is tracing — the OpenAI server's, say — where nothing would
        otherwise come asking. A copy still parked when its request ends was
        waiting for a location this request never reached, which is ordinary for
        a registration, so it is unwound quietly and whatever it saved is kept.
        """
        # A finished request's last step is over, so the group workers it was
        # in are done, and what they sent it is complete.
        self.close([group for group in self.groups if any(request.named(finished) for request in group.members)])
        for request in self.requests.values():
            if not request.named(finished):
                continue
            for state in self.state.values():
                state.pop(request.id, None)
            for registration_id, shelf in request.shelf.items():
                if shelf["saves"] or shelf["error"] is not None:
                    request.harvested[registration_id] = shelf
            request.shelf = {}
            if not request.copies:
                continue
            for registration_id, mediator in request.copies.items():
                self.finish_dangling(mediator, quiet=True)
                saved = _saved(mediator) if self.reports is None or self.reports(mediator) else {}
                # A block that raised has to be reported: it saved nothing, and
                # without this a broken registration would look like an idle one.
                error = _error(mediator)
                if saved or error is not None:
                    request.harvested[registration_id] = {"saves": saved, "error": error}
            request.copies = {}
        # A request nobody traced that left nothing behind — another tenant's,
        # say — is over and owed nothing, and no collect will come asking about
        # it, so it is dropped here, off the scheduler.
        for request in list(self.requests.values()):
            if request.named(finished) and request.mediator is None and request.error is None and not request.harvested:
                self.retire(request.id)

    def retire(self, request_id: str) -> None:
        """Stop tracking a request, and let go of whatever else the engine keeps
        under its id. The one way a request leaves, so nothing held for it is
        left behind by whichever path saw it finish. On nnsight-serve its
        exports go to its sink object, or are dropped if it failed."""
        request = self.requests.pop(request_id)
        if request.tracked:
            keep = request.target is not None and not request.failed
            settle(request, object_key(request.target, request.index) if keep else None)
        for state in self.state.values():
            state.pop(request_id, None)
        if self.release is not None:
            self.release(request_id)

    def close(self, groups: list) -> None:
        """End these group workers (see ``..batched``): their step is over.

        A worker still parked is unwound quietly, as a registered copy is when
        its request ends. Its error, if it raised, becomes the error of every
        request it ran for; no other request sees it.
        """
        if self.serve is not None and groups:
            self.serve(groups)
        for group in groups:
            self.groups.remove(group)
            self.finish_dangling(group, quiet=True)
            error = _error(group)
            reports = self.reports is None or self.reports(group)
            if isinstance(group, VectorMediator):
                self.vectorized[group.registration] |= group.looped
                # A run that raised before looping says nothing of whether the
                # block loops, and another stage's copy may have got further.
                if error is None or group.looped:
                    self.learned.add(group.registration)
                if error is None and reports:
                    self.deliver(group)
            elif error is None and _saved(group):
                error = capture_exception(ValueError(
                    f"a batched edit sends its values home through tracer.batch.save/append/save_spans, "
                    f"one per request; .save() on {sorted(_saved(group))!r} has no request to go to"
                ))
            for request in group.members:
                shelf = request.shelf.get(group.registration)
                if shelf is None:
                    continue
                if not reports:
                    shelf["saves"].clear()
                # A real error replaces a stop from an earlier step, as `collect_nnsight` keeps it.
                if error is not None and (shelf["error"] is None or shelf["error"]["is_control_flow"]):
                    shelf["error"] = error
            if self.release is not None:
                self.release(group.name)

    def deliver(self, group: VectorMediator) -> None:
        """Send each request of a vectorized edit's step its part of what the block saved.

        A saved list bound above the step loop grows by the step's items; any
        other saved value, a list saved inside the loop included, replaces the
        one the step before left, as a variable bound in a loop does.
        """
        for name, value in _saved(group).items():
            for request, part in zip(group.members, split(value, group.batch)):
                shelf = request.shelf.get(group.registration)
                if shelf is None:
                    continue
                if isinstance(value, _StepItems):
                    shelf["saves"].setdefault(name, []).extend(part)
                else:
                    shelf["saves"][name] = part

    def serve_result(self, mediator: Any, output: Any) -> None:
        """Hand a finished request's output to a worker parked on ``tracer.result``.

        A worker parked anywhere else is left alone — its own location is what it
        is waiting for, and `finish_dangling` reports it.
        """
        if mediator is None or not mediator.alive:
            return
        pending = mediator.pending
        if pending is None or pending.provider != "result":
            return
        try:
            mediator.handle("result", output)
        except Exception as exception:
            # Raised by the block after its read: this request's error, deferred
            # like any other, not the collect's, which every request in it shares.
            mediator.exception = exception
        # The block may go on to call a module with what it read.
        mediator.interleaver.settle([mediator])

    def finish_dangling(self, mediator: Any, taps: frozenset = frozenset(), quiet: bool = False) -> None:
        """Surface a worker still parked when its request has finished.

        A worker still [`alive`][nnsight.intervention.interleaver.Mediator.alive] at the end was waiting on a location the model
        never reached — the interleaver's [`check_dangling_mediators`][nnsight.intervention.interleaver.Interleaver.check_dangling_mediators], but for a
        single request as it retires here rather than after a whole local run. Which
        of those a parked worker is, and what it should be told, is
        [`dangling_unwind`][nnsight.intervention.interleaver.dangling_unwind]'s to
        decide, so a trace behaves the same on this engine as it does locally: a read
        past the model's point is an error, and a ``tracer.iter`` loop the request
        could not supply — bounded and open alike — is cut short with a warning,
        keeping the values from the steps that ran. Surfacing differs, since the
        client is in another process: an error becomes the request's deferred error
        and is raised there.

        ``taps`` is the engine's tap set when it replays CUDA graphs: a module
        location outside it is never reached by a replayed step, and the error
        says so rather than reporting the model ran past it. ``quiet`` only
        unwinds (a registered copy has no request to report to).
        """
        if mediator is None or not mediator.alive:
            return

        # A worker whose request is over but which is parked nowhere already erred:
        # the interleaver deferred its exception and cleared its pending, and that
        # error — not a dangling read — is what its request goes home with. Still
        # alive means the error was raised outside the block (a swap that did not
        # fit its rows), so the block is still suspended; end it, or its greenlet
        # and everything its scope holds are never freed.
        requester = mediator.pending
        if requester is None:
            try:
                mediator.worker.throw()
            except BaseException:
                pass
            return

        error, expected = dangling_unwind(mediator)
        if (
            taps
            # A barrier unwinds with a ValueError and names no module location.
            and isinstance(error, OutOfOrderError)
            and requester.provider not in taps
            and requester.provider.rsplit(".", 1)[-1] in ("input", "output", "skip", "kernel")
        ):
            # Outside the taps nothing is reached however many steps ran, so the
            # loop's shape is beside the point: this is the whole reason.
            error, expected = (
                OutOfOrderError(
                    f"'{requester.provider}' is not a tap on this engine, so a replayed "
                    "CUDA graph never reaches it. Declare it at construction — "
                    "VLLM(..., taps=[...]) — or trace an engine built with "
                    "enforce_eager=True, which serves every location."
                ),
                None,
            )

        try:
            mediator.worker.throw(error)
        except BaseException as thrown:
            if quiet:
                return
            # `thrown is error` only when the block let the unwind through; anything
            # a `finally` raised on the way out is the request's error instead.
            if expected is not None and thrown is error:
                warnings.warn(expected)
            else:
                mediator.exception = thrown



class NNsightSampler(Sampler):
    """vLLM's sampler, offering a step's logits to the workers before it draws from them.

    The runner computes the logits and hands them straight to its sampler, so
    this call is the one place they pass. vLLM has applied a structured-output
    request's grammar mask by now, so a block reads, and edits, the masked logits.
    """

    def __call__(self, logits: Any, input_batch: "InputBatch") -> Any:
        model = self.nnsight_model
        return super().__call__(type(model).logits.provide(model, logits), input_batch)


class NNsightGPUModelRunner(GPUModelRunner):
    """A vLLM model runner that interleaves interventions with the forward."""

    #: The graph this step must run in on a tapped engine (see `_choose_graph`); ``None`` leaves it to vLLM.
    _step_graph: Any = None

    def load_model(self, *args: Any, **kwargs: Any) -> None:
        super().load_model(*args, **kwargs)

        # An Envoy tree over the real module. Passing a loaded module builds it
        # directly, so no weights are read twice and the paths match the ones the
        # client's meta tree gave the user. Building it here is also what walks
        # every module past `VLLMFragments.instrument`, so the tree comes back
        # already knowing which of its values are one rank's piece — on one rank
        # it finds nothing and stays inert.
        # The taps the client declared, if the engine replays CUDA graphs; they
        # ride the engine config so every worker process sees the same set.
        taps = self.vllm_config.additional_config.get("nnsight_taps", ())
        # Under pipeline parallelism this rank holds one stage's layers; the
        # rest of the tree is shells whose values cross stages over a link
        # (see pp_interleaver.py). Built before the tree, which instruments it.
        self.nnsight_pp = get_pp_group().world_size > 1
        if self.nnsight_pp:
            interleaver, meta_model = self._pipeline_interleaver(taps)
        else:
            interleaver, meta_model = VLLMInterleaver(taps, fragments=VLLMFragments()), None
        # `get_model`, not `self.model`: under CUDA graphs vLLM has wrapped the
        # module in its graph runner, and the tree is built over the module.
        self.nnsight_model: VLLM = VLLM(self.get_model(), interleaver=interleaver)
        self.nnsight_model.tokenizer = cached_tokenizer_from_config(self.model_config)
        if meta_model is not None:
            from ..pp_envoys import graft_children, resolver

            # Paths under a module another stage owns resolve to shells too,
            # and this rank answers the peers' parameter and state requests
            # from its own modules.
            graft_children(self.nnsight_model, meta_model, interleaver.local_rank, interleaver.link, interleaver.device)
            # Every location starts with the root envoy's path.
            interleaver.module_map.root_path = self.nnsight_model.path
            interleaver.link.resolver = resolver(self.get_model(), interleaver.module_map.root_path)
            self._replicate_heads(interleaver, meta_model)
        # Kernel sites on the attention backend this worker runs (see `..kernel`).
        register_kernels()

        interleaver = self.nnsight_model.interleaver
        # No envoy: the spans come from the scheduler rather than from an invoke,
        # so the row math never looks at a tree — and there is none to hand it yet.
        interleaver.batcher = VLLMBatcher(None)
        # This worker reuses one envoy tree across all requests, so refuse attaching
        # new `nn.Module` attributes inside request blocks.
        interleaver.shared = True
        # The requests of a step share its forward: run the module calls their
        # blocks make once for all of them where the call is token-wise.
        if coalesce_enabled():
            interleaver.coalescer = Coalescer(tokenwise())
            # Exports of one step are written as one (see `store.export`).
            interleaver.coalescer.register(EXPORTS, "span")
        # A worker's error must end only its own request, not tear down the engine
        # every other request shares.
        interleaver.defer_exceptions = True

        self.nnsight_requests = Requests(
            release=interleaver.finished if self.nnsight_pp else None,
            enrol=interleaver.enrol if self.nnsight_pp else None,
            device=self.device,
            serve=self._serve_groups if self.nnsight_pp else None,
            reports=self._reports_saves if self.nnsight_pp else None,
        )
        self.nnsight_requests.root = self.nnsight_model
        self._pipeline_scheduled: list = []
        self._pipeline_sent: dict = {}
        # Whether this stage named itself a waiter in the step's forward (a stage
        # before the last), and the stages that did (the last stage).
        self._pipeline_waiting = False
        self._pipeline_waiters: list[int] = []
        # The real steps this rank has run. Every stage runs the same steps, so
        # the counts agree, and a backward message carries it to be checked.
        self._pipeline_step = 0
        # The map that resolves a serialized request's persistent ids (the interleaver,
        # every module and envoy, the tokenizer) to this worker's objects. The tree changes
        # only in `nnsight_attach`, so build it once here rather than walk it every
        # step in `add`.
        self.nnsight_persistent_objects = (
            self.nnsight_model._remoteable_persistent_objects()
        )

        # vLLM's own sampler, made to serve `VLLM.logits`. A model with a sampler
        # of another kind (watermarking, diffusion), or with none (pooling), keeps
        # what it has and serves no logits.
        if type(self.sampler) is Sampler:
            self.sampler.__class__ = NNsightSampler
            self.sampler.nnsight_model = self.nnsight_model

    def _pipeline_interleaver(self, taps: Any) -> tuple:
        """This stage's interleaver and the whole architecture on the meta device.

        Runs after ``super().load_model``, so the module tree and the
        distributed groups exist, and before the envoy tree is built. Which
        stage holds which module comes from an exchange of what each stage
        holds; the stages talk over gloo groups of their own, one per
        tensor-parallel column (``new_group`` is collective, so every rank
        creates every column's group and keeps its own).
        """
        import torch.distributed as dist

        from ..pp import PPModuleMap, build_meta_tree, derive_owners, is_pp_missing, pipeline_columns, shared_modules, stub_rank_gated_modules
        from ..pp_envoys import install_shells
        from ..pp_interleaver import PPInterleaver
        from ..pp_transport import Link

        pp_group = get_pp_group()
        world, local = pp_group.world_size, pp_group.rank_in_group
        model = self.get_model()

        # Every module the architecture has, so a request serialized against
        # the client's full tree resolves here; a module built only on some
        # ranks gets a placeholder the forward never calls.
        meta_model = build_meta_tree(self.vllm_config)
        stub_rank_gated_modules(model, meta_model)

        held = [name for name, module in model.named_modules() if name and not is_pp_missing(module)]
        per_stage: list = [None] * world
        dist.all_gather_object(per_stage, held, group=pp_group.cpu_group)
        owners = derive_owners(per_stage)
        shared = shared_modules(per_stage, owners)
        # The sampler's two locations are nnsight's own, on the root, and are
        # produced where the model samples: the last stage.
        for location in (VLLM.logits, VLLM.samples):
            owners.setdefault(location.key, world - 1)
        module_map = PPModuleMap(world)
        module_map.set_derived_owners(owners, shared)

        # The stages of one engine replica form a pipeline group per
        # tensor-parallel column. Each rank knows its own; gathering them
        # across the whole world names every replica's columns, so the link's
        # groups are right under data parallelism too (new_group is
        # collective, so every rank creates every column and keeps its own).
        gathered: list = [None] * dist.get_world_size()
        dist.all_gather_object(gathered, list(pp_group.ranks))
        group = None
        for column in pipeline_columns(gathered):
            created = dist.new_group(ranks=list(column), backend="gloo")
            if dist.get_rank() in column:
                group = created
        device = torch.device(f"cuda:{torch.cuda.current_device()}")
        link = Link(group, local, world)
        install_shells(model, meta_model, module_map, local, link, device)
        return PPInterleaver(module_map, link, local, device, taps=taps, fragments=VLLMFragments()), meta_model

    def _replicate_heads(self, interleaver: Any, meta_model: torch.nn.Module) -> None:
        """Fetch the language-model head's state onto every stage that does
        not hold it, once, at load.

        It is the one large weight blocks read across stages (1.45 GiB and
        3 s per fetch at 14B), and it is the same for every request, so it is
        kept for the engine's life; fetched here, inside ``load_model``, it is
        counted when vLLM measures memory and sizes its KV cache. The whole
        state is fetched rather than a parameter by name, because what the
        head holds depends on the checkpoint: ``weight`` when unquantized,
        ``qweight`` and ``scales`` (and more) when its quantization covers the
        head. ``param(name)`` is then answered from it. A model whose head is
        tied to its embedding holds the weight on every stage already and has
        no shell for it, so nothing is fetched. Every other fetched value lives
        only as long as the requests that use it.
        """
        import torch.distributed as dist
        from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead

        from ..pp_envoys import STATE_MARK, RemoteShell

        # A request is answered by its owner's resolver; wait until every
        # stage has set one.
        dist.barrier(group=get_pp_group().cpu_group)
        local = dict(self.get_model().named_modules())
        root = interleaver.module_map.root_path
        for name, module in meta_model.named_modules():
            if isinstance(module, ParallelLMHead) and isinstance(local.get(name), RemoteShell):
                local[name]._fetch(f"{root}.{name}{STATE_MARK}")

    def _reports_saves(self, mediator: Any) -> bool:
        """Whether this stage's copy of the block has to send its saved values home.

        The last stage always does: every value the block reads reaches it, so
        its copy runs to the end holding all of them, and the engine keeps its
        value of every name. An earlier stage's copy is wanted only for what
        stays where it was made, a cache that observed this stage's modules;
        a stage with none of those can add nothing, and sending its saves
        anyway means pickling every saved tensor a second time and carrying
        it to the engine.
        """
        return not self.nnsight_pp or get_pp_group().is_last_rank or self.nnsight_model.interleaver.workers[mediator].reports

    def _parked_on_later_stage(self, mediator: Any) -> bool:
        """Return whether the worker is parked on a later stage's value.

        Only a stage before the last has such workers. While its request runs,
        one parked on a value of a step this stage has run makes the stage
        wait for that step's backward exchange (`_stage_needs_backward`). In
        a finished request it is the ordinary end of a block which read a
        later stage's value in the request's last round: there is no step left
        here to take it at, and the last stage's copy of the block, which
        reached that line, is the one the request's values and errors are
        collected from, so it is wound up quietly.
        """
        if not self.nnsight_pp or get_pp_group().is_last_rank:
            return False
        pending = mediator.pending
        if pending is None or pending.provider is None:
            return False
        interleaver = self.nnsight_model.interleaver
        owner = interleaver.owner(pending.provider)
        if owner is None:
            # A module this stage holds too, which another stage's forward calls.
            return interleaver.module_map.is_shared(pending.provider)
        return owner > interleaver.local_rank

    def _group_needs_backward(self, group: Any) -> bool:
        """Return whether a group worker on this stage is handed the later stages' values for its step.

        A vectorized edit's worker runs one step of a block written for one
        request, so nothing it does carries to the next step but its saves,
        which the last stage reports. A stage before the last needs the later
        stages' values for it only until a run has settled whether the block
        loops (`Requests.learned`); after that its parked copy is unwound
        quietly. A ``_form="batched"`` worker keeps ``tracer.batch.state`` across
        steps, so it is always handed them.
        """
        if not self.nnsight_pp or get_pp_group().is_last_rank:
            return True
        return not (isinstance(group, VectorMediator) and group.registration in self.nnsight_requests.learned)

    def _serve_groups(self, groups: list) -> None:
        """Hand the group workers about to be closed what arrived for them (see `_group_needs_backward`)."""
        self.nnsight_model.interleaver.serve([group for group in groups if self._group_needs_backward(group)])

    def _stage_needs_backward(self, request_ids: Any) -> bool:
        """Return whether a worker on this stage waits on a later stage's value of a step this stage has run.

        Checked on a stage before the last once its forward of a step is over:
        such a worker is resumed at the start of a later step, so the later
        stages' values for this step have to be here by then. A worker parked
        on a step still ahead waits for that step's exchange instead
        (`PPInterleaver.needs_backward`).
        """
        interleaver = self.nnsight_model.interleaver
        requests = self.nnsight_requests.requests
        for rid in request_ids:
            if rid not in requests:
                continue
            for mediator in requests[rid].workers():
                if mediator.alive and self._parked_on_later_stage(mediator) and interleaver.needs_backward(mediator):
                    return True
        return any(
            group.alive and self._parked_on_later_stage(group) and self._group_needs_backward(group)
            for group in self.nnsight_requests.groups
        )

    def _pipeline_workers(self, request_ids: Any) -> list:
        """The workers of the named requests that this engine carries, and the
        last step's group workers whose later-stage values arrive before this
        step closes them (see `_group_needs_backward`)."""
        requests = self.nnsight_requests.requests
        return [mediator for rid in request_ids if rid in requests for mediator in requests[rid].workers()] + [
            group for group in self.nnsight_requests.groups if self._group_needs_backward(group)
        ]

    def _pipeline_announce_failures(self) -> None:
        """Tell the other stages about workers that failed here, once each, so
        a peer's copy waiting on such a worker's values fails where it failed."""
        interleaver = self.nnsight_model.interleaver
        requests = self.nnsight_requests
        for mediator in [m for request in requests.requests.values() for m in request.workers()] + requests.groups:
            worker = interleaver.workers[mediator]
            if mediator.exception is not None and not worker.announced:
                worker.announced = True
                interleaver.failed(
                    mediator,
                    f"the block failed on stage {interleaver.local_rank}: "
                    f"{type(mediator.exception).__name__}: {mediator.exception}",
                )

    def capture_model(self, **kwargs: Any) -> Any:
        """Record vLLM's CUDA graphs with the interleaver open.

        A module hands off only while interleaving, and recording the graphs runs
        the forward outside any step — so open the interleaver (with no workers)
        for the recording, which is what lets `VLLMInterleaver.handle` register
        each tap's replay into the graph.

        A full graph has no tap in it, so on a tapped engine it runs only the
        steps where no request runs nnsight; `_step_graph` keeps the others off it.
        """
        interleaver = self.nnsight_model.interleaver
        if interleaver.taps:
            self._route_graphs()
        with interleaver:
            # No workers, but the handoff must run: it is what registers the taps.
            interleaver.busy = True
            return super().capture_model(**kwargs)

    def _route_graphs(self) -> None:
        """Have vLLM's choice of graph for a step follow `_step_graph`.

        vLLM picks the step's graph from the batch's shape, a full graph first
        where one was recorded. ``PIECEWISE`` takes the breakable graph for the
        same shape instead, which replays the taps; ``NONE`` runs the step
        eagerly, as vLLM does for a step larger than any graph.
        """
        from vllm.config import CUDAGraphMode
        from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor, _is_compatible

        manager = self.cudagraph_manager
        dispatch = manager.dispatch

        def routed(num_reqs, num_tokens, uniform_token_count, num_active_loras, max_query_len=None, num_ubatches=1):
            desc = dispatch(num_reqs, num_tokens, uniform_token_count, num_active_loras, max_query_len, num_ubatches)
            graph = self._step_graph
            if graph is None or desc.cg_mode == CUDAGraphMode.NONE:
                return desc
            if graph == CUDAGraphMode.PIECEWISE:
                if desc.cg_mode == CUDAGraphMode.PIECEWISE:
                    return desc
                # ponytail: reads vLLM 0.33's candidate table; re-check on a vLLM bump.
                for candidate in manager._candidates.get((num_tokens, desc.num_active_loras), ()):
                    if candidate.cg_mode == CUDAGraphMode.PIECEWISE and _is_compatible(
                        candidate, num_reqs, num_tokens, uniform_token_count,
                        desc.num_active_loras, max_query_len, num_ubatches,
                    ):
                        return candidate
            # No breakable graph for this shape, or the step asked for none.
            return BatchExecutionDescriptor(
                cg_mode=CUDAGraphMode.NONE, num_tokens=num_tokens, num_reqs=num_reqs,
                num_active_loras=desc.num_active_loras, num_ubatches=num_ubatches,
            )

        manager.dispatch = routed

    def _choose_graph(self, scheduler_output: "SchedulerOutput") -> None:
        """Set `_step_graph` for this step on a tapped engine, from the requests it runs.

        A request asking for ``eager`` makes the step eager, and its workers alone
        are served locations off the taps (`VLLMInterleaver.untapped`). Any other
        nnsight work keeps the step off a full graph. A step of plain requests
        is left to vLLM. Every rank reads the same scheduler output, so every
        rank chooses alike.
        """
        from vllm.config import CUDAGraphMode

        interleaver = self.nnsight_model.interleaver
        interleaver.untapped = frozenset()
        self._step_graph = None
        if not interleaver.taps:
            return
        requests = self.nnsight_requests
        # vLLM picks the graph before it lays out the batch (where `prepare_inputs`
        # takes the new requests), so take them now; taking them again is a no-op.
        requests.add(scheduler_output.scheduled_new_reqs, self.nnsight_persistent_objects)
        running = [requests.requests[req] for req in scheduler_output.num_scheduled_tokens if req in requests.requests]
        eager = [request for request in running if request.eager]
        if eager:
            self._step_graph = CUDAGraphMode.NONE
            interleaver.untapped = frozenset(id(worker) for request in eager for worker in request.workers())
        elif any(request.mediator is not None or request.copies or request.groups for request in running):
            self._step_graph = CUDAGraphMode.PIECEWISE

    def prepare_inputs(self, scheduler_output: "SchedulerOutput", *args: Any, **kwargs: Any) -> "InputBatch":
        batch = super().prepare_inputs(scheduler_output, *args, **kwargs)

        requests = self.nnsight_requests
        requests.add(
            scheduler_output.scheduled_new_reqs, self.nnsight_persistent_objects
        )
        requests.refuse_chunked(batch)
        # The batch's order, not the scheduler's: the forward's tensors follow the batch.
        spans = list(zip(batch.req_ids, batch.num_scheduled_tokens.tolist()))
        requests.scope(self.nnsight_model, spans)
        return batch

    def execute_model(self, scheduler_output: "SchedulerOutput", *args: Any, **kwargs: Any) -> Any:
        # Registered blocks are collected off the scheduler's own finished set:
        # a request nobody traced has no collect coming for it, and this is the
        # one place the runner is told it is over.
        if scheduler_output.finished_req_ids:
            self.nnsight_requests.harvest(scheduler_output.finished_req_ids)
        # Every tensor-parallel rank runs this once per step (see `begin_step`).
        begin_step()
        self._choose_graph(scheduler_output)

        # The worker runs each block directly as a mediator greenlet, with no Tracer
        # to open a trace scope, so a block's `.save()` would see no trace and raise.
        # Open one on this thread — the forward thread the greenlet is created and run
        # on, which need not be load_model's (under Ray it isn't). Idempotent: depth
        # persists per thread, and is left open; each worker marks its saves in a set
        # of its own (see `Requests.scope`), so none collect in the thread's.
        if not getattr(_local, "depth", 0):
            inc()

        interleaver = self.nnsight_model.interleaver
        # A dummy run schedules made-up requests, and exchanges nothing.
        pipeline = self.nnsight_pp and not kwargs.get("dummy_run", False)
        scheduled = scheduler_output.num_scheduled_tokens
        # Set again below: a stage before the last waits only once its forward
        # of the step is over.
        self._pipeline_waiting = False
        self._pipeline_waiters = []
        # Before any parked worker is resumed below: each worker counts the steps its own request ran.
        self.nnsight_requests.exclude_missed_steps(interleaver.counts)
        if self.nnsight_pp and scheduler_output.total_num_scheduled_tokens == 0:
            # No forward runs and vLLM calls no `sample_tokens` for the step:
            # nothing is served, closed or exchanged.
            return super().execute_model(scheduler_output, *args, **kwargs)
        waiters: list[int] = []
        if pipeline:
            from ..pp_transport import WAITERS, unpack

            self._pipeline_step += 1
            # The earlier stages' values for this step came with its activations.
            intermediate_tensors = args[0] if args else kwargs.get("intermediate_tensors")
            if intermediate_tensors is not None:
                waiters = list(intermediate_tensors.tensors.pop(WAITERS, []))
                if get_pp_group().is_last_rank:
                    # Recorded before the forward: a step that raises here still
                    # answers the stages waiting on it (see `sample_tokens`).
                    self._pipeline_waiters = waiters
                interleaver.receive(unpack(intermediate_tensors.tensors), forward=True)
            # A request running this step has had its previous step's values
            # from the later stages arrive (see `_pipeline_exchange_after_sampling`);
            # its workers parked on those are resumed now, before the forward.
            interleaver.serve(self._pipeline_workers(scheduled))
        # vLLM lays the batch out partway through this call, so there is nothing
        # to register yet. Entering empty leaves the interleaver with no worker
        # to start — `Requests.scope` starts them as they appear.
        interleaver.mediators = []

        with interleaver:
            output = super().execute_model(scheduler_output, *args, **kwargs)
            if pipeline:
                self._pipeline_announce_failures()
                # A group worker counts its step like a request does.
                self._pipeline_scheduled = list(scheduled) + [group.name for group in self.nnsight_requests.groups]
                # A stage before the last has served everything it will for
                # this step during its forward, so its step closes here, and
                # what it served leaves with the activations.
                if not get_pp_group().is_last_rank:
                    self._close_step()
                    from vllm.sequence import IntermediateTensors

                    from ..pp_transport import WAITERS, pack

                    if isinstance(output, IntermediateTensors):
                        waiting = self._stage_needs_backward(scheduled)
                        if waiting:
                            waiters.append(get_pp_group().rank_in_group)
                        # vLLM sends the dictionary without waiting, and waits for
                        # the send at the top of this stage's next step: the
                        # tensors added here are kept until then.
                        self._pipeline_sent = pack(interleaver.flush_forward())
                        if waiters:
                            self._pipeline_sent[WAITERS] = waiters
                        # A new dictionary: under piecewise CUDA graphs the one
                        # returned may be reused by the next replay, which would
                        # then send this step's keys again.
                        output = IntermediateTensors({**output.tensors, **self._pipeline_sent})
                        self._pipeline_waiting = waiting
        return output

    def _close_step(self) -> None:
        """Count one more round of each request the step ran, which tells a
        later serve which parked reads are answerable. Called after the
        forward on a stage before the last and after sampling on the last."""
        interleaver = self.nnsight_model.interleaver
        for req_id in self._pipeline_scheduled:
            interleaver.rounds[req_id] = interleaver.rounds.get(req_id, 0) + 1
        self._pipeline_scheduled = []

    def sample_tokens(self, *args: Any, **kwargs: Any) -> Any:
        if not self.nnsight_pp:
            return super().sample_tokens(*args, **kwargs)
        try:
            output = super().sample_tokens(*args, **kwargs)
            # None: the step's `execute_model` raised, and there is no step to close.
            if output is not None:
                self._pipeline_exchange_after_sampling()
                # Sampling closes the step on the stage that samples: every block
                # that was going to finish this step has, whether it read
                # activations, logits, or samples.
                if get_pp_group().is_last_rank:
                    self._close_step()
            return output
        finally:
            self._pipeline_release_waiters()

    def _pipeline_exchange_after_sampling(self) -> None:
        """Carry the last stage's values for this step back to the earlier stages waiting on them.

        vLLM calls ``sample_tokens`` on every stage for every step that ran a
        forward, in step order. The last stage sends what it served this step
        and a mark per request that the step is done to each stage that named
        itself under ``WAITERS`` in the step's forward (see
        `_stage_needs_backward`); such a stage receives it here, so it holds the
        step's values before its next forward, which is when a worker parked on
        one of them is resumed. The message carries the step's count, which the
        receiver checks against its own.

        A waiting stage waits here until the last stage has sampled. vLLM's own
        token broadcast does not make it wait (it runs on a side stream and is
        read ``pp_size`` steps later), so this wait is what orders the step
        before its next one. A step no stage waits on sends nothing, and the
        steps vLLM keeps in flight overlap as they do without nnsight.
        """
        pp = get_pp_group()
        interleaver = self.nnsight_model.interleaver
        if pp.is_last_rank:
            entries = interleaver.flush_backward(self._pipeline_scheduled)
            if self._pipeline_waiters:
                interleaver.link.send_backward(self._pipeline_waiters, entries, self._pipeline_step)
                self._pipeline_waiters = []
        elif self._pipeline_waiting:
            interleaver.receive(
                interleaver.link.recv_backward(pp.world_size - 1, self.device, self._pipeline_step), forward=False
            )

    def _pipeline_release_waiters(self) -> None:
        """End the step's exchange, whether or not it ran.

        On the last stage, a waiting stage that was sent nothing (the step's
        forward or sampling raised, or the send did) is sent the step's
        message with no entries, so it does not wait forever.
        """
        try:
            if self._pipeline_waiters:
                self.nnsight_model.interleaver.link.send_backward(self._pipeline_waiters, [], self._pipeline_step)
        finally:
            self._pipeline_waiting = False
            self._pipeline_waiters = []

    def sample(self, *args: Any, **kwargs: Any) -> Any:
        model = self.nnsight_model
        # What this call produces — the logits, then the sampled ids — carries
        # one row per request, not per token.
        self.nnsight_requests.unflatten(model)
        # Re-entered for those values; a worker that finished in the forward is
        # parked nowhere and so is not served. Both are served through the
        # eproperties the client reads (VLLM.logits, VLLM.samples), whose
        # `provide` hands the value over at the eproperty's own location, so the
        # two sides can't drift out of sync. The logits never leave this call:
        # it computes them and hands them to the sampler, which serves them
        # (see `NNsightSampler`).
        with model.interleaver:
            output = super().sample(*args, **kwargs)
            sampler_output = output[0]
            sampler_output.sampled_token_ids = type(model).samples.provide(
                model, sampler_output.sampled_token_ids
            )

        self._finish_erred(sampler_output)
        return output

    def _finish_erred(self, sampler_output: Any) -> None:
        """End any request whose worker raised — a ``tracer.stop()`` or a real error.

        vLLM decides a request is done from the token it just sampled, so such a
        request is retired by forcing its sampled token to the end-of-sequence id the
        scheduler's stop check compares against — the request's own
        ``sampling_params.eos_token_id``, kept as ``Request.eos`` — which then finishes it. Whether the
        exception was an intentional stop or a real error only decides if it is
        re-raised at the client (see [`nnsight.intervention.errors`][nnsight.intervention.errors]). Only a
        request's traced worker ends it — a registered copy's error stays its own — so
        they are found on the tracked requests; its row in this step's output is
        its ``batch_group``, which [`Requests.unflatten`][nnsight.modeling.vllm.model_runners.GPUModelRunner.Requests.unflatten] set.

        An end-of-sequence token finishes a request whatever its ``min_tokens``.
        A request with no eos id — ``ignore_eos`` clears it — has nothing to force: it
        runs to ``max_tokens``, where it finishes naturally and its error is surfaced
        then; forcing a stop there would need vLLM's own abort, which does not surface
        a finished output on the synchronous engine.
        """
        for request in self.nnsight_requests.requests.values():
            mediator = request.mediator
            if mediator is None or mediator.exception is None or mediator.batch_group is None:
                continue
            if request.eos is not None:
                sampler_output.sampled_token_ids[mediator.batch_group[0]] = request.eos

    def collect_nnsight(
        self,
        request_ids: list[str],
        finished_request_ids: list[str] | None = None,
        outputs: dict | None = None,
    ) -> bytes | None:
        """Return the saved values and any deferred error of the named requests.

        Keyed per request rather than merged, so two traces that happen to name a
        variable the same don't overwrite each other on the way home. Each entry is
        ``{"error": ..., "sequences": {index: {"saves": {...}, "registered": {...}}}}``,
        one sequence per sampled ``n`` (just ``0`` unless the request asked for
        several), plus flat ``saves`` and ``registered``: the primary sequence's.

        Every rank ran the block and so has workers to wind up, which is why every
        rank is called; an early return on the others once left their workers in
        place for the life of the engine. But only the first tensor-parallel rank
        of each pipeline stage replies with values, and the rest return ``None``:
        the ranks of a stage run the same layers and their reads are gathered
        across the group, so each holds the same values, and pickling them on
        every rank would only be thrown away. Under pipeline parallelism each
        stage replies, and the engine merges the replies (see
        [`collected_from`][nnsight.modeling.vllm.engines.engine.collected_from]).

        A registered block's values are kept apart from the trace's own because
        they are not the same kind of thing: a name a *trace* saved on several
        requests is one shared container the invokes were writing into, and
        [`merge_shared_saves`][nnsight.modeling.vllm.collect.merge_shared_saves]
        reassembles it on that assumption. A registration saving the same name on
        every request it runs on looks identical from the outside and is not — it
        is one value per request — so merging them together would quietly fold a
        thousand separate activations into one.

        Args:
            request_ids: Requests to collect saved values from.
            finished_request_ids: Those that are done, whose workers are wound up
                and forgotten afterwards.
            outputs: Engine request id -> the ``RequestOutput`` that request
                produced, for serving ``tracer.result``. The engine has it and the
                worker does not, so it has to be handed back across; a caller that
                does not pass it simply leaves ``result`` unserved.
        """
        requests = self.nnsight_requests
        finished = set(finished_request_ids or [])
        wanted = set(request_ids) | finished
        collected: dict[str, dict] = {}

        def entry_for(request_id: str) -> dict:
            return collected.setdefault(request_id, {"error": None, "sequences": {}})

        def note(entry: dict, error: dict | None) -> None:
            """Keep the request's first error, but a real one over a stop, which the client does not raise."""
            if error is not None and (entry["error"] is None or entry["error"]["is_control_flow"]):
                entry["error"] = error

        def sequence_of(entry: dict, index: int) -> dict:
            """One sampled sequence's values."""
            return entry["sequences"].setdefault(index, {"saves": {}, "registered": {}})

        # Harvest anything finished that the scheduler has not got to yet, so a
        # collect never reads an empty shelf for a request that is over.
        if finished:
            requests.harvest(finished)

        taps = self.nnsight_model.interleaver.taps
        for request in list(requests.requests.values()):
            if not request.named(wanted):
                continue
            done = request.named(finished)
            engine_id, index = request.key(wanted)
            entry = entry_for(engine_id)
            sequence = sequence_of(entry, index)
            # Registered values, taken rather than read: the output they ride
            # home on is the one the caller already has, so nothing else will
            # come asking and holding a second copy would just grow.
            for taken in request.harvested.values():
                sequence["registered"].update(taken["saves"])
                note(entry, taken["error"])
            request.harvested = {}

            mediator = request.mediator
            if mediator is not None:
                if done and outputs and engine_id in outputs:
                    # The run's return value, served the way `Envoy.interleave`
                    # serves it locally — the block runs here in the worker and
                    # the value is a `RequestOutput` the *engine* assembles, so
                    # this is the first moment both exist. Each sequence's
                    # block gets a copy holding its own completion and what a
                    # registered block saved for it; the engine attaches those
                    # to *its* output afterwards, which the trace never sees.
                    output = copy.copy(outputs[engine_id])
                    output.outputs = [
                        completion
                        for completion in output.outputs
                        if completion.index == index
                    ]
                    if sequence["registered"]:
                        output.saves = dict(sequence["registered"])
                    requests.serve_result(mediator, output)
                if done:
                    # Still parked when its request finished: waiting on a
                    # location the model never reached — its deferred error.
                    requests.finish_dangling(mediator, taps, quiet=self._parked_on_later_stage(mediator))
                sequence["saves"] = request.saves() if self._reports_saves(mediator) else {}
            note(entry, request.deferred())
            # The client raises this error and drops the saves, handles included.
            request.failed = entry["error"] is not None and not entry["error"]["is_control_flow"]
            if done and not request.copies:
                requests.retire(request.id)
        # A worker that sat out the step before its request ended is still in `out`,
        # holding its scope, until a next step that an idle engine never takes.
        requests.out = {mediator for mediator in requests.out if mediator.alive}

        if not get_tp_group().is_first_rank:
            return None
        # The flat keys are the primary sequence, which is all there is unless the
        # request asked for several; `attach` reads those. A request
        # can lack sequence 0: under `n > 1`, a child nothing traced whose
        # registered copies saved nothing is dropped at harvest.
        for entry in collected.values():
            primary = entry["sequences"].get(0, {"saves": {}, "registered": {}})
            entry["saves"], entry["registered"] = primary["saves"], primary["registered"]

        # Saves may still be device work in flight; they are about to be copied out.
        # With none on a device or in pinned memory (nothing saved, or only
        # pageable host values), the wait would only stall the engine loop
        # behind the step async scheduling already has in flight.
        if has_device_tensor(collected):
            torch.cuda.synchronize()

        # Tensors leave as byte strings, each owning only its own elements, which
        # msgpack carries natively; the structure around them is pickled.
        try:
            meta, buffers = pack(collected)
        except Exception:
            # A value that will not pickle is its own request's error. Raised from
            # here it would fail the whole collect, and at tp > 1 leave the other
            # ranks' replies queued for the next call to read as its own.
            for request_id, entry in collected.items():
                try:
                    pack(entry)
                except Exception as exception:
                    collected[request_id] = {
                        "error": capture_exception(exception),
                        "sequences": {}, "saves": {}, "registered": {},
                    }
            meta, buffers = pack(collected)
        return {"meta": meta, "buffers": raw(buffers)}

    # ------------------------------------------------------------------
    # Worker-side RPC entry points (called by name via collective_rpc)
    # ------------------------------------------------------------------

    def nnsight_register(
        self,
        registration_id: str,
        payload: bytes,
        name: str | None = None,
        batched: bool = False,
        vectorized: bool = False,
        aliases: dict | None = None,
    ) -> None:
        """Keep a block and run it for every request from now on.

        See [`nnsight.modeling.vllm.registration`][nnsight.modeling.vllm.registration].
        Runs on all ranks, so every rank builds the same per-request copies and
        their reads stay in lockstep — which is what a sharded model's gathers
        need. ``name`` is what requests may address it by (``edits=[...]``);
        ``batched`` runs it once per step over its requests (see ``..batched``),
        and ``vectorized`` does too for a block written for one request (see
        ``..vectorized``). ``aliases`` are its nnsight-serve owner's attached
        names (see `owned`).
        """
        self.nnsight_requests.register(
            registration_id,
            payload,
            self.nnsight_persistent_objects,
            name=name,
            batched=batched,
            vectorized=vectorized,
            aliases=aliases,
        )

    def nnsight_attach(self, name: str, payload: bytes, rows: str | None) -> None:
        """Add a module to the model's tree as ``model.<name>`` (`VLLM.attach`).

        Runs on all ranks, so every rank holds the module and registers it
        alike, and the ranks share the same calls of it.
        """
        module = loads(payload, persistent_objects=self.nnsight_persistent_objects)
        coalescer = self.nnsight_model.interleaver.coalescer
        if rows == "span" and coalescer is None:
            raise ValueError(
                "a module attached with rows='span' is called through the coalescer, "
                f"and this engine was built with {COALESCE} off."
            )
        # The tree is closed to request blocks, which would change the model
        # under every other request. This call is the engine's own way in.
        interleaver = self.nnsight_model.interleaver
        interleaver.shared = False
        try:
            attached = self.nnsight_model._add_envoy(name, module.to(self.device))
        finally:
            interleaver.shared = True
        # A block refers to a module or an envoy by its path; requests from now
        # on can name the new ones.
        for envoy in attached.modules():
            self.nnsight_persistent_objects[f"Module:{envoy.path}"] = envoy._module
            self.nnsight_persistent_objects[f"Envoy:{envoy.path}"] = envoy
        if rows == "token":
            interleaver.tokenwise.add(module)
        if rows is not None and coalescer is not None:
            coalescer.register(module, rows)

    def nnsight_detach(self, name: str) -> None:
        """Take ``model.<name>`` out of the tree, undoing `nnsight_attach` (`VLLM.detach`).

        A request already running holds the module it unpickled; one submitted
        later names a path no longer in the persistent objects, and fails.
        A name this rank does not hold is a no-op, so a detach that failed on
        some ranks can be sent again.
        """
        interleaver = self.nnsight_model.interleaver
        envoy = self.nnsight_model._child_map.get(name)
        if envoy is None:
            return
        parts = list(envoy.modules())
        interleaver.shared = False
        try:
            self.nnsight_model._remove_envoy(name)
        finally:
            interleaver.shared = True
        coalescer = interleaver.coalescer
        for part in parts:
            self.nnsight_persistent_objects.pop(f"Module:{part.path}", None)
            self.nnsight_persistent_objects.pop(f"Envoy:{part.path}", None)
            interleaver.tokenwise.discard(part._module)
            if coalescer is not None:
                coalescer.registered.pop(part._module, None)

    def nnsight_clear_registered(self, registration_id: str) -> None:
        """Stop running a block and drop what it has not handed back."""
        self.nnsight_requests.unregister(registration_id)

    def nnsight_pipeline_filed(self) -> int:
        """How many workers this stage still holds other stages' values or errors for.

        A leak gauge for pipeline parallelism: zero once every request has finished.
        """
        interleaver = self.nnsight_model.interleaver
        return len(interleaver.inbox) + len(interleaver.errors)

    def nnsight_request_count(self) -> int:
        """How many requests' workers this runner still tracks.

        A leak gauge: it should return to zero once every request has finished or
        been aborted. A number that only grows across requests means workers are
        outliving their requests — a finished one is freed in `collect_nnsight`,
        an aborted one when its stream is closed (see the async and serve backends).
        A request nothing collects for (untraced, with no edit installed) is
        dropped at the next step, off the scheduler's finished set.
        """
        return len(self.nnsight_requests.requests)
