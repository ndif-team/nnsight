"""The interleaver of one pipeline stage.

Every stage runs the whole block. This interleaver serves the modules the
stage holds as any interleaver does, and for the rest: what its own workers
are served here goes into the step's outbox (`serving`) and reaches the other
stages forward on vLLM's tensor dictionary and backward point to point over
`Link` to stages that wait on it (see `pp_transport`), and what its workers
ask of other stages is taken from the inbox those deliveries fill, in the
order they ask (`chase`, `serve`). A worker asking for an earlier stage's
value is answered in place, since that stage's step, and its payload, came
before this one; a worker asking for a later stage's value parks until that
stage's values for the step arrive in `sample_tokens`, before this stage's
next step. Once a step's payload is delivered, a value missing from it was not
served in that step, and the worker is told so.
"""

from __future__ import annotations

from collections import deque
from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Optional

import torch
from greenlet import getcurrent
from torch.utils._pytree import tree_map

from ...intervention.interleaver import EarlyStopException, Event, Mediator
from .interleaver import VLLMInterleaver
from .pp_transport import ERROR, VALUE, Link, RemoteError
from .vectorized import Handles, Tokens, VectorMediator, _refused

ROUND = "round"  # the last stage has run this step for the request; its ordinal is the request's step count after it


def _clone(value: Any) -> Any:
    return tree_map(lambda t: t.detach().clone() if isinstance(t, torch.Tensor) else t, value)


@dataclass
class Worker:
    """What a stage keeps for one worker of a request."""

    req: str
    ordinal: int
    #: The step of the run the worker's block is at (see `PPInterleaver._step`).
    step: int = 0
    #: Whether this stage holds something of the worker's that only it can report: a cache observed here.
    reports: bool = False
    #: Whether the other stages were told this worker failed here.
    announced: bool = False
    #: How many ``export()`` calls the block has made: the same on every stage, so it names an export.
    exports: int = 0
    #: The location this stage is about to be served for an export, which stays here (see `export`).
    exporting: Optional[str] = None


class PPInterleaver(VLLMInterleaver):
    """A [`VLLMInterleaver`][nnsight.modeling.vllm.interleaver.VLLMInterleaver] for one stage of a pipeline.

    Attributes:
        module_map: Which stage holds each module path.
        link: The request-and-reply wire to the other stages, for parameters and state.
        local_rank: This stage.
        device: Where a taken value is placed before the worker gets it.
        rounds: Request id -> how many forwards this stage has run for it.
        arrived: Request id -> how many of its steps the later stages' values have arrived for.
    """

    def __init__(
        self,
        module_map: Any,
        link: Link,
        local_rank: int,
        device: torch.device,
        taps: Iterable[str] = (),
        **kwargs: Any,
    ) -> None:
        super().__init__(taps, **kwargs)
        self.module_map = module_map
        self.link = link
        self.local_rank = local_rank
        self.device = device
        #: What this stage keeps for each worker it runs (see `enrol`).
        self.workers: dict[Mediator, Worker] = {}
        self.rounds: dict[str, int] = {}
        self.arrived: dict[str, int] = {}
        # This step's entries for the other stages, and the ones that arrived
        # from earlier stages this step, which the stages after this one need too.
        self.outbox: list[tuple] = []
        self.relayed: list[tuple] = []
        # (request id, worker ordinal) -> provider -> what arrived for it, in order.
        self.inbox: dict[tuple, dict[str, deque]] = {}
        # (request id, worker ordinal) -> provider (or None for the whole block) -> why it will not come.
        self.errors: dict[tuple, dict[Optional[str], str]] = {}

    # ---------------------------------------------------------------- where

    def owner(self, provider: str) -> Optional[int]:
        """The stage holding ``provider``'s module, or ``None`` when it is this one."""
        owner = self.module_map.get_owning_rank(provider)
        return None if owner is None or owner == self.local_rank else owner

    def parameter(self, envoy: Any, name: str) -> torch.Tensor:
        """``Envoy.param``: a module another stage holds has its parameter fetched from that stage.

        Asked here and not through an envoy class, because a request's envoys
        are rebuilt on each stage with the classes the client's tree gave them.
        """
        from .pp_envoys import RemoteShell

        module = envoy._module
        if isinstance(module, RemoteShell):
            return module.fetch_parameter(name)
        return super().parameter(envoy, name)

    def call_inputs(self, args: tuple, kwargs: dict) -> AbstractContextManager:
        """Run a module another stage holds, passed to a call, as its meta copy on the owner's state.

        See `_held_inputs`.
        """
        from .pp_envoys import _held_inputs  # lazy: pp_envoys imports vllm

        return _held_inputs(args, kwargs)

    def export(self, envoy: Any, select: Optional[Callable[[Any], Any]] = None) -> dict:
        """``Envoy.export``: the stage that holds the module writes its output; no stage sends it.

        Every stage returns the same handle, since every stage runs the same
        block for the same request: the owning stage, the request, which of
        its workers, and which of the block's exports this is. The owner
        waits for the module as a read does and writes the value to its store
        under that name; any other stage has nothing to wait for. A value the
        block only keeps therefore never crosses stages.
        """
        from .store import export_value, write

        provider = f"{envoy.path}.output"
        stage = self.module_map.get_owning_rank(provider)
        if stage is None or self.module_map.is_shared(provider):
            raise ValueError(
                f"{envoy.path!r} is not held by one stage alone, so no one stage can export it; "
                "read its .output, or export the modules inside it"
            )
        mediator = Mediator.current("export")
        vectorized = isinstance(mediator, VectorMediator)
        worker = self.workers[mediator]
        key = [stage, worker.req, worker.ordinal, worker.exports]
        worker.exports += 1
        if stage == self.local_rank:
            worker.exporting = provider
            value = envoy.output
            value = value if select is None else select(value)
            if vectorized and not isinstance(value, Tokens):
                # Only the owner has the value, so the other stages give each
                # request its rows of the write from the step's token spans.
                raise _refused(
                    "Under pipeline parallelism, exporting anything but one per-token tensor "
                    "(pass select= to pick it; a per-request value has no rows the other stages know)"
                )
            # Written on its own: only the owning stage has the value, so the
            # stages' workers would not park on a shared write alike.
            export_value(value, export=write, key=key)
        if vectorized:
            spans = mediator.batch.spans
            return Handles({"key": key}, [start for start, _ in spans], [length for _, length in spans], mediator.batch)
        return {"key": key}

    def _sends(self, provider: str) -> bool:
        """Whether this stage's value of ``provider`` goes to the other stages.

        A module this stage alone holds, or one several stages hold whole,
        which only the stage whose forward calls it serves. Anything else
        (``tracer.result``, a container every stage runs its own part of) is
        each stage's own.
        """
        return self.module_map.get_owning_rank(provider) == self.local_rank or self.module_map.is_shared(provider)

    def _take_shared(self, mediator: Mediator) -> bool:
        """Hand the worker another stage's value of a module this stage holds too, if one is filed.

        This stage's forward does not call such a module when another stage's
        does, so the filed value is the only one there will be.
        """
        pending = mediator.pending
        if pending.event is not Event.VALUE or not self.module_map.is_shared(pending.provider):
            return False
        items = self.inbox.get(self._key(mediator), {}).get(pending.provider)
        if not items:
            return False
        self._hand(mediator, tree_map(lambda t: t.to(self.device) if isinstance(t, torch.Tensor) else t, items.popleft()))
        return True

    def _key(self, mediator: Mediator) -> tuple[str, int]:
        worker = self.workers[mediator]
        return worker.req, worker.ordinal

    # ------------------------------------------------------------ the owner

    def serving(
        self,
        mediator: Mediator,
        provider: str,
        value: Any,
    ) -> None:
        """Put what this stage is about to serve its worker in the step's outbox.

        Copied now, before the worker gets it: the block may change the value
        in place before it parks again (vLLM's fused norm writes into its
        inputs), and the peers must get what the worker was handed.
        """
        worker = self.workers.get(mediator)
        if worker is not None and worker.exporting == provider:
            # Read for an export: the other stages' copies did not ask for it.
            worker.exporting = None
            return
        if self._sends(provider) and self.link.peers:
            self.outbox.append((VALUE, self.local_rank, *self._key(mediator), provider, _clone(value)))

    def failed(self, mediator: Mediator, message: str) -> None:
        """This worker will serve nothing more: tell the peers' copies waiting on it."""
        self.outbox.append((ERROR, self.local_rank, *self._key(mediator), None, message))

    def served(
        self,
        mediator: Mediator,
        provider: str,
        value: Any,
        selected: Optional[tuple] = None,
        event: Event = Event.VALUE,
    ) -> None:
        """The worker has parked again: note the step, then answer what it asks next.

        A cache observation (``selected``) stays where it was made: each
        stage's cache keeps what its own modules produced, and the caches are
        unioned at collect, so this stage's saves go home for that.
        """
        if selected is not None:
            if self.owner(provider) is None:
                self.workers[mediator].reports = True
            return
        if self.owner(provider) is None:
            # A local visit is served in the round being run, so that is the
            # step the block is at, whatever module fired.
            self.workers[mediator].step = self.rounds.get(self.workers[mediator].req, 0)
        self.chase(mediator)

    def started(self, mediator: Mediator) -> None:
        """A worker has started and parked for the first time."""
        self.chase(mediator)

    # ------------------------------------------------------------- the wire

    def flush_forward(self) -> list[tuple]:
        """The entries for the next stage: this step's, and the earlier stages'
        that arrived this step, which the stages after this one have not seen."""
        entries = self.outbox + self.relayed
        self.outbox, self.relayed = [], []
        return entries

    def flush_backward(self, reqs: Iterable[str]) -> list[tuple]:
        """The last stage's entries for the earlier ones after a step: what it
        and the stages between served (see `receive` for which those are),
        and a mark per request that the step is done, so a worker waiting for
        a value of it stops waiting. The mark carries how many steps the
        request has had, so a stage that skipped the exchange on earlier steps
        (see `_pipeline_exchange_after_sampling`) catches up."""
        entries = self.outbox + self.relayed + [(ROUND, self.local_rank, req, self.rounds.get(req, 0) + 1, None, None) for req in reqs]
        self.outbox, self.relayed = [], []
        return entries

    def receive(self, entries: list[tuple], forward: bool) -> None:
        """File a payload's entries. Forward, the ones from earlier stages are
        this stage's and are kept for the stages after it; backward, the ones
        from later stages. Each value is filed once whichever way it came.

        What is kept to send on is a copy taken now: the filed value is handed
        to this stage's copy of the block, which may change it in place before
        the send. A stage before the last sends on everything it got forward;
        the last sends back only the stages between's, since the first stage's
        reached every later stage forward and no stage before it needs them.
        """
        last = self.local_rank == self.link.world - 1
        for entry in entries:
            kind, stage, req, ordinal, provider, payload = entry
            if (stage < self.local_rank) != forward or stage == self.local_rank:
                continue
            key = (req, ordinal)
            if kind == VALUE:
                self.inbox.setdefault(key, {}).setdefault(provider, deque()).append(payload)
            elif kind == ERROR:
                self.errors.setdefault(key, {})[provider] = payload
            elif kind == ROUND:
                self.arrived[req] = max(self.arrived.get(req, 0), ordinal)
            if forward and (not last or stage > 0):
                self.relayed.append((kind, stage, req, ordinal, provider, _clone(payload)))

    # --------------------------------------------------------- the receiver

    def _step(self, mediator: Mediator) -> int:
        """The step of the run the worker's block is at.

        Two sources: a local visit is served in the round being run, which
        `served` records; and ``tracer.iter`` pins a worker's requests to a
        step, read off the pending request while the pin stands (it is relaxed
        after its first hit, and the requests that follow in the same step
        carry occurrence counts instead). A block with no ``tracer.iter`` and
        no local visit yet is at step 0.
        """
        pending = mediator.pending
        if mediator.iteration is not None and pending is not None and pending.iteration is not None:
            self.workers[mediator].step = pending.iteration
        return self.workers[mediator].step

    def _produced(self, mediator: Mediator, owner: int) -> bool:
        """Whether ``owner``'s values for the step the worker is at are here.

        An earlier stage's values for a step arrive with the step, before this
        stage's forward; a later stage's arrive after that stage's forward of
        the step, before this stage's next one, and `arrived` counts them.
        """
        step = self._step(mediator)
        if owner > self.local_rank:
            return step < self.arrived.get(self.workers[mediator].req, 0)
        return step <= self.rounds.get(self.workers[mediator].req, 0)

    def needs_backward(self, mediator: Mediator) -> bool:
        """Return whether the worker is at a step this stage has already run.

        A worker parked there on a later stage's value takes it from that
        step's backward payload, so the stage has to receive it; one at a step
        still ahead takes it from that step's payload instead.
        """
        return self._step(mediator) < self.rounds.get(self.workers[mediator].req, 0)

    def chase(self, mediator: Mediator) -> None:
        """Answer the worker's requests for other stages' modules as far as possible now.

        A write to another stage's module is absorbed (the owner applies the
        same line). A read is answered from the inbox once the owner's values
        for that step are here (see `_produced`); otherwise the worker stays
        parked for `serve` to answer at a later step.
        """
        while mediator.alive and (pending := mediator.pending) is not None and pending.provider is not None:
            owner = self.owner(pending.provider)
            if owner is None:
                if not self._take_shared(mediator):
                    return
                continue
            if pending.event in (Event.SWAP, Event.SKIP):
                self._resume(mediator, mediator.switch)
                continue
            if pending.event is not Event.VALUE or not self._produced(mediator, owner):
                return
            self._take(mediator, owner)

    def _take(self, mediator: Mediator, owner: int) -> None:
        """Hand the worker the next item filed for its read, or why there is none."""
        provider = mediator.pending.provider
        key = self._key(mediator)
        items = self.inbox.get(key, {}).get(provider)
        if items:
            value = items.popleft()
            self._hand(mediator, tree_map(lambda t: t.to(self.device) if isinstance(t, torch.Tensor) else t, value))
            return
        errors = self.errors.get(key, {})
        message = errors.get(provider, errors.get(None))
        if message is None:
            message = (
                f"'{provider}' was requested at step {self._step(mediator)} of request "
                f"{self.workers[mediator].req!r}, but stage {owner} served nothing for it in that step: "
                "its copy of the block did not reach that read, or the model ran past it"
            )
        self._hand(mediator, RemoteError(message))

    def _hand(self, mediator: Mediator, value: Any) -> None:
        """Resume the worker with ``value`` (thrown into it when it is a RemoteError)."""
        mediator.worker.parent = getcurrent()
        # A pinned step relaxes on its first hit, as it does when a local visit
        # serves it, so the step's later requests follow the model.
        if mediator.iteration:
            mediator.iteration = None
        if isinstance(value, RemoteError):
            self._resume(mediator, lambda: mediator.worker.throw(value))
        else:
            self._resume(mediator, lambda: mediator.switch(value))

    def _resume(self, mediator: Mediator, resume: Callable[[], Any]) -> None:
        """Run the worker to where it parks next; a raise on the way is its request's own error."""
        try:
            mediator.pending = resume()
        except Exception as exception:
            # The block raised on the way: deferred to its own request, as a
            # raise out of a module's handoff is (see Interleaver.handle).
            if not self.defer_exceptions:
                raise
            mediator.exception = exception
            mediator.pending = None

    def _settle_round(self, calls: list) -> Optional[EarlyStopException]:
        """Run the round's calls for their requests, and chase what each resumed worker asks next.

        The coalescer runs the calls outside the callers' blocks, so a state a
        call fetches from another stage is kept for the callers' requests (see
        `Kept.calling`). A worker resumed from a call may next ask for another
        stage's module: a read already in the inbox, or a write to absorb.
        Chasing it inside the round lets it park on its next call in time for
        the next round, so it runs together with the other workers' calls
        rather than alone.
        """
        with self.link.kept.calling(self.workers[mediator].req for mediator, _ in calls):
            stopped = super()._settle_round(calls)
        for mediator, _ in calls:
            try:
                self.chase(mediator)
            except Exception as exception:
                stopped = self._failed(mediator, exception) or stopped
        return stopped

    def serve(self, mediators: Iterable[Mediator]) -> None:
        """Resume workers parked on other stages' values that have arrived.

        Called at the start of a step for the workers of the requests it runs.
        With a coalescer, or a worker that `intercepts_calls`, runs with
        ``interleaving`` set, so module calls the resumed workers make park and
        run together in `settle` rather than one worker at a time. A worker that raises is handled as in `settle`, and
        the other workers are still served.
        """
        workers = list(mediators)
        was = self.interleaving
        self.interleaving = was or self.coalescer is not None or any(mediator.intercepts_calls for mediator in workers)
        stopped = None
        try:
            for mediator in workers:
                try:
                    if not mediator.alive or (pending := mediator.pending) is None or pending.provider is None:
                        continue
                    owner = self.owner(pending.provider)
                    if owner is None:
                        if self._take_shared(mediator):
                            self.chase(mediator)
                        continue
                    if pending.event is not Event.VALUE or not self._produced(mediator, owner):
                        continue
                    self._take(mediator, owner)
                    self.chase(mediator)
                except Exception as exception:
                    stopped = self._failed(mediator, exception) or stopped
            stopped = self.settle(workers) or stopped
        finally:
            self.interleaving = was
        if stopped is not None:
            raise stopped

    def enrol(self, mediator: Mediator, req: str, ordinal: int) -> None:
        """A new request's worker: which request it rides and which of its workers it is.

        The same on every stage, since every stage builds the same workers in
        the same order, so the stages can name a worker to each other.
        """
        self.workers[mediator] = Worker(req, ordinal)

    def finished(self, req: str) -> None:
        """Forget a request: its rounds here, what was filed for it, and what was kept for it."""
        for mediator in [mediator for mediator, worker in self.workers.items() if worker.req == req]:
            del self.workers[mediator]
        self.rounds.pop(req, None)
        self.arrived.pop(req, None)
        for key in [key for key in self.inbox if key[0] == req]:
            del self.inbox[key]
        for key in [key for key in self.errors if key[0] == req]:
            del self.errors[key]
        self.link.drop(req)
