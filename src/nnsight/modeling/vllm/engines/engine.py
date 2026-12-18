"""Carry saved values back out of the engine.

A worker's saved values live in the worker process, and nothing in vLLM's own
output carries them. The engine knows when a request finishes, which is when its
worker has nothing left to run, so that is where they are fetched and attached to
the output the request produced.

While a block is registered (see
[`nnsight.modeling.vllm.registration`][nnsight.modeling.vllm.registration]),
every finished request is collected for, not only the traced ones: the block
runs on requests nnsight never created, and this is the one place their values
can be handed back on the output they belong to. With none registered, only a
traced request is.
"""

from __future__ import annotations

import asyncio
import pickle
import weakref
from typing import Any

from vllm.v1.engine.llm_engine import LLMEngine

from ..registration import bind_edits
from ..wire import unpack


def merge_saves(reports: list[dict]) -> dict:
    """One dict of saved values from the ranks' reports, the last rank's first.

    The last rank's value of a name wins: under pipeline parallelism every
    value the block reads reaches the last stage, whose copy of the block
    runs to the end holding all of them, and under tensor parallelism the
    ranks hold equal values. A cache is the one thing that stays where it was
    made, each stage's holding what its own modules produced, so a name bound
    to a cache is the union of the ranks' entries by module path.
    """
    from ....intervention.cache import Cache, CacheView

    def cache_of(value: Any) -> Cache | None:
        # tracer.cache() hands the block a CacheView over its Cache.
        if isinstance(value, CacheView):
            return value._cache
        return value if isinstance(value, Cache) else None

    ordered = list(reversed(reports))
    merged: dict[str, Any] = {}
    for report in ordered:
        for name, value in report.items():
            merged.setdefault(name, value)
    for name, value in merged.items():
        cache = cache_of(value)
        if cache is None:
            continue
        for report in ordered:
            other = cache_of(report.get(name))
            if other is not None and other is not cache:
                for path, entries in other.entries.items():
                    cache.entries.setdefault(path, entries)
    return merged


def merge_collected(replies: list[dict]) -> dict:
    """Combine the unpacked replies to ``collect_nnsight`` into one entry per request.

    The first tensor-parallel rank of each pipeline stage replies, and the
    other ranks reply ``None``: without pipeline parallelism that is one
    reply, which this hands back as it is. Under it, the last stage's reply
    carries every value the block read, and an earlier stage's carries what
    only it holds, a cache that observed its own modules (see the runner's
    ``_reports_saves``). Saves and registered values are taken the last
    stage's first (`merge_saves`), and so is the error, a real one over a stop.
    """
    if len(replies) == 1:
        return replies[0]
    merged: dict[str, dict] = {}
    reports: dict[str, dict] = {}
    for reply in replies:
        for request_id, entry in reply.items():
            into = merged.setdefault(
                request_id,
                {"saves": {}, "error": None, "registered": {}, "sequences": {}},
            )
            report = reports.setdefault(request_id, {"saves": [], "registered": [], "errors": [], "sequences": {}})
            report["saves"].append(entry.get("saves") or {})
            report["registered"].append(entry.get("registered") or {})
            report["errors"].append(entry.get("error"))
            for index, sequence in (entry.get("sequences") or {}).items():
                into["sequences"].setdefault(index, {"saves": {}, "registered": {}})
                per_index = report["sequences"].setdefault(index, {"saves": [], "registered": []})
                per_index["saves"].append(sequence.get("saves") or {})
                per_index["registered"].append(sequence.get("registered") or {})
    for request_id, report in reports.items():
        into = merged[request_id]
        errors = [error for error in reversed(report["errors"]) if error is not None]
        into["error"] = next((error for error in errors if not error["is_control_flow"]), errors[0] if errors else None)
        into["saves"] = merge_saves(report["saves"])
        into["registered"] = merge_saves(report["registered"])
        for index, per_index in report["sequences"].items():
            into["sequences"][index]["saves"] = merge_saves(per_index["saves"])
            into["sequences"][index]["registered"] = merge_saves(per_index["registered"])
    return merged


def attach(output: Any, entry: dict) -> None:
    """Put a request's collected values on its output.

    ``saves`` carries both kinds, since from the caller's side they are simply
    what was saved for this request. ``nnsight_saves`` keeps the trace's own
    apart, because that is what gets pushed back into the trace's variables and a
    registered value must not land there — see
    [`collect_nnsight`][nnsight.modeling.vllm.model_runners.GPUModelRunner.NNsightGPUModelRunner.collect_nnsight].

    A request that asked for several sampled sequences ran the block once per
    sequence, so each has values of its own. They go on the completion they
    belong to — ``output.outputs[i].saves``, alongside that sequence's text and
    token ids — while ``output.saves`` stays the primary sequence's, which is all
    there is unless ``n`` was set.
    """
    output.saves = {**entry["registered"], **entry["saves"]}
    output.nnsight_saves = entry["saves"]
    output.nnsight_error = entry["error"]
    # An nnengine program's saves, exports and stop (see `..nnengine`).
    if "nnengine" in entry:
        output.nnengine = entry["nnengine"]

    sequences = entry.get("sequences") or {}
    for completion in getattr(output, "outputs", ()) or ():
        sequence = sequences.get(getattr(completion, "index", 0))
        if sequence is not None:
            completion.saves = {**sequence["registered"], **sequence["saves"]}
    # The trace's own, per sequence and in order, for the push back into the
    # caller's variables.
    output.nnsight_sequences = [
        sequences[index]["saves"] for index in sorted(sequences)
    ]


def collected_from(replies: list, device: Any = None) -> dict:
    """The values in the replies to a ``collect_nnsight`` call, by request id.

    Only the first tensor-parallel rank of each pipeline stage replies with
    values; the rest reply ``None``. A reply is the wire form of
    [`pack`][nnsight.modeling.vllm.wire.pack]; tensors land on the device they
    were saved on, or on ``device`` when given. Several stages' replies are
    combined by `merge_collected`.
    """
    return merge_collected(
        [unpack(reply["meta"], reply["buffers"], device) for reply in replies or () if reply is not None]
    )


class _CollectBatcher:
    """One ``collect_nnsight`` call for every request of an engine that finishes together.

    An async engine finishes many requests in one step, and more while a collect
    is in flight; a call per request puts a round trip to every rank (a barrier
    across them under tensor or pipeline parallelism) behind each one. The
    requests waiting for the same ``device`` when a call is made share it, as
    the synchronous engine's step collects every request it finished in one call.
    """

    def __init__(self) -> None:
        self.pending: list[tuple[str, Any, Any, asyncio.Future]] = []
        self.task: asyncio.Task | None = None

    def submit(self, engine: Any, request_id: str, output: Any, device: Any) -> asyncio.Future:
        """Queue a request for the next call; the future resolves to its collected values."""
        loop = asyncio.get_running_loop()
        # A drain is gone once its loop closes, whether or not it finished; a new
        # one starts on a list of its own, so the old one's waiters stay with it.
        if self.task is None or self.task.done() or self.task.get_loop() is not loop:
            self.pending = []
            self.task = loop.create_task(self._drain(engine, self.pending))
        future = loop.create_future()
        self.pending.append((request_id, output, device, future))
        return future

    @staticmethod
    async def _drain(engine: Any, pending: list) -> None:
        """Make calls until no request on ``pending`` is waiting.

        A failed call fails only its own requests. Each call carries the
        waiting requests of one ``device``, so a request's tensors are never
        unpacked onto a device another request asked for.
        """
        try:
            while pending:
                # One turn of the loop, so requests whose outputs reach their
                # streams in the same turn share the call. Best effort: vLLM's
                # output handler hands a step's outputs over in chunks with a
                # turn between them, so one step's requests can take several calls.
                await asyncio.sleep(0)
                device = pending[0][2]
                # Kept on `pending` until answered, so a cancellation below
                # still reaches them.
                batch = [entry for entry in pending if entry[2] == device]
                try:
                    ids = [request_id for request_id, *_ in batch]
                    outputs = {request_id: output for request_id, output, *_ in batch if output is not None}
                    args = (ids, ids, pickle.dumps(outputs)) if outputs else (ids, ids)
                    replies = await engine.collective_rpc("collect_nnsight", args=args)
                    values = collected_from(replies, device)
                    for request_id, *_, future in batch:
                        # A waiter cancelled meanwhile is still collected, which
                        # frees its workers.
                        if not future.done():
                            future.set_result(values.get(request_id))
                except Exception as exception:
                    for *_, future in batch:
                        if not future.done():
                            future.set_exception(exception)
                answered = {id(entry) for entry in batch}
                pending[:] = [entry for entry in pending if id(entry) not in answered]
        except BaseException:
            # Cancelled (the loop is shutting down), or closed when a loop that
            # closed without cancelling it is collected: nothing will answer the
            # waiters, and a closed loop cannot be told.
            for *_, future in pending:
                if not future.done() and not future.get_loop().is_closed():
                    future.cancel()
            pending.clear()
            raise


# A batcher holds its engine only through a running drain, so an engine that is
# dropped takes its batcher with it.
_BATCHERS: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


async def acollect(engine: Any, request_id: str, output: Any = None, device: Any = None) -> dict | None:
    """One finished request's collected values.

    The awaitable form, for the engines whose ``collective_rpc`` is a coroutine.
    ``output`` is the finished ``RequestOutput``, which the worker cannot build
    and needs in order to serve ``tracer.result``; without one this is simply the
    call that winds the request's workers up and frees what they held. Every rank
    is called, since each has workers to wind up, but only the first
    tensor-parallel rank of each pipeline stage replies with values; the rest
    reply ``None``. Tensors land on ``device`` when given (see `collected_from`).
    Requests of one engine collected at the same time share one call (see
    `_CollectBatcher`).
    """
    batcher = _BATCHERS.get(engine)
    if batcher is None:
        batcher = _BATCHERS[engine] = _CollectBatcher()
    return await batcher.submit(engine, request_id, output, device)


class NNsightLLMEngine(LLMEngine):
    """An engine that attaches each finished request's saved values to its output.

    `VLLM._load_sync` swaps this class onto vLLM's engine rather than building
    it, and sets the two attributes `step` reads: ``nnsight_owed``, the requests
    that carried a block or named edits, and ``nnsight_edits``, the model's
    installed edits.
    """

    def add_request(self, request_id: str, prompt: Any, params: Any, *args: Any, **kwargs: Any) -> str:
        extra_args = getattr(params, "extra_args", None) or {}
        if {"nnsight_mediator", "nnsight_edits", "nnsight_program", "nnsight_program_registrations"} & set(extra_args):
            self.nnsight_owed.add(request_id)
        # Nothing is installed between this call and the request's first step on
        # the synchronous engine, so with no edit there is nothing to fix or salt.
        if self.nnsight_edits:
            prompt, params = bind_edits(prompt, params, self.nnsight_edits)
        return super().add_request(request_id, prompt, params, *args, **kwargs)

    def abort_request(self, request_ids: list[str], internal: bool = False) -> None:
        super().abort_request(request_ids, internal)
        # An aborted request never finishes, so `step` never collects it; collect
        # now, which unwinds its workers and frees what they held.
        ids = list(request_ids)
        self.engine_core.collective_rpc("collect_nnsight", args=(ids, ids))

    def step(self) -> Any:
        outputs = super().step()

        # Only a request that carried a block is owed anything, unless an edit is
        # installed, which runs on every request. A collect for the rest would
        # find nothing and still wait behind the step already in flight. The
        # outputs ride along so a block parked on `tracer.result` can be served:
        # the value it is waiting for is assembled here, not in the worker.
        finished = [output for output in outputs if output.finished]
        by_id = {
            output.request_id: output
            for output in finished
            if self.nnsight_edits or output.request_id in self.nnsight_owed
        }
        self.nnsight_owed.difference_update(output.request_id for output in finished)
        if not by_id:
            return outputs

        # Pickled here: the utility call is msgpack-encoded on its way to the
        # engine core, which refuses a plain object like RequestOutput unless
        # VLLM_ALLOW_INSECURE_SERIALIZATION is set; bytes pass natively.
        finished = list(by_id)
        replies = self.engine_core.collective_rpc(
            "collect_nnsight", args=(finished, finished, pickle.dumps(by_id))
        )
        collected = collected_from(replies)
        for output in outputs:
            entry = collected.get(output.request_id)
            if entry is not None:
                attach(output, entry)

        return outputs
