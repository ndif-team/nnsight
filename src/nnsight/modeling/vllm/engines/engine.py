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

import pickle
from typing import Any

from vllm.v1.engine.llm_engine import LLMEngine

from ..wire import unpack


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

    Only the first tensor-parallel rank replies with values; the rest reply
    ``None``. The reply is the wire form of [`pack`][nnsight.modeling.vllm.wire.pack];
    tensors land on the device they were saved on, or on ``device`` when given.
    """
    reply = next(reply for reply in replies if reply is not None)
    return unpack(reply["meta"], reply["buffers"], device)


async def acollect(engine: Any, request_id: str, output: Any = None, device: Any = None) -> dict | None:
    """One finished request's collected values.

    The awaitable form, for the engines whose ``collective_rpc`` is a coroutine.
    ``output`` is the finished ``RequestOutput``, which the worker cannot build
    and needs in order to serve ``tracer.result``; without one this is simply the
    call that winds the request's workers up and frees what they held. Every rank
    is called, since each has workers to wind up, but only the first
    tensor-parallel rank replies with values; the rest reply ``None``. Tensors
    land on ``device`` when given (see `collected_from`).
    """
    ids = [request_id]
    args = (ids, ids) if output is None else (ids, ids, pickle.dumps({request_id: output}))
    replies = await engine.collective_rpc("collect_nnsight", args=args)
    return collected_from(replies, device).get(request_id)


class NNsightLLMEngine(LLMEngine):
    """An engine that attaches each finished request's saved values to its output.

    `VLLM._load_sync` swaps this class onto vLLM's engine rather than building
    it, and sets the two attributes `step` reads: ``nnsight_owed``, the requests
    that carried a block or named edits, and ``nnsight_edits``, the model's
    installed edits.
    """

    def add_request(self, request_id: str, prompt: Any, params: Any, *args: Any, **kwargs: Any) -> str:
        extra_args = getattr(params, "extra_args", None) or {}
        if "nnsight_mediator" in extra_args or "nnsight_edits" in extra_args:
            self.nnsight_owed.add(request_id)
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
