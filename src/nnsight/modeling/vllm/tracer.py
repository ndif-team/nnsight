"""A tracer whose workers can be built without running the model.

The base [`InterleavingTracer`][nnsight.intervention.tracer.InterleavingTracer] builds a trace's
workers and, in the same step, runs the forward. An async vLLM trace instead hands
the request to the engine and streams the outputs, so it needs the worker-building
step on its own, before any forward. [`VLLMTracer`][nnsight.modeling.vllm.tracer.VLLMTracer] factors that step into
[`prepare`][nnsight.modeling.vllm.tracer.VLLMTracer.prepare]; the synchronous path (`execute`) still runs it and then the
forward, exactly as the base does. Keeping this in the vLLM package leaves the base
tracer untouched.
"""

from __future__ import annotations

from types import CodeType
from typing import Any

from ...intervention.interleaver import Mediator
from ...intervention.tracer import InterleavingTracer
from ...tracing.tracer import push_result
from ...intervention.util import clear_shared_locals, shared_locals
from ...tracing.util import Scope


def no_barrier(n: int) -> None:
    """Refuse a barrier, which this runtime cannot hold.

    A barrier releases when ``n`` of a trace's blocks have reached it, which
    needs them all running against one forward. Here each invoke is a separate
    vLLM request, scheduled independently and possibly in different steps
    entirely, so the blocks never coexist and the barrier would simply never
    release — a hang rather than an error. Say so at the call instead.
    """
    raise NotImplementedError(
        f"tracer.barrier({n}) cannot work on vLLM: each invoke is its own "
        "request and the engine schedules them independently, so the blocks "
        "never run against the same forward and the barrier would never "
        "release. Compute the shared value outside the trace, or put both "
        "prompts in one invoke."
    )


class VLLMTracer(InterleavingTracer):
    """An [`InterleavingTracer`][nnsight.intervention.tracer.InterleavingTracer] whose worker-building is callable on its own."""

    def barrier(self, n: int) -> None:
        """Not available here — see [`no_barrier`][nnsight.modeling.vllm.tracer.no_barrier]."""
        no_barrier(n)

    def prepare(self, code: CodeType) -> tuple:
        """Build the trace's workers and combined call input, without running the model.

        The first half of `execute`: collect the invoke workers (or the single
        direct-input worker) onto the interleaver and assemble the batched call
        input, then return the workers alongside it. The async backend uses this to
        get the workers to serialize and the input to submit, in place of
        [`interleave`][nnsight.intervention.envoy.Envoy.interleave].

        Returns:
            ``(workers, args, kwargs)`` — the workers to read results from, and the
            combined ``(args, kwargs)`` for the model call.
        """
        frame = self.info.frame
        glbls = frame.f_globals
        interleaver = self.envoy.interleaver
        # The batcher belongs to this trace; each Invoker adds its input to it through
        # self.tracer.batcher while the body runs to collect invokes.
        self.batcher = self.envoy._batcher_class(self.envoy, self.kwargs)
        # >0 rows means direct input (one implicit invoke); 0 means invoke mode
        # (the body defines the batch via tracer.invoke(...)). Trace-level params
        # that aren't data go to the call.
        if self.envoy._batch_size(*self.args, **self.kwargs):
            mediator = Mediator(
                code,
                glbls,
                dict(frame.f_locals),
                node=self.node,
            )
            mediator.batch_group = self.batcher.add(*self.args, **self.kwargs)
            interleaver.mediators.append(mediator)
            forward_kwargs: dict[str, Any] = {}
        else:
            forward_kwargs = dict(self.kwargs)
            # Invokers append their workers as this runs.
            exec(code, Scope(dict(frame.f_locals), shared_locals(frame), glbls))
            if not interleaver.mediators:
                raise ValueError(
                    "trace() needs an input, or at least one "
                    "`with tracer.invoke(...)` block"
                )

        mediators = list(interleaver.mediators)
        args, kwargs = self.batcher.assemble(self.fn)
        return mediators, args, {**kwargs, **forward_kwargs}

    def execute(self, code: CodeType) -> None:
        """Build the workers, run the forward interleaved, push results back."""
        model = self.envoy
        if model._threaded():
            # Other threads trace this engine too. They share the interleaver
            # while a trace builds its workers, and nothing while the engine runs.
            try:
                with model.interleaver.building:
                    try:
                        mediators, (prompts, params, adapters), kwargs = self.prepare(code)
                        model._attach_mediators(params, adapters, **kwargs)
                    finally:
                        model.interleaver.cancel()
                outputs = model._wait(model._generate_async(prompts, params, adapters))
                model._collect(mediators, outputs)
                for mediator in mediators:
                    push_result(self.info.frame, mediator.lcls.writes())
            finally:
                clear_shared_locals()
            return
        try:
            mediators, args, kwargs = self.prepare(code)
            self.envoy.interleave(self.fn, *args, **kwargs)
            # Not in a finally: a trace that raises binds nothing.
            for mediator in mediators:
                push_result(self.info.frame, mediator.lcls.writes())
        finally:
            # interleave clears the interleaver on its way out; do it here too so a
            # failure before it doesn't leave workers/batcher behind.
            self.envoy.interleaver.cancel()
            # The invoke bodies that shared a store are done with it; holding it
            # until the outermost trace exits leaks a frame per trace.
            clear_shared_locals()
