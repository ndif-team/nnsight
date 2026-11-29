"""Request tracking and lifecycle across the process boundary.

Each invoke becomes one vLLM request that the engine schedules on its own clock,
so the port has to keep three things straight: which tokens in a step's flat slab
belong to which request, which requests are still running, and which have finished
and can be forgotten. These tests exercise that bookkeeping directly — batched
requests of different lengths, generations that finish at different steps, and the
worker-side state left behind once a request is done.
"""

import subprocess
import sys
import textwrap

import pytest
import torch

pytest.importorskip("vllm")

import nnsight  # noqa: E402


def _worker_request_state(worker):
    """Read a worker's request bookkeeping, run there via ``collective_rpc``.

    The tracked workers live in the worker process; this returns how many there are
    and how many have been started (their greenlet exists), so the client can assert
    a finished request was cleaned up — collect drops the mediator, so both fall to 0.
    """
    requests = worker.model_runner.nnsight_requests
    traced = [r.mediator for r in requests.requests.values() if r.mediator is not None]
    return {
        "mediators": len(traced),
        "started": sum(1 for mediator in traced if mediator.worker is not None),
    }


def _request_state(model):
    return model.vllm_entrypoint.llm_engine.collective_rpc(_worker_request_state)[0]


def _out_of_batch(worker) -> int:
    """How many workers a runner holds as out of the batch, run there via ``collective_rpc``."""
    return len(worker.model_runner.nnsight_requests.out)


class TestClientCleanup:
    @torch.no_grad()
    def test_mediators_cleared_after_trace(self, vllm_gpt2, ET_prompt):
        with vllm_gpt2.trace(ET_prompt, temperature=0.0, top_p=1):
            vllm_gpt2.logits.save()

        # The interleaver's per-trace workers are dropped when the trace ends.
        assert vllm_gpt2.interleaver.mediators == []

    @torch.no_grad()
    def test_repeated_traces_stay_correct(self, vllm_gpt2, ET_prompt):
        for _ in range(5):
            with vllm_gpt2.trace(ET_prompt, temperature=0.0, top_p=1):
                logits = vllm_gpt2.logits.save()
            assert vllm_gpt2.tokenizer.decode(logits.argmax(dim=-1)) == " Paris"
            assert vllm_gpt2.interleaver.mediators == []


class TestWorkerCleanup:
    @torch.no_grad()
    def test_finished_request_is_forgotten(self, vllm_gpt2, ET_prompt):
        with vllm_gpt2.trace(ET_prompt, temperature=0.0, top_p=1):
            vllm_gpt2.logits.save()

        # collect_nnsight pops each finished request, so nothing is left behind.
        assert _request_state(vllm_gpt2)["mediators"] == 0

    @torch.no_grad()
    def test_generation_leaves_no_residue(self, vllm_gpt2, MSG_prompt):
        with vllm_gpt2.trace(
            MSG_prompt, temperature=0.0, top_p=1.0, max_tokens=5
        ) as tracer:
            logits = list().save()
            for _ in tracer.all():
                logits.append(vllm_gpt2.logits)

        assert len(logits) == 5
        state = _request_state(vllm_gpt2)
        assert state["mediators"] == 0
        assert state["started"] == 0

    @torch.no_grad()
    def test_an_interrupted_run_leaves_nothing_for_the_next(
        self, vllm_gpt2, ET_prompt, MSG_prompt
    ):
        # `LLM.generate` returns every output its engine finishes, so requests an
        # interrupted run left behind came back in the next trace's variables.
        engine = vllm_gpt2.vllm_entrypoint.llm_engine

        def interrupted():
            del engine.step
            engine.step()
            raise KeyboardInterrupt

        engine.step = interrupted
        with pytest.raises(KeyboardInterrupt):
            with vllm_gpt2.trace(temperature=0.0, max_tokens=8, ignore_eos=True) as tracer:
                with tracer.invoke(ET_prompt):
                    hidden = vllm_gpt2.transformer.h[5].output.save()
                with tracer.invoke(MSG_prompt):
                    hidden = vllm_gpt2.transformer.h[5].output.save()

        with vllm_gpt2.trace(ET_prompt, temperature=0.0, max_tokens=1):
            hidden = vllm_gpt2.transformer.h[5].output.save()

        assert isinstance(hidden, torch.Tensor)
        assert engine.collective_rpc("nnsight_request_count") == [0]

    @torch.no_grad()
    def test_nothing_is_held_once_the_last_request_is_collected(
        self, vllm_gpt2, ET_prompt, MSG_prompt
    ):
        # The short request ends one step before the long one, so its worker
        # sits out that last step, and no step after it lets it go.
        with vllm_gpt2.trace(temperature=0.0, ignore_eos=True) as tracer:
            with tracer.invoke(ET_prompt, max_tokens=5):
                short = list().save()
                for _ in tracer.all():
                    short.append(vllm_gpt2.samples)
            with tracer.invoke(MSG_prompt, max_tokens=6):
                long = list().save()
                for _ in tracer.all():
                    long.append(vllm_gpt2.samples)

        assert len(long) >= 6
        engine = vllm_gpt2.vllm_entrypoint.llm_engine
        assert engine.collective_rpc(_out_of_batch) == [0]

    @torch.no_grad()
    def test_only_a_traced_request_is_collected(self, vllm_gpt2, ET_prompt):
        # A collect waits behind the step in flight, so a request owed nothing
        # (no block, no edit installed) must not cost one.
        core = vllm_gpt2.vllm_entrypoint.llm_engine.engine_core
        rpc, methods = core.collective_rpc, []

        def counted(method, *args, **kwargs):
            methods.append(method)
            return rpc(method, *args, **kwargs)

        core.collective_rpc = counted
        try:
            vllm_gpt2.generate([ET_prompt, ET_prompt], max_tokens=2)
            assert "collect_nnsight" not in methods

            with vllm_gpt2.trace(ET_prompt, max_tokens=2):
                hidden = vllm_gpt2.transformer.h[5].output.save()
            assert methods.count("collect_nnsight") == 1
            assert hidden.shape[-1] == 768
        finally:
            del core.collective_rpc


class TestBatchIsolation:
    @torch.no_grad()
    def test_clean_and_corrupted_are_independent(self, vllm_gpt2, ET_prompt):
        with vllm_gpt2.trace(temperature=0.0, top_p=1) as tracer:
            with tracer.invoke(ET_prompt):
                clean_hs = vllm_gpt2.transformer.h[-2].mlp.output.save()
                clean_logits = vllm_gpt2.logits.save()

            with tracer.invoke(ET_prompt):
                out = vllm_gpt2.transformer.h[-2].mlp.output.clone()
                out[:] = 0
                vllm_gpt2.transformer.h[-2].mlp.output = out
                corrupted_hs = vllm_gpt2.transformer.h[-2].mlp.output.save()
                corrupted_logits = vllm_gpt2.logits.save()

        assert not torch.all(clean_hs == 0)
        assert torch.all(corrupted_hs == 0)
        assert vllm_gpt2.tokenizer.decode(clean_logits.argmax(dim=-1)) == " Paris"
        assert vllm_gpt2.tokenizer.decode(corrupted_logits.argmax(dim=-1)) != " Paris"

    @torch.no_grad()
    def test_different_length_prompts_get_their_own_spans(
        self, vllm_gpt2, ET_prompt, MSG_prompt
    ):
        et_tokens = len(vllm_gpt2.tokenizer.encode(ET_prompt))
        msg_tokens = len(vllm_gpt2.tokenizer.encode(MSG_prompt))

        with vllm_gpt2.trace(temperature=0.0, top_p=1) as tracer:
            with tracer.invoke(ET_prompt):
                et_hs = vllm_gpt2.transformer.h[0].output.save()
                et_logits = vllm_gpt2.logits.save()

            with tracer.invoke(MSG_prompt):
                msg_hs = vllm_gpt2.transformer.h[0].output.save()
                msg_logits = vllm_gpt2.logits.save()

        # Each invoke is narrowed to exactly its own tokens within the shared slab,
        # not the whole batch.
        assert et_hs.shape[0] == et_tokens
        assert msg_hs.shape[0] == msg_tokens
        assert vllm_gpt2.tokenizer.decode(et_logits.argmax(dim=-1)) == " Paris"
        assert vllm_gpt2.tokenizer.decode(msg_logits.argmax(dim=-1)) == " New"

    @torch.no_grad()
    def test_identical_prompts_do_not_collide(self, vllm_gpt2, ET_prompt):
        with vllm_gpt2.trace(temperature=0.0, top_p=1) as tracer:
            with tracer.invoke(ET_prompt):
                first = vllm_gpt2.logits.save()
            with tracer.invoke(ET_prompt):
                second = vllm_gpt2.logits.save()

        # vLLM tags same-content requests with the same hash; the two saves must
        # still come home to their own invoke rather than overwriting each other.
        assert first is not second
        assert vllm_gpt2.tokenizer.decode(first.argmax(dim=-1)) == " Paris"
        assert vllm_gpt2.tokenizer.decode(second.argmax(dim=-1)) == " Paris"

    @torch.no_grad()
    def test_three_invokes_stay_distinct(self, vllm_gpt2, ET_prompt, MSG_prompt):
        JP_prompt = "The capital of Japan is the city of"

        with vllm_gpt2.trace(temperature=0.0, top_p=1) as tracer:
            with tracer.invoke(ET_prompt):
                a = vllm_gpt2.logits.save()
            with tracer.invoke(MSG_prompt):
                b = vllm_gpt2.logits.save()
            with tracer.invoke(JP_prompt):
                c = vllm_gpt2.logits.save()

        # Three requests in one batch, each collected under its own invoke.
        assert a is not b and b is not c and a is not c
        assert a.shape[-1] == vllm_gpt2.tokenizer.vocab_size
        assert vllm_gpt2.tokenizer.decode(a.argmax(dim=-1)) == " Paris"
        assert vllm_gpt2.tokenizer.decode(b.argmax(dim=-1)) == " New"

    @torch.no_grad()
    def test_invoke_body_may_reference_module_globals(self, vllm_gpt2, ET_prompt):
        # An invoke body is serialized into its request; a module global it uses
        # (here `torch`) must travel with it, not be dropped by the reducer.
        with vllm_gpt2.trace(temperature=0.0, top_p=1) as tracer:
            with tracer.invoke(ET_prompt):
                vllm_gpt2.transformer.h[-2].mlp.output = torch.zeros_like(
                    vllm_gpt2.transformer.h[-2].mlp.output
                )
                logits = vllm_gpt2.logits.save()

        assert vllm_gpt2.tokenizer.decode(logits.argmax(dim=-1)) != " Paris"

    @torch.no_grad()
    def test_empty_invoke_contributes_no_request(self, vllm_gpt2, ET_prompt):
        with vllm_gpt2.trace(temperature=0.0, top_p=1) as tracer:
            with tracer.invoke():
                pass
            with tracer.invoke(ET_prompt):
                logits = vllm_gpt2.logits.save()

        assert vllm_gpt2.tokenizer.decode(logits.argmax(dim=-1)) == " Paris"


class TestConcurrentGeneration:
    @torch.no_grad()
    def test_invokes_finish_at_their_own_step_counts(
        self, vllm_gpt2, ET_prompt, MSG_prompt
    ):
        with vllm_gpt2.trace(temperature=0.0, top_p=1.0) as tracer:
            with tracer.invoke(ET_prompt, max_tokens=6):
                et_logits = list().save()
                for _ in tracer.iter[:6]:
                    et_logits.append(vllm_gpt2.logits)

            with tracer.invoke(MSG_prompt, max_tokens=3):
                msg_logits = list().save()
                for _ in tracer.iter[:3]:
                    msg_logits.append(vllm_gpt2.logits)

        # The shorter request finishes at step 3 while the longer runs to 6; the
        # batch is repacked each decode step and each invoke collects its own count.
        assert len(et_logits) == 6
        assert len(msg_logits) == 3
        assert _request_state(vllm_gpt2)["mediators"] == 0

    @torch.no_grad()
    def test_intervention_on_one_of_several_invokes(self, vllm_gpt2, MSG_prompt):
        # The same prompt runs twice side by side; only the second is intervened
        # on, and only its prediction moves — the corruption stays in its own request.
        with vllm_gpt2.trace(temperature=0.0, top_p=1.0, max_tokens=3) as tracer:
            with tracer.invoke(MSG_prompt):
                clean = list().save()
                for _ in tracer.iter[:3]:
                    clean.append(vllm_gpt2.logits.argmax(dim=-1))

            with tracer.invoke(MSG_prompt):
                corrupted = list().save()
                for _ in tracer.iter[:3]:
                    out = vllm_gpt2.transformer.h[-2].output.clone()
                    out[:] = 0
                    vllm_gpt2.transformer.h[-2].output = out
                    corrupted.append(vllm_gpt2.logits.argmax(dim=-1))

        assert vllm_gpt2.tokenizer.batch_decode(clean) == [" New", " York", " City"]
        assert vllm_gpt2.tokenizer.batch_decode(corrupted) != [" New", " York", " City"]

    @torch.no_grad()
    def test_many_traces_leave_worker_empty(self, vllm_gpt2, ET_prompt, MSG_prompt):
        for prompt in (ET_prompt, MSG_prompt) * 3:
            with vllm_gpt2.trace(prompt, temperature=0.0, top_p=1, max_tokens=2):
                vllm_gpt2.logits.save()
        # No request bookkeeping accumulates across many traces.
        state = _request_state(vllm_gpt2)
        assert state["mediators"] == 0
        assert state["started"] == 0

    @torch.no_grad()
    def test_each_invoke_collects_its_own_generation(
        self, vllm_gpt2, ET_prompt, MSG_prompt
    ):
        # Each invoke keeps its own saved list, filled across its own generation
        # steps, and both come home from the one trace.
        with vllm_gpt2.trace(temperature=0.0, top_p=1.0, max_tokens=3) as tracer:
            with tracer.invoke(ET_prompt):
                et = list().save()
                for _ in tracer.all():
                    et.append(vllm_gpt2.logits.argmax(dim=-1))

            with tracer.invoke(MSG_prompt):
                msg = list().save()
                for _ in tracer.all():
                    msg.append(vllm_gpt2.logits.argmax(dim=-1))

        assert len(et) == 3
        assert len(msg) == 3
        assert vllm_gpt2.tokenizer.batch_decode(msg) == [" New", " York", " City"]


class TestSeveralSequences:
    """``n > 1``: one prompt, several sampled continuations.

    vLLM fans the request into a child per sequence, each of which runs its own
    copy of the block against its own rows. So there are `n` of every saved
    value, and they come back as a list — one entry per sequence, in order.
    """

    @torch.no_grad()
    def test_saves_come_back_one_per_sequence(self, vllm_gpt2, ET_prompt):
        with vllm_gpt2.trace(ET_prompt, max_tokens=3, temperature=1.0, seed=0, n=2):
            hidden = vllm_gpt2.transformer.h[5].output.save()

        assert isinstance(hidden, list) and len(hidden) == 2
        prompt_rows = len(vllm_gpt2.tokenizer.encode(ET_prompt))
        for value in hidden:
            assert value.shape[0] == prompt_rows

    @torch.no_grad()
    def test_one_sequence_is_still_one_value(self, vllm_gpt2, ET_prompt):
        # The list is what "more than one" looks like; n=1 is unchanged.
        with vllm_gpt2.trace(ET_prompt, max_tokens=3, temperature=0.0):
            hidden = vllm_gpt2.transformer.h[5].output.save()

        assert isinstance(hidden, torch.Tensor)

    @torch.no_grad()
    def test_the_result_is_each_sequences_own(self, vllm_gpt2, ET_prompt):
        # The engine's output carries n completions; each sequence's block is
        # handed a copy holding its own, so the result is a list like any other.
        with vllm_gpt2.trace(
            ET_prompt, max_tokens=3, temperature=1.0, seed=0, n=2
        ) as tracer:
            result = tracer.result.save()

        assert isinstance(result, list) and len(result) == 2
        for index, output in enumerate(result):
            assert type(output).__name__ == "RequestOutput"
            assert [completion.index for completion in output.outputs] == [index]

    @torch.no_grad()
    def test_equal_values_are_still_one_per_sequence(self, vllm_gpt2, ET_prompt):
        # The list does not depend on what was saved: `True` is one object in
        # every run, and was once collapsed to a single value for it.
        with vllm_gpt2.trace(ET_prompt, max_tokens=1, temperature=1.0, seed=0, n=3):
            flag = nnsight.save(True)

        assert flag == [True, True, True]

    @torch.no_grad()
    def test_a_registered_value_rides_its_own_sequences_result(
        self, vllm_gpt2_uncached, ET_prompt
    ):
        # Each sequence's result carries what an installed block saved for that
        # sequence. They once shared one output, which kept the last one's.
        model = vllm_gpt2_uncached

        with model.edit() as (tracer, edit):
            first = nnsight.save(model.samples.item())
        try:
            with model.trace(
                ET_prompt, max_tokens=1, temperature=1.0, seed=0, n=3
            ) as tracer:
                result = tracer.result.save()

            assert [output.saves["first"] for output in result] == [
                output.outputs[0].token_ids[0] for output in result
            ]
        finally:
            edit.clear()

    @torch.no_grad()
    def test_each_completion_carries_its_own(self, vllm_gpt2_uncached, ET_prompt):
        # An installed block runs once per sequence too, and its values ride the
        # completion they belong to — next to that sequence's text and token ids.
        # This is the shape an async or serve caller reads, where there is no
        # variable to push a list into.
        model = vllm_gpt2_uncached

        with model.edit() as (tracer, edit):
            hidden = model.transformer.h[5].output.save()
        try:
            output = model.generate([ET_prompt], max_tokens=3, temperature=1.0,
                                    seed=0, n=2)[0]

            assert len(output.outputs) == 2
            prompt_rows = len(model.tokenizer.encode(ET_prompt))
            for completion in output.outputs:
                assert completion.saves["hidden"].shape[0] == prompt_rows
            # Each sequence's own object, not one shared between them.
            assert (
                output.outputs[0].saves["hidden"]
                is not output.outputs[1].saves["hidden"]
            )
        finally:
            edit.clear()

    @torch.no_grad()
    def test_the_sequences_diverge_where_they_should(self, vllm_gpt2, ET_prompt):
        # Same prompt, so the prefill matches; the sampled steps are each
        # sequence's own.
        with vllm_gpt2.trace(
            ET_prompt, max_tokens=4, temperature=1.0, seed=0, n=2
        ) as tracer:
            steps = nnsight.save([])
            for _ in tracer.iter[:4]:
                steps.append(vllm_gpt2.samples)
            result = tracer.result.save()

        assert isinstance(steps, list) and len(steps) == 2
        first, second = (
            [int(step.flatten()[0]) for step in sequence] for sequence in steps
        )
        assert first == list(result[0].outputs[0].token_ids)
        assert second == list(result[1].outputs[0].token_ids)

    @torch.no_grad()
    def test_no_worker_is_left_behind(self, vllm_gpt2, ET_prompt):
        # The child requests are named "{index}_{parent}"; when that went
        # unmatched nothing was collected and nothing was ever freed.
        engine = vllm_gpt2.vllm_entrypoint.llm_engine

        for _ in range(3):
            with vllm_gpt2.trace(ET_prompt, max_tokens=2, temperature=1.0,
                                 seed=0, n=2):
                hidden = vllm_gpt2.transformer.h[5].output.save()

        assert engine.collective_rpc("nnsight_request_count") == [0]


class TestSameNameAcrossInvokes:
    """Several invokes saving one name: separate values, not copies of one."""

    @torch.no_grad()
    def test_each_invoke_keeps_its_own(self, vllm_gpt2, ET_prompt, MSG_prompt):
        # This is the shape every steering/patching recipe has. Merging them kept
        # only the last, so three prompts came back holding one prompt's value.
        with vllm_gpt2.trace(temperature=0.0, max_tokens=1) as tracer:
            with tracer.invoke(ET_prompt):
                hidden = vllm_gpt2.transformer.h[5].output.save()
            with tracer.invoke(MSG_prompt):
                hidden = vllm_gpt2.transformer.h[5].output.save()

        assert isinstance(hidden, list) and len(hidden) == 2
        # In invoke order, each sized to its own prompt.
        assert hidden[0].shape[0] == len(vllm_gpt2.tokenizer.encode(ET_prompt))
        assert hidden[1].shape[0] == len(vllm_gpt2.tokenizer.encode(MSG_prompt))

    @torch.no_grad()
    def test_distinct_names_are_untouched(self, vllm_gpt2, ET_prompt, MSG_prompt):
        with vllm_gpt2.trace(temperature=0.0, max_tokens=1) as tracer:
            with tracer.invoke(ET_prompt):
                et = vllm_gpt2.transformer.h[5].output.save()
            with tracer.invoke(MSG_prompt):
                msg = vllm_gpt2.transformer.h[5].output.save()

        assert isinstance(et, torch.Tensor) and isinstance(msg, torch.Tensor)
        assert et.shape[0] != msg.shape[0]

    @torch.no_grad()
    def test_a_container_saved_above_the_invokes_still_merges(
        self, vllm_gpt2, ET_prompt, MSG_prompt
    ):
        # One object locally, so its per-request copies merge slot-wise rather
        # than coming back as a list of copies.
        with vllm_gpt2.trace(temperature=0.0, max_tokens=1) as tracer:
            rows = nnsight.save([None, None])
            with tracer.invoke(ET_prompt):
                rows[0] = vllm_gpt2.transformer.h[5].output
            with tracer.invoke(MSG_prompt):
                rows[1] = vllm_gpt2.transformer.h[5].output

        assert len(rows) == 2
        assert rows[0] is not None and rows[1] is not None
        assert rows[0].shape[0] == len(vllm_gpt2.tokenizer.encode(ET_prompt))
        assert rows[1].shape[0] == len(vllm_gpt2.tokenizer.encode(MSG_prompt))

    @torch.no_grad()
    def test_one_object_saved_by_two_requests_reaches_both(
        self, vllm_gpt2, ET_prompt, MSG_prompt
    ):
        # `.save()` marks by object id, and `True` is one object, so both requests
        # mark the same id. The short request is collected first; the long one is
        # still running and re-read every step, and must keep its save.
        with vllm_gpt2.trace(temperature=0.0, ignore_eos=True) as tracer:
            with tracer.invoke(ET_prompt, max_tokens=1):
                short = nnsight.save(True)
            with tracer.invoke(MSG_prompt, max_tokens=4):
                long = nnsight.save(True)
                for _ in tracer.iter[:4]:
                    vllm_gpt2.samples

        assert short is True and long is True


class TestPerInvokeSampling:
    """An invoke's own sampling settings survive the trace-level ones.

    Trace-level settings fill in for whatever an invoke did not name. Working out
    "did not name" by comparing against a fresh `SamplingParams` cannot tell the
    value a caller passed from the one it would have had anyway — so an invoke
    asking for a setting that happens to be vLLM's default had it silently
    replaced, which is most of the values anyone types.
    """

    @torch.no_grad()
    def test_a_default_valued_setting_is_still_the_invokes(self, vllm_gpt2,
                                                           ET_prompt, MSG_prompt):
        # 16 is vLLM's own default max_tokens, and 3 is not; both are this
        # invoke's business, and the trace-level 4 applies to neither.
        with vllm_gpt2.trace(temperature=0.0, max_tokens=4) as tracer:
            with tracer.invoke(ET_prompt, max_tokens=16, ignore_eos=True):
                long = tracer.result.save()
            with tracer.invoke(MSG_prompt, max_tokens=3, ignore_eos=True):
                short = tracer.result.save()

        assert len(long.outputs[0].token_ids) == 16
        assert len(short.outputs[0].token_ids) == 3

    @torch.no_grad()
    def test_the_trace_level_setting_still_fills_in(self, vllm_gpt2, ET_prompt,
                                                    MSG_prompt):
        with vllm_gpt2.trace(temperature=0.0, max_tokens=4, ignore_eos=True) as tracer:
            with tracer.invoke(ET_prompt):
                first = tracer.result.save()
            with tracer.invoke(MSG_prompt, max_tokens=2):
                second = tracer.result.save()

        assert len(first.outputs[0].token_ids) == 4
        assert len(second.outputs[0].token_ids) == 2

    @torch.no_grad()
    def test_a_default_valued_temperature_is_kept(self, vllm_gpt2, ET_prompt):
        # temperature=1.0 is the default, and asking for it against a greedy
        # trace has to mean sampling. Two draws at temperature 1 diverge; two
        # greedy ones cannot.
        texts = set()
        for seed in (0, 1, 2, 3):
            with vllm_gpt2.trace(temperature=0.0, max_tokens=6) as tracer:
                with tracer.invoke(ET_prompt, temperature=1.0, seed=seed,
                                   ignore_eos=True):
                    result = tracer.result.save()
            texts.add(result.outputs[0].text)

        assert len(texts) > 1, f"every draw came back identical: {texts}"


class TestRequestIds:
    """The worker parses vLLM's request ids once, on arrival."""

    @pytest.mark.parametrize(
        "request_id, engine_id, index",
        [
            ("abc-deadbeef", "abc", 0),  # vLLM's eight-hex suffix
            ("1_abc-deadbeef", "abc", 1),  # n>1 child of a suffixed parent
            ("my-id-deadbeef", "my-id", 0),  # a dash of the caller's own, then the suffix
            ("my-id", "my-id", 0),  # no suffix: randomization off, or a foreign id
            ("12_abc", "abc", 12),
        ],
    )
    def test_parsing(self, request_id, engine_id, index):
        from nnsight.modeling.vllm.model_runners.GPUModelRunner import Request

        request = Request(request_id)
        assert (request.engine_id, request.index) == (engine_id, index)

    def test_a_digits_underscore_id_of_its_own_is_not_a_child(self):
        from nnsight.modeling.vllm.model_runners.GPUModelRunner import Request

        request = Request("12_abc-deadbeef")
        assert request.key({"12_abc"}) == ("12_abc", 0)
        assert request.key({"abc"}) == ("abc", 12)
        assert request.named({"12_abc"}) and request.named({"abc"})


def test_a_trace_needs_no_insecure_serialization():
    """The collect RPC pickles the outputs it sends; nothing about tracing needs the flag.

    Run in a clean subprocess because the flag is read by the engine's processes
    at spawn, and this suite's conftest sets it for the request-state probes.
    """
    import os
    import subprocess
    import sys
    import textwrap

    if torch.cuda.device_count() < 1:
        pytest.skip("vLLM tests need a GPU")
    script = textwrap.dedent(
        """
        import os
        assert "VLLM_ALLOW_INSECURE_SERIALIZATION" not in os.environ
        from nnsight.modeling.vllm import VLLM
        model = VLLM("gpt2", gpu_memory_utilization=0.1, dispatch=True)
        with model.trace("The Eiffel Tower is in", temperature=0.0, top_p=1.0, max_tokens=2) as tracer:
            h = model.transformer.h[3].output.clone().save()
            out = tracer.result.save()
        assert h.shape[-1] == 768, h.shape
        assert len(out.outputs[0].token_ids) == 2, out
        print("TRACE_OK")
        """
    )
    env = {k: v for k, v in os.environ.items() if k != "VLLM_ALLOW_INSECURE_SERIALIZATION"}
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=900)
    assert proc.returncode == 0 and "TRACE_OK" in proc.stdout, proc.stderr[-4000:]


class TestEnvoysByReference:
    """A request names the model's envoys by path; the worker resolves each to a copy
    made for that request, and a block cannot mount a module on the shared tree."""

    def test_a_request_carries_no_envoy_state(self, vllm_gpt2, ET_prompt):
        from nnsight.modeling.vllm import vllm as vmod

        captured = []
        attach = vmod.VLLM._attach_mediators

        def capture(self, params, lora_requests, **kwargs):
            result = attach(self, params, lora_requests, **kwargs)
            captured.extend(p.extra_args["nnsight_mediator"] for p in params)
            return result

        vmod.VLLM._attach_mediators = capture
        try:
            with vllm_gpt2.trace(ET_prompt, temperature=0.0, top_p=1):
                hidden = vllm_gpt2.transformer.h[3].output[-1].clone().save()
        finally:
            vmod.VLLM._attach_mediators = attach
        (payload,) = captured
        assert b"Envoy:model" in payload and b"Module:" not in payload
        assert len(payload) < 3000, len(payload)
        assert hidden.shape[-1] == 768

    def test_a_block_cannot_mount_on_the_shared_tree(self, vllm_gpt2, ET_prompt):
        with pytest.raises(RuntimeError, match="shared by every request"):
            with vllm_gpt2.trace(ET_prompt, temperature=0.0, top_p=1):
                vllm_gpt2.transformer.sae = torch.nn.Linear(2, 2)
        # The refused write left nothing behind for the next request.
        with vllm_gpt2.trace(ET_prompt, temperature=0.0, top_p=1):
            logits = vllm_gpt2.logits.save()
        assert logits.shape[-1] == 50257

    def test_a_stateful_root_runs_on_a_worker(self, tmp_path):
        # An alias and a wrapper class send the root by value, and the worker
        # rebuilds it inside the run on the tree every request shares.
        if torch.cuda.device_count() < 1:
            pytest.skip("vLLM tests need a GPU")
        script = tmp_path / "stateful_root.py"
        script.write_text(
            textwrap.dedent(
                """
                import torch
                from nnsight.modeling.vllm import VLLM

                def main():
                    class Wrapped(VLLM):
                        def last_block(self):
                            return self.blocks[-1]

                    model = Wrapped(
                        "gpt2",
                        rename={"transformer.h": "blocks"},
                        tensor_parallel_size=1,
                        gpu_memory_utilization=0.1,
                        dispatch=True,
                    )
                    kwargs = dict(temperature=0.0, top_p=1.0, max_tokens=1)
                    with model.trace("The Eiffel Tower is in", **kwargs):
                        named = model.transformer.h[-1].output.clone().save()
                    with model.trace("The Eiffel Tower is in", **kwargs):
                        aliased = model.blocks[-1].output.clone().save()
                    with model.trace("The Eiffel Tower is in", **kwargs):
                        through_method = model.last_block().output.clone().save()
                    assert torch.allclose(aliased.float(), named.float())
                    assert torch.allclose(through_method.float(), named.float())
                    print("TRACE_OK", flush=True)

                if __name__ == "__main__":
                    main()
                """
            )
        )
        proc = subprocess.run(
            [sys.executable, str(script)], capture_output=True, text=True, timeout=900
        )
        assert proc.returncode == 0 and "TRACE_OK" in proc.stdout, proc.stderr[-4000:]
