"""Blocks registered on the engine, which run for every request it handles.

A trace rides one request; a registration is installed once and applies to
everything the engine runs afterwards, including requests nnsight never created.
What it saves comes back on that request's ``RequestOutput``, by the same collect
a traced value uses, and is dropped as it goes.
"""

import pytest
import torch

pytest.importorskip("vllm")

import nnsight  # noqa: E402


def sampling(max_tokens: int = 3):
    from vllm import SamplingParams

    return SamplingParams(temperature=0.0, max_tokens=max_tokens, ignore_eos=True)


class TestRegistration:
    @torch.no_grad()
    def test_untraced_requests_carry_their_own_values(self, vllm_gpt2_uncached):
        model = vllm_gpt2_uncached
        prompts = ["The Eiffel Tower is in", "Hello world", "A"]

        with model.edit() as (tracer, registration):
            hidden = model.transformer.h[5].output.save()
        try:
            outputs = model.generate(prompts, max_tokens=3, temperature=0.0,
                                     ignore_eos=True)

            assert len(outputs) == len(prompts)
            for output in outputs:
                # Its own value, sized to its own prompt.
                assert "hidden" in output.saves
                assert output.saves["hidden"].shape[0] == len(
                    output.prompt_token_ids
                )
            # Not one object shared between them.
            assert len({id(o.saves["hidden"]) for o in outputs}) == len(outputs)
        finally:
            registration.clear()

    @torch.no_grad()
    def test_clear_stops_it(self, vllm_gpt2_uncached, ET_prompt):
        model = vllm_gpt2_uncached

        with model.edit() as (tracer, registration):
            hidden = model.transformer.h[5].output.save()
        registration.clear()

        outputs = model.generate([ET_prompt], max_tokens=2, temperature=0.0,
                                 ignore_eos=True)
        assert "hidden" not in getattr(outputs[0], "saves", {})

    @torch.no_grad()
    def test_several_registrations_keep_their_own_names(self, vllm_gpt2_uncached,
                                                        ET_prompt):
        model = vllm_gpt2_uncached

        with model.edit() as (tracer, deep_reg):
            deep = model.transformer.h[8].output.save()
        with model.edit() as (tracer, shallow_reg):
            shallow = model.transformer.h[2].output.save()
        try:
            saves = model.generate([ET_prompt], max_tokens=2, temperature=0.0,
                                   ignore_eos=True)[0].saves
            # Both ran on the one request, each with a scope of its own.
            assert {"deep", "shallow"} <= set(saves)
            assert saves["deep"].shape == saves["shallow"].shape
        finally:
            deep_reg.clear()
            shallow_reg.clear()

    @torch.no_grad()
    def test_iteration_follows_the_generated_tokens(self, vllm_gpt2_uncached,
                                                    ET_prompt):
        # Without the tracer's iter/all a registered block finishes inside the
        # prefill and never sees a generated token.
        model = vllm_gpt2_uncached
        steps = 4

        with model.edit() as (tracer, registration):
            readout = nnsight.save([])
            for step in tracer.iter[:steps]:
                readout.append(model.transformer.h[5].output[-1])
        try:
            outputs = model.generate([ET_prompt], max_tokens=steps,
                                     temperature=0.0, ignore_eos=True)
            assert len(outputs[0].saves["readout"]) == steps
        finally:
            registration.clear()

    @torch.no_grad()
    def test_edits_every_request(self, vllm_gpt2_uncached, ET_prompt):
        model = vllm_gpt2_uncached
        before = model.generate([ET_prompt], max_tokens=3, temperature=0.0,
                                ignore_eos=True)[0].outputs[0].text

        with model.edit() as (tracer, registration):
            model.transformer.h[5].output[:] = 0
        try:
            during = model.generate([ET_prompt], max_tokens=3, temperature=0.0,
                                    ignore_eos=True)[0].outputs[0].text
        finally:
            registration.clear()
        after = model.generate([ET_prompt], max_tokens=3, temperature=0.0,
                               ignore_eos=True)[0].outputs[0].text

        assert during != before
        assert after == before

    @torch.no_grad()
    def test_a_trace_reaches_its_registered_value_through_result(
        self, vllm_gpt2_uncached, ET_prompt
    ):
        model = vllm_gpt2_uncached

        with model.edit() as (tracer, registration):
            hidden = model.transformer.h[5].output.save()
        try:
            with model.trace(ET_prompt, temperature=0.0, max_tokens=2,
                             ignore_eos=True) as tracer:
                own = model.transformer.h[2].output.save()
                result = tracer.result.save()

            # The trace's own value arrives as a variable; the registration's
            # rides the output it is handed.
            assert own is not None
            assert "hidden" in result.saves
            # What the block was handed is the snapshot taken at collect time, so
            # it carries the registered value and the generation but not the
            # trace's own saves — those are what that collect is computing, and
            # one of them is this object.
            assert "own" not in result.saves
            assert result.outputs[0].token_ids
        finally:
            registration.clear()


class TestEachRequestHasItsOwnScope:
    @torch.no_grad()
    def test_a_list_from_outside_the_block_is_one_per_request(self,
                                                             vllm_gpt2_uncached):
        # One list shared by every request's copy grew with each request, and
        # every output carried all the earlier ones' entries.
        model = vllm_gpt2_uncached
        rows = []

        with model.edit() as (tracer, edit):
            rows.append(model.transformer.h[5].output.shape[0])
            seen = nnsight.save(len(rows))
        try:
            outputs = model.generate(["Hello world", "The Eiffel Tower is in"],
                                     max_tokens=1, temperature=0.0)
        finally:
            edit.clear()

        assert [output.saves["seen"] for output in outputs] == [1, 1]


class TestAnEditThatRaises:
    """An installed block's error ends its request, not the engine.

    This is the case edits exist for — requests from something that has never
    heard of nnsight — so a broken block gets to run on traffic that cannot
    anticipate it, once per request, for as long as it stays installed.
    """

    @torch.no_grad()
    def test_the_engine_survives_and_keeps_answering(self, vllm_gpt2_uncached,
                                                     ET_prompt):
        model = vllm_gpt2_uncached

        # Once per request with no check: the default form's install check would refuse it.
        with model.edit(_form="request") as (tracer, edit):
            hidden = model.transformer.h[5].output.save()
            raise ValueError("boom, every request")
        try:
            # Long enough to run the forwards that used to trip it.
            outputs = model.generate([ET_prompt], max_tokens=4, temperature=0.0,
                                     ignore_eos=True)
            assert len(outputs) == 1
            assert outputs[0].outputs[0].token_ids
        finally:
            edit.clear()

        # And once it is gone, everything is as before.
        after = model.generate([ET_prompt], max_tokens=2, temperature=0.0,
                               ignore_eos=True)
        assert after[0].outputs[0].token_ids

    @torch.no_grad()
    def test_by_default_an_error_of_the_check_run_is_raised_and_the_edit_taken_off(self, vllm_gpt2_uncached):
        # In the vectorized form, so the install check runs it, and it fails there:
        # a [T, 768] activation times a [3, 3] constant.
        model = vllm_gpt2_uncached
        with pytest.raises(RuntimeError, match="cannot be multiplied"):
            with model.edit() as (tracer, edit):
                h = model.transformer.h[5].output
                h[:] = h @ torch.ones(3, 3, device="cuda")
        assert edit.cleared and edit not in model._installed_edits

    @torch.no_grad()
    def test_an_edits_stop_does_not_hide_the_traces_error(self, vllm_gpt2_uncached,
                                                          ET_prompt):
        # A stop is not raised at the client, so taking the edit's stop as the
        # request's error would drop the trace's real one on the floor.
        model = vllm_gpt2_uncached

        with model.edit() as (tracer, edit):
            hidden = model.transformer.h[5].output.save()
            tracer.stop()
        try:
            with pytest.raises(RuntimeError, match="ValueError"):
                with model.trace(ET_prompt, temperature=0.0, max_tokens=2):
                    hidden = model.transformer.h[5].output.save()
                    raise ValueError("the trace's own")
        finally:
            edit.clear()


class TestEditHandles:
    @torch.no_grad()
    def test_clear_edits_clears_every_one(self, vllm_gpt2_uncached, ET_prompt):
        model = vllm_gpt2_uncached

        with model.edit() as (tracer, deep):
            deep_hidden = model.transformer.h[8].output.save()
        with model.edit() as (tracer, shallow):
            shallow_hidden = model.transformer.h[2].output.save()

        model.clear_edits()

        assert deep.cleared and shallow.cleared
        assert model._installed_edits == []
        saves = getattr(
            model.generate([ET_prompt], max_tokens=2, temperature=0.0,
                           ignore_eos=True)[0],
            "saves",
            {},
        )
        assert "deep_hidden" not in saves and "shallow_hidden" not in saves

    @torch.no_grad()
    def test_a_cleared_edit_drops_out_of_the_list(self, vllm_gpt2_uncached):
        model = vllm_gpt2_uncached

        with model.edit() as (tracer, edit):
            hidden = model.transformer.h[5].output.save()
        assert model._installed_edits == [edit]

        edit.clear()
        assert model._installed_edits == []
        # Clearing twice is a no-op, not an error.
        edit.clear()

    def test_inplace_false_is_refused(self, vllm_gpt2_uncached):
        # There is no copy to edit instead — the engine is what every caller shares.
        with pytest.raises(ValueError, match="inplace"):
            vllm_gpt2_uncached.edit(inplace=False)


class TestBarrierIsRefused:
    """Each invoke is its own request, so the blocks never meet — say so."""

    def test_in_a_trace(self, vllm_gpt2):
        with pytest.raises(NotImplementedError, match="barrier"):
            with vllm_gpt2.trace(temperature=0.0, max_tokens=1) as tracer:
                barrier = tracer.barrier(2)

    def test_in_an_edit(self, vllm_gpt2_uncached):
        # Not entered: an edit's body runs per request on the worker, so calling
        # it there would only surface as that request's deferred error.
        tracer = vllm_gpt2_uncached.edit()
        with pytest.raises(NotImplementedError, match="barrier"):
            tracer.barrier(2)


class TestGenerateWithoutABlock:
    @torch.no_grad()
    def test_returns_request_outputs(self, vllm_gpt2, ET_prompt):
        outputs = vllm_gpt2.generate([ET_prompt], max_tokens=3, temperature=0.0,
                                     ignore_eos=True)

        assert isinstance(outputs, list) and len(outputs) == 1
        assert outputs[0].outputs[0].text
        assert len(outputs[0].outputs[0].token_ids) == 3

    @torch.no_grad()
    def test_still_traces_inside_a_with_block(self, vllm_gpt2, ET_prompt):
        with vllm_gpt2.generate(ET_prompt, temperature=0.0, max_tokens=1) as tracer:
            logits = vllm_gpt2.logits.save()

        assert logits.shape[-1] == vllm_gpt2.tokenizer.vocab_size

    @torch.no_grad()
    def test_max_new_tokens_is_accepted(self, vllm_gpt2, ET_prompt):
        outputs = vllm_gpt2.generate([ET_prompt], max_new_tokens=2,
                                     temperature=0.0, ignore_eos=True)
        assert len(outputs[0].outputs[0].token_ids) == 2


class TestResult:
    @torch.no_grad()
    def test_result_is_the_finished_request_output(self, vllm_gpt2, ET_prompt):
        with vllm_gpt2.trace(ET_prompt, temperature=0.0, max_tokens=3,
                             ignore_eos=True) as tracer:
            result = tracer.result.save()

        assert type(result).__name__ == "RequestOutput"
        assert len(result.outputs[0].token_ids) == 3

    @torch.no_grad()
    def test_each_invoke_gets_its_own(self, vllm_gpt2, ET_prompt, MSG_prompt):
        with vllm_gpt2.trace(temperature=0.0, max_tokens=2,
                             ignore_eos=True) as tracer:
            with tracer.invoke(ET_prompt):
                first = tracer.result.save()
            with tracer.invoke(MSG_prompt):
                second = tracer.result.save()

        assert first.request_id != second.request_id
        assert first.prompt != second.prompt


class TestPrefixCaching:
    @torch.no_grad()
    def test_an_edit_sees_a_repeated_prefix_whole(self, vllm_gpt2):
        # Off by default: B's first 48 tokens are A's, and still run.
        prefix = "Once upon a time in a small village by the sea there lived " * 4
        a, b = prefix + "an old fisherman", prefix + "a young baker"
        vllm_gpt2.generate(a, max_tokens=1, temperature=0.0)

        with vllm_gpt2.edit() as (tracer, registration):
            rows = nnsight.save(vllm_gpt2.transformer.h[5].output.shape[0])
        try:
            output = vllm_gpt2.generate(b, max_tokens=1, temperature=0.0)[0]
        finally:
            registration.clear()

        assert not vllm_gpt2.vllm_entrypoint.llm_engine.vllm_config.cache_config.enable_prefix_caching
        assert output.saves["rows"] == len(output.prompt_token_ids)


class TestNamedEdits:
    """``model.edit(name=...)`` and the ``edits=[...]`` request argument.

    A request that names the edits it wants runs those and every unnamed edit;
    a request that names none runs them all; an unknown name is an error.
    """

    def _install(self, model):
        with model.edit() as (tracer, unnamed):
            plain = model.transformer.h[2].output[-1].norm().save()
        with model.edit(name="a") as (tracer, a):
            value_a = model.transformer.h[3].output[-1].norm().save()
        with model.edit(name="b") as (tracer, b):
            value_b = model.transformer.h[4].output[-1].norm().save()
        return unnamed, a, b

    @torch.no_grad()
    def test_generate_selects_named_edits(self, vllm_gpt2_uncached, ET_prompt):
        model = vllm_gpt2_uncached
        unnamed, a, b = self._install(model)
        try:
            assert a.name == "a" and unnamed.name is None
            every = model.generate([ET_prompt], max_tokens=1, temperature=0.0)[0]
            assert set(every.saves) >= {"plain", "value_a", "value_b"}

            only_a = model.generate([ET_prompt], max_tokens=1, temperature=0.0, edits=["a"])[0]
            assert "value_a" in only_a.saves and "plain" in only_a.saves
            assert "value_b" not in only_a.saves

            none = model.generate([ET_prompt], max_tokens=1, temperature=0.0, edits=[])[0]
            assert "plain" in none.saves
            assert "value_a" not in none.saves and "value_b" not in none.saves
        finally:
            model.clear_edits()

    @torch.no_grad()
    def test_trace_and_invoke_select(self, vllm_gpt2_uncached, ET_prompt, MSG_prompt):
        model = vllm_gpt2_uncached
        self._install(model)
        try:
            with model.trace(max_tokens=1, temperature=0.0, edits=["a"]) as tracer:
                with tracer.invoke(ET_prompt):
                    first = tracer.result.save()
                with tracer.invoke(MSG_prompt, edits=["b"]):      # the invoke's own wins
                    second = tracer.result.save()
            assert "value_a" in first.saves and "value_b" not in first.saves
            assert "value_b" in second.saves and "value_a" not in second.saves
            assert "plain" in first.saves and "plain" in second.saves
        finally:
            model.clear_edits()

    @torch.no_grad()
    def test_unknown_name_is_refused(self, vllm_gpt2_uncached, ET_prompt):
        model = vllm_gpt2_uncached
        self._install(model)
        try:
            with pytest.raises(ValueError, match="no edit is installed under that name"):
                model.generate([ET_prompt], max_tokens=1, edits=["nope"])
            with pytest.raises(ValueError, match="no edit is installed under that name"):
                with model.trace(ET_prompt, max_tokens=1, edits=["nope"]) as tracer:
                    result = tracer.result.save()
        finally:
            model.clear_edits()

    @torch.no_grad()
    def test_a_string_is_not_a_list(self, vllm_gpt2_uncached, ET_prompt):
        model = vllm_gpt2_uncached
        with pytest.raises(TypeError, match="list of edit names"):
            model.generate([ET_prompt], max_tokens=1, edits="a")

    @torch.no_grad()
    def test_names_are_tags(self, vllm_gpt2_uncached, ET_prompt):
        """Two edits under one name both run when it is asked for."""
        model = vllm_gpt2_uncached
        with model.edit(name="pair") as (tracer, one):
            first_norm = model.transformer.h[1].output[-1].norm().save()
        with model.edit(name="pair") as (tracer, two):
            second_norm = model.transformer.h[2].output[-1].norm().save()
        try:
            output = model.generate([ET_prompt], max_tokens=1, edits=["pair"])[0]
            assert "first_norm" in output.saves and "second_norm" in output.saves
            assert repr(one).startswith("<Registration 'pair'")
        finally:
            model.clear_edits()


class TestPrefixCacheSalt:
    """Which edits a request runs decides which cached blocks it may be served.

    No engine: `bind_edits` runs where a request is submitted, and `Requests.add`
    where a worker first sees it.
    """

    @staticmethod
    def installed():
        from nnsight.modeling.vllm.registration import Registration

        return [
            Registration(None, "registration-steer", name="refusal_steer"),
            Registration(None, "registration-probe", name="deception_probe"),
            Registration(None, "registration-audit"),
        ]

    @staticmethod
    def bound(prompt, installed, edits=None):
        from nnsight.modeling.vllm.registration import bind_edits

        params = sampling()
        if edits is not None:
            params.extra_args = {"nnsight_edits": edits}
        return bind_edits(prompt, params, installed)

    def test_requests_running_the_same_edits_share_a_salt(self):
        installed = self.installed()
        first, params = self.bound("The Eiffel Tower is in", installed, ["refusal_steer"])
        again, _ = self.bound({"prompt_token_ids": [464, 9, 31]}, list(reversed(installed)), ["refusal_steer"])
        other, _ = self.bound("The Eiffel Tower is in", installed, ["deception_probe"])
        every, _ = self.bound("The Eiffel Tower is in", installed)

        assert first["prompt"] == "The Eiffel Tower is in"
        assert first["cache_salt"] == again["cache_salt"]
        assert len({first["cache_salt"], other["cache_salt"], every["cache_salt"]}) == 3
        # The named edit and the unnamed one, in install order.
        assert params.extra_args["nnsight_registrations"] == ["registration-steer", "registration-audit"]
        assert params.extra_args["nnsight_edits"] == ["refusal_steer"]
        assert params.skip_reading_prefix_cache is False

    def test_a_callers_own_salt_is_kept_apart(self):
        installed = self.installed()
        plain, _ = self.bound({"prompt": "Madison Square Garden"}, installed)
        tenant, _ = self.bound({"prompt": "Madison Square Garden", "cache_salt": "tenant-7"}, installed)
        same, _ = self.bound({"prompt": "Madison Square Garden", "cache_salt": "tenant-7"}, installed)

        assert tenant["cache_salt"] != plain["cache_salt"]
        assert tenant["cache_salt"] == same["cache_salt"]

    def test_no_edit_leaves_the_prompt_unsalted(self):
        params = sampling()
        prompt, bound = self.bound("Madison Square Garden", [])

        assert prompt == "Madison Square Garden"
        assert bound.extra_args == {"nnsight_registrations": []}
        assert params.extra_args is None

    def test_an_uncached_edit_shares_with_no_request(self):
        from nnsight.modeling.vllm.registration import Registration

        installed = [Registration(None, "registration-pooled", cache=False)]
        first, params = self.bound("The Eiffel Tower is in", installed)
        second, _ = self.bound("The Eiffel Tower is in", installed)

        assert first["cache_salt"] != second["cache_salt"]
        assert params.skip_reading_prefix_cache is True

    def test_the_worker_runs_the_edits_the_submitter_resolved(self):
        from types import SimpleNamespace

        from nnsight.intervention.interleaver import Mediator
        from nnsight.modeling.vllm.model_runners.GPUModelRunner import Requests

        requests = Requests()
        for registration_id in ("registration-steer", "registration-late"):
            requests.templates[registration_id] = Mediator(compile("pass", "<edit>", "exec"), {}, {})
            requests.names[registration_id] = None

        def arriving(request_id, extra_args):
            params = sampling()
            params.extra_args = extra_args
            return SimpleNamespace(req_id=request_id, sampling_params=params)

        requests.add(
            [
                # Submitted before `registration-late` was installed, and after
                # `registration-gone` was cleared.
                arriving("resolved", {"nnsight_registrations": ["registration-gone", "registration-steer"]}),
                arriving("unresolved", {}),
            ],
            {},
        )

        assert list(requests.requests["resolved"].copies) == ["registration-steer"]
        assert list(requests.requests["unresolved"].copies) == ["registration-steer", "registration-late"]


@torch.no_grad()
def test_requests_share_cached_blocks_only_under_the_same_edits():
    # With prefix caching on, requests running an edit fill blocks holding what
    # it wrote. A request running the same edit is served them and sees only
    # the rows after the cached prefix; one running a `cache=False` edit
    # recomputes its prompt; a plain request after the edit is cleared matches
    # one no cached block can reach.
    from nnsight.modeling.vllm import VLLM

    if torch.cuda.device_count() < 1:
        pytest.skip("vLLM tests need a GPU")
    model = VLLM("gpt2", gpu_memory_utilization=0.1, enable_prefix_caching=True, dispatch=True)
    # Several key/value blocks long: only a full block is registered.
    prompt = "Madison Square Garden is located in the city of New York. " * 6 + "The Eiffel Tower is located in the city of"
    settings = dict(max_tokens=4, temperature=0.0, ignore_eos=True)

    with pytest.warns(UserWarning, match="cache=False"):
        with model.edit() as (tracer, steer):
            model.transformer.h[3].output[0][:] = 0
            rows = nnsight.save(model.transformer.h[5].output.shape[0])
    try:
        first = model.generate([prompt], **settings)[0]
        second = model.generate([prompt], **settings)[0]
        assert first.saves["rows"] == len(first.prompt_token_ids)
        assert second.saves["rows"] < len(second.prompt_token_ids)
        assert second.outputs[0].token_ids == first.outputs[0].token_ids

        with model.edit(cache=False) as (tracer, whole):
            seen = nnsight.save(model.transformer.h[5].output.shape[0])
        third = model.generate([prompt], **settings)[0]
        assert third.saves["seen"] == len(third.prompt_token_ids)
    finally:
        model.clear_edits()

    plain = model.generate([prompt], **settings)[0]
    fresh = model.generate([{"prompt": prompt, "cache_salt": "computed-anew"}], **settings)[0]
    assert plain.outputs[0].token_ids == fresh.outputs[0].token_ids
