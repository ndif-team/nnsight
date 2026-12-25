"""Language-model-level tests on a real ``TransformersModel`` (gpt2).

Covers generation, activation read/modify, input setting, source ops, iteration
over generation, early stop, gradients, caching, sessions, and module aliasing.
"""

import importlib.util
import json
import os
import subprocess
import sys
import textwrap

import pytest
import torch

import nnsight
from nnsight.intervention.envoy import Envoy
from nnsight.intervention.eproperty import eproperty
from nnsight.modeling.transformers import TransformersModel

PROMPT = "Madison Square Garden is located in the city of"


class Heads(Envoy):
    """A custom Envoy exposing a per-head ``.heads`` view via an eproperty: the
    preprocess reshapes ``[B, S, H]`` into ``[B, n_heads, S, head_dim]`` and the
    transform writes an edited view back into the module's real layout."""

    n_heads = 12

    @eproperty(key="output")
    def heads(self, value):
        b, s, h = value.shape
        return value.view(b, s, self.n_heads, h // self.n_heads).transpose(1, 2)

    @heads.transform
    def heads(self, value, raw):
        b, nh, s, hd = value.shape
        return value.transpose(1, 2).reshape(b, s, nh * hd)


class HiddenCopy(Envoy):
    """A copy of the first element of a tuple output; the transform rebuilds the
    tuple around the edited copy from the raw served value."""

    @eproperty(key="output")
    def hidden(self, value):
        return value[0].clone()

    @hidden.transform
    def hidden(self, edited, raw):
        return (edited.clone(), *raw[1:])


@pytest.fixture(scope="module")
def gpt2():
    return TransformersModel("gpt2", task="text-generation", dispatch=True)


@pytest.fixture(scope="module")
def lm():
    from nnsight import LanguageModel

    return LanguageModel("gpt2", dispatch=True)


@pytest.fixture(scope="module")
def llama():
    # A modern decoder architecture (RoPE / GQA / RMSNorm) — a different envoy tree
    # (model.layers) and a bare-tensor layer output, unlike gpt2.
    return TransformersModel(
        "hf-internal-testing/tiny-random-LlamaForCausalLM",
        task="text-generation",
        dispatch=True,
    )


class TestLanguageModel:
    """The deprecated ``LanguageModel`` still behaves as it did before the rewrite:
    token ids out of ``generate`` (read them off ``tracer.result``), decoded a step
    at a time through ``model.generator.streamer.output``, and greedy unless asked
    otherwise."""

    @torch.no_grad()
    def test_generate_returns_token_ids(self, lm):
        # Where TransformersModel yields the pipeline's decoded records, this yields
        # the prompt and completion as ids: 9 prompt tokens + 3 generated.
        with lm.generate(PROMPT, max_new_tokens=3) as tracer:
            out = tracer.result.save()
        assert isinstance(out, torch.Tensor)
        assert out.shape == (1, 12)
        assert lm.tokenizer.decode(out[0]) == (
            "Madison Square Garden is located in the city of New York City"
        )

    @torch.no_grad()
    def test_generation_is_greedy_by_default(self, lm):
        # The checkpoint's task_specific_params ask the text-generation pipeline for
        # do_sample=True; generating through the model doesn't, so neither does this.
        with lm.generate(PROMPT, max_new_tokens=3) as tracer:
            first = tracer.result.save()
        with lm.generate(PROMPT, max_new_tokens=3) as tracer:
            second = tracer.result.save()
        assert torch.equal(first, second)

    @torch.no_grad()
    def test_generator_output_is_the_result(self, lm):
        # Two ways to the same value: the module the output is passed through, and
        # the return of the call itself.
        with lm.generate(PROMPT, max_new_tokens=3) as tracer:
            through_generator = lm.generator.output.save()
            returned = tracer.result.save()
        assert torch.equal(through_generator, returned)

    @torch.no_grad()
    def test_streamer_gives_a_step_at_a_time(self, lm):
        # The prompt arrives as one block, then a token per step.
        with lm.generate(PROMPT, max_new_tokens=3) as tracer:
            steps = nnsight.save([])
            for _ in tracer.iter[:3]:
                steps.append(lm.generator.streamer.output)
        assert len(steps) == 3
        assert steps[0].shape[-1] > 1  # the prompt
        assert all(step.shape[-1] == 1 for step in steps[1:])  # one new token each

    @torch.no_grad()
    def test_intervention_changes_generation(self, lm):
        # Zeroing the embeddings changes what comes out — the trace body is running
        # against the real generate, not a copy of it.
        with lm.generate(PROMPT, max_new_tokens=3) as tracer:
            clean = tracer.result.save()
        with lm.generate(PROMPT, max_new_tokens=3) as tracer:
            lm.transformer.wte.output = lm.transformer.wte.output * 0
            zeroed = tracer.result.save()
        assert not torch.equal(clean, zeroed)

    @torch.no_grad()
    def test_batched_generate_stacks_prompts(self, lm):
        with lm.generate([PROMPT, "The Eiffel Tower is in"], max_new_tokens=3) as tracer:
            out = tracer.result.save()
        assert out.shape[0] == 2
        assert lm.tokenizer.decode(out[0]).startswith("Madison Square Garden")

    @torch.no_grad()
    def test_invokes_generate_per_prompt(self, lm):
        # The ids are a batched tensor, so each invoke reads its own rows out of
        # them — the same way it reads its own rows of an activation.
        with lm.generate(max_new_tokens=3) as tracer:
            with tracer.invoke(PROMPT):
                first = lm.transformer.h[0].output.save()
                first_ids = tracer.result.save()
            with tracer.invoke("The Eiffel Tower is in"):
                second = lm.transformer.h[0].output.save()
                second_ids = tracer.result.save()
        assert first.shape[0] == 1 and second.shape[0] == 1
        assert first_ids.shape[0] == 1 and second_ids.shape[0] == 1
        # The shorter prompt is left-padded up to the longer one, so read past the
        # padding to see what each invoke actually generated from.
        decode = lambda ids: lm.tokenizer.decode(ids[0], skip_special_tokens=True)
        assert decode(first_ids).startswith("Madison Square Garden")
        assert decode(second_ids).startswith("The Eiffel Tower")

    def test_tokenizer_kwargs_reach_the_tokenizer(self):
        from nnsight import LanguageModel

        model = LanguageModel("gpt2", tokenizer_kwargs={"padding_side": "right"})
        assert model.tokenizer.padding_side == "right"

    def test_task_is_text_generation(self, lm):
        assert lm.task == "text-generation"

    @torch.no_grad()
    def test_sampling_can_be_asked_for(self, lm):
        # Greedy is only the default; a generate kwarg still wins over it.
        torch.manual_seed(0)
        with lm.generate(PROMPT, max_new_tokens=5, do_sample=True, top_k=50) as tracer:
            first = tracer.result.save()
        torch.manual_seed(1)
        with lm.generate(PROMPT, max_new_tokens=5, do_sample=True, top_k=50) as tracer:
            second = tracer.result.save()
        assert not torch.equal(first, second)

    @torch.no_grad()
    def test_caller_generation_config_wins(self, lm):
        from transformers import GenerationConfig

        with lm.generate(PROMPT, generation_config=GenerationConfig(max_new_tokens=2)) as tracer:
            out = tracer.result.save()
        assert out.shape == (1, 11)  # 9 prompt tokens + 2

    @torch.no_grad()
    def test_num_return_sequences_stacks(self, lm):
        # Every returned sequence becomes a row, not just the first.
        kwargs = dict(max_new_tokens=3, num_return_sequences=2, do_sample=True)
        with lm.generate(PROMPT, **kwargs) as tracer:
            out = tracer.result.save()
        assert out.shape[0] == 2

    @torch.no_grad()
    def test_called_directly_without_a_block(self, lm):
        # No `with`: generate just generates, and still returns ids.
        out = lm.generate(PROMPT, max_new_tokens=3)
        assert isinstance(out, torch.Tensor) and out.shape == (1, 12)

    @torch.no_grad()
    def test_generate_takes_token_ids(self, lm):
        # Generating goes through the model, so it takes the inputs a forward takes
        # — not only the text a pipeline would tokenize for itself.
        ids = lm.tokenizer(PROMPT).input_ids
        with lm.generate(ids, max_new_tokens=3) as tracer:
            out = tracer.result.save()
        assert out.shape == (1, 12)
        assert lm.tokenizer.decode(out[0]).endswith("New York City")

    @torch.no_grad()
    def test_generate_takes_a_tensor(self, lm):
        ids = lm.tokenizer(PROMPT, return_tensors="pt").input_ids
        with lm.generate(ids, max_new_tokens=3) as tracer:
            out = tracer.result.save()
        assert out.shape == (1, 12)

    @torch.no_grad()
    def test_generate_takes_an_encoding(self, lm):
        enc = lm.tokenizer(PROMPT, return_tensors="pt")
        with lm.generate(enc, max_new_tokens=3) as tracer:
            out = tracer.result.save()
        assert out.shape == (1, 12)


class TestGeneration:
    @torch.no_grad()
    def test_generate_returns_token_ids(self, gpt2):
        # generate goes through the model: the result is the prompt plus completion
        # as ids (9 prompt tokens + 3 generated), not the pipeline's decoded records.
        with gpt2.generate(PROMPT, max_new_tokens=3, do_sample=False) as tracer:
            out = tracer.result.save()
        assert isinstance(out, torch.Tensor)
        assert out.shape == (1, 12)
        assert gpt2.tokenizer.decode(out[0]) == (
            "Madison Square Garden is located in the city of New York City"
        )

    @torch.no_grad()
    def test_generate_and_pipe_differ(self, gpt2):
        # The two entry points on the same model: generate yields token ids off the
        # model, pipe yields the task pipeline's decoded records.
        with gpt2.generate(PROMPT, max_new_tokens=3, do_sample=False) as tracer:
            ids = tracer.result.save()
        with gpt2.pipe(PROMPT, max_new_tokens=3, do_sample=False) as tracer:
            records = tracer.result.save()
        assert isinstance(ids, torch.Tensor)
        assert isinstance(records, list) and "generated_text" in records[0]

    @torch.no_grad()
    def test_generation_is_greedy_by_default(self, gpt2):
        # The checkpoint's task_specific_params ask the text-generation pipeline for
        # do_sample=True; generating through the model doesn't, so neither does this.
        with gpt2.generate(PROMPT, max_new_tokens=3) as tracer:
            first = tracer.result.save()
        with gpt2.generate(PROMPT, max_new_tokens=3) as tracer:
            second = tracer.result.save()
        assert torch.equal(first, second)

    @torch.no_grad()
    def test_generator_output_matches_result(self, gpt2):
        # The deprecated model.generator.output reads the same ids tracer.result does.
        with pytest.warns(nnsight.NNsightDeprecationWarning):
            with gpt2.generate(PROMPT, max_new_tokens=3, do_sample=False) as tracer:
                through_generator = gpt2.generator.output.save()
                returned = tracer.result.save()
        assert torch.equal(through_generator, returned)

    @torch.no_grad()
    def test_greedy_generation_text(self, gpt2):
        with gpt2.pipe(PROMPT, max_new_tokens=5, do_sample=False) as tracer:
            result = tracer.result.save()
        assert (
            result[0]["generated_text"]
            == "Madison Square Garden is located in the city of New York City.\n"
        )

    @torch.no_grad()
    def test_beam_search_matches_transformers(self, gpt2):
        # nnsight injects its own streamer to give per-step token access, and
        # transformers refuses any streamer under beam search — so beam search
        # only runs at all if the streamer stays out of it.
        kwargs = dict(max_new_tokens=3, num_beams=3, do_sample=False)
        with gpt2.generate(PROMPT, **kwargs) as tracer:
            hidden = gpt2.transformer.h[-1].output.save()
            ids = tracer.result.save()
        encoding = gpt2.tokenizer(PROMPT, return_tensors="pt").to(gpt2._module.device)
        assert torch.equal(ids, gpt2._module.generate(**encoding, **kwargs))
        # The beams are the rows a read inside the block sees.
        assert hidden.shape[0] == 3

    @torch.no_grad()
    def test_beams_from_the_generation_config_count_too(self, gpt2, monkeypatch):
        # A checkpoint can ask for beam search in its own generation_config, with
        # no num_beams in the call.
        monkeypatch.setattr(gpt2._module.generation_config, "num_beams", 3)
        with gpt2.generate(PROMPT, max_new_tokens=3, do_sample=False) as tracer:
            ids = tracer.result.save()
        assert ids.shape == (1, 12)

    @torch.no_grad()
    def test_save_hidden_states_and_input(self, gpt2):
        with gpt2.trace(PROMPT):
            hs_in = gpt2.transformer.h[-1].input.save()
            hs_out = gpt2.transformer.h[-1].output.save()
        assert hs_in.shape[-1] == 768  # (batch, seq, hidden)
        assert hs_out.shape[-1] == 768


class TestCombinedWith:
    """A trace combined with another context manager on the same ``with`` line —
    ``with torch.no_grad(), model.trace(...):`` — captures and interleaves the block
    the same as a trace on its own line, whichever order the items come in."""

    def test_no_grad_then_trace(self, gpt2):
        with torch.no_grad(), gpt2.trace(PROMPT):
            hidden = gpt2.transformer.h[0].output.save()
        assert hidden.shape[-1] == 768

    def test_trace_then_no_grad(self, gpt2):
        with gpt2.trace(PROMPT), torch.no_grad():
            hidden = gpt2.transformer.h[0].output.save()
        assert hidden.shape[-1] == 768

    def test_combined_with_edit_lands(self, gpt2):
        with torch.no_grad(), gpt2.trace(PROMPT):
            clean = gpt2.output.logits[0, -1].argmax().save()
        with torch.no_grad(), gpt2.trace(PROMPT):
            gpt2.transformer.h[-1].output[:] = 0
            edited = gpt2.output.logits[0, -1].argmax().save()
        assert clean.item() != edited.item()

    def test_combined_with_binds_tracer(self, gpt2):
        # `as tracer` binds through the multi-item header, so tracer.result reads.
        with torch.no_grad(), gpt2.generate(
            PROMPT, max_new_tokens=3, do_sample=False
        ) as tracer:
            ids = tracer.result.save()
        assert isinstance(ids, torch.Tensor) and ids.shape == (1, 12)

    def test_parenthesized_header_one_item_per_line(self, gpt2):
        # The layout ruff and black give a header too long for one line: each item
        # on its own line, so the trace is entered from a line below the `with`.
        with (
            gpt2.trace(PROMPT) as tracer,
            torch.no_grad(),
        ):
            hidden = gpt2.transformer.h[0].output.save()
        assert hidden.shape[-1] == 768
        assert tracer.info is not None

    def test_combined_with_invoke_inside(self, gpt2):
        with torch.no_grad(), gpt2.trace() as tracer:
            with tracer.invoke(PROMPT):
                hidden = gpt2.transformer.h[0].output.save()
        assert hidden.shape[-1] == 768


class TestActivationModification:
    @torch.no_grad()
    def test_inplace_zeroing(self, gpt2):
        with gpt2.trace(PROMPT):
            pre = gpt2.transformer.h[-1].output.clone().save()
            gpt2.transformer.h[-1].output[:] = 0
            post = gpt2.transformer.h[-1].output.save()
        assert not (pre == 0).all()
        assert (post == 0).all()

    @torch.no_grad()
    def test_zeroing_layer_changes_prediction(self, gpt2):
        with gpt2.trace(PROMPT):
            ref = gpt2.output.logits[0, -1].argmax().save()
        with gpt2.trace(PROMPT):
            gpt2.transformer.h[-1].output[:] = 0
            modified = gpt2.output.logits[0, -1].argmax().save()
        assert ref.item() != modified.item()

    @torch.no_grad()
    def test_embedding_multiplication(self, gpt2):
        with gpt2.trace(PROMPT):
            pre = gpt2.transformer.wte.output.clone().save()
            gpt2.transformer.wte.output = gpt2.transformer.wte.output * 0
            post = gpt2.transformer.wte.output.save()
        assert not (pre == 0).all()
        assert (post == 0).all()


class TestGradients:
    def test_grad_capture_and_edit(self, gpt2):
        with gpt2.trace(PROMPT):
            a1 = gpt2.transformer.h[0].output
            loss = gpt2.output.logits.sum()
            with loss.backward():
                g1 = a1.grad.clone().save()
                a1.grad = a1.grad * 2  # replace the gradient flowing onward
                g2 = a1.grad.save()
        assert g1.shape[-1] == 768
        assert torch.equal(g1 * 2, g2)

    def test_grad_with_multiple_invokers(self, gpt2):
        """A gradient requested inside a batched invoke (two+ invokes).

        Each invoke's module output is a storage-sharing view of the full batch,
        which is not in the loss graph — a naive hook on it never fires. The grad
        must be provided and match the same input's single-invoke gradient.
        """
        # Reference: one invoke, no batching.
        with gpt2.trace() as tracer:
            with tracer.invoke(PROMPT):
                ref_x = gpt2.transformer.h[5].attn.c_proj.output
                with gpt2.lm_head.output.sum().backward():
                    ref_grad = ref_x.grad.save()

        # Two invokes -> invoke 2's activation is a batch-slice view.
        with gpt2.trace() as tracer:
            with tracer.invoke(PROMPT):
                gpt2.lm_head.output.save()
            with tracer.invoke(PROMPT):
                batched_x = gpt2.transformer.h[5].attn.c_proj.output
                with gpt2.lm_head.output.sum().backward():
                    batched_grad = batched_x.grad.save()

        assert batched_grad is not None
        assert batched_grad.shape == ref_grad.shape
        # Relative error (the summed-logit gradients are large, so an absolute
        # tolerance is meaningless; batched vs single differ only by fp noise).
        rel = (ref_grad - batched_grad).norm() / ref_grad.norm()
        assert rel < 1e-3, rel.item()

    def test_grad_edit_with_multiple_invokers(self, gpt2):
        """Editing a gradient inside a batched invoke is spliced back and re-read."""
        with gpt2.trace() as tracer:
            with tracer.invoke(PROMPT):
                gpt2.lm_head.output.save()
            with tracer.invoke(PROMPT):
                x = gpt2.transformer.h[5].attn.c_proj.output
                with gpt2.lm_head.output.sum().backward():
                    before = x.grad.clone().save()
                    x.grad = x.grad * 3.0
                    after = x.grad.save()
        assert torch.allclose(after, before * 3.0, atol=1e-4)


class TestAdhocModules:
    @torch.no_grad()
    def test_logit_lens(self, gpt2):
        # Apply lm_head to an intermediate hidden state, out of execution order.
        with gpt2.trace("The Eiffel Tower is in the city of"):
            hidden = gpt2.transformer.h[-1].output
            logits = gpt2.lm_head(gpt2.transformer.ln_f(hidden))
            tokens = torch.softmax(logits, dim=-1).argmax(dim=-1).save()
        assert (
            gpt2.tokenizer.decode(tokens[0])
            == "\n-el Tower is a the middle centre Paris"
        )


class TestInputSetting:
    @torch.no_grad()
    def test_zero_input(self, gpt2):
        with gpt2.trace(PROMPT):
            gpt2.transformer.h[1].input = gpt2.transformer.h[1].input * 0
            after = gpt2.transformer.h[1].input.save()
        assert (after == 0).all()


class TestSource:
    @torch.no_grad()
    def test_source_op_output(self, gpt2):
        with gpt2.trace(PROMPT):
            act = gpt2.transformer.h[0].mlp.source.self_act_0.output.save()
        assert act.ndim == 3  # (batch, seq, 4*hidden)


class TestEarlyStop:
    @torch.no_grad()
    def test_stop_halts_run(self, gpt2):
        with gpt2.trace(PROMPT) as tracer:
            first_layer = gpt2.transformer.h[0].output.save()
            tracer.stop()
        assert first_layer.shape[-1] == 768

    @torch.no_grad()
    def test_the_module_stopped_at_is_still_cached(self, gpt2):
        # The stop ends what follows the location it fires at, not that location:
        # layer 5 has run, and the cache observing it records it.
        with gpt2.trace(PROMPT) as tracer:
            cache = tracer.cache(
                modules=[gpt2.transformer.h[4], gpt2.transformer.h[5]]
            ).save()
            gpt2.transformer.h[5].output
            tracer.stop()
        assert "model.transformer.h.5" in cache.keys()

    @torch.no_grad()
    def test_a_stop_in_one_invoke_serves_its_siblings_that_step(self, gpt2):
        # One batched forward, so the stop ends the run for both invokes — but the
        # step it fires on completes, and the sibling parked on the same visit is
        # served in it.
        with pytest.warns(UserWarning, match="never reached"):
            with gpt2.generate(max_new_tokens=8, do_sample=False) as tracer:
                with tracer.invoke(PROMPT):
                    stopping = nnsight.save([])
                    for _ in tracer.all():
                        stopping.append(gpt2.lm_head.output[0, -1].argmax(dim=-1))
                        if len(stopping) == 3:
                            tracer.stop()
                with tracer.invoke(PROMPT):
                    sibling = nnsight.save([])
                    for _ in tracer.all():
                        sibling.append(gpt2.lm_head.output[0, -1].argmax(dim=-1))
        assert len(stopping) == 3
        assert len(sibling) == 3


class TestIteration:
    @torch.no_grad()
    def test_per_step_hidden_states(self, gpt2):
        with gpt2.generate(PROMPT, max_new_tokens=3, do_sample=False) as tracer:
            captured = nnsight.save([])
            for step in tracer.iter[:3]:
                captured.append(gpt2.transformer.h[0].output)
        assert len(captured) == 3
        # First step processes the full prompt; later (cached) steps process one token.
        assert captured[0].shape[1] > 1
        assert captured[1].shape[1] == 1

    @torch.no_grad()
    def test_with_form_matches_for_form(self, gpt2):
        # The deprecated `with tracer.iter[...]:` runs the block once per step, the
        # same as looping — the loop is just moved inside it.
        with gpt2.generate(PROMPT, max_new_tokens=3, do_sample=False) as tracer:
            via_for = nnsight.save([])
            for _ in tracer.iter[:3]:
                via_for.append(gpt2.transformer.h[0].output)
        with pytest.warns(nnsight.NNsightDeprecationWarning):
            with gpt2.generate(PROMPT, max_new_tokens=3, do_sample=False) as tracer:
                via_with = nnsight.save([])
                with tracer.iter[:3]:
                    via_with.append(gpt2.transformer.h[0].output)
        assert len(via_with) == len(via_for) == 3
        assert all(torch.equal(a, b) for a, b in zip(via_with, via_for))

    @torch.no_grad()
    def test_with_form_open_ended_runs_to_the_last_step(self, gpt2):
        # `tracer.iter[:]` re-runs until the model stops, the same as the for form:
        # the over-run step is thrown into and caught, keeping the reached steps.
        with pytest.warns(nnsight.NNsightDeprecationWarning):
            with gpt2.generate(PROMPT, max_new_tokens=3, do_sample=False) as tracer:
                captured = nnsight.save([])
                with tracer.iter[:]:
                    captured.append(gpt2.transformer.h[0].output)
        assert len(captured) == 3

    @torch.no_grad()
    def test_with_form_single_step(self, gpt2):
        with pytest.warns(nnsight.NNsightDeprecationWarning):
            with gpt2.generate(PROMPT, max_new_tokens=3, do_sample=False) as tracer:
                box = nnsight.save({})
                with tracer.iter[1]:
                    box["x"] = gpt2.transformer.h[0].output
        assert box["x"].shape[0] == 1  # a single cached decode step

    @torch.no_grad()
    def test_for_form_does_not_warn(self, gpt2):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("error", nnsight.NNsightDeprecationWarning)
            with gpt2.generate(PROMPT, max_new_tokens=2, do_sample=False) as tracer:
                for _ in tracer.iter[:2]:
                    gpt2.transformer.h[0].output.save()


class TestSession:
    @torch.no_grad()
    def test_cross_trace_value_flow(self, gpt2):
        # Capture a hidden state in one trace, reuse it in the next — no explicit
        # .save() needed inside the session.
        with gpt2.session():
            with gpt2.trace(PROMPT):
                h0 = gpt2.transformer.h[0].output
            with gpt2.trace(PROMPT):
                diff = (gpt2.transformer.h[0].output - h0).abs().sum().save()
        assert diff.item() == 0.0  # same input -> identical


class TestCache:
    @torch.no_grad()
    def test_cache_all_outputs(self, gpt2):
        with gpt2.trace(PROMPT) as tracer:
            cache = tracer.cache()
        assert cache["model.transformer.h.0"].output is not None
        assert cache["model.transformer.h.0"].inputs is None

    @torch.no_grad()
    def test_cache_non_blocking_flag(self, gpt2):
        # non_blocking is a device-transfer speed flag; either setting yields the
        # same captured values (the default True is safe under single-stream runs).
        with gpt2.trace(PROMPT) as tracer:
            fast = tracer.cache(modules=[gpt2.transformer.h[0]], non_blocking=True)
        with gpt2.trace(PROMPT) as tracer:
            sync = tracer.cache(modules=[gpt2.transformer.h[0]], non_blocking=False)
        assert torch.equal(
            fast["model.transformer.h.0"].output,
            sync["model.transformer.h.0"].output,
        )

    @torch.no_grad()
    def test_cache_output_and_inputs(self, gpt2):
        with gpt2.trace(PROMPT) as tracer:
            cache = tracer.cache(include_inputs=True)
        assert torch.equal(
            cache["model.transformer.h.0"].output,
            cache["model.transformer.h.1"].inputs[0][0],
        )

    @torch.no_grad()
    def test_cache_generation_accumulates(self, gpt2):
        with gpt2.generate(PROMPT, max_new_tokens=3, do_sample=False) as tracer:
            cache = tracer.cache(modules=[gpt2.transformer.h[0].attn.c_attn])
        assert len(cache["model.transformer.h.0.attn.c_attn"]) == 3

    @torch.no_grad()
    def test_cache_per_invoke_holds_its_own_rows(self, gpt2):
        # A cache opened inside an invoke records that invoke's rows, not the whole
        # batch — the same value the invoke's own read sees.
        with gpt2.trace() as tracer:
            with tracer.invoke("the cat sat"):
                ca = tracer.cache(modules=[gpt2.transformer.h[0].mlp])
                a = gpt2.transformer.h[0].mlp.output.save()
            with tracer.invoke("a much longer prompt appears now"):
                cb = tracer.cache(modules=[gpt2.transformer.h[0].mlp])
                b = gpt2.transformer.h[0].mlp.output.save()
        cached_a = ca["model.transformer.h.0.mlp"].output
        cached_b = cb["model.transformer.h.0.mlp"].output
        assert cached_a.shape[0] == 1 and cached_b.shape[0] == 1
        # `cache` moves values off the compute device by default (device="cpu"), so
        # compare on CPU — otherwise this only passes on a CPU-only machine.
        assert torch.equal(cached_a, a.cpu())
        assert torch.equal(cached_b, b.cpu())

    @torch.no_grad()
    def test_cache_captures_intervention(self, gpt2):
        with gpt2.trace(PROMPT) as tracer:
            cache = tracer.cache()
            gpt2.transformer.h[0].attn.c_attn.output = torch.zeros_like(
                gpt2.transformer.h[0].attn.c_attn.output
            )
        assert (cache["model.transformer.h.0.attn.c_attn"].output == 0).all()

    @torch.no_grad()
    def test_cache_alias_navigation(self):
        g = TransformersModel(
            "gpt2", task="text-generation", dispatch=True, rename={"mlp": "my_mlp"}
        )
        with g.trace(PROMPT) as tracer:
            cache = tracer.cache()
        assert torch.equal(
            cache.transformer.h[0].my_mlp.output,
            cache["model.transformer.h.0.mlp"].output,
        )

    @torch.no_grad()
    def test_cache_alias_full_navigation_and_index(self):
        # Full `cache.model....` paths, alias-renamed keys, and string indexing
        # into a renamed ModuleList entry.
        g = TransformersModel(
            "gpt2",
            task="text-generation",
            dispatch=True,
            rename={"transformer": "model", "h.0": "first_layer", "1": "second_layer"},
        )
        with g.trace(PROMPT) as tracer:
            cache = tracer.cache()
        assert torch.equal(
            cache["model.transformer.h.0"].output,
            cache.model.model.first_layer.output,
        )
        assert torch.equal(
            cache["model.transformer.h.1"].output,
            cache.model.model.h["second_layer"].output,
        )
        assert torch.equal(
            cache["model.model.first_layer"].output,
            cache.model.transformer.h[0].output,
        )


class TestRename:
    @torch.no_grad()
    def test_module_alias_everywhere(self):
        gpt2 = TransformersModel(
            "gpt2", task="text-generation", dispatch=True, rename={"mlp": "my_mlp"}
        )
        with gpt2.trace(PROMPT):
            via_alias = gpt2.transformer.h[0].my_mlp.output.save()
            via_name = gpt2.transformer.h[0].mlp.output.save()
        assert torch.equal(via_alias, via_name)

    @torch.no_grad()
    def test_modulelist_mount(self):
        gpt2 = TransformersModel(
            "gpt2", task="text-generation", dispatch=True, rename={"transformer.h": "layers"}
        )
        assert gpt2.layers[0] is gpt2.transformer.h[0]
        with gpt2.trace(PROMPT):
            out = gpt2.layers[0].output.save()
        assert out.shape[-1] == 768

    @torch.no_grad()
    def test_deep_path_mounts_on_root(self):
        gpt2 = TransformersModel(
            "gpt2", task="text-generation", dispatch=True,
            rename={"transformer.h.3.mlp": "my_mlp"},
        )
        assert gpt2.my_mlp is gpt2.transformer.h[3].mlp
        with gpt2.trace(PROMPT):
            mounted = gpt2.my_mlp.output.save()
            direct = gpt2.transformer.h[3].mlp.output.save()
        assert torch.equal(mounted, direct)

    @torch.no_grad()
    def test_leading_dot_module_list(self):
        # A leading dot is a no-op: `.h` aliases the `h` ModuleList as `layers`
        # wherever it resolves (under transformer).
        gpt2 = TransformersModel(
            "gpt2", task="text-generation", dispatch=True, rename={".h": "layers"}
        )
        assert gpt2.transformer.layers[0] is gpt2.transformer.h[0]
        with gpt2.trace(PROMPT):
            out = gpt2.transformer.layers[1].mlp.output.save()
        assert out.shape[-1] == 768

    @torch.no_grad()
    def test_forward_call_via_alias(self):
        # Calling an aliased module runs the same forward as calling it by name.
        gpt2 = TransformersModel(
            "gpt2", task="text-generation", dispatch=True,
            rename={"transformer.h.0.mlp": "my_mlp"},
        )
        hidden = torch.randn(1, 4, 768, device=gpt2.device)
        assert torch.equal(gpt2.my_mlp(hidden), gpt2.transformer.h[0].mlp(hidden))

    @torch.no_grad()
    def test_input_via_alias(self):
        # Reading `.input` through an alias matches reading it through the name.
        gpt2 = TransformersModel(
            "gpt2", task="text-generation", dispatch=True, rename={"mlp": "ffn"}
        )
        with gpt2.trace(PROMPT):
            via_alias = gpt2.transformer.h[0].ffn.input.save()
            via_name = gpt2.transformer.h[0].mlp.input.save()
        assert torch.equal(via_alias, via_name)

    @torch.no_grad()
    def test_dotted_alias_binds_on_its_prefix(self):
        # GPT-2 spells the attention's output projection and the MLP's down
        # projection both `c_proj`; a dotted alias tells them apart.
        from nnsight.intervention.aliasing import spellings

        rename = {"attn": "self_attn", "attn.c_proj": "attn.o_proj", "mlp.c_proj": "mlp.down_proj"}
        gpt2 = TransformersModel("gpt2", task="text-generation", dispatch=True, rename=rename)
        block = gpt2.transformer.h[0]
        assert block.attn.o_proj is block.attn.c_proj
        assert block.mlp.down_proj is block.mlp.c_proj
        assert block._aliases == {"self_attn": "attn"}
        assert block.attn._aliases == {"o_proj": "c_proj"}
        assert block.mlp._aliases == {"down_proj": "c_proj"}
        assert "model.transformer.h.0.self_attn.o_proj" in spellings(
            rename, "model.transformer.h.0.attn.c_proj"
        )

        with gpt2.trace(PROMPT):
            via_alias = block.self_attn.o_proj.output.save()
            via_name = block.attn.c_proj.output.save()
            clean = gpt2.output.logits.save()
        assert torch.equal(via_alias, via_name)
        with gpt2.trace(PROMPT):
            block.mlp.down_proj.input[:] = 0
            edited = gpt2.output.logits.save()
        with gpt2.trace(PROMPT):
            block.mlp.c_proj.input[:] = 0
            expected = gpt2.output.logits.save()
        assert torch.equal(edited, expected) and not torch.equal(edited, clean)

    @pytest.mark.parametrize("rename", [{"*.h": "*.layers"}, {"attn.c_proj": "mlp.o_proj"}])
    def test_dotted_alias_prefix_must_name_an_ancestor(self, rename):
        with pytest.raises(ValueError, match="names no ancestor"):
            TransformersModel("gpt2", task="text-generation", rename=rename)


@pytest.fixture(scope="module")
def gpt2_meta():
    # Undispatched: architecture on meta, no real weights. scan never dispatches
    # it, so it's safe to share this instance across the scan tests.
    return TransformersModel("gpt2", task="text-generation")


class TestScan:
    @torch.no_grad()
    def test_scan_reads_shapes_without_weights(self, gpt2_meta):
        assert gpt2_meta.dispatched is False
        with gpt2_meta.scan(PROMPT):
            hs = gpt2_meta.transformer.h[-1].output.save()
        assert hs.shape[-1] == 768
        # scanning only propagates shapes: the model is never loaded.
        assert gpt2_meta.dispatched is False
        assert all(p.device.type == "meta" for p in gpt2_meta._module.parameters())

    @torch.no_grad()
    def test_scan_values_are_fake(self, gpt2_meta):
        with gpt2_meta.scan(PROMPT):
            out = gpt2_meta.transformer.wte.output.save()
        assert "Fake" in type(out).__name__

    @torch.no_grad()
    def test_scan_shapes_match_real_trace(self, gpt2):
        # Fidelity: shapes seen in a fake scan match a real forward pass.
        with gpt2.scan(PROMPT):
            scanned = gpt2.transformer.h[-1].output.save()
        with gpt2.trace(PROMPT):
            traced = gpt2.transformer.h[-1].output.save()
        assert tuple(scanned.shape) == tuple(traced.shape)

    @torch.no_grad()
    def test_scan_does_not_dispatch_but_trace_does(self):
        model = TransformersModel("gpt2", task="text-generation")
        with model.scan(PROMPT):
            model.transformer.h[0].output.save()
        assert model.dispatched is False
        with model.trace(PROMPT):
            real = model.transformer.h[0].output.save()
        assert model.dispatched is True
        assert real.device.type != "meta"
        assert torch.isfinite(real).all()

    def test_parent_links_survive_dispatch(self):
        model = TransformersModel("gpt2", task="text-generation")
        block = model.transformer.h[3]
        model.dispatch()
        # Dispatch re-points every envoy at the real module; none is rebuilt, and
        # each still points at its live parent.
        assert model.parent is None
        for node in model.modules():
            for child in node._children:
                assert child.parent is node, child.path
        assert model.transformer.h[3] is block and block.parent is model.transformer.h
        assert block.mlp.c_fc.root is model
        assert model.generator.parent is model

    @pytest.mark.parametrize("key", ["dtype", "torch_dtype"])
    @torch.no_grad()
    def test_dtype_auto_builds_on_meta(self, key):
        """`dtype="auto"` must not break the lazy build.

        It means "read the dtype off the checkpoint weights", which only
        from_pretrained can do — the meta build goes through from_config, where a
        string dtype is resolved with `getattr(torch, dtype)` and "auto" raises.
        It is a natural value to carry from a config file, and it works on the
        dispatch path, so it would fail only when `dispatch` is flipped off.
        """
        model = TransformersModel("gpt2", task="text-generation", **{key: "auto"})
        assert model.dispatched is False
        # The architecture is there, on meta, with no weights loaded.
        assert len(model.transformer.h) == model.config.n_layer
        assert all(p.device.type == "meta" for p in model._module.parameters())
        # "auto" must not survive onto the config either: from_config would take
        # it as its default and hit the same getattr(torch, "auto").
        assert model.config.dtype != "auto"

    @torch.no_grad()
    def test_explicit_dtype_still_reaches_the_meta_build(self):
        """Dropping "auto" must not drop a real dtype."""
        model = TransformersModel(
            "gpt2", task="text-generation", dtype=torch.float16
        )
        assert all(p.dtype == torch.float16 for p in model._module.parameters())

    @pytest.mark.parametrize(
        "repo, key",
        [
            ("hf-internal-testing/tiny-random-MixtralForCausalLM", "experts_implementation"),
            ("gpt2", "attn_implementation"),
        ],
    )
    def test_implementation_kwargs_reach_the_meta_config(self, repo, key):
        """An `*_implementation=` load kwarg is on the meta model's config.

        The real load stores it on the config; the meta build must agree, so
        that what the lazy model reports before dispatch is what it runs after.
        """
        model = TransformersModel(repo, task="text-generation", **{key: "eager"})
        assert model.dispatched is False
        assert getattr(model._module.config, f"_{key}") == "eager"
        model.dispatch()
        assert getattr(model._module.config, f"_{key}") == "eager"

    def test_meta_config_unchanged_without_config_kwargs(self):
        """Placement kwargs are still dropped, and leave the config as it was."""
        plain = TransformersModel("gpt2", task="text-generation")
        placed = TransformersModel(
            "gpt2", task="text-generation", device_map="cpu", max_memory={"cpu": "1GB"}
        )
        assert placed.dispatched is False
        assert placed._module.config.to_dict() == plain._module.config.to_dict()
        assert placed._module.config._attn_implementation == plain._module.config._attn_implementation

    @pytest.mark.parametrize("dispatch", [False, True])
    @torch.no_grad()
    def test_config_kwarg_builds_the_model(self, dispatch):
        """A `config=` load kwarg is the config the model is built from.

        Neither route passes it to transformers by itself: AutoConfig returns it
        as unused, and `pipeline()` only resolves the model class with it.
        """
        from transformers import AutoConfig

        repo = "hf-internal-testing/tiny-random-GPTNeoXForCausalLM"
        config = AutoConfig.from_pretrained(repo)
        parallel = config.use_parallel_residual
        config.use_parallel_residual = not parallel
        config.num_hidden_layers = 1

        model = TransformersModel(
            repo, task="text-generation", config=config, dispatch=dispatch
        )
        assert model.dispatched is dispatch
        assert model._module.config.use_parallel_residual is not parallel
        assert len(model.gpt_neox.layers) == 1
        # The caller's object is copied, not built on.
        assert model._module.config is not config
        if not dispatch:
            model.dispatch()
            assert model._module.config.use_parallel_residual is not parallel
            assert len(model.gpt_neox.layers) == 1
        assert all(p.device.type != "meta" for p in model._module.parameters())
        with model.trace(PROMPT):
            logits = model.output.logits.save()
        assert torch.isfinite(logits).all()

    @torch.no_grad()
    def test_unchanged_config_kwarg_loads_the_checkpoint(self, gpt2):
        """A `config=` load still loads the checkpoint's weights and preprocessors."""
        from transformers import AutoConfig

        model = TransformersModel(
            "gpt2",
            task="text-generation",
            config=AutoConfig.from_pretrained("gpt2"),
            dispatch=True,
        )
        assert model.tokenizer is not None
        with model.trace(PROMPT):
            logits = model.output.logits.save()
        with gpt2.trace(PROMPT):
            expected = gpt2.output.logits.save()
        assert torch.equal(logits, expected)


@pytest.fixture(scope="module")
def custom_hub_cache(tmp_path_factory):
    """Tiny checkpoints in a custom hub cache, laid out as a download would.

    The text repo has two revisions whose tokenizers differ in size, so a loaded
    tokenizer's size says which revision it came from. The audio repo is for a
    task that loads a feature extractor.
    """
    from huggingface_hub.file_download import repo_folder_name
    from tokenizers import ByteLevelBPETokenizer
    from transformers import (
        GPT2Config,
        GPT2LMHeadModel,
        PreTrainedTokenizerFast,
        Wav2Vec2Config,
        Wav2Vec2FeatureExtractor,
        Wav2Vec2ForSequenceClassification,
    )

    cache = tmp_path_factory.mktemp("custom_hub_cache")

    def snapshot(repo_id, revision, commit):
        repo = cache / repo_folder_name(repo_id=repo_id, repo_type="model")
        (repo / "refs").mkdir(parents=True, exist_ok=True)
        (repo / "refs" / revision).write_text(commit)
        path = repo / "snapshots" / commit
        path.mkdir(parents=True)
        return str(path)

    text, sizes = "nnsight-test/tiny-gpt2", {}
    for revision, commit, vocab_size in (("main", "0" * 40, 262), ("pinned", "1" * 40, 270)):
        path = snapshot(text, revision, commit)
        bpe = ByteLevelBPETokenizer()
        bpe.train_from_iterator(
            ["the quick brown fox jumps over the lazy dog", "nnsight traces models"],
            vocab_size=vocab_size,
            min_frequency=1,
            special_tokens=["<|endoftext|>"],
        )
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=bpe,
            unk_token="<|endoftext|>",
            bos_token="<|endoftext|>",
            eos_token="<|endoftext|>",
            pad_token="<|endoftext|>",
        )
        tokenizer.save_pretrained(path)
        config = GPT2Config(
            vocab_size=len(tokenizer),
            n_positions=16,
            n_embd=8,
            n_layer=1,
            n_head=1,
            bos_token_id=tokenizer.bos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        GPT2LMHeadModel(config).save_pretrained(path)
        sizes[revision] = len(tokenizer)
    assert sizes["main"] != sizes["pinned"]

    audio = "nnsight-test/tiny-wav2vec2"
    path = snapshot(audio, "main", "2" * 40)
    Wav2Vec2ForSequenceClassification(
        Wav2Vec2Config(
            hidden_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=32,
            conv_dim=(8, 8),
            conv_stride=(5, 2),
            conv_kernel=(10, 3),
            num_feat_extract_layers=2,
            num_conv_pos_embeddings=16,
            num_conv_pos_embedding_groups=2,
            classifier_proj_size=8,
        )
    ).save_pretrained(path)
    Wav2Vec2FeatureExtractor().save_pretrained(path)

    return {"cache_dir": str(cache), "text": text, "audio": audio, "sizes": sizes}


@pytest.fixture(scope="module")
def loads_from_custom_cache(custom_hub_cache, tmp_path_factory):
    """What each load path read, given a ``cache_dir`` and a pinned ``revision``.

    Offline with an empty default cache, so a load that ignores the ``cache_dir``
    fails. ``HF_HUB_CACHE`` is read at import, hence the subprocess.
    """
    script = textwrap.dedent(
        """
        import json
        import sys

        from transformers import AutoConfig, AutoModelForCausalLM

        from nnsight.modeling.transformers import TransformersModel

        text, audio, cache_dir = sys.argv[1:]
        fetch = dict(cache_dir=cache_dir, revision="pinned")
        load = dict(task="text-generation", **fetch)
        builds = {
            "lazy": lambda: TransformersModel(text, **load),
            "dispatch": lambda: TransformersModel(text, dispatch=True, **load),
            "config": lambda: TransformersModel(
                text, config=AutoConfig.from_pretrained(text, **fetch), dispatch=True, **load
            ),
            "module": lambda: TransformersModel(
                AutoModelForCausalLM.from_pretrained(text, **fetch), **load
            ),
            "audio": lambda: TransformersModel(
                audio, task="audio-classification", cache_dir=cache_dir
            ),
            "model_kwargs lazy": lambda: TransformersModel(
                text, task="text-generation", model_kwargs=fetch
            ),
            "model_kwargs dispatch": lambda: TransformersModel(
                text, task="text-generation", model_kwargs=fetch, dispatch=True
            ),
        }
        read = {}
        for name, build in builds.items():
            try:
                model = build()
                read[name] = (
                    type(model.feature_extractor).__name__
                    if name == "audio"
                    else len(model.tokenizer)
                )
            except Exception as error:
                read[name] = repr(error)
        print(json.dumps(read))
        """
    )
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            script,
            custom_hub_cache["text"],
            custom_hub_cache["audio"],
            custom_hub_cache["cache_dir"],
        ],
        capture_output=True,
        text=True,
        timeout=900,
        env={
            **os.environ,
            "CUDA_VISIBLE_DEVICES": "",
            "HF_HUB_CACHE": str(tmp_path_factory.mktemp("empty_hub_cache")),
            "HF_HUB_OFFLINE": "1",
        },
    )
    assert result.returncode == 0, result.stderr[-3000:]
    return json.loads(result.stdout.strip().splitlines()[-1])


class TestLoadKwargs:
    """Every load path fetches the preprocessors with the kwargs the weights get.

    The lazy build, a ``config=`` load and a module passed in hand the pipeline a
    model that is already built, and it still fetches the tokenizer by repo id.
    """

    @pytest.mark.parametrize("path", ["lazy", "dispatch", "config", "module"])
    def test_tokenizer_comes_from_the_cache_dir_and_revision(
        self, custom_hub_cache, loads_from_custom_cache, path
    ):
        assert loads_from_custom_cache[path] == custom_hub_cache["sizes"]["pinned"]

    def test_lazy_feature_extractor_comes_from_the_cache_dir(self, loads_from_custom_cache):
        # The one preprocessor the lazy build loads itself.
        assert loads_from_custom_cache["audio"] == "Wav2Vec2FeatureExtractor"

    @pytest.mark.parametrize("path", ["lazy", "dispatch"])
    def test_model_kwargs_are_load_kwargs(self, custom_hub_cache, loads_from_custom_cache, path):
        read = loads_from_custom_cache[f"model_kwargs {path}"]
        assert read == custom_hub_cache["sizes"]["pinned"]


def _has_lora(model) -> bool:
    return any("lora" in name.lower() for name, _ in model._module.named_modules())


peft_installed = importlib.util.find_spec("peft") is not None


@pytest.fixture(scope="module")
def lora_adapter(tmp_path_factory):
    # Build a tiny LoRA adapter over gpt2 and save it locally, so PEFT tests run
    # offline against a real adapter (adapter_config.json + weights on disk).
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    path = tmp_path_factory.mktemp("lora_adapter")
    base = AutoModelForCausalLM.from_pretrained("gpt2")
    config = LoraConfig(task_type="CAUSAL_LM", target_modules=["c_attn"], r=4)
    get_peft_model(base, config).save_pretrained(str(path))
    return str(path)


@pytest.fixture(scope="module")
def tiny_peft_bundle(tmp_path_factory):
    """A fully local base checkpoint and two adapters for env-transition tests."""
    from peft import LoraConfig, get_peft_model
    from transformers import GPT2Config, GPT2LMHeadModel

    root = tmp_path_factory.mktemp("tiny_peft_bundle")
    base_path = root / "base"
    config = GPT2Config(
        vocab_size=32,
        n_positions=16,
        n_embd=8,
        n_layer=1,
        n_head=1,
        bos_token_id=0,
        eos_token_id=1,
    )
    GPT2LMHeadModel(config).save_pretrained(base_path)

    adapters = []
    for name, rank in (("adapter_a", 2), ("adapter_b", 4)):
        adapter_path = root / name
        base = GPT2LMHeadModel(config)
        lora = LoraConfig(task_type="CAUSAL_LM", target_modules=["c_attn"], r=rank)
        get_peft_model(base, lora).save_pretrained(adapter_path)
        adapters.append(str(adapter_path))

    return str(base_path), *adapters


@pytest.fixture(scope="module")
def trained_peft_bundle(tmp_path_factory):
    """A local base checkpoint and an adapter that is not the identity.

    ``init_lora_weights=False`` gives ``lora_B`` values, and the
    ``modules_to_save`` copy of ``ln_f`` is moved off the original, so both
    kinds of adapter module change the output and a disabled adapter can only
    match the base by running neither.
    """
    from peft import LoraConfig, get_peft_model
    from transformers import GPT2Config, GPT2LMHeadModel

    root = tmp_path_factory.mktemp("trained_peft_bundle")
    config = GPT2Config(
        vocab_size=32, n_positions=16, n_embd=8, n_layer=1, n_head=1,
        bos_token_id=0, eos_token_id=1,
    )
    torch.manual_seed(0)
    GPT2LMHeadModel(config).save_pretrained(root / "base")
    lora = LoraConfig(
        target_modules=["c_attn"], modules_to_save=["ln_f"], r=2, init_lora_weights=False
    )
    adapted = get_peft_model(GPT2LMHeadModel(config), lora)
    with torch.no_grad():
        for name, parameter in adapted.named_parameters():
            if "modules_to_save" in name:
                parameter.add_(0.5)
    adapted.save_pretrained(root / "adapter")
    return str(root / "base"), str(root / "adapter")


@pytest.mark.skipif(not peft_installed, reason="peft is not installed")
class TestPeft:
    def test_meta_load_grafts_adapter(self, lora_adapter):
        # Undispatched: the adapter's architecture is grafted onto the meta model
        # (so remote module paths match) without loading real weights.
        model = TransformersModel("gpt2", task="text-generation", peft=lora_adapter)
        assert model.dispatched is False
        assert _has_lora(model)
        assert all(p.device.type == "meta" for p in model._module.parameters())

    def test_get_env_reports_peft(self, lora_adapter):
        model = TransformersModel("gpt2", task="text-generation", peft=lora_adapter)
        assert model._remoteable_get_env()["peft"] == lora_adapter

    def test_get_env_omits_peft_without_an_adapter(self, gpt2):
        assert "peft" not in gpt2._remoteable_get_env()

    @torch.no_grad()
    def test_dispatch_and_trace_with_peft(self, lora_adapter):
        model = TransformersModel(
            "gpt2", task="text-generation", peft=lora_adapter, dispatch=True
        )
        assert _has_lora(model)
        with model.trace(PROMPT):
            out = model.transformer.h[0].attn.output[0].save()
        assert out.shape[-1] == 768
        assert torch.isfinite(out).all()

    @torch.no_grad()
    def test_set_env_transitions(self, lora_adapter):
        # Server-side per-request swap: load, no-op, unload — each leaves a
        # traceable model with the right adapter state.
        model = TransformersModel("gpt2", task="text-generation", dispatch=True)
        assert model.peft is None and not _has_lora(model)

        model._remoteable_set_env({"peft": lora_adapter})  # None -> X
        assert model.peft == lora_adapter and _has_lora(model)
        assert model.transformer.h[0].path == "model.transformer.h.0"
        assert model.transformer.h[0].attn.c_attn.lora_A.path == (
            "model.transformer.h.0.attn.c_attn.lora_A"
        )

        module_after_load = model._module
        model._remoteable_set_env({"peft": lora_adapter})  # X -> X (no-op)
        assert model._module is module_after_load

        model._remoteable_set_env({})  # X -> None
        assert model.peft is None and not _has_lora(model)

        with model.trace(PROMPT):
            out = model.transformer.h[0].attn.output[0].save()
        assert out.shape[-1] == 768

    @torch.no_grad()
    def test_set_env_swap_rebuilds_paths_offline(self, tiny_peft_bundle):
        base_path, adapter_a, adapter_b = tiny_peft_bundle
        model = TransformersModel(base_path, task="text-generation", dispatch=True)

        for adapter in (adapter_a, adapter_b):
            model._remoteable_set_env({"peft": adapter})
            assert model.peft == adapter and _has_lora(model)
            assert model.transformer.h[0].path == "model.transformer.h.0"
            assert model.transformer.h[0].attn.c_attn.lora_A.path == (
                "model.transformer.h.0.attn.c_attn.lora_A"
            )

        model._remoteable_set_env({})
        assert model.peft is None and not _has_lora(model)
        assert model.transformer.h[0].path == "model.transformer.h.0"

    @torch.no_grad()
    def test_swap_keeps_custom_envoy_classes_and_aliases(self, tiny_peft_bundle):
        from transformers.models.gpt2.modeling_gpt2 import GPT2MLP

        class Mlp(Envoy):
            pass

        base_path, adapter_a, _ = tiny_peft_bundle
        model = TransformersModel(
            base_path, task="text-generation", dispatch=True,
            rename={"mlp": "ffn"}, envoys={GPT2MLP: Mlp},
        )
        model.load_adapter(adapter_a)
        block = model.transformer.h[0]
        assert _has_lora(model)
        assert type(block.mlp) is Mlp and block.ffn is block.mlp

        model.load_adapter(None)
        block = model.transformer.h[0]
        assert type(block.mlp) is Mlp and block.ffn is block.mlp

    @torch.no_grad()
    def test_load_adapter_builds_the_tree_construction_does(self, tiny_peft_bundle):
        base_path, adapter_a, _ = tiny_peft_bundle
        built = TransformersModel(base_path, task="text-generation", peft=adapter_a, dispatch=True)
        loaded = TransformersModel(base_path, task="text-generation", dispatch=True)
        loaded.load_adapter(adapter_a)
        paths = lambda model: [envoy.path for envoy in model.modules()]
        assert paths(loaded) == paths(built)

    @torch.no_grad()
    def test_an_adapter_leaves_the_base_paths_where_they_were(self, tiny_peft_bundle):
        # The adapter is attached in place: every path of the base model is
        # still a path of the adapted one, and names the same kind of thing.
        base_path, adapter_a, _ = tiny_peft_bundle
        base = TransformersModel(base_path, task="text-generation", dispatch=True)
        adapted = TransformersModel(base_path, task="text-generation", peft=adapter_a, dispatch=True)
        paths = lambda model: [envoy.path for envoy in model.modules()]
        assert set(paths(base)) < set(paths(adapted))
        assert type(adapted._module) is type(base._module)

        # The targeted module holds what it replaced.
        c_attn = adapted.transformer.h[0].attn.c_attn
        assert type(c_attn.base_layer._module) is type(base.transformer.h[0].attn.c_attn._module)

    @torch.no_grad()
    def test_an_attached_adapter_computes_what_pefts_wrapper_does(self, tiny_peft_bundle):
        from peft import PeftModel
        from transformers import GPT2LMHeadModel

        base_path, adapter_a, _ = tiny_peft_bundle
        ids = torch.tensor([[2, 5, 7, 3]])
        reference = PeftModel.from_pretrained(GPT2LMHeadModel.from_pretrained(base_path), adapter_a)
        # A freshly initialised lora_B is zero; give it values so the adapter
        # is not the identity and the comparison means something.
        for name, parameter in reference.named_parameters():
            if "lora_B" in name:
                torch.nn.init.normal_(parameter, generator=torch.Generator().manual_seed(0))
        path = base_path + "-trained"
        reference.save_pretrained(path)
        expected = reference.eval()(input_ids=ids).logits
        plain = GPT2LMHeadModel.from_pretrained(base_path).eval()(input_ids=ids).logits
        assert not torch.allclose(expected, plain, atol=1e-4)

        model = TransformersModel(base_path, task="text-generation", dispatch=True, device="cpu")
        model.load_adapter(path)
        with model.trace(ids):
            logits = model.output.logits.save()
        torch.testing.assert_close(logits, expected, atol=1e-5, rtol=1e-4)

        # Removing it gives back the base model, module for module.
        model.load_adapter(None)
        base = TransformersModel(base_path, task="text-generation", dispatch=True, device="cpu")
        assert [envoy.path for envoy in model.modules()] == [envoy.path for envoy in base.modules()]
        assert not hasattr(model._module, "peft_config")
        with model.trace(ids):
            logits = model.output.logits.save()
        torch.testing.assert_close(logits, plain, atol=1e-5, rtol=1e-4)

    @torch.no_grad()
    def test_one_block_of_code_runs_with_and_without_an_adapter(self, tiny_peft_bundle):
        base_path, adapter_a, _ = tiny_peft_bundle
        model = TransformersModel(base_path, task="text-generation", dispatch=True)
        shapes = []
        for adapter in (None, adapter_a, None):
            model.load_adapter(adapter)
            with model.trace(torch.tensor([[2, 5, 7, 3]])):
                hidden = model.transformer.h[0].attn.c_attn.output.save()
            shapes.append(tuple(hidden.shape))
        assert shapes[0] == shapes[1] == shapes[2]

    def test_an_adapter_whose_weights_have_no_place_is_refused(self, tiny_peft_bundle, tmp_path):
        import json, shutil

        base_path, adapter_a, _ = tiny_peft_bundle
        # The same config with weights saved for a module this model does not have.
        from safetensors.torch import load_file, save_file

        broken = tmp_path / "broken"
        shutil.copytree(adapter_a, broken)
        weights = load_file(broken / "adapter_model.safetensors")
        save_file(
            {key.replace("transformer.h.0", "transformer.h.7"): value for key, value in weights.items()},
            broken / "adapter_model.safetensors",
        )
        model = TransformersModel(base_path, task="text-generation", dispatch=True)
        with pytest.raises(ValueError, match="did not attach"):
            model.load_adapter(str(broken))
        # Left as it was: no adapter, the base tree, and it still runs.
        assert model.peft is None and not _has_lora(model)
        with torch.no_grad(), model.trace(torch.tensor([[2, 5, 7, 3]])):
            out = model.transformer.h[0].output.save()
        assert out is not None

    def test_modules_to_save_are_put_back(self, tmp_path):
        from peft import LoraConfig, get_peft_model
        from transformers import GPT2Config, GPT2LMHeadModel

        config = GPT2Config(vocab_size=32, n_positions=16, n_embd=8, n_layer=1, n_head=1)
        GPT2LMHeadModel(config).save_pretrained(tmp_path / "base")
        lora = LoraConfig(target_modules=["c_attn"], modules_to_save=["ln_f"], r=2)
        get_peft_model(GPT2LMHeadModel(config), lora).save_pretrained(tmp_path / "adapter")

        base_path = str(tmp_path / "base")
        model = TransformersModel(base_path, task="text-generation", dispatch=True)
        before = [envoy.path for envoy in model.modules()]
        model.load_adapter(str(tmp_path / "adapter"))
        assert type(model.transformer.ln_f._module).__name__ != "LayerNorm"
        model.load_adapter(None)
        assert [envoy.path for envoy in model.modules()] == before
        assert type(model.transformer.ln_f._module).__name__ == "LayerNorm"

    def test_a_prompt_learning_adapter_is_refused(self, tmp_path):
        from peft import PromptTuningConfig, get_peft_model
        from transformers import GPT2Config, GPT2LMHeadModel

        config = GPT2Config(vocab_size=32, n_positions=16, n_embd=8, n_layer=1, n_head=1)
        GPT2LMHeadModel(config).save_pretrained(tmp_path / "base")
        prompt = PromptTuningConfig(task_type="CAUSAL_LM", num_virtual_tokens=2)
        get_peft_model(GPT2LMHeadModel(config), prompt).save_pretrained(tmp_path / "adapter")
        model = TransformersModel(str(tmp_path / "base"), task="text-generation", dispatch=True)
        with pytest.raises(ValueError, match="cannot be attached to its\s+modules in place"):
            model.load_adapter(str(tmp_path / "adapter"))

    @torch.no_grad()
    def test_a_remote_request_with_an_adapter_runs_on_a_server_without_one(self, tiny_peft_bundle):
        # What NDIF does: the client is a meta model built with `peft=`, the
        # server holds the dispatched base; the request carries the adapter id,
        # the server attaches it, and the request's module paths resolve there.
        from nnsight.schema.request import RequestModel
        from nnsight.tracing.backend import Backend

        base_path, adapter_a, _ = tiny_peft_bundle
        client = TransformersModel(base_path, task="text-generation", peft=adapter_a)
        server = TransformersModel(base_path, task="text-generation", dispatch=True)
        assert all(p.device.type == "meta" for p in client._module.parameters())

        class Server(Backend):
            def __call__(self, tracer):
                blob = RequestModel.serialize(tracer, compress=False)
                server._remoteable_set_env(client._remoteable_get_env())
                remote = RequestModel.deserialize(
                    blob, server._remoteable_persistent_objects(), compress=False
                )
                remote.execute(remote.info.code)
                self.saves = dict(remote.info.frame.f_locals)

        ids = torch.tensor([[2, 5, 7, 3]])
        backend = Server()
        with client.trace(ids, backend=backend):
            lora = client.transformer.h[0].attn.c_attn.lora_A.default.output.save()
            client.transformer.h[0].output[:, -1] = 0
            logits = client.output.logits.save()
        assert server.peft == adapter_a
        assert backend.saves["lora"].shape[:2] == (1, 4)
        with server.trace(ids):
            server.transformer.h[0].output[:, -1] = 0
            direct = server.output.logits.save()
        torch.testing.assert_close(backend.saves["logits"], direct)

        # A request without an adapter takes it off the server again.
        client = TransformersModel(base_path, task="text-generation")
        with client.trace(ids, backend=Server()):
            client.output.logits.save()
        assert server.peft is None and not _has_lora(server)

    def test_load_adapter_before_dispatch(self, lora_adapter):
        # The post-hoc form of `peft=`: on a meta model only the adapter's
        # config is grafted (safetensors cannot load onto meta — issue #555),
        # and the weights arrive with the base's at dispatch.
        model = TransformersModel("gpt2", task="text-generation")
        assert not _has_lora(model)

        model.load_adapter(lora_adapter)
        assert model.dispatched is False
        assert _has_lora(model)
        assert all(p.device.type == "meta" for p in model._module.parameters())
        assert model._remoteable_get_env()["peft"] == lora_adapter

        with torch.no_grad(), model.trace(PROMPT):  # first trace dispatches
            out = model.transformer.h[0].attn.output[0].save()
        assert model.dispatched is True
        assert _has_lora(model)
        assert out.shape[-1] == 768
        assert torch.isfinite(out).all()

    def test_load_adapter_before_dispatch_on_an_edit_copy(self, tiny_peft_bundle):
        base_path, adapter_a, _ = tiny_peft_bundle
        model = TransformersModel(base_path, task="text-generation")
        with model.edit() as (_, edited):
            edited.transformer.h[0].output[:] = 0
        edited.load_adapter(adapter_a)

        model.dispatch()
        assert edited.dispatched is True
        assert edited._module is model._module
        assert edited.pipeline is model.pipeline
        assert model.peft == edited.peft == adapter_a
        assert _has_lora(model)

        edited.load_adapter(None)  # and once dispatched, a swap reaches both too
        assert model.peft is edited.peft is None
        assert not _has_lora(model)

    def test_failed_adapter_load_before_and_after_dispatch(self, tiny_peft_bundle, tmp_path):
        base_path, adapter_a, _ = tiny_peft_bundle
        model = TransformersModel(base_path, task="text-generation")
        with model.edit() as (_, edited):
            edited.transformer.h[0].output[:] = 0
        pipeline = model.pipeline

        with pytest.raises(ValueError, match="adapter_config.json"):
            edited.load_adapter(str(tmp_path / "missing"), autocast_adapter_dtype=False)
        assert model.peft is edited.peft is None
        assert model.autocast_adapter_dtype is edited.autocast_adapter_dtype is True
        assert model.pipeline is edited.pipeline is pipeline

        edited.load_adapter(adapter_a, autocast_adapter_dtype=False)
        assert model.peft == edited.peft == adapter_a
        assert model.autocast_adapter_dtype is edited.autocast_adapter_dtype is False
        model.dispatch()
        edited.dispatch()
        assert model._module is edited._module

        with pytest.raises(ValueError, match="adapter_config.json"):
            edited.load_adapter(str(tmp_path / "missing"))
        assert model.peft is edited.peft is None
        assert model.autocast_adapter_dtype is edited.autocast_adapter_dtype is True
        assert not _has_lora(model)

    def test_load_adapter_before_dispatch_removed_again(self, lora_adapter):
        model = TransformersModel("gpt2", task="text-generation")
        model.load_adapter(lora_adapter)
        model.load_adapter(None)
        assert model.peft is None and not _has_lora(model)
        assert "peft" not in model._remoteable_get_env()

    @torch.no_grad()
    def test_load_adapter_after_dispatch(self, lora_adapter):
        model = TransformersModel("gpt2", task="text-generation", dispatch=True)
        model.load_adapter(lora_adapter)
        assert _has_lora(model)
        with model.trace(PROMPT):
            out = model.transformer.h[0].attn.output[0].save()
        assert out.shape[-1] == 768

        model.load_adapter(None)
        assert model.peft is None and not _has_lora(model)
        with model.trace(PROMPT):
            out = model.transformer.h[0].attn.output[0].save()
        assert out.shape[-1] == 768

    def test_load_adapter_shadows_the_module_method(self, lora_adapter):
        # Reached by fallthrough, transformers' own load_adapter would mutate
        # the module structure without the envoy tree noticing (and fail
        # outright on meta). Ours must win the name.
        model = TransformersModel("gpt2", task="text-generation")
        assert type(model).load_adapter is TransformersModel.load_adapter

    def test_an_attach_and_detach_leave_every_requires_grad_flag(self, trained_peft_bundle):
        # peft freezes every base parameter on injection; left frozen, the base
        # refuses every backward once the adapter is gone.
        base_path, adapter = trained_peft_bundle
        built = TransformersModel(base_path, task="text-generation", peft=adapter, dispatch=True)
        assert all(
            p.requires_grad
            for name, p in built._module.named_parameters()
            if "lora_" not in name and "modules_to_save" not in name
        )

        model = TransformersModel(base_path, task="text-generation", dispatch=True)
        model._module.transformer.h[0].mlp.requires_grad_(False)  # a mixed pattern
        before = {name: p.requires_grad for name, p in model._module.named_parameters()}
        by_identity = {id(p): p.requires_grad for p in model._module.parameters()}
        assert 0 < sum(before.values()) < len(before)

        model.load_adapter(adapter)
        base = [p for p in model._module.parameters() if id(p) in by_identity]
        added = [p for p in model._module.parameters() if id(p) not in by_identity]
        assert len(base) == len(by_identity) and added
        assert all(p.requires_grad == by_identity[id(p)] for p in base)
        # The adapter's own parameters keep what peft gives a saved adapter.
        assert not any(p.requires_grad for p in added)

        model.load_adapter(None)
        assert {name: p.requires_grad for name, p in model._module.named_parameters()} == before

    def test_a_backward_runs_with_an_adapter_and_after_it(self, trained_peft_bundle):
        # The server path: one request brings an adapter, the next one does
        # not. A saved adapter is frozen, so with the base frozen as well
        # nothing in either forward requires grad and both backwards refuse.
        base_path, adapter = trained_peft_bundle
        server = TransformersModel(base_path, task="text-generation", dispatch=True)
        for env in ({"peft": adapter}, {}):
            server._remoteable_set_env(env)
            with server.trace(torch.tensor([[2, 5, 7, 3]])):
                hidden = server.transformer.h[0].output
                with server.output.logits[0, -1].max().backward():
                    grad = hidden.grad.save()
            assert grad.shape == (1, 4, 8) and grad.abs().sum() > 0

    @torch.no_grad()
    def test_the_switch_runs_the_base_and_the_adapter_on_one_tree(self, trained_peft_bundle):
        base_path, adapter = trained_peft_bundle
        ids = torch.tensor([[2, 5, 7, 3]])
        model = TransformersModel(base_path, task="text-generation", dispatch=True)
        with model.trace(ids):
            base_logits = model.output.logits.save()

        model.load_adapter(adapter)
        assert model.adapters_enabled
        with model.trace(ids):
            adapted_logits = model.output.logits.save()
        assert not torch.allclose(adapted_logits, base_logits, atol=1e-4)

        paths = [envoy.path for envoy in model.modules()]
        flags = {name: p.requires_grad for name, p in model._module.named_parameters()}
        module = model._module
        c_attn = model.transformer.h[0].attn.c_attn
        for enabled, expected in ((False, base_logits), (True, adapted_logits), (False, base_logits)):
            (model.enable_adapters if enabled else model.disable_adapters)()
            assert model.adapters_enabled is enabled
            # Nothing in the tree moved, and no flag changed.
            assert model._module is module and model.transformer.h[0].attn.c_attn is c_attn
            assert [envoy.path for envoy in model.modules()] == paths
            assert {name: p.requires_grad for name, p in model._module.named_parameters()} == flags
            with model.trace(ids):
                held = model.transformer.h[0].attn.c_attn.base_layer.output.save()
                hidden = model.transformer.h[0].attn.c_attn.output.save()
                logits = model.output.logits.save()
            assert torch.equal(logits, expected)
            assert torch.equal(hidden, held) is not enabled

        # Off, the adapter's own modules are in the tree but do not run.
        assert _has_lora(model)
        with pytest.raises(nnsight.intervention.interleaver.OutOfOrderError):
            with model.trace(ids):
                model.transformer.h[0].attn.c_attn.lora_A.default.output.save()

    def test_the_switch_needs_an_attached_adapter(self, gpt2):
        for switch in (gpt2.disable_adapters, gpt2.enable_adapters):
            with pytest.raises(ValueError, match="No PEFT adapter is attached"):
                switch()
        # Ours, not transformers' (which refuses an adapter nnsight attached).
        assert type(gpt2).disable_adapters is TransformersModel.disable_adapters
        assert type(gpt2).enable_adapters is TransformersModel.enable_adapters

    def test_a_newly_loaded_adapter_starts_enabled(self, tiny_peft_bundle):
        base_path, adapter_a, adapter_b = tiny_peft_bundle
        for dispatch in (False, True):
            model = TransformersModel(base_path, task="text-generation", peft=adapter_a, dispatch=dispatch)
            model.disable_adapters()
            model.load_adapter(adapter_a)  # the same adapter: a no-op
            assert model.adapters_enabled is False
            model.load_adapter(adapter_b)
            assert model.adapters_enabled is True
            from peft.tuners.tuners_utils import BaseTunerLayer

            layers = [m for m in model._module.modules() if isinstance(m, BaseTunerLayer)]
            assert layers and not any(layer.disable_adapters for layer in layers)

    @torch.no_grad()
    def test_a_disabled_adapter_stays_off_through_dispatch(self, trained_peft_bundle):
        base_path, adapter = trained_peft_bundle
        ids = torch.tensor([[2, 5, 7, 3]])
        base = TransformersModel(base_path, task="text-generation", dispatch=True)
        with base.trace(ids):
            expected = base.output.logits.save()

        model = TransformersModel(base_path, task="text-generation", peft=adapter)
        model.disable_adapters()
        with model.trace(ids):  # dispatches
            logits = model.output.logits.save()
        assert model.dispatched and model.adapters_enabled is False
        assert torch.equal(logits, expected)

    @torch.no_grad()
    def test_the_switch_travels_with_a_remote_request(self, trained_peft_bundle):
        base_path, adapter = trained_peft_bundle
        client = TransformersModel(base_path, task="text-generation", peft=adapter)
        assert "adapters_enabled" not in client._remoteable_get_env()
        client.disable_adapters()
        env = client._remoteable_get_env()
        assert env["peft"] == adapter and env["adapters_enabled"] is False

        server = TransformersModel(base_path, task="text-generation", dispatch=True)
        server._remoteable_set_env(env)
        assert server.peft == adapter and server.adapters_enabled is False
        module = server._module
        # The server's model is shared: a request that names the adapter and
        # says nothing else runs it enabled, whatever the last caller asked.
        server._remoteable_set_env({"peft": adapter})
        assert server.adapters_enabled is True and server._module is module
        server._remoteable_set_env({})
        assert server.peft is None and not _has_lora(server)

    @torch.no_grad()
    def test_a_request_that_switches_the_adapter_off_leaves_the_next_one_on(
        self, trained_peft_bundle
    ):
        # A request body runs on a copy of the server's wrapper that shares its
        # module, so `disable_adapters()` there switches the shared module off
        # without the server's wrapper taking part. The next request asks for
        # the adapter and must get it.
        from nnsight.schema.request import RequestModel
        from nnsight.tracing.backend import Backend

        base_path, adapter = trained_peft_bundle
        ids = torch.tensor([[2, 5, 7, 3]])
        server = TransformersModel(base_path, task="text-generation", dispatch=True)

        class Server(Backend):
            def __init__(self, client):
                self.client = client

            def __call__(self, tracer):
                blob = RequestModel.serialize(tracer, compress=False)
                server._remoteable_set_env(self.client._remoteable_get_env())
                remote = RequestModel.deserialize(
                    blob, server._remoteable_persistent_objects(), compress=False
                )
                remote.execute(remote.info.code)
                self.saves = dict(remote.info.frame.f_locals)

        def request(switch_off):
            client = TransformersModel(base_path, task="text-generation", peft=adapter)
            backend = Server(client)
            with client.trace(ids, backend=backend):
                if switch_off:
                    client.disable_adapters()
                logits = client.output.logits.save()
            return backend.saves["logits"]

        on, off = request(False), request(True)
        assert not torch.allclose(on, off, atol=1e-4)
        assert torch.equal(request(False), on)

    def test_an_adapter_that_fails_to_load_leaves_the_base_as_it_was(
        self, tiny_peft_bundle, tmp_path
    ):
        # The names match but the shapes do not: an adapter for another size
        # of the same family.
        from peft import LoraConfig, get_peft_model
        from transformers import GPT2Config, GPT2LMHeadModel

        wider = GPT2Config(vocab_size=32, n_positions=16, n_embd=16, n_layer=1, n_head=1)
        lora = LoraConfig(target_modules=["c_attn"], r=2, init_lora_weights=False)
        get_peft_model(GPT2LMHeadModel(wider), lora).save_pretrained(tmp_path / "wider")

        base_path, _, _ = tiny_peft_bundle
        ids = torch.tensor([[2, 5, 7, 3]])
        model = TransformersModel(base_path, task="text-generation", dispatch=True)
        with torch.no_grad(), model.trace(ids):
            before = model.output.logits.save()
        with pytest.raises(RuntimeError, match="size mismatch"):
            model.load_adapter(str(tmp_path / "wider"))
        assert model.peft is None and not _has_lora(model)
        with torch.no_grad(), model.trace(ids):
            after = model.output.logits.save()
        assert torch.equal(after, before)

    @torch.no_grad()
    def test_removing_a_merged_adapter_gives_the_base(self, trained_peft_bundle):
        from peft.tuners.tuners_utils import BaseTunerLayer

        base_path, adapter = trained_peft_bundle
        ids = torch.tensor([[2, 5, 7, 3]])
        model = TransformersModel(base_path, task="text-generation", dispatch=True)
        with model.trace(ids):
            base = model.output.logits.save()
        model.load_adapter(adapter)
        for module in model._module.modules():
            if isinstance(module, BaseTunerLayer):
                module.merge()
        model.load_adapter(None)
        with model.trace(ids):
            logits = model.output.logits.save()
        torch.testing.assert_close(logits, base, atol=1e-6, rtol=0)

    @torch.no_grad()
    def test_switching_off_unmerges_a_merged_layer(self, trained_peft_bundle):
        from peft.tuners.tuners_utils import BaseTunerLayer

        base_path, adapter = trained_peft_bundle
        ids = torch.tensor([[2, 5, 7, 3]])
        model = TransformersModel(base_path, task="text-generation", dispatch=True)
        with model.trace(ids):
            base = model.output.logits.save()
        model.load_adapter(adapter)
        with model.trace(ids):
            adapted = model.output.logits.save()
        (layer,) = [m for m in model._module.modules() if isinstance(m, BaseTunerLayer)]
        weight = layer.base_layer.weight.clone()

        layer.merge()
        model.disable_adapters()
        assert not layer.merged
        with model.trace(ids):
            logits = model.output.logits.save()
        # Subtracting the merged delta again rounds.
        torch.testing.assert_close(logits, base, atol=1e-6, rtol=0)
        model.enable_adapters()

        # Bit for bit: a copy of the weight, put back once the switch has unmerged.
        layer.merge()
        model.disable_adapters()
        layer.base_layer.weight.copy_(weight)
        with model.trace(ids):
            logits = model.output.logits.save()
        assert torch.equal(logits, base)

        model.enable_adapters()
        with model.trace(ids):
            logits = model.output.logits.save()
        assert torch.equal(logits, adapted)

    def test_a_tensor_parallel_model_refuses_an_adapter(self, tiny_peft_bundle):
        # What a `distributed_config` load leaves on the model, read without
        # launching ranks.
        class Mesh:
            def size(self):
                return 2

        base_path, adapter_a, _ = tiny_peft_bundle
        model = TransformersModel(base_path, task="text-generation", dispatch=True)
        model._module._device_mesh = Mesh()
        model._module.config.distributed_config = None
        model._module._resolve_parallel_plans = lambda distributed_config: ({}, {}, {})
        with pytest.raises(ValueError, match="not supported on a tensor-parallel load"):
            model.load_adapter(adapter_a)
        assert model.peft is None and not _has_lora(model)

    def test_autocast_adapter_dtype(self, tmp_path):
        from peft import LoraConfig, get_peft_model
        from transformers import GPT2Config, GPT2LMHeadModel

        config = GPT2Config(vocab_size=32, n_positions=16, n_embd=8, n_layer=1, n_head=1)
        GPT2LMHeadModel(config).save_pretrained(tmp_path / "base")
        lora = LoraConfig(target_modules=["c_attn"], r=2, init_lora_weights=False)
        # peft's own default would save it in float32.
        get_peft_model(
            GPT2LMHeadModel(config).to(torch.bfloat16), lora, autocast_adapter_dtype=False
        ).save_pretrained(tmp_path / "adapter")
        base_path, adapter = str(tmp_path / "base"), str(tmp_path / "adapter")

        def dtypes(model):
            if not model.dispatched:
                model.dispatch()
            return {p.dtype for name, p in model._module.named_parameters() if "lora_" in name}

        def build(**kwargs):
            return TransformersModel(
                base_path, task="text-generation", dtype=torch.bfloat16, **kwargs
            )

        held = build(peft=adapter, dispatch=True)
        assert dtypes(held) == {torch.float32}

        # Stored before dispatch and applied at it. Local only: it does not
        # travel with a remote request.
        kept = build(peft=adapter, autocast_adapter_dtype=False)
        assert "autocast_adapter_dtype" not in kept._remoteable_get_env()
        assert dtypes(kept) == {torch.bfloat16}

        loaded = build()
        loaded.load_adapter(adapter, autocast_adapter_dtype=False)
        assert dtypes(loaded) == {torch.bfloat16}
        # The same adapter with the other choice is another adapter.
        loaded.load_adapter(adapter)
        assert dtypes(loaded) == {torch.float32}
        loaded.load_adapter(adapter, autocast_adapter_dtype=False)
        assert dtypes(loaded) == {torch.bfloat16}


def _hidden(block_output):
    """A gpt2 block's output is a tuple (string path) or a bare tensor (raw
    input_ids path); return the hidden-state tensor either way."""
    return block_output[0] if isinstance(block_output, tuple) else block_output


class TestTokenization:
    """Input forms TransformersModel accepts. Every invoke — strings, token-id
    lists, tensors, or a pre-tokenized encoding — is normalized to per-row
    ``input_ids`` and left-pad batched into one forward, so mixed formats and
    unequal lengths combine freely.
    """

    @torch.no_grad()
    def test_list_of_strings_is_a_batch(self, gpt2):
        with gpt2.trace(["the cat sat here", "a dog ran now"]):
            out = gpt2.transformer.h[0].output.save()
        assert _hidden(out).shape[0] == 2

    @torch.no_grad()
    def test_unequal_length_list_is_padded(self, gpt2):
        # Different token lengths are left-padded to a common length, not rejected.
        with gpt2.trace(["hi", "a much longer prompt appears here"]):
            out = gpt2.transformer.h[0].output.save()
        assert _hidden(out).shape[0] == 2

    @torch.no_grad()
    def test_token_id_list(self, gpt2):
        ids = gpt2.tokenizer("the quick brown fox").input_ids  # list[int]
        with gpt2.trace(ids):
            out = gpt2.transformer.h[0].output.save()
        assert _hidden(out).shape[1] == len(ids)

    @torch.no_grad()
    def test_list_of_token_id_lists(self, gpt2):
        a = gpt2.tokenizer("the quick brown fox").input_ids
        b = gpt2.tokenizer("a dog ran").input_ids
        with gpt2.trace([a, b]):  # list[list[int]]
            out = gpt2.transformer.h[0].output.save()
        assert _hidden(out).shape[0] == 2

    @torch.no_grad()
    def test_one_dimensional_tensor(self, gpt2):
        ids = gpt2.tokenizer("the quick brown fox", return_tensors="pt").input_ids[0]
        assert ids.ndim == 1
        with gpt2.trace(ids):
            out = gpt2.transformer.h[0].output.save()
        assert _hidden(out).shape[0] == 1  # one row, not one row per token
        assert _hidden(out).shape[1] == ids.shape[0]

    @torch.no_grad()
    def test_batch_encoding_positional(self, gpt2):
        enc = gpt2.tokenizer("the quick brown fox", return_tensors="pt")
        with gpt2.trace(enc):  # passed positionally, not unpacked
            out = gpt2.transformer.h[0].output.save()
        assert _hidden(out).shape[1] == enc.input_ids.shape[1]

    @torch.no_grad()
    def test_input_ids_keyword(self, gpt2):
        ids = gpt2.tokenizer("the quick brown fox", return_tensors="pt").input_ids
        with gpt2.trace(input_ids=ids):
            out = gpt2.transformer.h[0].output.save()
        assert _hidden(out).shape[1] == ids.shape[1]

    @torch.no_grad()
    def test_input_ids_and_attention_mask_keyword(self, gpt2):
        enc = gpt2.tokenizer("the quick brown fox", return_tensors="pt")
        with gpt2.trace(input_ids=enc.input_ids, attention_mask=enc.attention_mask):
            out = gpt2.transformer.h[0].output.save()
        assert _hidden(out).shape[1] == enc.input_ids.shape[1]

    @torch.no_grad()
    def test_raw_tensor_input(self, gpt2):
        ids = gpt2.tokenizer("the quick brown fox", return_tensors="pt").input_ids
        with gpt2.trace(ids):
            out = gpt2.transformer.h[0].output.save()
        assert _hidden(out).shape[1] == ids.shape[1]

    @torch.no_grad()
    def test_batch_encoding_unpacked(self, gpt2):
        enc = gpt2.tokenizer("the quick brown fox", return_tensors="pt")
        with gpt2.trace(**enc):
            out = gpt2.transformer.h[0].output.save()
        assert _hidden(out).shape[1] == enc.input_ids.shape[1]


class TestSkipRealModel:
    @torch.no_grad()
    def test_skip_mlp_changes_prediction(self, gpt2):
        # Capture the mlp output shape first (reading it runs the module, so the
        # skip must happen in a separate trace).
        with gpt2.trace(PROMPT):
            mlp_out = gpt2.transformer.h[0].mlp.output.save()
        with gpt2.trace(PROMPT):
            base = gpt2.output.logits.save()
        with gpt2.trace(PROMPT):
            gpt2.transformer.h[0].mlp.skip(torch.zeros_like(mlp_out))
            skipped = gpt2.output.logits.save()
        assert not torch.allclose(base, skipped)

    @torch.no_grad()
    def test_skipped_module_output_is_replacement(self, gpt2):
        with gpt2.trace(PROMPT):
            mlp_out = gpt2.transformer.h[0].mlp.output.save()
        with gpt2.trace(PROMPT):
            gpt2.transformer.h[0].mlp.skip(torch.zeros_like(mlp_out))
            out = gpt2.transformer.h[0].mlp.output.save()
        assert torch.all(out == 0)


class TestMultipleBackward:
    def test_two_backward_passes_differ(self, gpt2):
        with gpt2.trace(PROMPT):
            a1 = gpt2.transformer.h[0].output
            logits = gpt2.output.logits
            with logits.sum().backward(retain_graph=True):
                g1 = a1.grad.clone().save()
            with (logits.sum() * 3).backward():
                g2 = a1.grad.clone().save()
        # Different objective on each pass -> different gradients (grads are not
        # accumulated across the two backward contexts).
        assert not torch.allclose(g1, g2)


class TestModernDecoder:
    """A non-gpt2 decoder (tiny Llama, RoPE/GQA/RMSNorm): trace, generate, source,
    and batching all work across a different tree and layer-output structure."""

    @torch.no_grad()
    def test_tree_and_bare_tensor_output(self, llama):
        assert hasattr(llama, "model") and hasattr(llama, "lm_head")
        with llama.trace("hello world"):
            out = llama.model.layers[0].output.save()
        # A Llama decoder layer returns its hidden states directly, not a tuple.
        assert isinstance(out, torch.Tensor) and out.ndim == 3

    @torch.no_grad()
    def test_edit_layer_changes_logits(self, llama):
        with llama.trace("hello world"):
            base = llama.output.logits.save()
        with llama.trace("hello world"):
            llama.model.layers[0].output[:] = 0
            edited = llama.output.logits.save()
        assert not torch.allclose(base, edited)

    @torch.no_grad()
    def test_generate_returns_ids(self, llama):
        with llama.generate("hello", max_new_tokens=3) as tracer:
            ids = tracer.result.save()
        assert ids.ndim == 2 and ids.shape[0] == 1

    def test_source_instrumentation(self, llama):
        # The forward's operations are exposed for source tracing (a different AST
        # from gpt2's forward).
        ops = str(llama.model.layers[0].source)
        assert "self_" in ops or "torch_" in ops

    @torch.no_grad()
    def test_batched_narrowing(self, llama):
        with llama.trace() as tracer:
            with tracer.invoke("hi there"):
                a = llama.model.layers[0].output.save()
            with tracer.invoke("a b c d e"):
                b = llama.model.layers[0].output.save()
        # Each invoke is narrowed to its own row on the batch dim.
        assert a.shape[0] == 1 and b.shape[0] == 1


class TestCustomEnvoys:
    """`envoys=` maps a module type or path suffix to a custom Envoy subclass, so a
    custom eproperty (a per-head view here) attaches to specific modules."""

    @pytest.fixture(scope="class")
    def heads_model(self):
        from transformers.models.gpt2.modeling_gpt2 import GPT2MLP

        return TransformersModel(
            "gpt2", task="text-generation", dispatch=True, envoys={GPT2MLP: Heads}
        )

    def test_type_key_maps_module_to_subclass(self, heads_model):
        assert isinstance(heads_model.transformer.h[0].mlp, Heads)
        # A module not named by the map stays the base Envoy.
        assert type(heads_model.transformer.h[0].attn) is Envoy

    def test_string_key_maps_by_path_suffix(self):
        model = TransformersModel(
            "gpt2", task="text-generation", dispatch=True, envoys={"mlp": Heads}
        )
        assert isinstance(model.transformer.h[2].mlp, Heads)

    def test_string_key_matches_rename_alias(self):
        """A suffix key written in an alias's name reaches the module the alias
        points at — one `envoys=` map can then serve several architectures."""
        model = TransformersModel(
            "gpt2", task="text-generation", rename={"mlp": "ffn"}, envoys={"ffn": Heads}
        )
        block = model.transformer.h[2]
        assert type(block.ffn) is Heads
        assert block.mlp is block.ffn  # same envoy, now of the mapped class

    def test_multi_component_alias_matches_on_binding_envoy(self):
        class Layers(Envoy):
            pass

        model = TransformersModel(
            "gpt2", task="text-generation",
            rename={"transformer.h": "layers"}, envoys={"layers": Layers},
        )
        assert type(model.layers) is Layers
        assert model.transformer.h is model.layers
        assert type(model.transformer.h[0]) is Envoy  # the blocks are not `layers`

    def test_native_match_stands_over_alias_match(self):
        class Other(Envoy):
            pass

        model = TransformersModel(
            "gpt2", task="text-generation",
            rename={"mlp": "ffn"}, envoys={"mlp": Heads, "ffn": Other},
        )
        assert type(model.transformer.h[0].ffn) is Heads

    @torch.no_grad()
    def test_eproperty_reads_a_sibling_through_parent(self):
        """An eproperty on `attn` reaches the block's `mlp` through `self.parent`;
        the MLP runs after attention, so the read is in order."""

        class Attn(Envoy):
            @eproperty(key="output")
            def with_mlp(self, value):
                return value[0] + self.parent.mlp.output

        model = TransformersModel(
            "gpt2", task="text-generation", dispatch=True, envoys={"attn": Attn}
        )
        with model.trace("hello world"):
            summed = model.transformer.h[1].attn.with_mlp.save()
        with model.trace("hello world"):
            attn = model.transformer.h[1].attn.output[0].save()
            mlp = model.transformer.h[1].mlp.output.save()
        assert torch.allclose(summed, attn + mlp)

    def test_class_key_alias_matches(self):
        from transformers.models.gpt2.modeling_gpt2 import GPT2MLP

        model = TransformersModel(
            "gpt2", task="text-generation", rename={GPT2MLP: "ffn"}, envoys={"ffn": Heads}
        )
        assert type(model.transformer.h[0].ffn) is Heads

    @torch.no_grad()
    def test_eproperty_works_on_alias_matched_envoy(self):
        model = TransformersModel(
            "gpt2", task="text-generation", dispatch=True,
            rename={"mlp": "ffn"}, envoys={"ffn": Heads},
        )
        with model.trace("hello world"):
            view = model.transformer.h[0].ffn.heads.save()
        assert view.ndim == 4 and view.shape[1] == Heads.n_heads

    def test_alias_key_reaches_descendants_of_aliased_modules(self):
        """Spellings compose through ancestors: a key can name a module under an
        aliased container, in the names the user types (`model.layers[0].self_attn`)."""
        class Attn(Envoy):
            pass

        class Proj(Envoy):
            pass

        model = TransformersModel(
            "gpt2", task="text-generation",
            rename={"transformer.h": "layers", "attn": "self_attn", "mlp": "ffn"},
            envoys={"layers.0.self_attn": Attn, "ffn.c_fc": Proj},
        )
        assert type(model.layers[0].self_attn) is Attn
        assert type(model.layers[1].self_attn) is Envoy  # the key says block 0
        assert type(model.layers[3].ffn.c_fc) is Proj
        assert type(model.layers[3].ffn.c_proj) is Envoy

    def test_wildcard_key_names_every_entry_of_an_aliased_container(self):
        class Block(Envoy):
            pass

        model = TransformersModel(
            "gpt2", task="text-generation",
            rename={"transformer.h": "layers"}, envoys={"layers.*": Block},
        )
        assert len(model.layers) == 12
        assert all(type(block) is Block for block in model.layers)
        # Not the container, nor the blocks' children: the key ends the path.
        assert type(model.layers) is Envoy
        assert type(model.layers[0].attn) is Envoy

    def test_wildcard_rename_alias_is_a_spelling(self):
        """`*` means the same in a `rename` key, so an alias bound through one
        is a spelling an `envoys=` key can be written in."""
        class Block(Envoy):
            pass

        model = TransformersModel(
            "gpt2", task="text-generation",
            rename={"*.h": "layers"}, envoys={"layers.*": Block},
        )
        assert model.layers is model.transformer.h
        assert all(type(block) is Block for block in model.layers)

    def test_class_key_alias_does_not_spell_what_is_under_it(self):
        from transformers.models.gpt2.modeling_gpt2 import GPT2MLP

        class Proj(Envoy):
            pass

        model = TransformersModel(
            "gpt2", task="text-generation",
            rename={GPT2MLP: "ffn"}, envoys={"ffn.c_fc": Proj},
        )
        assert model.transformer.h[0].ffn.c_fc is model.transformer.h[0].mlp.c_fc
        assert type(model.transformer.h[0].ffn.c_fc) is Envoy

    def test_wildcard_key_on_a_native_path(self):
        class Block(Envoy):
            pass

        model = TransformersModel(
            "gpt2", task="text-generation", envoys={"transformer.h.*": Block}
        )
        assert all(type(block) is Block for block in model.transformer.h)
        assert type(model.transformer.h) is Envoy

    def test_wildcard_does_not_match_a_shorter_path(self):
        from nnsight.intervention.aliasing import path_ends_with

        assert path_ends_with("model.layers.0", "layers.*")
        assert not path_ends_with("model.layers", "layers.*")
        assert not path_ends_with("model.layers.0.attn", "layers.*")

    @torch.no_grad()
    def test_eproperty_works_on_wildcard_matched_envoy(self):
        model = TransformersModel(
            "gpt2", task="text-generation", dispatch=True,
            rename={"transformer.h": "layers"}, envoys={"layers.*": Heads},
        )
        with model.trace("hello world"):
            view = model.layers[5].heads.save()
        assert view.ndim == 4 and view.shape[1] == Heads.n_heads

    @torch.no_grad()
    def test_custom_eproperty_reads_per_head_view(self, heads_model):
        with heads_model.trace("hello world"):
            view = heads_model.transformer.h[0].mlp.heads.save()
        assert view.ndim == 4 and view.shape[1] == Heads.n_heads

    @torch.no_grad()
    def test_transform_writes_edited_view_back(self, heads_model):
        with heads_model.trace("hello world"):
            base = heads_model.output.logits.save()
        with heads_model.trace("hello world"):
            heads_model.transformer.h[0].mlp.heads[:, 5] = 0  # zero head 5
            edited = heads_model.output.logits.save()
        assert not torch.allclose(base, edited)

    @torch.no_grad()
    def test_a_repeated_read_is_the_same_view(self, heads_model):
        """``x[...] += f(x)`` reads twice; both reads are the view the write-back carries."""
        mlp = heads_model.transformer.h[0].mlp
        with heads_model.trace("hello world"):
            first = mlp.heads
            same = nnsight.save(mlp.heads is first)
            first[:, 5] *= 2
            once = heads_model.output.logits.save()
        with heads_model.trace("hello world"):
            mlp.heads[:, 5] += mlp.heads[:, 5]
            twice = heads_model.output.logits.save()
        with heads_model.trace("hello world"):
            base = heads_model.output.logits.save()
        assert same and torch.equal(once, twice) and not torch.allclose(base, once)

    @torch.no_grad()
    def test_an_edit_by_the_last_statement_goes_back(self, heads_model):
        """The block ends without another request; the write-back is flushed at its end."""
        seen = []
        handle = heads_model._module.lm_head.register_forward_hook(lambda module, args, out: seen.append(out.clone()))
        try:
            with heads_model.trace("hello world"):
                pass
            with heads_model.trace("hello world"):
                heads_model.transformer.h[0].mlp.heads[:, 5] = 0
        finally:
            handle.remove()
        assert len(seen) == 2 and not torch.allclose(seen[0], seen[1])

    @torch.no_grad()
    def test_another_view_of_the_location_is_its_own(self, heads_model):
        """The memo is per eproperty: ``.output`` after ``.heads`` is the model's tensor, not the heads view."""
        mlp = heads_model.transformer.h[0].mlp
        with heads_model.trace("hello world"):
            heads = mlp.heads
            out = mlp.output
            shapes = nnsight.save((heads.ndim, out.ndim, out is heads))
        assert shapes == (4, 3, False)

    @torch.no_grad()
    def test_a_view_is_read_anew_on_every_step(self, heads_model):
        """One view a step and nothing else between: each step's is the next call's, not the last view."""
        mlp = heads_model.transformer.h[0].mlp
        with heads_model.generate("hello world", max_new_tokens=3, min_new_tokens=3, do_sample=False) as tracer:
            views = nnsight.save([])
            for step in tracer.iter[:3]:
                views.append(mlp.heads)
        assert [v.shape[2] for v in views[1:]] == [1, 1] and views[0].shape[2] > 1
        assert not torch.equal(views[1], views[2])

    @torch.no_grad()
    def test_transform_with_raw_rebuilds_a_tuple(self):
        """The transform's raw argument: a copied element of a tuple output is
        written back into the tuple, and the copy stays the user's."""
        from transformers.models.gpt2.modeling_gpt2 import GPT2Attention

        model = TransformersModel(
            "gpt2", task="text-generation", dispatch=True, envoys={GPT2Attention: HiddenCopy}
        )
        with model.trace("hello world"):
            base = model.output.logits.save()
        with model.trace("hello world"):
            model.transformer.h[0].attn.hidden[:] = 0
            kept = model.transformer.h[0].attn.hidden.save()
            out = model.transformer.h[0].attn.output.save()
            edited = model.output.logits.save()
        assert not torch.allclose(base, edited)
        assert torch.equal(kept, torch.zeros_like(kept))
        assert isinstance(out, tuple) and torch.equal(out[0], torch.zeros_like(out[0]))


class TestAttnImplementation:
    """The attention implementation travels with every remote request."""

    def _weights(self, model):
        with model.trace(PROMPT):
            weights = model.transformer.h[0].attn.output[1].save()
        return weights

    def test_get_env_carries_the_resolved_implementation(self):
        # Sent even when nothing was asked for: the server's model is shared,
        # and the previous request may have moved it off the default.
        model = TransformersModel("gpt2", task="text-generation")
        assert model.attn_implementation == "sdpa"
        assert model._remoteable_get_env() == {"attn_implementation": "sdpa"}

        model = TransformersModel(
            "gpt2", task="text-generation", attn_implementation="eager"
        )
        assert model._remoteable_get_env() == {"attn_implementation": "eager"}

    @torch.no_grad()
    def test_set_env_switches_the_implementation(self):
        # Server-side: sdpa returns no attention weights, eager does, and a
        # request from a client that loaded the default switches back.
        model = TransformersModel("gpt2", task="text-generation", dispatch=True)
        assert model.attn_implementation == "sdpa"
        assert self._weights(model) is None

        model._remoteable_set_env({"attn_implementation": "eager"})
        assert model.attn_implementation == "eager"
        weights = self._weights(model)
        assert weights.shape[1] == model._module.config.n_head
        assert torch.allclose(weights.sum(-1), torch.ones_like(weights.sum(-1)))

        model._remoteable_set_env({"attn_implementation": "sdpa"})
        assert model.attn_implementation == "sdpa"
        assert self._weights(model) is None

    def test_set_env_from_an_older_client_leaves_it(self, gpt2_meta):
        # No attention key at all is a client that predates it, not a request
        # for the default.
        gpt2_meta._remoteable_set_env({"attn_implementation": "eager"})
        gpt2_meta._remoteable_set_env({})
        assert gpt2_meta.attn_implementation == "eager"
        gpt2_meta._remoteable_set_env({"attn_implementation": "sdpa"})

    def test_same_implementation_is_a_no_op(self, gpt2_meta, monkeypatch):
        calls = []
        monkeypatch.setattr(
            type(gpt2_meta._module), "set_attn_implementation",
            lambda self, name, **kw: calls.append(name),
        )
        gpt2_meta._remoteable_set_env(
            {"attn_implementation": gpt2_meta.attn_implementation}
        )
        assert calls == []

    def test_unknown_implementation_is_refused(self, gpt2_meta):
        with pytest.raises(ValueError, match="bogus"):
            gpt2_meta._remoteable_set_env({"attn_implementation": "bogus"})
        assert gpt2_meta.attn_implementation == "sdpa"

    def test_a_switch_that_does_not_take_is_refused(self, gpt2_meta, monkeypatch):
        # transformers only warns for a model that cannot switch dynamically;
        # the user asked for weights and would silently get none.
        monkeypatch.setattr(
            type(gpt2_meta._module), "set_attn_implementation",
            lambda self, name, **kw: None,
        )
        with pytest.raises(ValueError, match="cannot switch"):
            gpt2_meta._remoteable_set_env({"attn_implementation": "eager"})
