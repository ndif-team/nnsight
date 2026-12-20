"""Programs on GPT-2: host module calls, padding invariance, decode, aliases, and the pickle-free remote routes."""

import json
import os
import pickle
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pytest
import torch

from nnsight.intervention.backends.remote import RemoteBackend
from nnsight.modeling.huggingface import _ID_CACHE
from nnsight.program.codec import PROGRAM_PAYLOAD_MAGIC
from nnsight.program.dsl import (
    ModuleHandle,
    State,
    Tensor,
    backward,
    backward_root,
    keep_for_backward,
    prefill,
    prefill_program,
    program,
    save,
    step,
    step_program,
    stop_if,
)
from nnsight.program.hf_executor import execute_program_payload
from nnsight.schema.response import ResponseModel, Status

SHORT = "Hi"
LONG = "The quick brown fox jumps over the lazy dog in Paris"


class LocalSAE(torch.nn.Module):
    """Defined only in this test file, which the simulated server cannot import."""

    def __init__(self, d: int = 768, features: int = 32) -> None:
        super().__init__()
        torch.manual_seed(1)
        self.W_enc = torch.nn.Parameter(torch.randn(d, features) / d**0.5)
        self.b_enc = torch.nn.Parameter(torch.zeros(features))
        self.W_dec = torch.nn.Parameter(torch.randn(features, d) / features**0.5)

    def forward(self, x):
        return torch.relu(x @ self.W_enc + self.b_enc) @ self.W_dec


@step_program
def logit_lens(model, *, layer: int = 0):
    h = model.transformer.h[layer].output
    save("h", h)
    save("lens", model.lm_head(model.transformer.ln_f(h))[-1])


@program
class Probe:
    vec: Tensor[("d_model",), "float32"]
    count = State(shape=(), dtype="int64", init=0)

    @step
    def body(self, model, ctx, state):
        h = model.transformer.h[2].output
        save("mean", h.mean(0))
        save("last", h[-1])
        save("positions", ctx.positions)
        save("prompt_len", ctx.prompt_len)
        model.transformer.h[2].output = h + self.vec
        save("logits", model.logits)
        state["count"] = state["count"] + 1
        stop_if(state["count"] >= 3)


@prefill_program
def encode(model, sae: ModuleHandle["tokenwise"]):
    h = model.transformer.h[4].output
    save("recon", sae(h))
    save("logits", model.logits)


def _assert_outputs_close(left, right):
    assert left.tokens == right.tokens and left.stopped == right.stopped
    assert left.saves.keys() == right.saves.keys()
    for name in left.saves:
        assert len(left.saves[name]) == len(right.saves[name])
        for a, b in zip(left.saves[name], right.saves[name]):
            torch.testing.assert_close(a.cpu(), b.cpu(), atol=2e-4, rtol=2e-4)


class TestHostModules:
    def test_logit_lens_uses_the_models_own_head(self, gpt2):
        out = gpt2.run_program(logit_lens, "The Eiffel Tower is in", params={"layer": 6})
        with torch.no_grad():
            expected = gpt2._module.lm_head(gpt2._module.transformer.ln_f(out.saves["h"][0]))[-1]
        torch.testing.assert_close(out.saves["lens"][0], expected)
        assert {"lm_head", "transformer.ln_f"} <= gpt2.schema().tokenwise_modules

    def test_final_layer_lens_matches_the_models_logits(self, gpt2):
        @step_program
        def last(model):
            h = model.transformer.h[11].output
            save("lens", model.lm_head(model.transformer.ln_f(h))[-1])
            save("logits", model.logits)

        out = gpt2.run_program(last, "The Eiffel Tower is in")
        torch.testing.assert_close(out.saves["lens"][0], out.saves["logits"][0], atol=1e-4, rtol=1e-4)


class TestPadding:
    def test_short_prompt_reads_the_same_alone_and_batched(self, gpt2):
        vec = torch.randn(768) * 0.5
        alone = gpt2.run_program(Probe, SHORT, vec=vec, max_new_tokens=4)
        batched = gpt2.run_program(Probe, SHORT, LONG, vec=vec, max_new_tokens=4)
        _assert_outputs_close(alone, batched[0])
        length = len(gpt2.tokenizer(SHORT).input_ids)
        assert alone.saves["positions"][0].tolist() == list(range(length))
        assert [int(p) for p in alone.saves["positions"][1:]] == [length, length + 1]
        assert int(alone.saves["prompt_len"][0]) == length
        assert len(alone.tokens) == 3 and alone.stopped

    def test_long_prompt_reads_the_same_alone_and_batched(self, gpt2):
        vec = torch.zeros(768)
        alone = gpt2.run_program(Probe, LONG, vec=vec, max_new_tokens=4)
        batched = gpt2.run_program(Probe, [SHORT, LONG], vec=vec, max_new_tokens=4)
        _assert_outputs_close(alone, batched[1])

    def test_steering_changes_the_next_token_logits(self, gpt2):
        # A constant shift is cancelled by the next LayerNorm's mean subtraction; a ramp is not.
        plain = gpt2.run_program(Probe, SHORT, vec=torch.zeros(768))
        steered = gpt2.run_program(Probe, SHORT, vec=torch.linspace(-3.0, 3.0, 768))
        assert not torch.allclose(plain.saves["logits"][0], steered.saves["logits"][0])

    def test_token_ids_and_text_run_the_same(self, gpt2):
        ids = gpt2.tokenizer(SHORT).input_ids
        vec = torch.zeros(768)
        _assert_outputs_close(gpt2.run_program(Probe, SHORT, vec=vec), gpt2.run_program(Probe, ids, vec=vec))


class TestBackward:
    def test_batched_vjp_gradients_index_their_component_axis(self, gpt2):
        @program
        class Components:
            @prefill
            def forward(self, model):
                keep_for_backward("h", model.transformer.h[0].output)
                backward_root("root", model.logits[:2])

            @backward(mode="batched_vjp")
            def grad(self, grads):
                save("all", grads["h"])
                save("first", grads["h"][:, 0, :])

        out = gpt2.run_program(Components, SHORT)
        length = len(gpt2.tokenizer(SHORT).input_ids)
        assert out.saves["all"][0].shape == (length, 2, 768)
        torch.testing.assert_close(out.saves["first"][0], out.saves["all"][0][:, 0, :])

    def test_linearized_dx_of_a_left_padded_prompt_matches_it_alone(self, gpt2):
        @program
        class Linear:
            @prefill
            def forward(self, model):
                keep_for_backward("h", model.transformer.h[1].output)
                backward_root("root", model.logits[7])

            @backward(mode="linearized_dx")
            def grad(self, grads):
                save("h", grads["h"])

        alone = gpt2.run_program(Linear, SHORT)
        batched = gpt2.run_program(Linear, SHORT, LONG)
        assert gpt2.tokenizer.padding_side == "left"
        assert torch.isfinite(batched[0].saves["h"][0]).all()
        torch.testing.assert_close(alone.saves["h"][0], batched[0].saves["h"][0], atol=1e-4, rtol=1e-4)


class TestSchema:
    def test_meta_and_dispatched_models_share_a_schema(self, gpt2):
        from nnsight import TransformersModel

        meta = TransformersModel("openai-community/gpt2", task="text-generation")
        assert meta.schema() == gpt2.schema()
        assert gpt2.schema().site_shapes["transformer.h.0.output"] == (768,)
        assert gpt2.schema().dims["d_model"] == 768 and gpt2.schema().dims["vocab_size"] == 50257

    def test_an_aliased_path_records_its_canonical_site(self, gpt2):
        from nnsight import TransformersModel

        renamed = TransformersModel(
            "openai-community/gpt2", task="text-generation", rename={"transformer.h": "layers"}, dispatch=True
        )

        @step_program
        def aliased(model):
            save("h", model.layers[3].output[-1])

        @step_program
        def canonical(model):
            save("h", model.transformer.h[3].output[-1])

        torch.testing.assert_close(
            renamed.run_program(aliased, SHORT).saves["h"][0], gpt2.run_program(canonical, SHORT).saves["h"][0]
        )


class TestRemote:
    def test_local_simulation_matches_a_local_run_without_pickle(self, gpt2, monkeypatch):
        sae = LocalSAE()
        here = gpt2.run_program(encode, [SHORT, LONG], sae=sae)

        def refuse(*args, **kwargs):
            raise AssertionError("unpickling during a program run")

        monkeypatch.setattr(pickle, "loads", refuse)
        monkeypatch.setattr(torch, "load", refuse)
        simulated = gpt2.run_program(encode, [SHORT, LONG], sae=sae, remote="local")
        for left, right in zip(here, simulated):
            _assert_outputs_close(left, right)
        assert __name__ in sys.modules  # restored after the simulated server hid it

    def test_remote_backend_posts_a_program_ir_request(self, gpt2, monkeypatch):
        # The model key is resolved from this cache instead of the Hub, which is offline here.
        monkeypatch.setitem(_ID_CACHE, "openai-community/gpt2", "openai-community/gpt2")
        sent, frames = [], {}

        class Connection:
            def __init__(self):
                self.messages = [json.dumps({"session_id": "s"})]

            def recv(self):
                return self.messages.pop(0)

            def settimeout(self, seconds):  # the status display wakes the loop to animate
                pass

            def close(self):
                pass

        connection = Connection()

        def post(self, request, blob):
            sent.append((request, blob))
            frames["url"] = execute_program_payload(gpt2, blob, compress=request.compress)
            done = ResponseModel(id="job", status=Status.COMPLETED, data="url")
            connection.messages.append(done.model_dump_json())
            return ResponseModel(id="job", status=Status.RECEIVED)

        monkeypatch.setattr("websocket.create_connection", lambda *args, **kwargs: connection)
        monkeypatch.setattr(RemoteBackend, "_post", post)
        monkeypatch.setattr(RemoteBackend, "download_result", lambda self, url: self.finalize(frames[url]))

        remote = gpt2.run_program(logit_lens, SHORT, params={"layer": 3}, remote="http://ndif.test")
        request, blob = sent[0]
        assert request.format == "program_ir"
        if not request.compress:
            assert blob.startswith(PROGRAM_PAYLOAD_MAGIC)
        _assert_outputs_close(remote, gpt2.run_program(logit_lens, SHORT, params={"layer": 3}))
