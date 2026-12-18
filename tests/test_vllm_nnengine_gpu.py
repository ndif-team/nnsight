"""nnengine programs on a real vLLM engine (gpt2), against the trace path and against single-request runs.

Needs a GPU and vLLM. Run in the vLLM env, e.g.
``CUDA_VISIBLE_DEVICES=0 python -m pytest -q tests/test_vllm_nnengine_gpu.py``.
"""

from __future__ import annotations

import os

import pytest
import torch

pytest.importorskip("vllm")
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() and os.environ.get("NNSIGHT_TEST_VLLM_GPU") != "1", reason="needs a GPU for vLLM"
)

from nnsight.modeling.vllm.nnengine import prepare_program_request  # noqa: E402
from nnsight.nnengine import (  # noqa: E402
    Factorizability,
    KVEffect,
    ModuleHandle,
    Scalar,
    State,
    Tensor,
    decode,
    prefill,
    prefill_program,
    program,
    save,
    step,
    step_program,
    stop_if,
)

REPO = "openai-community/gpt2"
PROMPT = "The Eiffel Tower is located in the city of"
GREEDY = dict(temperature=0.0, max_tokens=6, ignore_eos=False)


def _engine(**kwargs):
    from nnsight.modeling.vllm import VLLM

    return VLLM(REPO, gpu_memory_utilization=0.12, dispatch=True, dtype="float32", **kwargs)


@pytest.fixture(scope="module")
def gpt2():
    return _engine()


@pytest.fixture(scope="module")
def gpt2_chunked():
    return _engine(enable_chunked_prefill=True, max_num_batched_tokens=64, max_num_seqs=8)


@pytest.fixture(scope="module")
def gpt2_cached():
    return _engine(enable_prefix_caching=True)


@step_program
def steer(model, vec: Tensor[("d",), "float32"], alpha: Scalar["float32"], *, layer: int = 5):
    h = model.transformer.h[layer].output
    model.transformer.h[layer].output = h + alpha * vec


@prefill_program
def lens(model, *, layer: int = 11):
    save("lens", model.transformer.ln_f(model.transformer.h[layer].output[-1]))


@prefill_program
def pool(model, *, layer: int = 6):
    save("mean", model.transformer.h[layer].output.mean(0))


@step_program
def dump(model, ctx):
    save("late", model.transformer.h[3].output, where=ctx.positions >= 3)


@program
class Monitor:
    threshold: Scalar["float32"]
    limit: Scalar["float32"]
    fired = State(shape=(), dtype="float32")

    @decode
    def body(self, model, state):
        peak = model.transformer.h[6].output.amax()
        state["fired"] = state["fired"] + torch.where(peak > self.threshold, 1.0, 0.0)
        stop_if(state["fired"] >= self.limit)


@prefill_program
def add_mean(model, ctx):
    h = model.transformer.h[2].output
    model.transformer.h[2].output = torch.where(ctx.is_last_prompt, h + h.mean(0), h)


@program
class Rescale:
    """A prefill write that reads state, a pooled readout that sets the state, and a decode that reads it."""

    gain = State(shape=(), dtype="float32", init=2.0)

    @prefill
    def warm(self, model, state):
        h = model.transformer.h[2].output
        model.transformer.h[2].output = h * (0.3 * state["gain"] + 0.1)
        pooled = model.transformer.h[6].output
        save("mean", pooled.mean(0))
        state["gain"] = pooled.mean(0).norm()

    @decode
    def watch(self, model, state):
        save("gain", state["gain"])


def _vec(seed: int = 0) -> torch.Tensor:
    return torch.randn(768, generator=torch.Generator().manual_seed(seed)) * 8


def _plain(model, prompt=PROMPT) -> list[int]:
    return list(model.generate(prompt, **GREEDY)[0].outputs[0].token_ids)


def _ids(output) -> list[int]:
    return list(output.outputs[0].token_ids)


def test_steering_is_stateless_pure_write_and_moves_generation(gpt2):
    compiled = steer(layer=5).trace(schema=gpt2.schema(), strict=True)
    assert compiled.contract.prefill_factorizability is Factorizability.STATELESS
    assert compiled.contract.prefill_kv_effect is KVEffect.PURE_WRITE
    zero = gpt2.run_program(PROMPT, steer(layer=5), bindings={"vec": _vec(), "alpha": 0.0}, **GREEDY)
    strong = gpt2.run_program(PROMPT, steer(layer=5), bindings={"vec": _vec(), "alpha": 1.0}, **GREEDY)
    assert _ids(zero[0]) == _plain(gpt2)
    assert _ids(strong[0]) != _plain(gpt2)


def test_register_program_runs_on_plain_generate_and_clears(gpt2):
    baseline = _plain(gpt2)
    bindings = {"vec": _vec(), "alpha": 1.0}
    expected = gpt2.run_program(PROMPT, steer(layer=5), bindings=bindings, **GREEDY)[0]
    registration = gpt2.register_program(steer(layer=5), bindings=bindings)
    try:
        steered = gpt2.generate(PROMPT, **GREEDY)[0]
        assert _ids(steered) == _ids(expected) != baseline
        assert steered.saves == {} and steered.exports == {} and not steered.stopped
    finally:
        registration.clear()
    assert _plain(gpt2) == baseline


def test_logit_lens_and_mean_pool_match_the_trace_path(gpt2):
    import nnsight

    out = gpt2.run_program(PROMPT, lens(layer=11), max_tokens=1, temperature=0.0)[0]
    pooled = gpt2.run_program(PROMPT, pool(layer=6), max_tokens=1, temperature=0.0)[0]
    with gpt2.trace(PROMPT, max_tokens=1, temperature=0.0):
        mean = nnsight.save(gpt2.transformer.h[6].output.mean(0))  # h[6] runs before ln_f
        last = nnsight.save(gpt2.transformer.ln_f.output[-1].clone())
    torch.testing.assert_close(out.saves["lens"][0].float().cpu(), last.float().cpu(), rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(pooled.saves["mean"][0].float().cpu(), mean.float().cpu(), rtol=1e-3, atol=1e-3)


def test_monitor_state_and_stop_if_end_generation(gpt2):
    outs = gpt2.run_program(
        [PROMPT, PROMPT], Monitor(), bindings=[{"threshold": -1e9, "limit": 2.0}, {"threshold": 1e9, "limit": 1.0}], **GREEDY
    )
    # The first fires every decode step: its second decode step ends it with the end-of-sequence id.
    assert outs[0].stopped and len(_ids(outs[0])) == 3 and _ids(outs[0])[-1] == gpt2.tokenizer.eos_token_id
    assert not outs[1].stopped and _ids(outs[1]) == _plain(gpt2)


def test_conditional_dump_keeps_flagged_rows(gpt2):
    import nnsight

    out = gpt2.run_program(PROMPT, dump, max_tokens=2, temperature=0.0)[0]
    with gpt2.trace(PROMPT, max_tokens=1, temperature=0.0):
        h = nnsight.save(gpt2.transformer.h[3].output.clone())
    late = out.saves["late"]
    assert len(late) == 2  # the prefill step's rows from position 3, then the one decode step's row
    torch.testing.assert_close(late[0].float().cpu(), h[3:].float().cpu(), rtol=1e-3, atol=1e-3)


def test_mixed_batch_matches_each_request_alone(gpt2):
    from vllm import SamplingParams

    schema = gpt2.schema()
    programs = [
        (steer(layer=5).trace(schema=schema, strict=True), {"vec": _vec(1), "alpha": 1.0}),
        None,  # an untraced request between them
        (pool(layer=6).trace(schema=schema, strict=True), {}),
        (steer(layer=5).trace(schema=schema, strict=True), {"vec": _vec(2), "alpha": 0.5}),
    ]
    prompts = [PROMPT, "Madison Square Garden is in", "The capital of Japan is", PROMPT + " Paris, and"]
    params = SamplingParams(**GREEDY)
    requests = [
        (prompt, params) if spec is None else prepare_program_request(prompt, params, compiled=spec[0], bindings=spec[1], request_id="")
        for prompt, spec in zip(prompts, programs)
    ]
    together = gpt2.vllm_entrypoint.generate([p for p, _ in requests], sampling_params=[q for _, q in requests])
    for index, (prompt, spec) in enumerate(zip(prompts, programs)):
        if spec is None:
            assert _ids(together[index]) == _plain(gpt2, prompt)
            continue
        alone = gpt2.vllm_entrypoint.generate([requests[index][0]], sampling_params=[requests[index][1]])[0]
        assert _ids(together[index]) == _ids(alone)
        for name, values in alone.nnengine["saves"].items():
            for a, b in zip(together[index].nnengine["saves"][name], values, strict=True):
                torch.testing.assert_close(a, b, rtol=1e-3, atol=1e-3)


def test_chunked_prefill_matches_whole_prompt(gpt2, gpt2_chunked):
    prompt = " ".join(["word"] * 150)  # past the 64-token step budget
    for program_, bindings in ((pool(layer=6), {}), (steer(layer=5), {"vec": _vec(3), "alpha": 1.0})):
        whole = gpt2.run_program(prompt, program_, bindings=bindings, **GREEDY)[0]
        chunked = gpt2_chunked.run_program(prompt, program_, bindings=bindings, **GREEDY)[0]
        assert _ids(chunked) == _ids(whole)
        for name in whole.saves:
            torch.testing.assert_close(chunked.saves[name][0].cpu(), whole.saves[name][0].cpu(), rtol=1e-3, atol=1e-3)


def test_holistic_prefill_split_by_chunking_is_refused(gpt2_chunked):
    @prefill_program
    def first(model):
        save("first", model.transformer.h[0].output[0])

    with pytest.raises(RuntimeError, match="chunked prefill"):
        gpt2_chunked.run_program(" ".join(["word"] * 150), first, **GREEDY)


def test_prefix_cache_shares_pure_writes_and_never_opaque_ones(gpt2_cached):
    model = gpt2_cached
    prompt = " ".join(["cache"] * 80)
    plain = _plain(model, prompt)
    bindings = {"vec": _vec(4), "alpha": 1.0}
    first = model.run_program(prompt, steer(layer=5), bindings=bindings, **GREEDY)[0]
    second = model.run_program(prompt, steer(layer=5), bindings=bindings, **GREEDY)[0]
    # Same program and bindings: the second reuses the first's steered blocks and generates the same.
    assert second.num_cached_tokens > 0 and _ids(second) == _ids(first)
    opaque = [model.run_program(prompt, add_mean, **GREEDY)[0] for _ in range(2)]
    assert all(out.num_cached_tokens == 0 for out in opaque) and _ids(opaque[0]) == _ids(opaque[1])
    # Neither program's blocks reach an untraced request with the same prompt.
    assert _plain(model, prompt) == plain


def _assert_same_run(got, want):
    assert _ids(got) == _ids(want)
    assert got.saves.keys() == want.saves.keys()
    for name, values in want.saves.items():
        for a, b in zip(got.saves[name], values, strict=True):
            torch.testing.assert_close(a.float().cpu(), b.float().cpu(), rtol=1e-3, atol=1e-3)


def test_prefix_cache_resumes_streaming_and_stateful_across_agentic_turns(gpt2, gpt2_cached):
    from vllm import SamplingParams

    model = gpt2_cached
    generator = torch.Generator().manual_seed(11)
    turn1 = torch.randint(100, 50000, (80,), generator=generator).tolist()
    turn2 = turn1 + torch.randint(100, 50000, (20,), generator=generator).tolist()  # the next turn extends the first
    for program_ in (pool(layer=6), Rescale()):
        model.clear_checkpoints()
        cold = gpt2.run_program(turn2, program_, **GREEDY)[0]  # no prefix cache on this engine
        model.run_program(turn1, program_, **GREEDY)
        warm = model.run_program(turn2, program_, **GREEDY)[0]
        # Turn 1's five full blocks are reused; its checkpoint at token 80 carries the pooled statistics and the state.
        assert warm.num_cached_tokens == 80
        _assert_same_run(warm, cold)
        # With the checkpoints gone, the client sees no checkpoint and the request recomputes from token 0.
        model.clear_checkpoints()
        again = model.run_program(turn2, program_, **GREEDY)[0]
        assert again.num_cached_tokens == 0
        _assert_same_run(again, cold)
        # A request sent as though a checkpoint existed, when none does, fails closed instead of skipping tokens.
        model.clear_checkpoints()
        compiled = program_.trace(schema=model.schema(), strict=True)
        prompt, params = prepare_program_request(
            {"prompt_token_ids": turn2}, SamplingParams(**GREEDY), compiled=compiled, bindings={}, request_id="", has_checkpoint=True
        )
        raced = model.vllm_entrypoint.generate([prompt], sampling_params=[params])[0]
        assert raced.nnsight_error["type_name"] == "CheckpointEvictedError"
    # An untraced request cached turn 2's blocks past the program's checkpoint at 80: the hit lands at 96,
    # where no checkpoint is, the request fails closed, and run_program recomputes it from token 0.
    model.clear_checkpoints()
    model.vllm_entrypoint.generate([{"prompt_token_ids": turn2}], sampling_params=[SamplingParams(**GREEDY)])
    model.run_program(turn1, pool(layer=6), **GREEDY)
    retried = model.run_program(turn2, pool(layer=6), **GREEDY)[0]
    assert retried.num_cached_tokens == 0
    _assert_same_run(retried, gpt2.run_program(turn2, pool(layer=6), **GREEDY)[0])


@step_program
def sae_steer(model, sae: ModuleHandle["tokenwise"], *, layer: int = 5):
    h = model.transformer.h[layer].output
    features = sae(h)
    save("features", features)
    model.transformer.h[layer].output = h + features


def test_attached_module_handle_sae_on_gpu(gpt2):
    import nnsight

    torch.manual_seed(0)
    sae = torch.nn.Sequential(torch.nn.Linear(768, 64), torch.nn.ReLU(), torch.nn.Linear(64, 768))
    gpt2.attach("mini_sae", sae, rows="token")
    gpt2.attach("unstated_sae", torch.nn.Linear(768, 768), rows=None)
    try:
        out = gpt2.run_program(PROMPT, sae_steer(layer=5), bindings={"sae": "mini_sae"}, max_tokens=1, temperature=0.0)[0]
        with gpt2.trace(PROMPT, max_tokens=1, temperature=0.0):
            h = gpt2.transformer.h[5].output
            features = gpt2.mini_sae(h)
            gpt2.transformer.h[5].output = h + features
            features = nnsight.save(features.clone())
            token = nnsight.save(gpt2.samples.clone())
        assert torch.equal(out.saves["features"][0].cpu(), features.cpu())
        assert _ids(out) == token.view(-1).tolist()
        # Every decode step saves its one row after the prefill's rows.
        steps = gpt2.run_program(PROMPT, sae_steer(layer=5), bindings={"sae": "mini_sae"}, **GREEDY)[0]
        assert [tuple(f.shape) for f in steps.saves["features"][1:]] == [(1, 768)] * (len(_ids(steps)) - 1)
        # A module attached with no rows stated cannot serve ModuleHandle["tokenwise"]: the request fails at admission.
        with pytest.raises(RuntimeError, match="rows='token'"):
            gpt2.run_program(PROMPT, sae_steer(layer=5), bindings={"sae": "unstated_sae"}, **GREEDY)
    finally:
        gpt2.detach("mini_sae")
        gpt2.detach("unstated_sae")
