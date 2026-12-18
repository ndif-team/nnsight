"""The batched executor on a real PyTorch model, against hand-written single-request references."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from _nnengine_tiny import (
    VOCAB,
    WIDTH,
    LogitLens,
    Monitor,
    Steer,
    TinySAE,
    attribution,
    prompts,
    single_layout,
    tiny_model,
)
from nnsight.nnengine import (
    BatchLayout,
    ContinuationState,
    ModuleHandle,
    Scalar,
    State,
    StepExecutor,
    Tensor,
    TokenTensor,
    decode,
    decode_program,
    deserialize_continuation,
    export,
    is_linearized_backward,
    linearized_mode,
    prefill,
    program,
    run_program_on_model,
    save,
    serialize_continuation,
    step,
    step_program,
    stop_if,
    trace_program,
    validate_request_bindings,
)
from test_nnengine_part1 import SHAPED as SIZED
from test_nnengine_part1 import KernelReader, ReadsHiddenUnitsPastWidth

pytestmark = pytest.mark.filterwarnings("ignore:index_reduce")


def reference_generate(model, prompt: torch.Tensor, *, edits: dict, new_tokens: int) -> tuple[list[int], torch.Tensor]:
    """Greedy generation for one request with plain forward hooks ``edits[layer](output, is_decode)``."""
    kv: dict = {}
    phase = {"decode": False}
    hooks = [
        model.decoder_blocks[layer].register_forward_hook(lambda _m, _a, out, fn=fn: fn(out, phase["decode"]))
        for layer, fn in edits.items()
    ]
    try:
        with torch.no_grad():
            logits = model(prompt, single_layout(len(prompt)), kv)
            first_logits = logits[-1]
            tokens = [int(logits[-1].argmax())]
            phase["decode"] = True
            for offset in range(new_tokens):
                layout = single_layout(1, start=len(prompt) + offset, prompt=len(prompt), decode=True)
                tokens.append(int(model(torch.tensor([tokens[-1]]), layout, kv)[-1].argmax()))
    finally:
        for hook in hooks:
            hook.remove()
    return tokens, first_logits


def test_steering_with_per_request_bindings_matches_hooks():
    model, ir = tiny_model(), trace_program(Steer(layer=1))
    batch = prompts(5, 8, 3)
    generator = torch.Generator().manual_seed(7)
    bindings = {req: {"vec": torch.randn(WIDTH, generator=generator, dtype=torch.float64), "alpha": 2.0 + i} for i, req in enumerate(batch)}
    out = run_program_on_model(model, ir, prompts=batch, bindings=bindings, max_new_tokens=4)
    for req, prompt in batch.items():
        vec, alpha = bindings[req]["vec"], bindings[req]["alpha"]
        expected, _ = reference_generate(model, prompt, edits={1: lambda h, _d: h + alpha * vec}, new_tokens=4)
        assert out[req].tokens == expected
    assert any(out[req].tokens != reference_generate(model, p, edits={}, new_tokens=4)[0] for req, p in batch.items())


def test_one_batched_step_returns_the_steered_logits():
    model, ir = tiny_model(), trace_program(Steer(layer=0))
    batch = prompts(4, 6)
    vec = torch.linspace(-1, 1, WIDTH, dtype=torch.float64)
    bindings = {req: {"vec": vec * (i + 1), "alpha": 1.5} for i, req in enumerate(batch)}
    ids = torch.cat(list(batch.values()))
    layout = BatchLayout(req_ids=tuple(batch), spans=((0, 4), (4, 10)), prompt_lengths=(4, 6), chunk_starts=(0, 0))
    result = StepExecutor(model, ir).step(input_ids=ids, layout=layout, bindings=bindings, kv={})
    for g, (req, prompt) in enumerate(batch.items()):
        steer = bindings[req]["vec"] * 1.5
        _, logits = reference_generate(model, prompt, edits={0: lambda h, _d: h + steer}, new_tokens=0)
        assert torch.allclose(result.logits[g], logits, atol=1e-10)


def test_logit_lens_matches_the_captured_hidden_state():
    model, ir = tiny_model(), trace_program(LogitLens(layer=1))
    batch = prompts(5, 9)
    out = run_program_on_model(model, ir, prompts=batch)
    for req, prompt in batch.items():
        captured = {}
        hook = model.decoder_blocks[1].register_forward_hook(lambda _m, _a, h: captured.setdefault("h", h))
        with torch.no_grad():
            model(prompt, single_layout(len(prompt)), {})
        hook.remove()
        expected = model.output_projection(model.final_norm(captured["h"][-1])).log_softmax(-1)
        assert torch.allclose(out[req].saves["lens"][0], expected, atol=1e-10)


def _monitor_reference(model, sae, prompt, threshold, new_tokens):
    carried = {"fired": torch.tensor(0.0, dtype=torch.float64)}
    saves = {"fired": [], "peak": []}

    def edit(h, is_decode):
        features = sae(h)
        if not is_decode:
            carried["peak"] = features.amax()
            return h
        carried["fired"] = carried["fired"] + (features.amax(-1) > threshold).double().sum()
        carried["peak"] = torch.maximum(carried["peak"], features.amax())
        saves["fired"].append(carried["fired"])
        saves["peak"].append(carried["peak"])
        return h * (0.5 if carried["fired"] > 1 else 1.0)

    tokens, _ = reference_generate(model, prompt, edits={1: edit}, new_tokens=new_tokens)
    return tokens, saves


def test_stateful_monitor_carries_state_from_prefill_through_decode():
    model, sae, ir = tiny_model(), TinySAE(), trace_program(Monitor(layer=1))
    batch = prompts(4, 7, 5)
    thresholds = {"req0": 0.9, "req1": 1.4, "req2": 5.0}
    bindings = {req: {"sae": sae, "threshold": thresholds[req]} for req in batch}
    out = run_program_on_model(model, ir, prompts=batch, bindings=bindings, max_new_tokens=5)
    for req, prompt in batch.items():
        tokens, saves = _monitor_reference(model, sae, prompt, thresholds[req], 5)
        assert out[req].tokens == tokens
        for name in ("fired", "peak"):
            assert torch.allclose(torch.stack(out[req].saves[name]), torch.stack(saves[name]), atol=1e-10), (req, name)
    assert [float(out[req].saves["fired"][-1]) for req in batch] != [0.0] * 3


def _grads_reference(model, prompt, target, layer):
    captured = {}
    hooks = [model.decoder_blocks[i].register_forward_hook(lambda _m, _a, h, i=i: captured.setdefault(i, h)) for i in (layer, layer + 1)]
    logits = model(prompt, single_layout(len(prompt)), {})
    for hook in hooks:
        hook.remove()
    return logits[-1].log_softmax(-1), captured[layer], captured[layer + 1]


@pytest.mark.parametrize("cut", [False, True])
def test_standard_dx_matches_autograd_and_a_grad_write_flows_back(cut):
    model, ir = tiny_model(), trace_program(attribution("standard_dx")(layer=0, cut=cut))
    batch = prompts(5, 8, 3)
    targets = {req: F.one_hot(torch.tensor(7 * i + 2), VOCAB).double() for i, req in enumerate(batch)}
    out = run_program_on_model(model, ir, prompts=batch, bindings={req: {"target": t} for req, t in targets.items()})
    for req, prompt in batch.items():
        logp, h, h_next = _grads_reference(model, prompt, targets[req], 0)
        g, g_next = torch.autograd.grad((logp * targets[req]).sum(), [h, h_next])
        assert g.abs().sum() > 0
        saves = out[req].saves
        assert torch.allclose(saves["g_next"][0], g_next, atol=1e-10)
        assert torch.allclose(saves["g"][0], torch.zeros_like(g) if cut else g, atol=1e-10)


def test_batched_vjp_returns_one_gradient_per_root_component():
    model, ir = tiny_model(), trace_program(attribution("batched_vjp")(layer=1, cut=False))
    batch = prompts(6, 4)
    out = run_program_on_model(model, ir, prompts=batch, bindings={req: {"target": torch.zeros(VOCAB, dtype=torch.float64)} for req in batch})
    for req, prompt in batch.items():
        logp, h, _ = _grads_reference(model, prompt, None, 1)
        top = logp.topk(2).values
        expected = torch.stack([torch.autograd.grad(top[k], h, retain_graph=True)[0] for k in range(2)], 1)
        assert out[req].saves["g"][0].shape == (len(prompt), 2, WIDTH)
        assert torch.allclose(out[req].saves["g"][0], expected, atol=1e-10)


def test_linearized_dx_is_the_gradient_with_attention_and_norm_scales_frozen():
    model, ir = tiny_model(), trace_program(attribution("linearized_dx")(layer=0, cut=False))
    batch = prompts(7, 5)
    targets = {req: F.one_hot(torch.tensor(11 + i), VOCAB).double() for i, req in enumerate(batch)}
    out = run_program_on_model(model, ir, prompts=batch, bindings={req: {"target": t} for req, t in targets.items()})
    assert not is_linearized_backward()
    for req, prompt in batch.items():
        with linearized_mode():
            logp, h, h_next = _grads_reference(model, prompt, targets[req], 0)
        frozen, frozen_next = torch.autograd.grad((logp * targets[req]).sum(), [h, h_next])
        logp, h, _ = _grads_reference(model, prompt, targets[req], 0)
        (full,) = torch.autograd.grad((logp * targets[req]).sum(), [h])
        saved = out[req].saves["g"][0]
        assert torch.allclose(saved, frozen, atol=1e-10)
        assert torch.allclose(out[req].saves["g_next"][0], frozen_next, atol=1e-10)
        assert not torch.allclose(saved, full, atol=1e-6)  # the stop-gradients changed the result
        assert not torch.allclose(saved, full * h.detach(), atol=1e-6)


def test_kernel_probabilities_match_each_request_alone():
    model, ir = tiny_model(), trace_program(KernelReader())
    batch = prompts(4, 9, 6)
    out = run_program_on_model(model, ir, prompts=batch, chunk_size=3, max_new_tokens=2)
    for req, prompt in batch.items():
        alone = run_program_on_model(model, ir, prompts={req: prompt}, max_new_tokens=2)[req].saves["probs"]
        for batched, single in zip(out[req].saves["probs"], alone, strict=True):
            width = single.shape[-1]
            assert batched.shape[1] == 2 and torch.allclose(batched[..., :width], single, atol=1e-10)
            assert torch.all(batched[..., width:] == 0)
        assert torch.allclose(out[req].saves["probs"][0].sum(-1), torch.ones(len(prompt), 2, dtype=torch.float64))


@program
class PerRequestProjections:
    weight: Tensor[("d", "k"), "float64"]
    rows: Tensor[("k", "d"), "float64"]
    bias: Tensor[("k",), "float64"]
    direction: Tensor[("d",), "float64"]

    @prefill
    def body(self, model):
        h = model.decoder_blocks[2].output
        save("matmul", h @ self.weight)
        save("linear", F.linear(h, self.rows, self.bias))
        save("einsum", torch.einsum("td,dk->tk", h, self.weight))
        save("dot", h @ self.direction)
        save("cosine", F.cosine_similarity(h, self.direction, dim=-1))


def test_per_request_weights_apply_to_their_own_rows():
    model, ir = tiny_model(), trace_program(PerRequestProjections())
    batch = prompts(5, 3, 6)
    generator = torch.Generator().manual_seed(2)
    bindings = {
        req: {
            "weight": torch.randn(WIDTH, 3, generator=generator, dtype=torch.float64),
            "rows": torch.randn(3, WIDTH, generator=generator, dtype=torch.float64),
            "bias": torch.randn(3, generator=generator, dtype=torch.float64),
            "direction": torch.randn(WIDTH, generator=generator, dtype=torch.float64),
        }
        for req in batch
    }
    out = run_program_on_model(model, ir, prompts=batch, bindings=bindings)
    for req, prompt in batch.items():
        captured = {}
        hook = model.decoder_blocks[2].register_forward_hook(lambda _m, _a, h: captured.setdefault("h", h))
        with torch.no_grad():
            model(prompt, single_layout(len(prompt)), {})
        hook.remove()
        h, b = captured["h"], bindings[req]
        expected = {
            "matmul": h @ b["weight"], "linear": F.linear(h, b["rows"], b["bias"]), "einsum": h @ b["weight"],
            "dot": h @ b["direction"], "cosine": F.cosine_similarity(h, b["direction"], dim=-1),
        }
        for name, value in expected.items():
            assert torch.allclose(out[req].saves[name][0], value, atol=1e-10), (req, name)


class Centering(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x - x.mean(0)


@program
class SpanCentering:
    probe: ModuleHandle["span"]

    @prefill
    def body(self, model):
        save("centered", self.probe(model.decoder_blocks[0].output))


def test_span_module_sees_each_request_alone():
    model, ir, probe = tiny_model(), trace_program(SpanCentering()), Centering()
    batch = prompts(3, 7)
    out = run_program_on_model(model, ir, prompts=batch, bindings={req: {"probe": probe} for req in batch})
    for req, prompt in batch.items():
        alone = run_program_on_model(model, ir, prompts={req: prompt}, bindings={req: {"probe": probe}})[req]
        assert torch.allclose(out[req].saves["centered"][0], alone.saves["centered"][0], atol=1e-12)
        assert torch.allclose(out[req].saves["centered"][0].mean(0), torch.zeros(WIDTH, dtype=torch.float64), atol=1e-12)


@program
class BanAndForce:
    banned: Tensor[("vocab",), "float64"]

    @step
    def body(self, model, ctx):
        model.logits = model.logits - 1e9 * self.banned
        save("argmax", model.logits.argmax(-1))
        save("step", ctx.decode_step)


def test_logits_writes_steer_sampling_per_request():
    model, ir = tiny_model(), trace_program(BanAndForce())
    batch = prompts(4, 6)
    free = run_program_on_model(model, ir, prompts=batch, bindings={req: {"banned": torch.zeros(VOCAB, dtype=torch.float64)} for req in batch}, max_new_tokens=3)
    banned = {req: F.one_hot(torch.tensor(free[req].tokens[0]), VOCAB).double() for req in batch}
    out = run_program_on_model(model, ir, prompts=batch, bindings={req: {"banned": banned[req]} for req in batch}, max_new_tokens=3)
    for req in batch:
        assert free[req].tokens[0] not in out[req].tokens
        # decode_step is positions - prompt_len: -L..-1 over the prompt rows, then 0, 1, 2.
        steps = out[req].saves["step"]
        assert steps[0].tolist() == list(range(-len(batch[req]), 0)) and [int(s) for s in steps[1:]] == [0, 1, 2]
        assert [int(s) for s in out[req].saves["argmax"]] == out[req].tokens


@program
class SoftmaxOverPositions:
    @prefill
    def body(self, model, ctx):
        save("weights", ctx.positions.double().softmax(-1))


@program
class StackAcrossTokens:
    @prefill
    def body(self, model):
        h = model.decoder_blocks[0].output
        save("y", torch.stack([h, 2 * h], dim=-3).sum(1))


@program
class TransposeLastTwo:
    @prefill
    def body(self, model):
        save("y", model.decoder_blocks[0].output.transpose(-1, -2))


@program
class SumOverNegativeTuple:
    @prefill
    def body(self, model):
        save("y", model.decoder_blocks[0].output.sum((-2,)))


@program
class CosineNegativeDimOnSecondOperand:
    direction: Tensor[("d",), "float64"]

    @prefill
    def body(self, model):
        save("y", F.cosine_similarity(self.direction, model.decoder_blocks[0].output, dim=-2))


@program
class KeywordSoftmaxNegativeDim:
    @prefill
    def body(self, model):
        save("y", torch.softmax(input=model.decoder_blocks[0].output, dim=-2))


# Prompts of 10 and 14 tokens give 24 rows, the model's width, so a token-axis
# op keeps the row count and only the dim check can refuse it.
@pytest.mark.parametrize(
    "bound",
    [SoftmaxOverPositions(), StackAcrossTokens(), TransposeLastTwo(), SumOverNegativeTuple(), CosineNegativeDimOnSecondOperand(), KeywordSoftmaxNegativeDim()],
)
def test_a_dim_that_resolves_to_the_token_axis_is_refused_at_run_time(bound):
    model, ir = tiny_model(), trace_program(bound)
    bindings = {req: {"direction": torch.ones(WIDTH, dtype=torch.float64)} for req in ("req0", "req1")}
    with pytest.raises(RuntimeError, match="token rows"):
        run_program_on_model(model, ir, prompts=prompts(10, 14), bindings=bindings)


@program
class ProductOfTokenScalars:
    weight: Tensor[("d", "k"), "float64"]

    @prefill
    def body(self, model):
        flat = model.decoder_blocks[0].output.sum(-1)  # one number per token: [T]
        if self.form == "const":
            save("y", flat @ torch.ones(WIDTH, WIDTH, dtype=torch.float64))
        elif self.form == "request":
            save("y", flat @ self.weight)
        else:
            save("y", torch.outer(flat, torch.ones(3, dtype=torch.float64)))


@pytest.mark.parametrize("form", ["const", "request", "outer"])
def test_a_product_of_one_number_per_token_is_refused(form):
    # 24 rows: [T] @ [24, 24] contracts the token axis of both requests and still returns 24 numbers.
    model, ir = tiny_model(), trace_program(ProductOfTokenScalars(form=form))
    bindings = {req: {"weight": torch.ones(WIDTH, 3, dtype=torch.float64)} for req in ("req0", "req1")}
    with pytest.raises(RuntimeError, match="rank >= 1"):
        run_program_on_model(model, ir, prompts=prompts(10, 14), bindings=bindings)


@program
class PerRequestDotWithBias:
    direction: Tensor[("d",), "float64"]
    offset: Tensor[(), "float64"]

    @prefill
    def body(self, model):
        save("y", F.linear(model.decoder_blocks[1].output, self.direction, self.offset))


def test_a_per_request_bias_aligns_to_the_product_rank():
    model, ir = tiny_model(), trace_program(PerRequestDotWithBias())
    batch = prompts(4, 7, 5)
    generator = torch.Generator().manual_seed(9)
    bindings = {req: {"direction": torch.randn(WIDTH, generator=generator, dtype=torch.float64), "offset": float(i + 1)} for i, req in enumerate(batch)}
    out = run_program_on_model(model, ir, prompts=batch, bindings=bindings)
    for req, prompt in batch.items():
        h = _capture(model, prompt, 1)
        expected = h @ bindings[req]["direction"] + bindings[req]["offset"]  # F.linear refuses a 1-D weight with a bias
        assert out[req].saves["y"][0].shape == (len(prompt),)
        assert torch.allclose(out[req].saves["y"][0], expected, atol=1e-10)


def _capture(model, prompt, layer):
    captured = {}
    hook = model.decoder_blocks[layer].register_forward_hook(lambda _m, _a, h: captured.setdefault("h", h))
    with torch.no_grad():
        model(prompt, single_layout(len(prompt)), {})
    hook.remove()
    return captured["h"]


@program
class PeakIntoWideState:
    peak = State(shape=(3,), dtype="float64")

    @prefill
    def body(self, model, state):
        state["peak"] = model.decoder_blocks[0].output.amax()  # one number per request into a [3] state


def test_a_state_write_of_the_wrong_shape_is_refused():
    # Three requests and a 3-wide state: a [G] value would broadcast across [G, 3] without the shape check.
    model, ir = tiny_model(), trace_program(PeakIntoWideState())
    with pytest.raises(RuntimeError, match="holds"):
        run_program_on_model(model, ir, prompts=prompts(4, 5, 6))


@program
class PositionWeightedLastToken:
    @step
    def body(self, model, ctx):
        h = model.decoder_blocks[0].output
        save("weighted", ctx.positions.double() * h[-1])
        save("scaled", ctx.is_generated * torch.ones(3, dtype=torch.float64))


def test_lower_rank_operands_broadcast_per_row():
    model, ir = tiny_model(), trace_program(PositionWeightedLastToken())
    batch = prompts(5, 2, 24)
    out = run_program_on_model(model, ir, prompts=batch, max_new_tokens=2)
    for req, prompt in batch.items():
        alone = run_program_on_model(model, ir, prompts={req: prompt}, max_new_tokens=2)[req]
        for name in ("weighted", "scaled"):
            for batched, single in zip(out[req].saves[name], alone.saves[name], strict=True):
                assert torch.allclose(batched, single, atol=1e-12)
        weighted, last = out[req].saves["weighted"][0], out[req].saves["weighted"][0][-1] / (len(prompt) - 1)
        assert weighted.shape == (len(prompt), WIDTH)
        assert torch.allclose(weighted, torch.arange(len(prompt), dtype=torch.float64)[:, None] * last, atol=1e-10)
        # In decode is_generated is per-request: each request has one row.
        assert out[req].saves["scaled"][1].shape == (3,) and bool(out[req].saves["scaled"][1].eq(1).all())


@step_program
def steer_fn(model, vec: Tensor[("d",), "float64"], alpha: Scalar["float64"], *, layer: int = 0):
    h = model.decoder_blocks[layer].output
    model.decoder_blocks[layer].output = h + alpha * vec


def _steer_bindings(batch):
    generator = torch.Generator().manual_seed(11)
    return {req: {"vec": torch.randn(WIDTH, generator=generator, dtype=torch.float64), "alpha": 1.0 + i} for i, req in enumerate(batch)}


def test_a_flat_step_program_runs_like_the_class_form():
    model, batch = tiny_model(), prompts(5, 8, 3)
    bindings = _steer_bindings(batch)
    flat = run_program_on_model(model, trace_program(steer_fn(layer=2)), prompts=batch, bindings=bindings, max_new_tokens=3)
    cls = run_program_on_model(model, trace_program(Steer(layer=2)), prompts=batch, bindings=bindings, max_new_tokens=3)
    assert {req: out.tokens for req, out in flat.items()} == {req: out.tokens for req, out in cls.items()}


@decode_program(steps=slice(0, 2))
def early_steer(model, vec: Tensor[("d",), "float64"], *, layer: int):
    h = model.decoder_blocks[layer].output
    model.decoder_blocks[layer].output = h + vec
    save("steered", h + vec)


def test_a_decode_window_steers_only_its_steps():
    model, ir, batch = tiny_model(), trace_program(early_steer(layer=1)), prompts(5, 8, 3)
    bindings = _steer_bindings(batch)
    out = run_program_on_model(model, ir, prompts=batch, bindings=bindings, max_new_tokens=5)
    for req, prompt in batch.items():
        vec, seen = bindings[req]["vec"], {"step": -1}

        def edit(h, is_decode, vec=vec, seen=seen):
            seen["step"] += is_decode
            return h + vec if is_decode and seen["step"] < 2 else h

        expected, _ = reference_generate(model, prompt, edits={1: edit}, new_tokens=5)
        assert out[req].tokens == expected
        assert len(out[req].saves["steered"]) == 2


def _decode_reference(model, prompt, token, edit):
    kv: dict = {}
    with torch.no_grad():
        model(prompt, single_layout(len(prompt)), kv)
        hook = model.decoder_blocks[0].register_forward_hook(lambda _m, _a, h: edit(h))
        try:
            return model(token, single_layout(1, start=len(prompt), prompt=len(prompt), decode=True), kv)[-1]
        finally:
            hook.remove()


def test_a_decode_window_leaves_requests_outside_it_untouched():
    # One decode step batching a request at step 1 (inside the window) with one at step 2 (outside it).
    model, ir, batch = tiny_model(), trace_program(early_steer(layer=0)), prompts(4, 6)
    bindings = _steer_bindings(batch)
    executor, kv = StepExecutor(model, ir), {}
    prefill_layout = BatchLayout(req_ids=tuple(batch), spans=((0, 4), (4, 10)), prompt_lengths=(4, 6), chunk_starts=(0, 0))
    executor.step(input_ids=torch.cat(list(batch.values())), layout=prefill_layout, bindings=bindings, kv=kv)
    ids = torch.tensor([7, 9])
    layout = BatchLayout(
        req_ids=tuple(batch), spans=((0, 1), (1, 2)), prompt_lengths=(4, 6), chunk_starts=(4, 6), is_decode=True, decode_steps=(1, 2)
    )
    result = executor.step(input_ids=ids, layout=layout, bindings=bindings, kv=kv)
    vec = bindings["req0"]["vec"]
    assert torch.allclose(result.logits[0], _decode_reference(model, batch["req0"], ids[:1], lambda h: h + vec), atol=1e-10)
    assert torch.allclose(result.logits[1], _decode_reference(model, batch["req1"], ids[1:], lambda h: h), atol=1e-10)
    assert list(result.saves["req0"]) == ["steered"] and result.saves["req1"] == {}
    assert executor.saves["req1"] == {}


@program
class MaskedDumps:
    flag: Scalar["bool"]

    @step
    def body(self, model, ctx):
        h = model.decoder_blocks[1].output
        save("late_rows", h, where=ctx.positions >= 3)
        save("flagged_rows", h * 2, where=self.flag)
        export("peak", h.amax(-1), where=self.flag)


def test_where_masks_record_only_flagged_rows_and_requests():
    model, ir, batch = tiny_model(), trace_program(MaskedDumps()), prompts(5, 2, 7)
    flags = {"req0": True, "req1": False, "req2": True}
    bindings = {req: {"flag": flags[req]} for req in batch}
    whole = run_program_on_model(model, ir, prompts=batch, bindings=bindings, max_new_tokens=2)
    chunked = run_program_on_model(model, ir, prompts=batch, bindings=bindings, max_new_tokens=2, chunk_size=2)
    for req, prompt in batch.items():
        h = _capture(model, prompt, 1)
        late = whole[req].saves["late_rows"]
        # One entry for the prompt's rows from position 3 on, if any, and one per decode step at position >= 3.
        assert len(late) == (len(prompt) > 3) + sum(p >= 3 for p in (len(prompt), len(prompt) + 1))
        if len(prompt) > 3:
            assert torch.allclose(late[0], h[3:], atol=1e-10)
        if flags[req]:
            assert torch.allclose(whole[req].saves["flagged_rows"][0], 2 * h, atol=1e-10)
            assert len(whole[req].saves["flagged_rows"]) == len(whole[req].exports["peak"]) == 3
        else:
            assert "flagged_rows" not in whole[req].saves and whole[req].exports == {}
        for which in ("saves", "exports"):
            got, ref = getattr(chunked[req], which), getattr(whole[req], which)
            assert got.keys() == ref.keys()
            for name in ref:
                assert all(torch.allclose(a, b, atol=1e-10) for a, b in zip(got[name], ref[name], strict=True))


@program
class StopAfter:
    limit: Scalar["int64"]

    @decode
    def body(self, model, ctx):
        save("step", ctx.decode_step)
        stop_if(ctx.decode_step >= self.limit)


def test_stop_if_ends_generation_per_request():
    model, ir, batch = tiny_model(), trace_program(StopAfter()), prompts(5, 8, 3)
    limits = {"req0": 1, "req1": 0, "req2": 99}
    out = run_program_on_model(model, ir, prompts=batch, bindings={req: {"limit": limits[req]} for req in batch}, max_new_tokens=4)
    for req, prompt in batch.items():
        full, _ = reference_generate(model, prompt, edits={}, new_tokens=4)
        # Decode step s stops after its own token: the prefill's token plus s + 1 more.
        kept = min(limits[req] + 2, len(full))
        assert out[req].tokens == full[:kept]
        assert out[req].stopped == (limits[req] < 4)


# Admission: each request's bindings are checked on the CPU before it joins a batch.


@program
class BindsEveryKind:
    target: Scalar["int64", 0, "vocab"]
    direction: Tensor[("d",), "float64"]
    clean: TokenTensor[("d",), "float64"]
    probe: ModuleHandle["tokenwise"]

    @prefill
    def body(self, model):
        save("x", model.logits[self.target])


def _good_bindings() -> dict:
    return {"target": 3, "direction": torch.zeros(WIDTH, dtype=torch.float64), "clean": torch.zeros(5, WIDTH, dtype=torch.float64), "probe": nn.Identity()}


@pytest.mark.parametrize(
    ("change", "schema", "match"),
    [
        ({"target": 999999}, SIZED, "outside"),
        ({"target": -1}, SIZED, "outside"),
        ({"target": 3.5}, SIZED, "cast"),
        ({"direction": torch.zeros(WIDTH + 1, dtype=torch.float64)}, SIZED, "shape"),
        ({"direction": torch.zeros(2, WIDTH, dtype=torch.float64)}, SIZED, "shape"),
        ({"direction": torch.zeros(WIDTH + 1, dtype=torch.float64)}, None, "shape"),  # unsized: `d` must agree with `clean`
        ({"clean": torch.zeros(4, WIDTH, dtype=torch.float64)}, SIZED, "row per prompt token"),
        ({"clean": torch.zeros(5, WIDTH + 2, dtype=torch.float64)}, SIZED, "shape"),
        ({"probe": torch.ones(3)}, SIZED, "Module"),
        ({"probe": None}, SIZED, "needs bindings"),
    ],
)
def test_admission_refuses_a_bad_binding(change, schema, match):
    ir = trace_program(BindsEveryKind())
    validate_request_bindings(ir, _good_bindings(), schema=schema, prompt_len=5)
    bindings = {name: value for name, value in {**_good_bindings(), **change}.items() if value is not None}
    with pytest.raises(ValueError, match=match):
        validate_request_bindings(ir, bindings, schema=schema, prompt_len=5)


@program
class LogitOfToken:
    token: Scalar["int64"]

    @prefill
    def body(self, model):
        save("logit", model.logits[self.token])
        save("pair", model.logits[torch.stack([self.token, self.token - 1])])


@program
class LogitOfBoundedToken:
    token: Scalar["int64", 0, VOCAB]

    @prefill
    def body(self, model):
        save("logit", model.logits[self.token])


@pytest.mark.parametrize("together", [True, False])
def test_out_of_range_dynamic_indices_are_clamped_not_sent_to_the_kernel(together):
    # An unbounded index reads the edge row: 999999 the last vocabulary entry, -999999 the first.
    model, ir, batch = tiny_model(), trace_program(LogitOfToken()), prompts(5, 8, 3)
    tokens = {"req0": 7, "req1": 999999, "req2": -999999}
    edge = {"req0": (7, 6), "req1": (VOCAB - 1, VOCAB - 1), "req2": (0, 0)}
    bindings = {req: {"token": tokens[req]} for req in batch}
    groups = [batch] if together else [{req: prompt} for req, prompt in batch.items()]
    for group in groups:
        out = run_program_on_model(model, ir, prompts=group, bindings=bindings)
        for req, prompt in group.items():
            with torch.no_grad():
                logits = model(prompt, single_layout(len(prompt)), {})[-1]
            assert torch.allclose(out[req].saves["logit"][0], logits[edge[req][0]], atol=1e-10)
            assert torch.allclose(out[req].saves["pair"][0], logits[list(edge[req])], atol=1e-10)


def test_bounded_and_constant_indices_raise_on_the_cpu():
    model, batch = tiny_model(), prompts(5, 8)
    with pytest.raises(ValueError, match="outside"):  # admission, before any forward
        run_program_on_model(model, trace_program(LogitOfBoundedToken()), prompts=batch, bindings={req: {"token": 999999} for req in batch})
    with pytest.raises(IndexError, match="out of bounds"):  # a constant list is checked on the host
        run_program_on_model(model, trace_program(ReadsHiddenUnitsPastWidth()), prompts=batch)


@program
class PoolThenRescale:
    """Streaming statistics, a prefill write that reads state, and a decode that reads the state the prefill stored."""

    gain = State(shape=(), dtype="float64", init=2.0)

    @prefill
    def warm(self, model, state):
        h = model.decoder_blocks[0].output
        model.decoder_blocks[0].output = h * (0.3 * state["gain"] + 0.1)
        pooled = model.decoder_blocks[2].output
        values, where = pooled.max(0)
        save("mean", pooled.mean(0))
        save("var", pooled.var(0))
        save("max_where", where)
        state["gain"] = pooled.mean(0).norm()

    @decode
    def watch(self, model, state):
        save("gain", state["gain"])


def _finish(executor, model, prompt, *, req, start, kv, new_tokens):
    # The rest of one request's prefill from `start`, then greedy decode, as run_program_on_model does.
    layout = BatchLayout(req_ids=(req,), spans=((0, len(prompt) - start),), prompt_lengths=(len(prompt),), chunk_starts=(start,))
    tokens = [int(executor.step(input_ids=prompt[start:], layout=layout, bindings={req: {}}, kv=kv).samples[0])]
    for step in range(new_tokens):
        layout = BatchLayout(
            req_ids=(req,), spans=((0, 1),), prompt_lengths=(len(prompt),), chunk_starts=(len(prompt) + step,),
            is_decode=True, decode_steps=(step,),
        )
        tokens.append(int(executor.step(input_ids=torch.tensor([tokens[-1]]), layout=layout, bindings={req: {}}, kv=kv).samples[0]))
    return tokens, executor.output(req)


def test_a_prefill_resumed_from_a_snapshot_at_a_cached_prefix_matches_a_cold_run():
    model, ir = tiny_model(), trace_program(PoolThenRescale())
    turn1 = prompts(12)["req0"]
    turn2 = torch.cat([turn1, prompts(7, seed=9)["req0"]])  # a later turn that extends the first
    cold = run_program_on_model(model, ir, prompts={"t2": turn2}, max_new_tokens=3)["t2"]
    first, kv = StepExecutor(model, ir), {}
    layout = BatchLayout(req_ids=("t1",), spans=((0, 12),), prompt_lengths=(12,), chunk_starts=(0,))
    snapshots = first.step(input_ids=turn1, layout=layout, bindings={"t1": {}}, kv=kv, snapshots={"t1": (4, 8, 12, 16)}).snapshots["t1"]
    assert sorted(snapshots) == [4, 8, 12]  # 16 lies past this step's rows
    for cut in (4, 8, 12):
        # Taken before the step's commit: the state still holds its initial gain, the accumulators cover tokens [0, cut).
        assert snapshots[cut].computed_tokens == cut and "gain" not in snapshots[cut].state
        resumed = StepExecutor(model, ir)
        wire = serialize_continuation(state=snapshots[cut])
        resumed.import_state("t2", deserialize_continuation(payload=wire, device=torch.device("cpu")))
        cached = {("t2", layer): (keys[:cut], values[:cut]) for (_, layer), (keys, values) in kv.items()}
        tokens, out = _finish(resumed, model, turn2, req="t2", start=cut, kv=cached, new_tokens=3)
        assert tokens == cold.tokens
        assert out.saves.keys() == cold.saves.keys()
        for name, values in cold.saves.items():
            for got, want in zip(out.saves[name], values, strict=True):
                torch.testing.assert_close(got, want, rtol=0, atol=1e-10)


def test_a_prefill_resumed_without_its_state_is_refused_and_reset_forgets_a_request():
    model, ir = tiny_model(), trace_program(PoolThenRescale())
    prompt = prompts(12)["req0"]
    executor = StepExecutor(model, ir)
    layout = BatchLayout(req_ids=("r",), spans=((0, 4),), prompt_lengths=(12,), chunk_starts=(8,))
    with pytest.raises(RuntimeError, match="import its ContinuationState"):
        executor.step(input_ids=prompt[8:], layout=layout, bindings={"r": {}}, kv={})
    with pytest.raises(ValueError, match="cannot resume"):
        executor.import_state("r", ContinuationState(request_id="r", ir_hash="another", step=0, computed_tokens=8, state={}))
    executor.reset_state("r")
    tokens, out = _finish(executor, model, prompt, req="r", start=0, kv={}, new_tokens=1)
    assert executor.export_state("r").computed_tokens == 13 and len(out.saves["gain"]) == 1
    executor.reset_state("r")
    assert "r" not in executor.continuations and executor.output("r").saves == {}
