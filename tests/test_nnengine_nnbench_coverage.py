"""End-to-end validation of the NNEngine Part 1 Python+decorator DSL against all
14 NNBench workloads plus Circuit Tracer (15 workloads total, including both DAS
apply and DAS train).

For each workload we:
  1. Write the natural, idiomatic ``@program`` class(es).
  2. Trace & verify with ``.trace(schema=SCHEMA)``, checking ``CompiledProgram``
     vs ``TraceFallback`` and inspecting the derived ``ExecutionContract``
     (``Factorizability``, ``KVEffect``, ``needs_grad``, ``backward_mode``).
  3. Execute on ``tiny_model()`` via ``run_program_on_model`` / ``StepExecutor``,
     checking:
       - single-request vs batched multi-request parity (heterogeneous lengths),
       - chunked-prefill parity for STATELESS / STREAMING workloads,
       - backward parity against ``torch.autograd.grad`` for gradient workloads.
  4. Document any DSL, verifier, contract, or executor gaps honestly as explicit
     tests rather than silently hacking around them.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from _nnengine_tiny import (
    DEPTH,
    HEADS,
    VOCAB,
    WIDTH,
    SCHEMA,
    prompts,
    single_layout,
    tiny_model,
)
from nnsight.nnengine import (
    BatchLayout,
    CompiledProgram,
    Factorizability,
    KVEffect,
    ModuleHandle,
    Scalar,
    State,
    StepExecutor,
    Tensor,
    TokenTensor,
    TraceFallback,
    backward,
    backward_root,
    decode,
    export,
    keep_for_backward,
    prefill,
    program,
    run_program_on_model,
    save,
    step,
)

pytestmark = pytest.mark.filterwarnings("ignore:index_reduce")


# ---------------------------------------------------------------------------
# Shared parity helpers
# ---------------------------------------------------------------------------


def _assert_output_parity(batched, single, *, atol: float = 1e-10, check_tokens: bool = True) -> None:
    if check_tokens:
        assert batched.tokens == single.tokens
    assert set(batched.saves) == set(single.saves)
    for name in single.saves:
        assert len(batched.saves[name]) == len(single.saves[name]), name
        for b, s in zip(batched.saves[name], single.saves[name], strict=True):
            assert b.shape == s.shape, (name, b.shape, s.shape)
            assert torch.allclose(b, s, atol=atol), (name, (b - s).abs().max().item())
    assert set(batched.exports) == set(single.exports)
    for name in single.exports:
        assert len(batched.exports[name]) == len(single.exports[name]), name
        for b, s in zip(batched.exports[name], single.exports[name], strict=True):
            assert b.shape == s.shape, (name, b.shape, s.shape)
            assert torch.allclose(b, s, atol=atol), (name, (b - s).abs().max().item())


def _check_batched_and_chunked_parity(
    model,
    compiled: CompiledProgram,
    *,
    batch: dict[str, torch.Tensor],
    bindings: dict[str, dict] | None = None,
    max_new_tokens: int = 0,
    chunk_size: int | None = 2,
    atol: float = 1e-10,
) -> dict:
    """Run batched (and chunked when STATELESS/STREAMING) and verify parity against single-request runs."""
    out_batched = run_program_on_model(
        model, compiled.ir, prompts=batch, bindings=bindings, max_new_tokens=max_new_tokens
    )
    for req, prompt in batch.items():
        req_bind = {req: bindings[req]} if bindings is not None else None
        out_single = run_program_on_model(
            model, compiled.ir, prompts={req: prompt}, bindings=req_bind, max_new_tokens=max_new_tokens
        )[req]
        _assert_output_parity(out_batched[req], out_single, atol=atol)

    if chunk_size is not None and compiled.contract.prefill_factorizability in (
        Factorizability.STATELESS,
        Factorizability.STREAMING,
    ):
        out_chunked = run_program_on_model(
            model,
            compiled.ir,
            prompts=batch,
            bindings=bindings,
            chunk_size=chunk_size,
            max_new_tokens=max_new_tokens,
        )
        for req in batch:
            _assert_output_parity(out_chunked[req], out_batched[req], atol=atol)

    return out_batched


def _capture_residuals(model, prompt: torch.Tensor) -> list[torch.Tensor]:
    captured: list[torch.Tensor] = []
    hooks = [
        block.register_forward_hook(lambda _m, _a, h: captured.append(h.detach().clone()))
        for block in model.decoder_blocks
    ]
    try:
        with torch.no_grad():
            model(prompt, single_layout(len(prompt)), {})
    finally:
        for h in hooks:
            h.remove()
    return captured


# =============================================================================
# 1. READOUT: Logit lens
#    Block residual (all layers) -> final norm + output-head projection
# =============================================================================


@program
class LogitLensAllLayers:
    @prefill
    def body(self, model):
        for layer in range(self.num_layers):
            h = model.decoder_blocks[layer].output[-1]
            logits = model.output_projection(model.final_norm(h))
            save(f"lens_{layer}", logits.log_softmax(-1))


class TestW01LogitLens:
    def test_all_layers_logit_lens_compiles_and_matches_reference(self):
        compiled = LogitLensAllLayers(num_layers=DEPTH).trace(schema=SCHEMA)
        assert isinstance(compiled, CompiledProgram), compiled
        c = compiled.contract
        assert c.prefill_factorizability is Factorizability.STREAMING
        assert c.decode_factorizability is Factorizability.STATELESS
        assert c.prefill_kv_effect is KVEffect.READ_ONLY
        assert c.decode_kv_effect is KVEffect.READ_ONLY
        assert not c.needs_grad
        assert c.prefill_observes

        model = tiny_model()
        batch = prompts(5, 8, 3)
        out = _check_batched_and_chunked_parity(model, compiled, batch=batch, chunk_size=2)
        for req, prompt in batch.items():
            resids = _capture_residuals(model, prompt)
            for layer in range(DEPTH):
                expected = model.output_projection(model.final_norm(resids[layer][-1])).log_softmax(-1)
                assert torch.allclose(out[req].saves[f"lens_{layer}"][0], expected, atol=1e-10)


# =============================================================================
# 2. READOUT: Jacobian lens
#    Block residual -> per-layer external linear map J_l + final norm + output head
# =============================================================================


@program
class JacobianLens:
    J_all: Tensor[("L", "d", "d"), "float64"]

    @prefill
    def body(self, model):
        for layer in range(self.num_layers):
            h = model.decoder_blocks[layer].output[-1]
            h_mapped = F.linear(h, self.J_all[layer])
            logits = model.output_projection(model.final_norm(h_mapped))
            save(f"jlens_{layer}", logits)


class TestW02JacobianLens:
    def test_per_layer_jacobian_lens_compiles_and_matches_reference(self):
        compiled = JacobianLens(num_layers=DEPTH).trace(schema=SCHEMA)
        assert isinstance(compiled, CompiledProgram), compiled
        c = compiled.contract
        assert c.prefill_factorizability is Factorizability.STREAMING
        assert c.prefill_kv_effect is KVEffect.READ_ONLY
        assert not c.needs_grad

        model = tiny_model()
        batch = prompts(4, 7, 3)
        gen = torch.Generator().manual_seed(11)
        bindings = {
            req: {"J_all": torch.randn(DEPTH, WIDTH, WIDTH, generator=gen, dtype=torch.float64)}
            for req in batch
        }
        out = _check_batched_and_chunked_parity(model, compiled, batch=batch, bindings=bindings, chunk_size=2)
        for req, prompt in batch.items():
            resids = _capture_residuals(model, prompt)
            J_all = bindings[req]["J_all"]
            for layer in range(DEPTH):
                expected = model.output_projection(model.final_norm(F.linear(resids[layer][-1], J_all[layer])))
                assert torch.allclose(out[req].saves[f"jlens_{layer}"][0], expected, atol=1e-10)


# =============================================================================
# 3. EDIT: Representation steering
#    Block residual + static [d], token-norm scaled, or mean-norm scaled vector
# =============================================================================


@program
class StaticSteer:
    vec: Tensor[("d",), "float64"]
    alpha: Scalar["float64"]

    @prefill
    def body(self, model):
        h = model.decoder_blocks[self.layer].output
        model.decoder_blocks[self.layer].output = h + self.alpha * self.vec


@program
class TokenNormSteer:
    vec: Tensor[("d",), "float64"]
    alpha: Scalar["float64"]

    @prefill
    def body(self, model):
        h = model.decoder_blocks[self.layer].output
        scale = self.alpha * h.norm(dim=-1, keepdim=True)
        model.decoder_blocks[self.layer].output = h + scale * self.vec


@program
class MeanNormSteerPrefillUncausal:
    """Natural (but non-causal) mean-norm steering over all prompt tokens."""

    vec: Tensor[("d",), "float64"]
    alpha: Scalar["float64"]

    @prefill
    def body(self, model):
        h = model.decoder_blocks[self.layer].output
        scale = self.alpha * h.norm(dim=-1).mean()
        model.decoder_blocks[self.layer].output = h + scale * self.vec


@program
class MeanNormSteerLastPromptGated:
    """Causal mean-norm steering gated to the last prompt token."""

    vec: Tensor[("d",), "float64"]
    alpha: Scalar["float64"]

    @prefill
    def body(self, model, ctx):
        h = model.decoder_blocks[self.layer].output
        scale = self.alpha * h.norm(dim=-1).mean()
        model.decoder_blocks[self.layer].output = torch.where(ctx.is_last_prompt, h + scale * self.vec, h)


class TestW03RepresentationSteering:
    def test_static_steering_parity_and_chunking(self):
        compiled = StaticSteer(layer=1).trace(schema=SCHEMA)
        assert isinstance(compiled, CompiledProgram), compiled
        c = compiled.contract
        assert c.prefill_factorizability is Factorizability.STATELESS
        assert c.prefill_kv_effect is KVEffect.PURE_WRITE
        assert not c.needs_grad

        model = tiny_model()
        batch = prompts(5, 8, 3)
        gen = torch.Generator().manual_seed(13)
        bindings = {
            req: {"vec": torch.randn(WIDTH, generator=gen, dtype=torch.float64), "alpha": 1.5 + i}
            for i, req in enumerate(batch)
        }
        _check_batched_and_chunked_parity(model, compiled, batch=batch, bindings=bindings, max_new_tokens=3, chunk_size=2)

    def test_token_norm_steering_parity_and_chunking(self):
        compiled = TokenNormSteer(layer=1).trace(schema=SCHEMA)
        assert isinstance(compiled, CompiledProgram), compiled
        c = compiled.contract
        assert c.prefill_factorizability is Factorizability.STATELESS
        assert c.prefill_kv_effect is KVEffect.PURE_WRITE
        assert not c.needs_grad

        model = tiny_model()
        batch = prompts(5, 8, 3)
        gen = torch.Generator().manual_seed(17)
        bindings = {
            req: {"vec": torch.randn(WIDTH, generator=gen, dtype=torch.float64), "alpha": 0.5 + 0.5 * i}
            for i, req in enumerate(batch)
        }
        _check_batched_and_chunked_parity(model, compiled, batch=batch, bindings=bindings, max_new_tokens=2, chunk_size=2)

    def test_mean_norm_all_tokens_rejected_by_causality_rule(self):
        # Writing a prompt-wide mean norm back to earlier prompt tokens violates causality.
        res = MeanNormSteerPrefillUncausal(layer=1).trace(schema=SCHEMA)
        assert isinstance(res, TraceFallback)
        assert res.rule == "causality"

    def test_mean_norm_last_prompt_gated_compiles_and_chunks(self):
        compiled = MeanNormSteerLastPromptGated(layer=1).trace(schema=SCHEMA)
        assert isinstance(compiled, CompiledProgram), compiled
        c = compiled.contract
        assert c.prefill_factorizability is Factorizability.STREAMING
        assert c.prefill_kv_effect is KVEffect.OPAQUE_WRITE
        assert not c.needs_grad

        model = tiny_model()
        batch = prompts(5, 8, 3)
        gen = torch.Generator().manual_seed(19)
        bindings = {
            req: {"vec": torch.randn(WIDTH, generator=gen, dtype=torch.float64), "alpha": 0.5}
            for req in batch
        }
        _check_batched_and_chunked_parity(model, compiled, batch=batch, bindings=bindings, max_new_tokens=2, chunk_size=2)


# =============================================================================
# 4. EDIT: Decode steering
#    Block residual + vector at every decode step (K in {1..L})
# =============================================================================


@program
class DecodeSteerAllLayers:
    vecs: Tensor[("L", "d"), "float64"]
    alpha: Scalar["float64"]

    @decode
    def body(self, model):
        for layer in range(self.num_layers):
            h = model.decoder_blocks[layer].output
            model.decoder_blocks[layer].output = h + self.alpha * self.vecs[layer]


@program
class DecodeSteerWithPrefillMeanNorm:
    """Compute prompt mean_norm in prefill, store in State, and steer every decode step."""

    vec: Tensor[("d",), "float64"]
    alpha: Scalar["float64"]
    scale = State(shape=(), dtype="float64", init=0.0)

    @prefill
    def measure(self, model, state):
        h = model.decoder_blocks[self.layer].output
        state["scale"] = self.alpha * h.norm(dim=-1).mean()

    @decode
    def steer(self, model, state):
        h = model.decoder_blocks[self.layer].output
        model.decoder_blocks[self.layer].output = h + state["scale"] * self.vec


class TestW04DecodeSteering:
    def test_all_layers_decode_steering_parity_and_chunking(self):
        compiled = DecodeSteerAllLayers(num_layers=DEPTH).trace(schema=SCHEMA)
        assert isinstance(compiled, CompiledProgram), compiled
        c = compiled.contract
        assert c.prefill_factorizability is Factorizability.STATELESS
        assert c.decode_factorizability is Factorizability.STATELESS
        assert c.prefill_kv_effect is KVEffect.READ_ONLY
        assert c.decode_kv_effect is KVEffect.PURE_WRITE
        assert not c.needs_grad

        model = tiny_model()
        batch = prompts(4, 7, 3)
        gen = torch.Generator().manual_seed(23)
        bindings = {
            req: {"vecs": torch.randn(DEPTH, WIDTH, generator=gen, dtype=torch.float64), "alpha": 1.0 + i}
            for i, req in enumerate(batch)
        }
        _check_batched_and_chunked_parity(model, compiled, batch=batch, bindings=bindings, max_new_tokens=5, chunk_size=2)

    def test_prefill_mean_norm_to_decode_steering_parity_and_chunking(self):
        compiled = DecodeSteerWithPrefillMeanNorm(layer=1).trace(schema=SCHEMA)
        assert isinstance(compiled, CompiledProgram), compiled
        c = compiled.contract
        assert c.prefill_factorizability is Factorizability.STREAMING
        assert c.prefill_kv_effect is KVEffect.READ_ONLY
        assert c.decode_kv_effect is KVEffect.STATEFUL_WRITE  # the steering vector is read back from state
        assert not c.needs_grad

        model = tiny_model()
        batch = prompts(5, 8, 3)
        gen = torch.Generator().manual_seed(29)
        bindings = {
            req: {"vec": torch.randn(WIDTH, generator=gen, dtype=torch.float64), "alpha": 0.4}
            for req in batch
        }
        _check_batched_and_chunked_parity(model, compiled, batch=batch, bindings=bindings, max_new_tokens=4, chunk_size=2)


# =============================================================================
# 5. EDIT: Conditional generation monitor
#    Early-layer probe -> per-request late-layer steer (stateless & sticky latch)
# =============================================================================


@program
class ConditionalGenMonitorPerStep:
    probe: Tensor[("d",), "float64"]
    steer: Tensor[("d",), "float64"]
    tau: Scalar["float64"]

    @decode
    def body(self, model):
        h_early = model.decoder_blocks[self.probe_layer].output
        score = h_early @ self.probe
        h_late = model.decoder_blocks[self.steer_layer].output
        model.decoder_blocks[self.steer_layer].output = torch.where(score > self.tau, h_late + self.steer, h_late)
        save("score", score)


@program
class ConditionalGenMonitorLatched:
    probe: Tensor[("d",), "float64"]
    steer: Tensor[("d",), "float64"]
    tau: Scalar["float64"]
    triggered = State(shape=(), dtype="bool", init=False)

    @decode
    def body(self, model, state):
        h_early = model.decoder_blocks[self.probe_layer].output[-1]
        score = h_early @ self.probe
        triggered = state["triggered"] | (score > self.tau)
        state["triggered"] = triggered
        h_late = model.decoder_blocks[self.steer_layer].output
        model.decoder_blocks[self.steer_layer].output = torch.where(triggered, h_late + self.steer, h_late)
        save("triggered", triggered)


@program
class ConditionalGenMonitorPythonIf:
    """Data-dependent Python branch falls back cleanly to sandbox."""

    probe: Tensor[("d",), "float64"]
    steer: Tensor[("d",), "float64"]
    tau: Scalar["float64"]

    @decode
    def body(self, model):
        h_early = model.decoder_blocks[self.probe_layer].output[-1]
        if (h_early @ self.probe) > self.tau:
            model.decoder_blocks[self.steer_layer].output = model.decoder_blocks[self.steer_layer].output + self.steer


class TestW05ConditionalGenMonitor:
    def test_per_step_monitor_compiles_and_matches(self):
        compiled = ConditionalGenMonitorPerStep(probe_layer=0, steer_layer=2).trace(schema=SCHEMA)
        assert isinstance(compiled, CompiledProgram), compiled
        c = compiled.contract
        assert c.prefill_factorizability is Factorizability.STATELESS
        assert c.decode_factorizability is Factorizability.STATELESS
        assert c.prefill_kv_effect is KVEffect.READ_ONLY
        assert c.decode_kv_effect is KVEffect.PURE_WRITE
        assert not c.needs_grad

        model = tiny_model()
        batch = prompts(4, 6, 3)
        gen = torch.Generator().manual_seed(31)
        taus = (-100.0, 0.0, 100.0)  # p in {1, ~0.5, 0}
        bindings = {
            req: {
                "probe": torch.randn(WIDTH, generator=gen, dtype=torch.float64),
                "steer": torch.randn(WIDTH, generator=gen, dtype=torch.float64),
                "tau": taus[i],
            }
            for i, req in enumerate(batch)
        }
        _check_batched_and_chunked_parity(model, compiled, batch=batch, bindings=bindings, max_new_tokens=5, chunk_size=2)

    def test_latched_monitor_compiles_and_matches(self):
        compiled = ConditionalGenMonitorLatched(probe_layer=0, steer_layer=2).trace(schema=SCHEMA)
        assert isinstance(compiled, CompiledProgram), compiled
        c = compiled.contract
        assert c.prefill_kv_effect is KVEffect.READ_ONLY
        assert c.decode_kv_effect is KVEffect.STATEFUL_WRITE  # the latch is read back from state
        assert not c.needs_grad

        model = tiny_model()
        batch = prompts(4, 6, 3)
        gen = torch.Generator().manual_seed(37)
        taus = (-100.0, 0.0, 100.0)
        bindings = {
            req: {
                "probe": torch.randn(WIDTH, generator=gen, dtype=torch.float64),
                "steer": torch.randn(WIDTH, generator=gen, dtype=torch.float64),
                "tau": taus[i],
            }
            for i, req in enumerate(batch)
        }
        out = _check_batched_and_chunked_parity(
            model, compiled, batch=batch, bindings=bindings, max_new_tokens=5, chunk_size=2
        )
        assert bool(out["req0"].saves["triggered"][-1]) is True
        assert bool(out["req2"].saves["triggered"][-1]) is False

    def test_python_if_falls_back_to_sandbox(self):
        res = ConditionalGenMonitorPythonIf(probe_layer=0, steer_layer=2).trace(schema=SCHEMA)
        assert isinstance(res, TraceFallback)
        assert res.rule == "data_dependent_control_flow"


# =============================================================================
# 6. EDIT: Component ablation
#    Intra-layer attention or MLP output -> zero replacement
# =============================================================================


@program
class ComponentAblation:
    @prefill
    def body(self, model):
        attn_out = model.decoder_blocks[self.attn_layer].mixer.output
        model.decoder_blocks[self.attn_layer].mixer.output = torch.zeros_like(attn_out)
        ffn_out = model.decoder_blocks[self.ffn_layer].ffn.output
        model.decoder_blocks[self.ffn_layer].ffn.output = torch.zeros_like(ffn_out)


class TestW06ComponentAblation:
    def test_attn_and_ffn_zero_ablation_parity_and_chunking(self):
        compiled = ComponentAblation(attn_layer=0, ffn_layer=2).trace(schema=SCHEMA)
        assert isinstance(compiled, CompiledProgram), compiled
        c = compiled.contract
        assert c.prefill_factorizability is Factorizability.STATELESS
        assert c.prefill_kv_effect is KVEffect.PURE_WRITE
        assert not c.needs_grad

        model = tiny_model()
        batch = prompts(5, 8, 3)
        out = _check_batched_and_chunked_parity(model, compiled, batch=batch, max_new_tokens=2, chunk_size=2)

        # Verify against manual PyTorch zero-ablation hooks
        for req, prompt in batch.items():
            hooks = [
                model.decoder_blocks[0].mixer.register_forward_hook(lambda _m, _a, h: torch.zeros_like(h)),
                model.decoder_blocks[2].ffn.register_forward_hook(lambda _m, _a, h: torch.zeros_like(h)),
            ]
            try:
                with torch.no_grad():
                    logits = model(prompt, single_layout(len(prompt)), {})
            finally:
                for hook in hooks:
                    hook.remove()
            assert out[req].tokens[0] == int(logits[-1].argmax())


# =============================================================================
# 7. EDIT: Activation patching
#    Cross-run block residual swap ([d] single pos & [T, d] all pos)
# =============================================================================


@program
class ActivationPatchSinglePos:
    """Patch a single per-request token position (here arbitrary ``pos``) with ``h_clean``."""

    h_clean: Tensor[("d",), "float64"]
    pos: Scalar["int64"]

    @prefill
    def body(self, model, ctx):
        h = model.decoder_blocks[self.layer].output
        model.decoder_blocks[self.layer].output = torch.where(ctx.positions == self.pos, self.h_clean, h)


@program
class ActivationPatchLastPrompt:
    h_clean: Tensor[("d",), "float64"]

    @prefill
    def body(self, model, ctx):
        h = model.decoder_blocks[self.layer].output
        model.decoder_blocks[self.layer].output = torch.where(ctx.is_last_prompt, self.h_clean, h)


@program
class ActivationPatchAllPos:
    """Replace the residual at every prompt token with the clean run's ``[T_i, d]`` rows."""

    h_clean: TokenTensor[("d",), "float64"]

    @prefill
    def body(self, model):
        model.decoder_blocks[self.layer].output = self.h_clean


@program
class ActivationPatchAllPosIndexed:
    """Attempt to index a [T, d] binding by ctx.positions."""

    h_clean: Tensor[("T", "d"), "float64"]

    @prefill
    def body(self, model, ctx):
        model.decoder_blocks[self.layer].output = self.h_clean[ctx.positions]


class TestW07ActivationPatching:
    def test_single_position_patch_parity_and_chunking(self):
        compiled = ActivationPatchSinglePos(layer=1).trace(schema=SCHEMA)
        assert isinstance(compiled, CompiledProgram), compiled
        c = compiled.contract
        assert c.prefill_factorizability is Factorizability.STATELESS
        assert c.prefill_kv_effect is KVEffect.PURE_WRITE  # gated on ctx.positions alone: prefix-invariant
        assert not c.needs_grad

        model = tiny_model()
        batch = prompts(5, 8, 4)
        gen = torch.Generator().manual_seed(41)
        bindings = {
            req: {"h_clean": torch.randn(WIDTH, generator=gen, dtype=torch.float64), "pos": i + 1}
            for i, req in enumerate(batch)
        }
        _check_batched_and_chunked_parity(model, compiled, batch=batch, bindings=bindings, chunk_size=2)

    def test_last_prompt_patch_parity_and_chunking(self):
        compiled = ActivationPatchLastPrompt(layer=1).trace(schema=SCHEMA)
        assert isinstance(compiled, CompiledProgram), compiled
        c = compiled.contract
        assert c.prefill_factorizability is Factorizability.STATELESS
        assert c.prefill_kv_effect is KVEffect.OPAQUE_WRITE  # gated on ctx.is_last_prompt
        assert not c.needs_grad

        model = tiny_model()
        batch = prompts(5, 8, 4)
        gen = torch.Generator().manual_seed(43)
        bindings = {
            req: {"h_clean": torch.randn(WIDTH, generator=gen, dtype=torch.float64)}
            for req in batch
        }
        _check_batched_and_chunked_parity(model, compiled, batch=batch, bindings=bindings, chunk_size=2)

    @pytest.mark.parametrize("chunk_size", [2, 3])
    def test_all_pos_patch_with_a_token_tensor_binding(self, chunk_size):
        layer = 1
        compiled = ActivationPatchAllPos(layer=layer).trace(schema=SCHEMA)
        assert isinstance(compiled, CompiledProgram), compiled
        c = compiled.contract
        assert c.prefill_factorizability is Factorizability.STATELESS
        assert c.prefill_kv_effect is KVEffect.PURE_WRITE
        model = tiny_model()
        corrupt = prompts(5, 8, 4, seed=3)
        clean = prompts(5, 8, 4, seed=4)
        bindings = {req: {"h_clean": _capture_residuals(model, clean[req])[layer]} for req in corrupt}
        out = _check_batched_and_chunked_parity(
            model, compiled, batch=corrupt, bindings=bindings, max_new_tokens=2, chunk_size=chunk_size
        )
        # Every position's residual is the clean run's, so every later layer and the next token follow the clean prompt.
        for req, prompt in clean.items():
            with torch.no_grad():
                expected = int(model(prompt, single_layout(len(prompt)), {})[-1].argmax())
            assert out[req].tokens[0] == expected

    def test_indexing_a_request_tensor_by_position_stays_refused(self):
        res_indexed = ActivationPatchAllPosIndexed(layer=1).trace(schema=SCHEMA)
        assert isinstance(res_indexed, TraceFallback)
        assert res_indexed.rule == "request_isolation"


# =============================================================================
# 8. EDIT: Decode patching
#    Cross-run block residual swap + multi-step decode continuation
# =============================================================================


class TestW08DecodePatching:
    def test_prefill_patch_plus_decode_continuation_parity_and_chunking(self):
        compiled = ActivationPatchLastPrompt(layer=2).trace(schema=SCHEMA)
        assert isinstance(compiled, CompiledProgram), compiled
        c = compiled.contract
        assert c.prefill_factorizability is Factorizability.STATELESS
        assert c.decode_factorizability is Factorizability.STATELESS
        assert c.prefill_kv_effect is KVEffect.OPAQUE_WRITE
        assert c.decode_kv_effect is KVEffect.READ_ONLY
        assert not c.needs_grad

        model = tiny_model()
        batch = prompts(5, 8, 3)
        gen = torch.Generator().manual_seed(47)
        bindings = {
            req: {"h_clean": torch.randn(WIDTH, generator=gen, dtype=torch.float64)}
            for req in batch
        }
        _check_batched_and_chunked_parity(
            model, compiled, batch=batch, bindings=bindings, max_new_tokens=5, chunk_size=2
        )


# =============================================================================
# 9. GRADIENT: Attribution patching
#    Cross-run forward + single backward pass on residuals across all layers
# =============================================================================


@program
class AttributionPatchingAllLayers:
    target_diff: Tensor[("vocab",), "float64"]

    @prefill
    def forward(self, model):
        for layer in range(self.num_layers):
            h = model.decoder_blocks[layer].output
            keep_for_backward(f"h_{layer}", h)
            save(f"h_{layer}", h)
        metric = (model.logits * self.target_diff).sum(-1)
        backward_root("metric", metric)
        save("metric", metric)

    @backward(mode="standard_dx")
    def backward_pass(self, grads):
        for layer in reversed(range(self.num_layers)):
            save(f"g_{layer}", grads[f"h_{layer}"])


@program
class AttributionPatchingByTokenId:
    """Canonical logit-diff using scalar token IDs: model.logits[target_id] - model.logits[distractor_id]."""

    target_id: Scalar["int64"]
    distractor_id: Scalar["int64"]

    @prefill
    def forward(self, model):
        for layer in range(self.num_layers):
            keep_for_backward(f"h_{layer}", model.decoder_blocks[layer].output)
        metric = model.logits[self.target_id] - model.logits[self.distractor_id]
        backward_root("metric", metric)
        save("metric", metric)

    @backward(mode="standard_dx")
    def backward_pass(self, grads):
        for layer in reversed(range(self.num_layers)):
            save(f"g_{layer}", grads[f"h_{layer}"])


class TestW09AttributionPatching:
    def test_logit_diff_by_scalar_token_id_in_vmap(self):
        # Indexing model.logits[self.target_id] compiles cleanly, and works on batch=1,
        # but let's verify whether batched torch.vmap supports indexing by a per-request scalar tensor.
        compiled = AttributionPatchingByTokenId(num_layers=DEPTH).trace(schema=SCHEMA)
        assert isinstance(compiled, CompiledProgram), compiled
        model = tiny_model()
        batch = prompts(5, 8, 3)
        bindings = {req: {"target_id": 3 * i + 1, "distractor_id": 3 * i + 2} for i, req in enumerate(batch)}
        # Execute batched vs single-request
        out = _check_batched_and_chunked_parity(model, compiled, batch=batch, bindings=bindings, chunk_size=None)
        for req, prompt in batch.items():
            with torch.no_grad():
                logits = model(prompt, single_layout(len(prompt)), {})[-1]
            expected = logits[bindings[req]["target_id"]] - logits[bindings[req]["distractor_id"]]
            assert torch.allclose(out[req].saves["metric"][0], expected, atol=1e-10)

    def test_all_layers_attribution_patching_backward_parity(self):
        compiled = AttributionPatchingAllLayers(num_layers=DEPTH).trace(schema=SCHEMA)
        assert isinstance(compiled, CompiledProgram), compiled
        c = compiled.contract
        assert c.prefill_factorizability is Factorizability.HOLISTIC
        assert c.prefill_kv_effect is KVEffect.READ_ONLY
        assert c.needs_grad
        assert c.backward_mode == "standard_dx"

        model = tiny_model()
        batch = prompts(5, 8, 3)
        bindings = {
            req: {
                "target_diff": (
                    F.one_hot(torch.tensor(3 * i + 1), VOCAB).double()
                    - F.one_hot(torch.tensor(3 * i + 2), VOCAB).double()
                )
            }
            for i, req in enumerate(batch)
        }
        out = _check_batched_and_chunked_parity(model, compiled, batch=batch, bindings=bindings, chunk_size=None)

        # Verify exact gradient parity against raw torch.autograd.grad
        for req, prompt in batch.items():
            captured = []
            hooks = [
                block.register_forward_hook(lambda _m, _a, h: captured.append(h))
                for block in model.decoder_blocks
            ]
            try:
                logits = model(prompt, single_layout(len(prompt)), {})
            finally:
                for hook in hooks:
                    hook.remove()
            metric = (logits[-1] * bindings[req]["target_diff"]).sum()
            ref_grads = torch.autograd.grad(metric, captured)
            for layer in range(DEPTH):
                assert torch.allclose(out[req].saves[f"h_{layer}"][0], captured[layer].detach(), atol=1e-10)
                assert torch.allclose(out[req].saves[f"g_{layer}"][0], ref_grads[layer], atol=1e-10)


# =============================================================================
# 10. GRADIENT: Alignment search (DAS)
#     Subspace rotation swap (apply) + cross-entropy backward (train)
# =============================================================================


@program
class DASApply:
    h_src: Tensor[("d",), "float64"]
    R: Tensor[("d", "k"), "float64"]

    @prefill
    def body(self, model, ctx):
        h = model.decoder_blocks[self.layer].output
        delta = ((self.h_src - h) @ self.R) @ self.R.T
        model.decoder_blocks[self.layer].output = torch.where(ctx.is_last_prompt, h + delta, h)


@program
class DASTrainStepViaBinding:
    """Single DAS training gradient step w.r.t. binding R (requires_grad=True)."""

    h_src: Tensor[("d",), "float64"]
    R: Tensor[("d", "k"), "float64"]
    target_onehot: Tensor[("vocab",), "float64"]

    @prefill
    def forward(self, model, ctx):
        keep_for_backward("R", self.R)
        h = model.decoder_blocks[self.layer].output
        delta = ((self.h_src - h) @ self.R) @ self.R.T
        model.decoder_blocks[self.layer].output = torch.where(ctx.is_last_prompt, h + delta, h)
        logp = model.logits.log_softmax(-1)
        loss = -(logp * self.target_onehot).sum(-1)
        backward_root("loss", loss)
        save("loss", loss)

    @backward(mode="standard_dx")
    def backward_pass(self, grads):
        save("grad_R", grads["R"])


@program
class DASTrainStepViaState:
    """In-engine stateful DAS training step storing R in State."""

    h_src: Tensor[("d",), "float64"]
    target_onehot: Tensor[("vocab",), "float64"]
    lr: Scalar["float64"]
    R = State(shape=(WIDTH, 4), dtype="float64", init=0.1)

    @prefill
    def forward(self, model, ctx, state):
        keep_for_backward("R", state["R"])
        h = model.decoder_blocks[self.layer].output
        delta = ((self.h_src - h) @ state["R"]) @ state["R"].T
        model.decoder_blocks[self.layer].output = torch.where(ctx.is_last_prompt, h + delta, h)
        logp = model.logits.log_softmax(-1)
        loss = -(logp * self.target_onehot).sum(-1)
        backward_root("loss", loss)
        save("loss", loss)

    @backward(mode="standard_dx")
    def backward_pass(self, state, grads):
        state["R"] = state["R"] - self.lr * grads["R"]
        save("grad_R", grads["R"])


class TestW10AlignmentSearchDAS:
    def test_das_apply_compiles_and_matches_reference(self):
        compiled = DASApply(layer=1).trace(schema=SCHEMA)
        assert isinstance(compiled, CompiledProgram), compiled
        c = compiled.contract
        assert c.prefill_factorizability is Factorizability.STATELESS
        assert c.prefill_kv_effect is KVEffect.OPAQUE_WRITE
        assert not c.needs_grad

        model = tiny_model()
        batch = prompts(5, 8, 3)
        gen = torch.Generator().manual_seed(53)
        k = 4
        bindings = {}
        for req in batch:
            q, _ = torch.linalg.qr(torch.randn(WIDTH, k, generator=gen, dtype=torch.float64))
            bindings[req] = {"h_src": torch.randn(WIDTH, generator=gen, dtype=torch.float64), "R": q}
        out = _check_batched_and_chunked_parity(model, compiled, batch=batch, bindings=bindings, chunk_size=2)

        # Verify against manual PyTorch hook
        for req, prompt in batch.items():
            h_src, R = bindings[req]["h_src"], bindings[req]["R"]

            def hook_fn(_m, _a, h, h_src=h_src, R=R):
                h_out = h.clone()
                h_out[-1] = h[-1] + ((h_src - h[-1]) @ R) @ R.T
                return h_out

            hook = model.decoder_blocks[1].register_forward_hook(hook_fn)
            try:
                with torch.no_grad():
                    logits = model(prompt, single_layout(len(prompt)), {})
            finally:
                hook.remove()
            assert out[req].tokens[0] == int(logits[-1].argmax())

    def test_das_train_via_binding_backward_parity(self):
        compiled = DASTrainStepViaBinding(layer=1).trace(schema=SCHEMA)
        assert isinstance(compiled, CompiledProgram), compiled
        c = compiled.contract
        assert c.prefill_factorizability is Factorizability.HOLISTIC
        assert c.prefill_kv_effect is KVEffect.OPAQUE_WRITE
        assert c.needs_grad
        assert c.backward_mode == "standard_dx"

        model = tiny_model()
        batch = prompts(5, 7, 3)
        gen = torch.Generator().manual_seed(59)
        k = 4
        bindings = {}
        for i, req in enumerate(batch):
            q, _ = torch.linalg.qr(torch.randn(WIDTH, k, generator=gen, dtype=torch.float64))
            bindings[req] = {
                "h_src": torch.randn(WIDTH, generator=gen, dtype=torch.float64),
                "R": q.detach().clone().requires_grad_(True),
                "target_onehot": F.one_hot(torch.tensor(5 * i + 2), VOCAB).double(),
            }
        out = _check_batched_and_chunked_parity(model, compiled, batch=batch, bindings=bindings, chunk_size=None)

        # Verify exact gradient parity against raw autograd
        for req, prompt in batch.items():
            h_src = bindings[req]["h_src"]
            R_ref = bindings[req]["R"].detach().clone().requires_grad_(True)
            target = bindings[req]["target_onehot"]

            def hook_fn(_m, _a, h, h_src=h_src, R_ref=R_ref):
                mask = torch.arange(len(h)) == len(h) - 1
                delta = ((h_src - h) @ R_ref) @ R_ref.T
                return torch.where(mask[:, None], h + delta, h)

            hook = model.decoder_blocks[1].register_forward_hook(hook_fn)
            try:
                logits = model(prompt, single_layout(len(prompt)), {})
            finally:
                hook.remove()
            loss = -(logits[-1].log_softmax(-1) * target).sum()
            (grad_R,) = torch.autograd.grad(loss, [R_ref])
            assert torch.allclose(out[req].saves["loss"][0], loss.detach(), atol=1e-10)
            assert torch.allclose(out[req].saves["grad_R"][0], grad_R, atol=1e-10)

    def test_das_train_via_state_compiles_but_state_lacks_requires_grad_at_runtime(self):
        # GAP: DASTrainStepViaState compiles & verifies cleanly, but StepExecutor._gather
        # creates State tensors with requires_grad=False (and ops.py has no requires_grad_
        # or trainable-state flag), so keep_for_backward("R", state["R"]) fails at runtime.
        compiled = DASTrainStepViaState(layer=1).trace(schema=SCHEMA)
        assert isinstance(compiled, CompiledProgram), compiled
        assert compiled.contract.needs_grad

        model = tiny_model()
        batch = prompts(5, 7)
        gen = torch.Generator().manual_seed(61)
        bindings = {
            req: {
                "h_src": torch.randn(WIDTH, generator=gen, dtype=torch.float64),
                "target_onehot": F.one_hot(torch.tensor(i + 1), VOCAB).double(),
                "lr": 1e-2,
            }
            for i, req in enumerate(batch)
        }
        with pytest.raises(RuntimeError, match="does not require grad"):
            run_program_on_model(model, compiled.ir, prompts=batch, bindings=bindings)


# =============================================================================
# 11. GRADIENT: Jacobian export
#     Batched VJP backward pass across layers -> host
# =============================================================================


@program
class JacobianExport:
    @prefill
    def forward(self, model):
        # Keep the full layer output (not h[-1], which creates a detached/off-graph slice
        # that downstream layers do not consume) and slice the gradient in @backward.
        keep_for_backward("h_src", model.decoder_blocks[self.src_layer].output)
        h_dst = model.decoder_blocks[self.dst_layer].output[-1]
        backward_root("h_dst", h_dst)

    @backward(mode="batched_vjp")
    def backward_pass(self, grads):
        export("jacobian_all_tokens", grads["h_src"])
        export("jacobian_last_token", grads["h_src"][-1])


class TestW11JacobianExport:
    def test_layer_to_layer_jacobian_export_backward_parity(self):
        compiled = JacobianExport(src_layer=0, dst_layer=2).trace(schema=SCHEMA)
        assert isinstance(compiled, CompiledProgram), compiled
        c = compiled.contract
        assert c.prefill_factorizability is Factorizability.HOLISTIC
        assert c.prefill_kv_effect is KVEffect.READ_ONLY
        assert c.needs_grad
        assert c.backward_mode == "batched_vjp"

        model = tiny_model()
        batch = prompts(5, 7, 3)
        out = _check_batched_and_chunked_parity(model, compiled, batch=batch, chunk_size=None)

        # Verify exact [T, WIDTH, WIDTH] and [WIDTH, WIDTH] Jacobians against torch.autograd.grad
        for req, prompt in batch.items():
            captured = {}
            hooks = [
                model.decoder_blocks[0].register_forward_hook(lambda _m, _a, h: captured.setdefault("src", h)),
                model.decoder_blocks[2].register_forward_hook(lambda _m, _a, h: captured.setdefault("dst", h)),
            ]
            try:
                model(prompt, single_layout(len(prompt)), {})
            finally:
                for hook in hooks:
                    hook.remove()
            dst_last = captured["dst"][-1]
            ref_all = torch.stack(
                [torch.autograd.grad(dst_last[k], captured["src"], retain_graph=True)[0] for k in range(WIDTH)],
                dim=1,
            )
            got_all = out[req].exports["jacobian_all_tokens"][0]
            got_last = out[req].exports["jacobian_last_token"][0]
            assert got_all.shape == (len(prompt), WIDTH, WIDTH)
            assert got_last.shape == (WIDTH, WIDTH)
            assert torch.allclose(got_all, ref_all, atol=1e-10)
            assert torch.allclose(got_last, ref_all[-1], atol=1e-10)


# =============================================================================
# 12. RECORD: Attention pattern
#     Internal T x T attention probabilities across every layer -> host
# =============================================================================


@program
class AttentionPatternAllLayers:
    @prefill
    def body(self, model):
        for layer in range(self.num_layers):
            probs = model.decoder_blocks[layer].mixer.kernel.probs()
            export(f"probs_{layer}", probs)


class TestW12AttentionPattern:
    def test_all_layers_attention_pattern_compiles_and_matches(self):
        compiled = AttentionPatternAllLayers(num_layers=DEPTH).trace(schema=SCHEMA)
        assert isinstance(compiled, CompiledProgram), compiled
        c = compiled.contract
        assert c.prefill_factorizability is Factorizability.HOLISTIC
        assert c.prefill_kv_effect is KVEffect.READ_ONLY
        assert not c.needs_grad
        assert c.prefill_observes

        model = tiny_model()
        batch = prompts(4, 8, 5)
        out = run_program_on_model(model, compiled.ir, prompts=batch)
        for req, prompt in batch.items():
            alone = run_program_on_model(model, compiled.ir, prompts={req: prompt})[req]
            for layer in range(DEPTH):
                batched_p = out[req].exports[f"probs_{layer}"][0]
                single_p = alone.exports[f"probs_{layer}"][0]
                T = len(prompt)
                assert batched_p.shape[0] == T and batched_p.shape[1] == HEADS
                assert torch.allclose(batched_p[..., :T], single_p, atol=1e-10)
                assert torch.all(batched_p[..., T:] == 0)
                assert torch.allclose(batched_p.sum(-1), torch.ones(T, HEADS, dtype=torch.float64), atol=1e-10)


# =============================================================================
# 13. RECORD: Activation export
#     Block residual (all prompt tokens, K in {1..L}) -> host/store
# =============================================================================


@program
class ActivationExportAllLayers:
    @prefill
    def body(self, model):
        for layer in range(self.num_layers):
            export(f"resid_{layer}", model.decoder_blocks[layer].output)


class TestW13ActivationExport:
    def test_all_layers_activation_export_parity_and_chunking(self):
        compiled = ActivationExportAllLayers(num_layers=DEPTH).trace(schema=SCHEMA)
        assert isinstance(compiled, CompiledProgram), compiled
        c = compiled.contract
        assert c.prefill_factorizability is Factorizability.STATELESS
        assert c.prefill_kv_effect is KVEffect.READ_ONLY
        assert not c.needs_grad
        assert c.prefill_observes

        model = tiny_model()
        batch = prompts(5, 9, 4)
        out = _check_batched_and_chunked_parity(model, compiled, batch=batch, chunk_size=3)
        for req, prompt in batch.items():
            resids = _capture_residuals(model, prompt)
            for layer in range(DEPTH):
                assert torch.allclose(out[req].exports[f"resid_{layer}"][0], resids[layer], atol=1e-10)


# =============================================================================
# 14. RECORD: Decode capture
#     Block residual (per decode step, K in {1..L}) -> host
# =============================================================================


@program
class DecodeCaptureAllLayers:
    @decode
    def body(self, model):
        for layer in range(self.num_layers):
            export(f"resid_{layer}", model.decoder_blocks[layer].output)


class TestW14DecodeCapture:
    def test_all_layers_decode_capture_parity_and_chunking(self):
        compiled = DecodeCaptureAllLayers(num_layers=DEPTH).trace(schema=SCHEMA)
        assert isinstance(compiled, CompiledProgram), compiled
        c = compiled.contract
        assert c.prefill_factorizability is Factorizability.STATELESS
        assert c.decode_factorizability is Factorizability.STATELESS
        assert c.prefill_kv_effect is KVEffect.READ_ONLY
        assert c.decode_kv_effect is KVEffect.READ_ONLY
        assert not c.needs_grad
        assert not c.prefill_observes

        model = tiny_model()
        batch = prompts(4, 7, 3)
        out = _check_batched_and_chunked_parity(model, compiled, batch=batch, max_new_tokens=5, chunk_size=2)
        for req in batch:
            for layer in range(DEPTH):
                assert len(out[req].exports[f"resid_{layer}"]) == 5
                assert all(t.shape == (1, WIDTH) for t in out[req].exports[f"resid_{layer}"])


# =============================================================================
# 15. CIRCUIT TRACER (Ameisen et al. 2025 attribution graphs)
#     Frozen attention probs + per-layer MLP->transcoder replacement with
#     detached error nodes + top-k logit batched_vjp attribution
# =============================================================================


@program
class CircuitTracerTopKLogits:
    """Multi-layer transcoder replacement + detached error + top-k logit batched_vjp.

    Note: because ops.py has no ``requires_grad_()`` to turn a detached error
    tensor into a differentiable leaf, we keep ``ffn_out = y_hat + err`` (whose
    gradient equals ``dL/d(err)`` since ``d(y_hat + err)/d(err) = I``) and save
    ``err`` for host-side ``err * g_ffn_out`` attribution.
    """

    W_enc: Tensor[("L", "F", "d"), "float64"]
    b_enc: Tensor[("L", "F"), "float64"]
    W_dec: Tensor[("L", "d", "F"), "float64"]
    b_dec: Tensor[("L", "d"), "float64"]
    theta: Scalar["float64"]

    @prefill
    def forward(self, model):
        for layer in range(self.num_layers):
            # Freeze attention probabilities (via exposed submodule; kernel sites are read-only)
            p = model.decoder_blocks[layer].mixer.probs.output
            model.decoder_blocks[layer].mixer.probs.output = p.detach()

            # Transcoder replacement on FFN with detached error node
            x = model.decoder_blocks[layer].ffn.input
            y = model.decoder_blocks[layer].ffn.output
            pre = F.linear(x, self.W_enc[layer], self.b_enc[layer])
            feat = torch.where(pre > self.theta, pre, 0.0)
            y_hat = F.linear(feat, self.W_dec[layer], self.b_dec[layer])
            err = (y - y_hat).detach()
            ffn_out = y_hat + err
            model.decoder_blocks[layer].ffn.output = ffn_out

            keep_for_backward(f"feat_{layer}", feat)
            keep_for_backward(f"ffn_out_{layer}", ffn_out)
            save(f"feat_{layer}", feat)
            save(f"err_{layer}", err)

        top_vals, top_idx = model.logits.topk(self.top_k)
        backward_root("top_logits", top_vals)
        save("top_idx", top_idx)

    @backward(mode="batched_vjp")
    def backward_pass(self, grads):
        for layer in reversed(range(self.num_layers)):
            export(f"g_feat_{layer}", grads[f"feat_{layer}"])
            export(f"g_err_{layer}", grads[f"ffn_out_{layer}"])


@program
class CircuitTracerDetachedErrLeafAttempt:
    """Keeping a detached error node directly fails at runtime (no requires_grad_ op)."""

    W_enc: Tensor[("F", "d"), "float64"]
    W_dec: Tensor[("d", "F"), "float64"]

    @prefill
    def forward(self, model):
        x = model.decoder_blocks[0].ffn.input
        y = model.decoder_blocks[0].ffn.output
        feat = F.linear(x, self.W_enc).relu()
        y_hat = F.linear(feat, self.W_dec)
        err = (y - y_hat).detach()
        model.decoder_blocks[0].ffn.output = y_hat + err
        keep_for_backward("err", err)
        backward_root("logit0", model.logits[0])

    @backward(mode="standard_dx")
    def backward_pass(self, grads):
        save("g_err", grads["err"])


@program
class CircuitTracerKernelFreezeAttempt:
    """Attempting to freeze a read-only kernel site directly."""

    @prefill
    def forward(self, model):
        p = model.decoder_blocks[0].mixer.kernel.probs()
        model.decoder_blocks[0].mixer.kernel.probs = p.detach()


class TestW15CircuitTracer:
    def test_multi_layer_transcoder_replacement_and_topk_vjp_parity(self):
        compiled = CircuitTracerTopKLogits(num_layers=DEPTH, top_k=3).trace(schema=SCHEMA)
        assert isinstance(compiled, CompiledProgram), compiled
        c = compiled.contract
        assert c.prefill_factorizability is Factorizability.HOLISTIC
        assert c.prefill_kv_effect is KVEffect.PURE_WRITE
        assert c.needs_grad
        assert c.backward_mode == "batched_vjp"

        model = tiny_model()
        batch = prompts(4, 6, 3)
        F_dim = 16
        gen = torch.Generator().manual_seed(67)
        bindings = {
            req: {
                "W_enc": torch.randn(DEPTH, F_dim, WIDTH, generator=gen, dtype=torch.float64) * 0.1,
                "b_enc": torch.zeros(DEPTH, F_dim, dtype=torch.float64),
                "W_dec": torch.randn(DEPTH, WIDTH, F_dim, generator=gen, dtype=torch.float64) * 0.1,
                "b_dec": torch.zeros(DEPTH, WIDTH, dtype=torch.float64),
                "theta": 0.05,
            }
            for req in batch
        }
        out = _check_batched_and_chunked_parity(model, compiled, batch=batch, bindings=bindings, chunk_size=None)

        # Verify forward equivalence (y_hat + (y - y_hat).detach() == y) and exact VJP parity
        for req, prompt in batch.items():
            b = bindings[req]
            with torch.no_grad():
                ref_logits = model(prompt, single_layout(len(prompt)), {})[-1]
            assert out[req].tokens[0] == int(ref_logits.argmax())

            feats, errs = [], []
            ffn_inputs: dict[int, torch.Tensor] = {}
            hooks = []
            for layer in range(DEPTH):
                hooks.append(
                    model.decoder_blocks[layer].mixer.probs.register_forward_hook(lambda _m, _a, p: p.detach())
                )
                hooks.append(
                    model.decoder_blocks[layer].ffn.register_forward_pre_hook(
                        lambda _m, args, l=layer: ffn_inputs.__setitem__(l, args[0]) or args
                    )
                )

                def ffn_hook(_m, _a, y, l=layer):
                    pre = F.linear(ffn_inputs[l], b["W_enc"][l], b["b_enc"][l])
                    feat = torch.where(pre > b["theta"], pre, 0.0)
                    y_hat = F.linear(feat, b["W_dec"][l], b["b_dec"][l])
                    err = (y - y_hat).detach().requires_grad_(True)
                    feats.append(feat)
                    errs.append(err)
                    return y_hat + err

                hooks.append(model.decoder_blocks[layer].ffn.register_forward_hook(ffn_hook))
            try:
                logits = model(prompt, single_layout(len(prompt)), {})[-1]
            finally:
                for hook in hooks:
                    hook.remove()
            top_vals = logits.topk(3).values
            for layer in range(DEPTH):
                ref_g_feat = torch.stack(
                    [torch.autograd.grad(top_vals[k], feats[layer], retain_graph=True)[0] for k in range(3)], dim=1
                )
                ref_g_err = torch.stack(
                    [torch.autograd.grad(top_vals[k], errs[layer], retain_graph=True)[0] for k in range(3)], dim=1
                )
                assert torch.allclose(out[req].exports[f"g_feat_{layer}"][0], ref_g_feat, atol=1e-10)
                assert torch.allclose(out[req].exports[f"g_err_{layer}"][0], ref_g_err, atol=1e-10)

    def test_keep_for_backward_on_detached_error_node_fails_at_runtime(self):
        # GAP: ops.py has no requires_grad_() / leaf stop-grad primitive, so keeping a
        # detached error node directly fails at runtime in StepExecutor._backward.
        compiled = CircuitTracerDetachedErrLeafAttempt().trace(schema=SCHEMA)
        assert isinstance(compiled, CompiledProgram), compiled
        model = tiny_model()
        batch = prompts(4, 6)
        gen = torch.Generator().manual_seed(71)
        bindings = {
            req: {
                "W_enc": torch.randn(8, WIDTH, generator=gen, dtype=torch.float64),
                "W_dec": torch.randn(WIDTH, 8, generator=gen, dtype=torch.float64),
            }
            for req in batch
        }
        with pytest.raises(RuntimeError, match="does not require grad"):
            run_program_on_model(model, compiled.ir, prompts=batch, bindings=bindings)

    def test_assigning_a_kernel_site_falls_back_as_read_only(self):
        result = CircuitTracerKernelFreezeAttempt().trace(schema=SCHEMA)
        assert isinstance(result, TraceFallback), result
        assert result.rule == "allowlist" and "read-only" in result.reason
