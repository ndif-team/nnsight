"""Pipeline-parallel behaviors on one real PP=2 engine.

Every test runs on the session's shared engine (``pp2_engine``): a trace
written against the client's meta tree, executed across two stages. The tests
cover the read, write, and save paths, then each shape of ``tracer.iter``
against the cross-stage transport. Where the failure mode of a shape is a wait
that never ends (the link's deadline), the test bounds the elapsed time well
inside that limit.
"""

import time

import nnsight
import pytest
import torch

from _support import EARLY, LATE, PROMPT, PROMPT_B, STALL_BOUND_S

pytestmark = pytest.mark.gpu


def _layer(model, index):
    return model.model.layers[index]


# ---------------------------------------------------------------------------
# Reads, writes, saves
# ---------------------------------------------------------------------------


def test_cross_stage_reads_and_logits(pp2_engine):
    model = pp2_engine
    with model.trace(PROMPT, temperature=0.0, max_tokens=1):
        early = _layer(model, EARLY).output.save()
        late = _layer(model, LATE).output.save()
        logits = model.logits.save()

    # Layer outputs are (hidden, residual) tuples on this model, and come back
    # as such from either stage, every slot a real tensor.
    for name, value in (("early", early), ("late", late)):
        assert isinstance(value, tuple) and len(value) == 2, (name, type(value))
        for slot in value:
            assert isinstance(slot, torch.Tensor), (name, type(slot))
            assert torch.isfinite(slot.float()).all(), name
    assert isinstance(logits, torch.Tensor) and logits.shape[-1] > 100_000 // 2
    assert model.tokenizer.decode(logits[-1].argmax(dim=-1)).strip() == "Paris"


def test_cross_stage_write_changes_logits(pp2_engine):
    model = pp2_engine
    with model.trace(PROMPT, temperature=0.0, max_tokens=1):
        clean = model.logits.save()
    with model.trace(PROMPT, temperature=0.0, max_tokens=1):
        # A stage-0-owned write, replicated on both ranks: applied by the owner,
        # absorbed by the non-owner.
        hidden = _layer(model, EARLY).output[0]
        _layer(model, EARLY).output = (hidden * 0,) + tuple(_layer(model, EARLY).output[1:])
        zeroed = model.logits.save()
    assert not torch.equal(clean, zeroed)


def test_a_module_two_stages_hold_is_read_from_the_stage_that_calls_it(pp2_engine):
    """The model ties its embeddings, so vLLM builds the token embedding on the
    first and the last stage and calls it on the first. The last stage's copy
    of the block, the one collected, is handed the first stage's value."""
    model = pp2_engine
    with model.trace(PROMPT, temperature=0.0, max_tokens=1):
        embedded = model.model.embed_tokens.output.save()
        late = _layer(model, LATE).output[0].save()
        logits = model.logits.save()
    assert isinstance(embedded, torch.Tensor) and embedded.shape == late.shape
    assert model.tokenizer.decode(logits[-1].argmax(dim=-1)).strip() == "Paris"


def test_a_raise_after_a_cross_stage_write_ends_only_its_request(pp2_engine):
    """A block that writes the last stage's samples and then raises fails its own
    request with its own error, on every stage, and the engine serves the next trace."""
    model = pp2_engine
    with pytest.raises(Exception) as info:
        with model.trace(PROMPT, temperature=0.0, max_tokens=3):
            model.samples = model.samples
            raise ValueError("raised after the write")
    assert "raised after the write" in str(info.value), info.value
    with model.trace(PROMPT, temperature=0.0, max_tokens=1):
        logits = model.logits.save()
    assert model.tokenizer.decode(logits[-1].argmax(dim=-1)).strip() == "Paris"


def test_local_read_after_a_downstream_force_fails_fast(pp2_engine):
    """Forcing a downstream layer parks the upstream rank's worker through the
    forward, so its later read of an upstream layer is out of order there. The
    downstream rank reads that same layer by pull, and the owner answers that
    its forward already ran past it. The trace fails with the out-of-order
    error well inside the pull timeout, and the engine serves the next trace."""
    model = pp2_engine
    t0 = time.time()
    with pytest.raises(Exception) as info:
        with model.trace(PROMPT, temperature=0.0, max_tokens=2):
            late = _layer(model, LATE).output[0].sum()
            early = _layer(model, EARLY).output[0].sum()
            total = (late + early).save()
    assert "ran past" in str(info.value) and f"layers.{EARLY}" in str(info.value), info.value
    assert time.time() - t0 < STALL_BOUND_S
    with model.trace(PROMPT, temperature=0.0, max_tokens=2):
        early = _layer(model, EARLY).output[0].sum()
        late = _layer(model, LATE).output[0].sum()
        total = (early + late).save()
    assert torch.isfinite(total)


def test_uses_of_a_remote_module_raise_naming_the_owner(pp2_engine):
    """On the stage that does not hold a module, a parameter read as an
    attribute raises and names the owning stage; its served values still cross
    stages."""
    model = pp2_engine

    with pytest.raises(Exception, match="lives on pipeline stage"):
        with model.trace(PROMPT, temperature=0.0, max_tokens=1):
            _layer(model, LATE).input_layernorm.weight
    with model.trace(PROMPT, temperature=0.0, max_tokens=1):
        normed = model.model.norm.output.save()
    hidden = normed[0] if isinstance(normed, tuple) else normed
    assert torch.isfinite(hidden.float()).all()


def test_param_pulls_a_remote_parameter_in_both_directions(pp2_engine):
    """``param(name)`` on a module the other stage owns returns that stage's
    tensor; the pulled copy equals the owner's own, so the merged value is the
    same whichever rank's copy the merge keeps."""
    model = pp2_engine
    with model.trace(PROMPT, temperature=0.0, max_tokens=1):
        late = _layer(model, LATE).input_layernorm.param("weight").float().abs().sum().save()
        early = _layer(model, EARLY).input_layernorm.param("weight").float().abs().sum().save()
    assert late > 0 and early > 0 and late != early
    # Qwen2.5-0.5B layer 20's input norm weight, measured on one GPU.
    assert float(late) == pytest.approx(1424.374, rel=1e-3)


def test_calling_a_remote_module_computes_the_owner_result(pp2_engine):
    """A call of a module the other stage owns runs here on the owner's
    state: the final norm and a late layer's MLP applied to an early layer's
    output give the values a single GPU gives (measured on one GPU)."""
    model = pp2_engine
    with model.trace(PROMPT, temperature=0.0, max_tokens=1):
        h = _layer(model, EARLY).output[0]
        normed = model.model.norm(h).float().norm().save()
        through_mlp = _layer(model, LATE).mlp(h).float().norm().save()
    assert float(normed) == pytest.approx(687.934, rel=1e-3)
    assert float(through_mlp) == pytest.approx(1853.443, rel=1e-3)


def test_hooked_call_of_a_remote_module_gives_the_same_value(pp2_engine):
    """``hook=True`` on a module the other stage owns runs the same local
    call; the meta copy's internals are not part of the tree, so only the
    call's value is observable."""
    model = pp2_engine
    with model.trace(PROMPT, temperature=0.0, max_tokens=1):
        out = _layer(model, EARLY).output
        plain, _ = model.model.norm(out[0], out[1])
        hooked, _ = model.model.norm(out[0], out[1], hook=True)
        same = torch.equal(plain, hooked)
        flag = torch.tensor(same).save()
    assert bool(flag)


def test_skip_of_a_remote_layer_applies_on_its_owner(pp2_engine):
    """A ``.skip()`` of a layer the other stage owns is applied there: the
    logits change, and the non-owning stage absorbs the skip."""
    model = pp2_engine
    with model.trace(PROMPT, temperature=0.0, max_tokens=1):
        clean = model.logits.save()
    with model.trace(PROMPT, temperature=0.0, max_tokens=1):
        previous = _layer(model, LATE - 1).output
        _layer(model, LATE).skip(previous)
        skipped = model.logits.save()
    assert not torch.equal(clean, skipped)


def test_cross_stage_inputs_read_carries_the_argument_structure(pp2_engine):
    """A layer's ``.inputs`` is ``((positions, hidden, residual), {})``, int64
    beside bf16 in a nested tuple. The downstream rank pulls an upstream
    layer's inputs in place, and a write computed from them changes the logits
    exactly as the same write computed from the known values does."""
    model = pp2_engine
    with model.trace(PROMPT, temperature=0.0, max_tokens=1):
        previous = _layer(model, EARLY - 1).output[0]
        structure = _layer(model, EARLY).inputs.save()
        (positions, hidden, residual), kwargs = structure
        # ``positions.max() + 1`` is the token count; ``hidden`` is the
        # previous layer's output, so ``drift`` is zero.
        scale = float(positions.max() + 1)
        drift = float((hidden - previous).abs().max())
        late = _layer(model, LATE).output
        _layer(model, LATE).output = (late[0] * (scale + drift),) + tuple(late[1:])
        pulled = model.logits.save()

    (positions, hidden, residual), kwargs = structure
    n_tokens = positions.shape[0]
    assert positions.dtype == torch.int64 and positions.tolist() == list(range(n_tokens))
    assert hidden.dtype == torch.bfloat16 and residual.shape == hidden.shape and kwargs == {}

    with model.trace(PROMPT, temperature=0.0, max_tokens=1):
        late = _layer(model, LATE).output
        _layer(model, LATE).output = (late[0] * float(n_tokens),) + tuple(late[1:])
        reference = model.logits.save()
    assert torch.equal(pulled, reference)


def test_bounded_loop_saves_each_step(pp2_engine):
    model = pp2_engine
    with model.trace(PROMPT, temperature=0.0, max_tokens=4) as tracer:
        steps = nnsight.save([])
        for _ in tracer.iter[:4]:
            steps.append(_layer(model, LATE).output[0])
    assert len(steps) == 4
    assert all(isinstance(step, torch.Tensor) for step in steps)


def test_an_exported_layer_of_each_stage_reads_back_as_saved(pp2_engine):
    """``export()`` of a layer each stage holds, beside a read of the same
    layer: the file holds what the read returned, whichever stage wrote it,
    and at every decode step."""
    from nnsight.modeling.vllm.store import read

    model = pp2_engine
    with model.trace(PROMPT, temperature=0.0, max_tokens=3) as tracer:
        handles, kept = nnsight.save([]), nnsight.save([])
        for _ in tracer.iter[:3]:
            for index in (EARLY, LATE):
                handles.append(_layer(model, index).export(lambda out: out[0]))
                kept.append(_layer(model, index).output[0].clone())
    model.export_flush()
    assert len(handles) == len(kept) == 6
    assert len({tuple(handle["key"]) for handle in handles}) == 6
    for handle, tensor in zip(handles, kept):
        assert torch.equal(read(handle), tensor.cpu())


def test_a_whole_tuple_output_exports_as_its_tensors(pp2_engine):
    from nnsight.modeling.vllm.store import read

    model = pp2_engine
    with model.trace(PROMPT, temperature=0.0, max_tokens=1):
        handle = nnsight.save(_layer(model, EARLY).export())
        hidden, residual = _layer(model, EARLY).output
        hidden, residual = hidden.clone().save(), residual.clone().save()
    model.export_flush()
    first, second = read(handle)
    assert torch.equal(first, hidden.cpu()) and torch.equal(second, residual.cpu())


def test_cache_unions_both_stages(pp2_engine):
    model = pp2_engine
    with model.trace(PROMPT, temperature=0.0, max_tokens=1) as tracer:
        cache = tracer.cache(modules=[_layer(model, EARLY), _layer(model, LATE)]).save()
    assert sorted(cache.keys()) == [f"model.model.layers.{EARLY}", f"model.model.layers.{LATE}"]


# ---------------------------------------------------------------------------
# tracer.iter shapes against the pull machinery
# ---------------------------------------------------------------------------


def test_two_cross_stage_reads_per_step_match_across_traces(pp2_engine):
    """The second read of a pinned step's body names the same round as the
    first, whatever the engine's history: the same block returns the same
    values on a fresh and on a warmed engine."""
    model = pp2_engine

    def run():
        with model.trace(PROMPT, temperature=0.0, max_tokens=3) as tracer:
            vals = nnsight.save([])
            for _ in tracer.iter[:3]:
                a = _layer(model, LATE).output[0]
                b = _layer(model, LATE + 1).output[0]
                vals.append(float(a.sum()) + float(b.sum()))
        return list(vals)

    first, second = run(), run()
    assert len(first) == 3 and first == second, (first, second)


def test_bounded_loop_over_an_upstream_layer_completes(pp2_engine):
    """On the downstream rank the body's force is an upstream pull; a force for
    a round this rank has not opened parks and is served once that round runs."""
    model = pp2_engine
    t0 = time.time()
    with model.trace(PROMPT, temperature=0.0, max_tokens=4) as tracer:
        hs = nnsight.save([])
        for _ in tracer.iter[:4]:
            hs.append(float(_layer(model, EARLY).output[0].sum()))
    assert len(hs) == 4 and time.time() - t0 < STALL_BOUND_S


def test_open_loop_with_per_step_pulls_ends_with_the_run(pp2_engine):
    model = pp2_engine
    t0 = time.time()
    with model.trace(PROMPT, temperature=0.0, max_tokens=4) as tracer:
        hs = nnsight.save([])
        for _ in tracer.iter[:]:
            hs.append(float(_layer(model, LATE).output[0].sum()))
    assert len(hs) == 4 and time.time() - t0 < STALL_BOUND_S


def test_bounded_loop_past_generation_end_keeps_reached_steps(pp2_engine):
    """A loop asking for more steps than the request generates keeps the
    reached steps' values; the pulls it parked for rounds that never ran are
    unwound at collect, not waited on. The engine worker warns about the cut
    loop in its own process, so the client sees the values and no error."""
    model = pp2_engine
    t0 = time.time()
    with model.trace(PROMPT, temperature=0.0, max_tokens=4) as tracer:
        hs = nnsight.save([])
        for _ in tracer.iter[:8]:
            hs.append(float(_layer(model, LATE).output[0].sum()))
    assert len(hs) == 4 and time.time() - t0 < STALL_BOUND_S


def test_per_step_pulls_in_both_directions(pp2_engine):
    """Each step forces one value from each stage, so at generation end both
    ranks hold a parked pull of the other stage."""
    model = pp2_engine
    t0 = time.time()
    with model.trace(PROMPT, temperature=0.0, max_tokens=4) as tracer:
        pairs = nnsight.save([])
        for _ in tracer.iter[:]:
            early = float(_layer(model, EARLY).output[0].sum())
            late = float(_layer(model, LATE).output[0].sum())
            pairs.append((early, late))
    assert len(pairs) == 4 and time.time() - t0 < STALL_BOUND_S


def test_bounded_loop_with_pulls_in_both_directions(pp2_engine):
    """A bounded loop runs ahead of the model, so its upstream force for the
    next round parks; at the next step start that round has been produced by
    the upstream stage and the pull completes before this rank's own visit
    of the layer the peer is pulling."""
    model = pp2_engine
    t0 = time.time()
    with model.trace(PROMPT, temperature=0.0, max_tokens=4) as tracer:
        pairs = nnsight.save([])
        for _ in tracer.iter[:4]:
            early = float(_layer(model, EARLY).output[0].sum())
            late = float(_layer(model, LATE).output[0].sum())
            pairs.append((early, late))
    assert len(pairs) == 4 and time.time() - t0 < STALL_BOUND_S


def test_a_finished_request_leaves_a_concurrent_one_running(pp2_engine):
    """Collect for the short invoke's request serves only that request's
    workers; the long invoke's per-step pulls continue to their own end."""
    model = pp2_engine
    t0 = time.time()
    with model.trace(temperature=0.0) as tracer:
        with tracer.invoke(PROMPT, max_tokens=2):
            short_logits = model.logits.save()
        with tracer.invoke(PROMPT_B, max_tokens=8):
            vals = nnsight.save([])
            for _ in tracer.iter[:8]:
                x = _layer(model, LATE).output[0]
                y = _layer(model, LATE + 1).output[0]
                vals.append(float(x.sum()) + float(y.sum()))
    assert len(vals) == 8 and time.time() - t0 < STALL_BOUND_S
    assert isinstance(short_logits, torch.Tensor)


# ---------------------------------------------------------------------------
# Registered blocks
# ---------------------------------------------------------------------------


def test_registered_block_saves_a_remote_layer_for_every_request(pp2_engine):
    """A block installed with ``model.edit()`` runs on every rank for every
    request; a value it saves from a stage-1 layer comes home real from the
    owning stage, sized to the request's own prompt. A prompt the engine has
    not seen, so no prefix is served from the cache."""
    model = pp2_engine
    prompts = ["Registered blocks run for every request the engine handles", "A"]
    with model.edit() as (tracer, registration):
        hidden = _layer(model, LATE).output[0].save()
    try:
        outputs = model.generate(prompts, max_tokens=2, temperature=0.0, ignore_eos=True)
        assert len(outputs) == len(prompts)
        for output in outputs:
            value = output.saves["hidden"]
            assert isinstance(value, torch.Tensor), type(value)
            assert value.shape[0] == len(output.prompt_token_ids), (value.shape, len(output.prompt_token_ids))
    finally:
        registration.clear()


# ---------------------------------------------------------------------------
# Lifecycle
# ---------------------------------------------------------------------------


def test_every_rank_releases_finished_workers(pp2_engine):
    """A request with cross-stage pulls on every step finishes; afterwards no
    rank tracks it: workers, their saved tensors, and their pull records go
    with the request."""
    model = pp2_engine
    with model.trace(PROMPT, temperature=0.0, max_tokens=3) as tracer:
        hs = nnsight.save([])
        for _ in tracer.iter[:3]:
            hs.append(float(_layer(model, LATE).output[0].sum()))
    assert len(hs) == 3
    counts = model.vllm_entrypoint.llm_engine.collective_rpc("nnsight_request_count")
    assert len(counts) == 2 and all(count == 0 for count in counts), counts


def test_tracer_result_is_not_filed_on_the_other_stages(pp2_engine):
    """``tracer.result`` is each stage's own: it is not sent to the others, where
    it would arrive after the request was retired and stay for the engine's life."""
    model = pp2_engine
    with model.trace(PROMPT, temperature=0.0, max_tokens=2) as tracer:
        result = tracer.result.save()
    assert result is not None
    # A further request carries anything a stage still had to send.
    with model.trace(PROMPT, temperature=0.0, max_tokens=1):
        model.logits.save()
    filed = model.vllm_entrypoint.llm_engine.collective_rpc("nnsight_pipeline_filed")
    assert len(filed) == 2 and all(count == 0 for count in filed), filed


# ---------------------------------------------------------------------------
# Reads the block only saves: no transfer during the run, filled at collect
# ---------------------------------------------------------------------------


def test_save_only_reads_of_both_stages_come_back_filled(pp2_engine):
    """A read that is only saved is bound to a placeholder on the stage that
    does not hold it and filled from the holding stage's copy at collect, in
    both directions; the values equal the ones a consumed read carries over."""
    model = pp2_engine
    with model.trace(PROMPT, temperature=0.0, max_tokens=1):
        early = _layer(model, EARLY).output[0].save()
        late = _layer(model, LATE).output[0].save()
        logits = model.logits.save()
    with model.trace(PROMPT, temperature=0.0, max_tokens=1):
        early_used = _layer(model, EARLY).output[0].clone().save()
        late_used = _layer(model, LATE).output[0].clone().save()
    for value in (early, late, logits):
        assert isinstance(value, torch.Tensor), type(value)
    assert torch.equal(early.cpu(), early_used.cpu())
    assert torch.equal(late.cpu(), late_used.cpu())
    assert model.tokenizer.decode(logits[-1].argmax(dim=-1)).strip() == "Paris"


def test_per_step_saves_of_the_last_stage_logits_complete(pp2_engine):
    """A loop that only saves each step's logits is not held at any step
    start; every step's value is filled at collect."""
    model = pp2_engine
    t0 = time.time()
    with model.trace(PROMPT, temperature=0.0, max_tokens=5, ignore_eos=True) as tracer:
        steps = nnsight.save([])
        for _ in tracer.iter[:5]:
            steps.append(model.logits[-1])
    assert len(steps) == 5 and time.time() - t0 < STALL_BOUND_S
    assert all(isinstance(step, torch.Tensor) for step in steps)
    assert model.tokenizer.decode(steps[0].argmax(dim=-1)).strip() == "Paris"


def test_save_only_loop_past_generation_end_keeps_reached_steps(pp2_engine):
    """A save-only loop asking for more steps than the run makes keeps the
    reached steps on every stage alike, so every placeholder is filled."""
    model = pp2_engine
    t0 = time.time()
    with model.trace(PROMPT, temperature=0.0, max_tokens=4) as tracer:
        hs = nnsight.save([])
        for _ in tracer.iter[:8]:
            hs.append(_layer(model, LATE).output[0])
    assert len(hs) == 4 and time.time() - t0 < STALL_BOUND_S
    assert all(isinstance(h, torch.Tensor) for h in hs)


def test_a_save_only_read_beside_a_consumed_one_keeps_both_right(pp2_engine):
    """The saved read is not pushed and the consumed one is; the pushed items
    for the location are still taken in order."""
    model = pp2_engine
    with model.trace(PROMPT, temperature=0.0, max_tokens=2, ignore_eos=True) as tracer:
        kept = nnsight.save([])
        sums = nnsight.save([])
        for _ in tracer.iter[:2]:
            kept.append(_layer(model, LATE).output[0])
            sums.append(float(_layer(model, LATE).output[1].float().sum()))
    assert len(kept) == 2 and len(sums) == 2
    assert all(isinstance(h, torch.Tensor) for h in kept)


def test_a_save_only_read_of_inputs_keeps_the_argument_structure(pp2_engine):
    """A layer's ``.inputs``, saved and not used, is filled from the stage that
    holds the layer with its whole ``((positions, hidden, residual), {})``."""
    model = pp2_engine
    with model.trace(PROMPT, temperature=0.0, max_tokens=1):
        early = _layer(model, EARLY).inputs.save()
        late = _layer(model, LATE).inputs.save()
    for structure in (early, late):
        (positions, hidden, residual), kwargs = structure
        assert positions.dtype == torch.int64 and positions.tolist() == list(range(positions.shape[0]))
        assert hidden.dtype == torch.bfloat16 and residual.shape == hidden.shape and kwargs == {}


def test_a_used_read_of_the_last_stage_in_the_last_round_is_collected_from_that_stage(pp2_engine):
    """The first stage's copy of the block cannot take a later stage's value of
    the request's last round; the last stage's copy computes the line and the
    value comes home from it, with no error."""
    model = pp2_engine
    with model.trace(PROMPT, temperature=0.0, max_tokens=1):
        total = float(_layer(model, LATE).output[0].float().sum()).save()
        logits = model.logits.save()
    assert isinstance(total, float) and total == total  # a number, not NaN
    assert model.tokenizer.decode(logits[-1].argmax(dim=-1)).strip() == "Paris"
