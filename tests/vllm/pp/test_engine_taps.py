"""Cross-stage values at PP=2 on an engine that replays piecewise CUDA graphs (``taps``).

A stage before the last waits for the backward exchange only on a step where
one of its workers needs a later stage's value of it. These run the three
kinds of worker that make it wait (a vectorized edit's first run, a
per-request trace, a ``_form="batched"`` edit) on an engine whose forward
dictionary comes out of a replayed graph.
"""

import os

import nnsight
import pytest
import torch

from _support import EARLY, LATE, MODEL, free_gpus

pytestmark = pytest.mark.gpu

PROMPTS = ["Hello world", "The capital of France is"]


@pytest.fixture(scope="module")
def tapped():
    gpus = free_gpus()
    if len(gpus) < 2:
        pytest.skip(f"PP=2 needs 2 free GPUs, found {gpus}")
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(gpus[:2])
    from nnsight.modeling.vllm import VLLM

    return VLLM(
        MODEL,
        pipeline_parallel_size=2,
        taps=[f"model.layers.{EARLY}.output", f"model.layers.{LATE}.output"],
        gpu_memory_utilization=0.35,
        max_model_len=256,
        dispatch=True,
    )


def test_vectorized_edits_installed_one_after_another_save_every_step(tapped):
    model = tapped
    early, late = model.model.layers[EARLY], model.model.layers[LATE]
    probe = torch.randn(model.model.config.hidden_size)
    try:
        with model.edit(name="steer", _form="vectorized") as (tracer, _):
            for _ in tracer.all():
                score = (early.output[0][-1:].float() @ probe.to(early.output[0].device))[0]
                hidden = late.output[0]
                hidden[-1:] += torch.where(score > 0.0, torch.ones_like(hidden[-1:]), torch.zeros_like(hidden[-1:]))
        (steered,) = model.generate(PROMPTS[:1], max_tokens=6, temperature=0.0, ignore_eos=True, edits=["steer"])
        assert len(steered.outputs[0].token_ids) == 6
        model.clear_edits()

        with model.edit(name="logits", _form="vectorized") as (tracer, _):
            rows = nnsight.save([])
            for _ in tracer.all():
                score = (early.output[0][-1:].float() @ probe.to(early.output[0].device))[0]
                hidden = late.output[0]
                hidden[-1:] += torch.where(score > 0.0, torch.ones_like(hidden[-1:]), torch.zeros_like(hidden[-1:]))
                rows.append(model.logits[-1:].cpu())
        outputs = model.generate(PROMPTS, max_tokens=4, temperature=0.0, ignore_eos=True, edits=["logits"])
        assert [len(output.saves["rows"]) for output in outputs] == [4, 4]
        for output in outputs:
            # Each step's saved logits are the ones its sampled token came from.
            assert [int(row.argmax()) for row in output.saves["rows"]] == list(output.outputs[0].token_ids)
    finally:
        model.clear_edits()


def test_a_later_stage_value_carried_to_the_earlier_stage_a_step_later_changes_the_forward(tapped):
    model = tapped
    early, late = model.model.layers[EARLY], model.model.layers[LATE]

    with model.trace(PROMPTS[1], max_tokens=6, temperature=0.0, ignore_eos=True) as tracer:
        for _ in tracer.iter[3]:
            clean_late3 = nnsight.save(late.output[0][-1:].clone())
        for _ in tracer.iter[4]:
            clean_early4 = nnsight.save(early.output[0][-1:].clone())
            clean_late4 = nnsight.save(late.output[0][-1:].clone())

    with model.trace(PROMPTS[1], max_tokens=6, temperature=0.0, ignore_eos=True) as tracer:
        for _ in tracer.iter[3]:
            late3 = nnsight.save(late.output[0][-1:].clone())
        for _ in tracer.iter[4]:
            hidden = early.output[0]
            hidden[-1:] += late3.to(hidden.device)
            early4 = nnsight.save(hidden[-1:].clone())
            late4 = nnsight.save(late.output[0][-1:].clone())

    assert torch.equal(late3, clean_late3)
    assert torch.equal(early4, clean_early4 + late3)
    # Only the earlier stage's copy writes the layer it holds; the later layer moves only if it did.
    assert not torch.allclose(late4, clean_late4)


def test_a_batched_edit_carries_its_state_from_the_later_stage_into_the_next_steps_earlier_layer(tapped):
    model = tapped
    early, late = model.model.layers[EARLY], model.model.layers[LATE]
    try:
        for name, carry in (("watch", False), ("carry", True)):
            with model.edit(name=name, _form="batched") as (tracer, _):
                batch = tracer.batch
                hidden = early.output[0]
                for i, request_id in enumerate(batch.req_ids):
                    previous = batch.state.get(request_id)
                    if carry and previous is not None:
                        hidden[batch.ends[i]] += previous
                rows = late.output[0][batch.ends]
                for i, request_id in enumerate(batch.req_ids):
                    batch.state[request_id] = rows[i].clone()
                batch.append("late", rows.float().cpu())
        watched = model.generate(PROMPTS, max_tokens=4, temperature=0.0, ignore_eos=True, edits=["watch"])
        carried = model.generate(PROMPTS, max_tokens=4, temperature=0.0, ignore_eos=True, edits=["carry"])
    finally:
        model.clear_edits()

    for clean, edited in zip(watched, carried):
        assert len(clean.saves["late"]) == len(edited.saves["late"]) == 4
        assert torch.equal(clean.saves["late"][0], edited.saves["late"][0])
        assert not torch.allclose(clean.saves["late"][1], edited.saves["late"][1])
