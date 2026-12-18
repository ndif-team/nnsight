"""Streaming monoid lowering of a prefill for chunked prefill, checked against whole-prompt runs."""

from __future__ import annotations

import pytest
import torch

from _nnengine_tiny import SCHEMA, LogitLens, PooledReadout, Steer, attribution, prompts, single_layout, tiny_model
from nnsight.nnengine import (
    BatchLayout,
    MonoidSpec,
    StepExecutor,
    deserialize_continuation,
    lower_chunked_prefill,
    prefill,
    program,
    run_program_on_model,
    save,
    serialize_continuation,
    trace_program,
)
from nnsight.nnengine.chunk_lower import finalize_stats, identity_stats, merge_stats, partial_stats
from test_nnengine_part1 import CenteredRows, KernelReader, MedianReader

pytestmark = pytest.mark.filterwarnings("ignore:index_reduce")


def test_plan_lists_monoids_and_the_nodes_that_complete_at_the_last_chunk():
    ir = trace_program(PooledReadout(layer=0))
    plan = lower_chunked_prefill(ir)
    assert [(m.reduce, m.dim) for m in plan.monoids] == [
        ("mean", 0), ("var", 0), ("std", 0), ("sum", 0), ("amax", 0), ("amin", None), ("max", 0),
    ]
    nodes = ir.prefill.nodes
    assert all(n.id in plan.final_nodes for n in nodes if n.op == "save")
    gated_write = nodes[-1]
    assert gated_write.op == "write_site" and gated_write.id not in plan.final_nodes


def test_stateless_prefill_runs_unchanged_in_every_chunk():
    plan = lower_chunked_prefill(trace_program(Steer(layer=1)))
    assert plan.monoids == () and plan.final_nodes == frozenset()


@pytest.mark.parametrize("bound", [KernelReader(), MedianReader(), CenteredRows(), attribution("standard_dx")(layer=0, cut=False)])
def test_whole_prompt_programs_have_no_chunked_plan(bound):
    assert lower_chunked_prefill(trace_program(bound)) is None


def _assert_same(left: dict, right: dict, *, atol: float) -> None:
    for req in left:
        assert left[req].tokens == right[req].tokens
        assert left[req].saves.keys() == right[req].saves.keys()
        for name, values in left[req].saves.items():
            for a, b in zip(values, right[req].saves[name], strict=True):
                assert a.dtype == b.dtype and torch.allclose(a.double(), b.double(), atol=atol), (req, name)


@pytest.mark.parametrize("chunk_size", [1, 2, 3, 5])
def test_chunked_streaming_matches_whole_prompt_and_single_requests(chunk_size):
    model, ir = tiny_model(), trace_program(PooledReadout(layer=1))
    batch = prompts(7, 4, 9)
    whole = run_program_on_model(model, ir, prompts=batch, max_new_tokens=2)
    chunked = run_program_on_model(model, ir, prompts=batch, chunk_size=chunk_size, max_new_tokens=2)
    single = {req: run_program_on_model(model, ir, prompts={req: p}, chunk_size=chunk_size, max_new_tokens=2)[req] for req, p in batch.items()}
    _assert_same(whole, chunked, atol=1e-10)
    _assert_same(whole, single, atol=1e-10)


def test_streaming_statistics_equal_torch_on_the_captured_layer():
    model, ir = tiny_model(), trace_program(PooledReadout(layer=1))
    prompt = prompts(8)["req0"]
    captured = {}
    hook = model.decoder_blocks[1].register_forward_hook(lambda _m, _a, out: captured.setdefault("h", out.detach()))
    with torch.no_grad():
        model(prompt, single_layout(len(prompt)), {})
    hook.remove()
    h = captured["h"]
    saves = run_program_on_model(model, ir, prompts={"req0": prompt}, chunk_size=3)["req0"].saves
    expected = {
        "mean": h.mean(0), "var": h.var(0), "std": h.std(0, correction=0), "sum": h.sum(0), "amax": h.amax(0),
        "min_all": h.min(), "max_values": h.max(0).values, "max_where": h.max(0).indices,
        "pooled_logits": model.output_projection(model.final_norm(h.mean(0))),
    }
    for name, value in expected.items():
        assert torch.allclose(saves[name][0].double(), value.double(), atol=1e-10), name


def test_logit_lens_is_identical_chunked_and_whole():
    model, ir = tiny_model(), trace_program(LogitLens(layer=2))
    batch = prompts(6, 11)
    _assert_same(run_program_on_model(model, ir, prompts=batch), run_program_on_model(model, ir, prompts=batch, chunk_size=4), atol=1e-10)


@pytest.mark.parametrize("reduce", ["sum", "mean", "var", "std", "amax", "amin", "max", "min"])
@pytest.mark.parametrize("dim", [0, None])
def test_merged_chunk_statistics_equal_one_pass(reduce, dim):
    if reduce in ("max", "min") and dim is None:
        return  # traced as amax/amin
    generator = torch.Generator().manual_seed(4)
    rows = torch.randint(-3, 4, (12, 5), generator=generator).double()  # small integers: ties in max/min
    owner = torch.tensor([0] * 7 + [1] * 5)
    spec = MonoidSpec(node_id=0, reduce=reduce, dim=dim, correction=1.0)
    positions = torch.cat([torch.arange(7), torch.arange(5)])
    whole = finalize_stats(partial_stats(rows, spec=spec, owner=owner, positions=positions, size=2), spec=spec, dtype=rows.dtype)
    acc = None
    parts = [(slice(0, 3), slice(7, 9)), (slice(3, 7), slice(9, 12))]  # two chunks of each request
    for first, second in parts:
        index = torch.cat([torch.arange(12)[first], torch.arange(12)[second]])
        part = partial_stats(rows[index], spec=spec, owner=owner[index], positions=positions[index], size=2)
        acc = merge_stats(acc if acc is not None else identity_stats(part, spec=spec), part, spec=spec)
    merged = finalize_stats(acc, spec=spec, dtype=rows.dtype)
    for a, b in zip(whole if isinstance(whole, tuple) else (whole,), merged if isinstance(merged, tuple) else (merged,)):
        assert torch.allclose(a.double(), b.double(), atol=1e-12)


def _streamed(rows, chunks, *, reduce, dim, positions, owner, size):
    spec = MonoidSpec(node_id=0, reduce=reduce, dim=dim, correction=1.0)
    acc = None
    for index in chunks:
        part = partial_stats(rows[index], spec=spec, owner=owner[index], positions=positions[index], size=size)
        acc = merge_stats(acc if acc is not None else identity_stats(part, spec=spec), part, spec=spec)
    out = finalize_stats(acc, spec=spec, dtype=rows.dtype)
    return out if isinstance(out, tuple) else (out,)


def _torch_reduce(rows, reduce, dim):
    out = getattr(rows, reduce)() if dim is None else getattr(rows, reduce)(dim)
    return (out.values, out.indices) if reduce in ("max", "min") and dim is not None else (out,)


@pytest.mark.parametrize("dtype", [torch.float64, torch.int64, torch.int32])
@pytest.mark.parametrize("reduce", ["max", "min"])
def test_first_chunk_overwrites_the_identity_on_a_tie(dtype, reduce):
    # Every row equals the identity of a max (-inf, iinfo.min) or a min (+inf, iinfo.max); the prompt resumes at position 5.
    low = reduce == "max"
    fill = (float("-inf") if low else float("inf")) if dtype.is_floating_point else (torch.iinfo(dtype).min if low else torch.iinfo(dtype).max)
    rows = torch.full((6, 3), fill, dtype=dtype)
    positions, owner = torch.arange(5, 11), torch.zeros(6, dtype=torch.long)
    values, where = _streamed(rows, [torch.arange(0, 2), torch.arange(2, 6)], reduce=reduce, dim=0, positions=positions, owner=owner, size=1)
    assert torch.equal(values[0], rows[0]) and where.tolist() == [[5, 5, 5]]


@pytest.mark.parametrize(("reduce", "dim"), [("max", 0), ("min", 0), ("amax", 0), ("amin", 0), ("amax", None), ("amin", None)])
def test_bool_rows_stream_like_torch(reduce, dim):
    rows = torch.tensor([[False, False, True], [False, True, False], [False, False, True], [False, True, True]])
    positions, owner = torch.arange(4), torch.zeros(4, dtype=torch.long)
    streamed = _streamed(rows, [torch.arange(0, 1), torch.arange(1, 4)], reduce=reduce, dim=dim, positions=positions, owner=owner, size=1)
    for got, want in zip(streamed, _torch_reduce(rows, reduce, dim), strict=True):
        assert torch.equal(got[0], want)


@pytest.mark.parametrize(("reduce", "dim"), [("mean", 0), ("var", 0), ("std", None), ("amax", 0), ("max", 0), ("min", 0)])
def test_a_chunk_without_rows_for_a_request_leaves_its_statistics_unchanged(reduce, dim):
    # Request 1 has no rows in the first chunk; every value is negative, so an empty chunk's zeros would win a max.
    rows = -1 - torch.rand(9, 4, generator=torch.Generator().manual_seed(5), dtype=torch.float64)
    owner = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1, 1])
    positions = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3, 4])
    chunks = [torch.tensor([0, 1]), torch.tensor([2, 3, 4, 5, 6, 7, 8])]
    streamed = _streamed(rows, chunks, reduce=reduce, dim=dim, positions=positions, owner=owner, size=2)
    for g in (0, 1):
        for got, want in zip(streamed, _torch_reduce(rows[owner == g], reduce, dim), strict=True):
            assert not got[g].double().isnan().any() and torch.allclose(got[g].double(), want.double(), atol=1e-12)


@pytest.mark.parametrize("reduce", ["max", "min"])
def test_nan_rows_propagate_with_the_first_nan_position(reduce):
    rows = torch.tensor([[1.0, 2.0], [float("nan"), 0.5], [3.0, float("nan")], [float("nan"), 9.0], [0.0, float("nan")]], dtype=torch.float64)
    positions, owner = torch.arange(5), torch.zeros(5, dtype=torch.long)
    values, where = _streamed(rows, [torch.arange(0, 2), torch.arange(2, 5)], reduce=reduce, dim=0, positions=positions, owner=owner, size=1)
    expected = getattr(rows, reduce)(0)
    assert torch.equal(values[0].isnan(), expected.values.isnan()) and torch.equal(where[0], expected.indices)


def _chunk_layout(prompts_: dict, starts: dict, size: int) -> tuple[torch.Tensor, BatchLayout]:
    pieces = {req: p[starts[req] : starts[req] + size] for req, p in prompts_.items()}
    ends = torch.tensor([len(piece) for piece in pieces.values()]).cumsum(0).tolist()
    layout = BatchLayout(
        req_ids=tuple(pieces),
        spans=tuple(zip([0, *ends[:-1]], ends)),
        prompt_lengths=tuple(len(p) for p in prompts_.values()),
        chunk_starts=tuple(starts[req] for req in pieces),
    )
    return torch.cat(list(pieces.values())), layout


def test_accumulators_resume_from_a_serialized_continuation():
    model, ir = tiny_model(), trace_program(PooledReadout(layer=0))
    batch = prompts(6, 6)
    kv: dict = {}
    first = StepExecutor(model, ir)
    ids, layout = _chunk_layout(batch, {req: 0 for req in batch}, 4)
    first.step(input_ids=ids, layout=layout, bindings={req: {} for req in batch}, kv=kv)
    wire = {req: serialize_continuation(state=state) for req, state in first.continuations.items()}
    assert all(any(key.startswith("__acc") for key in state.state) for state in first.continuations.values())
    resumed = StepExecutor(model, ir)
    resumed.continuations = {req: deserialize_continuation(payload=payload, device=torch.device("cpu")) for req, payload in wire.items()}
    ids, layout = _chunk_layout(batch, {req: 4 for req in batch}, 4)
    result = resumed.step(input_ids=ids, layout=layout, bindings={req: {} for req in batch}, kv=kv)
    whole = run_program_on_model(model, ir, prompts=batch)
    for req in batch:
        for name in ("mean", "var", "max_where", "pooled_logits"):
            assert torch.allclose(result.saves[req][name].double(), whole[req].saves[name][0].double(), atol=1e-10)


def test_a_whole_prompt_program_refuses_a_partial_prompt_step():
    model, ir = tiny_model(), trace_program(KernelReader())
    ids, layout = _chunk_layout(prompts(6), {"req0": 0}, 3)
    with pytest.raises(ValueError, match="whole prompt"):
        StepExecutor(model, ir).step(input_ids=ids, layout=layout, bindings={"req0": {}}, kv={})


@program
class HalfPrecisionMean:
    @prefill
    def body(self, model):
        save("mean", model.decoder_blocks[0].output.half().mean(0))


def test_half_precision_means_accumulate_in_float32():
    model, ir = tiny_model(), trace_program(HalfPrecisionMean())
    batch = prompts(9)
    whole = run_program_on_model(model, ir, prompts=batch)["req0"].saves["mean"][0]
    chunked = run_program_on_model(model, ir, prompts=batch, chunk_size=2)["req0"].saves["mean"][0]
    assert whole.dtype == chunked.dtype == torch.float16
    assert torch.allclose(whole.float(), chunked.float(), atol=1e-3)
