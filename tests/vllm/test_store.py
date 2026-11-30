"""`store.export`: tensors leave the worker through a file instead of the collect reply."""

import os
import threading

import pytest
import torch

import nnsight
from nnsight.modeling.vllm.store import Store, export, read, records


def test_tensors_come_back_as_written_after_the_ring_wraps(tmp_path):
    store = Store(str(tmp_path), capacity=3 * 4096)
    tensors = [torch.randn(rows, 37, dtype=dtype) for rows, dtype in [(3, torch.float32), (7, torch.bfloat16), (1, torch.float16)] * 20]
    tensors.append(torch.empty(0, 37))
    where = [store.put(tensor) for tensor in tensors]
    store.flush()
    for tensor, record in zip(tensors, where):
        assert torch.equal(read(record), tensor)
    assert records(store.path) == where


def test_the_bytes_between_tensors_are_zero(tmp_path):
    store = Store(str(tmp_path), capacity=4096)
    first = store.put(torch.full((1000,), 7, dtype=torch.uint8))
    second = store.put(torch.full((10,), 9, dtype=torch.uint8))
    store.flush()
    with open(store.path, "rb") as file:
        data = file.read()
    assert second["offset"] == 4096 and data[4096:4106] == bytes([9]) * 10
    assert not any(data[4106:])


def test_a_full_ring_holds_the_caller_until_the_writer_drains(tmp_path, monkeypatch):
    store = Store(str(tmp_path), capacity=4096)
    gate = threading.Event()
    monkeypatch.setattr(os, "pwrite", lambda *args, pwrite=os.pwrite: (gate.wait(), pwrite(*args))[1])
    first, second = torch.ones(100, dtype=torch.float64), torch.zeros(100, dtype=torch.float64)
    records = [store.put(first)]
    blocked = threading.Thread(target=lambda: records.append(store.put(second)))
    blocked.start()
    blocked.join(0.3)
    assert blocked.is_alive()
    gate.set()
    blocked.join(5)
    store.flush()
    assert torch.equal(read(records[0]), first) and torch.equal(read(records[1]), second)


def test_a_tensor_larger_than_the_ring_is_refused(tmp_path):
    with pytest.raises(ValueError, match="does not fit"):
        Store(str(tmp_path), capacity=64).put(torch.zeros(100))


def test_a_batch_takes_one_region_and_gives_each_tensor_its_record(tmp_path):
    store = Store(str(tmp_path), capacity=4 * 4096)
    shapes = [[5, 37], [1, 37], [0, 37], [11, 37]]
    packed = torch.randn(17, 37, dtype=torch.bfloat16)
    before = store.put(torch.arange(9))
    where = store.put_batch(packed, shapes, site="resid_post")
    after = store.put(torch.arange(3))
    store.flush()

    row, start = 37 * 2, 0
    for record, shape in zip(where, shapes):
        assert record["offset"] == before["offset"] + 4096 + start * row and record["site"] == "resid_post"
        assert torch.equal(read(record), packed[start : start + shape[0]])
        start += shape[0]
    # One region for the four tensors: the next tensor starts one block later.
    assert after["offset"] == where[0]["offset"] + 4096
    assert records(store.path) == [before, *where, after]


def test_a_batch_of_strided_rows_is_written_row_major(tmp_path):
    store = Store(str(tmp_path))
    packed = torch.randn(6, 8)[:, ::2]
    where = store.put_batch(packed, [[2, 4], [4, 4]])
    store.flush()
    assert torch.equal(read(where[0]), packed[:2]) and torch.equal(read(where[1]), packed[2:])


def test_a_batch_whose_shapes_do_not_fill_the_tensor_is_refused(tmp_path):
    with pytest.raises(ValueError, match="hold 8 elements"):
        Store(str(tmp_path)).put_batch(torch.zeros(3, 4), [[2, 4]])


@pytest.fixture
def one_rank(tmp_path, monkeypatch):
    """This process as a worker's first rank, with a store of its own."""
    from types import SimpleNamespace

    pytest.importorskip("vllm")
    import vllm.distributed.parallel_state as parallel_state

    from nnsight.modeling.vllm import store

    rank = SimpleNamespace(rank_in_group=0)
    monkeypatch.setattr(parallel_state, "get_tp_group", lambda: rank)
    monkeypatch.setenv(store.EXPORT_DIR, str(tmp_path))
    monkeypatch.setattr(store, "_store", None)
    return rank


def _coalesced(tensors, **tags):
    """What each of several workers exporting at one point of a step is resumed with."""
    from nnsight.intervention.coalesce import Coalescer
    from nnsight.intervention.interleaver import Call
    from nnsight.modeling.vllm.store import EXPORTS

    coalescer = Coalescer()
    coalescer.register(EXPORTS, "span")
    outcomes = coalescer.run([(object(), Call(EXPORTS, (tensor,), tags)) for tensor in tensors])
    assert all(outcome.error is None for _, outcome in outcomes)
    return [outcome.value for _, outcome in outcomes]


def test_requests_holding_consecutive_rows_are_written_from_those_rows(one_rank, monkeypatch):
    """Each request was served its rows of one layer output: the write takes the rows where they are."""
    from nnsight.modeling.vllm import store

    resid_post = torch.randn(23, 48, dtype=torch.bfloat16)
    served = [resid_post[0:9], resid_post[9:10], resid_post[10:23]]
    batches = []
    monkeypatch.setattr(torch, "cat", lambda *args, **kwargs: pytest.fail("rows were copied"))
    put_batch = Store.put_batch
    monkeypatch.setattr(Store, "put_batch", lambda self, packed, shapes, **tags: batches.append(packed) or put_batch(self, packed, shapes, **tags))

    where = _coalesced(served)
    store.flush()

    assert len(batches) == 1 and batches[0].data_ptr() == resid_post.data_ptr() and batches[0].shape == resid_post.shape
    for record, tensor in zip(where, served):
        assert record["shape"] == list(tensor.shape) and torch.equal(read(record), tensor)
    assert [record["offset"] - where[0]["offset"] for record in where] == [0, 9 * 96, 10 * 96]


@pytest.mark.parametrize(
    "served",
    [
        # Rows of one tensor out of order, rows with a gap, and tensors of their own.
        lambda mlp_out: [mlp_out[9:23], mlp_out[0:9]],
        lambda mlp_out: [mlp_out[0:4], mlp_out[6:23]],
        lambda mlp_out: [mlp_out[0:4].clone(), mlp_out[4:23].clone()],
        lambda mlp_out: [mlp_out[0:4, ::2], mlp_out[4:23, ::2]],
    ],
    ids=["out_of_order", "gap", "separate", "strided"],
)
def test_requests_holding_other_rows_are_written_from_one_concatenation(one_rank, monkeypatch, served):
    from nnsight.modeling.vllm import store

    served = served(torch.randn(23, 48, dtype=torch.float16))
    batches = []
    put_batch = Store.put_batch
    monkeypatch.setattr(Store, "put_batch", lambda self, packed, shapes, **tags: batches.append(shapes) or put_batch(self, packed, shapes, **tags))

    where = _coalesced(served, leaf=1)
    store.flush()

    assert batches == [[list(tensor.shape) for tensor in served]]
    for record, tensor in zip(where, served):
        assert record["leaf"] == 1 and torch.equal(read(record), tensor)


def test_tensors_of_other_dtypes_and_row_shapes_are_written_apart(one_rank):
    from nnsight.modeling.vllm import store

    attn_out = torch.randn(12, 16)
    served = [attn_out[0:5], attn_out[5:12], torch.randn(3, 16, dtype=torch.float64), torch.randn(2, 4, 4)]
    where = _coalesced(served)
    store.flush()

    for record, tensor in zip(where, served):
        assert torch.equal(read(record), tensor)
    # The two that agree share a region; each of the others starts a block of its own.
    assert where[1]["offset"] - where[0]["offset"] == 5 * 16 * 4
    assert all(record["offset"] % 4096 == 0 for record in (where[0], where[2], where[3]))


def test_a_rank_other_than_the_first_resumes_every_request_with_none(one_rank, tmp_path):
    one_rank.rank_in_group = 1
    hidden = torch.randn(8, 16)
    assert _coalesced([hidden[0:3], hidden[3:8]]) == [None, None]
    assert not list(tmp_path.iterdir())


@pytest.fixture(scope="module")
def exporting(tmp_path_factory):
    from nnsight.modeling.vllm import VLLM

    if not torch.cuda.is_available():
        pytest.skip("vLLM tests need a GPU")
    directory = tmp_path_factory.mktemp("exports")
    return VLLM("gpt2", tensor_parallel_size=1, gpu_memory_utilization=0.1, dispatch=True, export_dir=str(directory))


def test_exported_layers_match_the_saved_ones(exporting):
    model = exporting
    prompts = ["The Eiffel Tower is in the city of", "Madison Square Garden is located in"]
    with model.trace(temperature=0.0, max_tokens=1) as tracer:
        for prompt in prompts:
            with tracer.invoke(prompt):
                where, kept = [], []
                for block in model.transformer.h:
                    hidden = block.output[0]
                    where.append(export(hidden))
                    kept.append(hidden.clone())
                where, kept = nnsight.save(where), nnsight.save(kept)
    model.export_flush()
    assert len(where) == len(kept) == len(prompts)
    for records, tensors in zip(where, kept):
        assert len(records) == len(model.transformer.h)
        for record, tensor in zip(records, tensors):
            assert torch.equal(read(record), tensor.cpu())


def test_a_module_exports_its_own_output(exporting):
    """``module.export()`` on one GPU: the record the store returns, readable as the saved value."""
    model = exporting
    block = model.transformer.h[3]
    with model.trace("The Eiffel Tower is in the city of", temperature=0.0, max_tokens=1):
        where = nnsight.save(block.export(lambda out: out[0]))
        kept = block.output[0].clone().save()
    model.export_flush()
    assert torch.equal(read(where), kept.cpu())


def test_sharded_requests_of_one_step_export_what_they_save(tmp_path_factory):
    """Two ranks: every rank's blocks park on the shared write, the first rank
    writes, and each request's record reads back as the rows it saved."""
    from nnsight.modeling.vllm import VLLM

    if torch.cuda.device_count() < 2:
        pytest.skip("needs two GPUs")
    model = VLLM(
        "Qwen/Qwen2.5-0.5B",
        tensor_parallel_size=2,
        gpu_memory_utilization=0.2,
        dispatch=True,
        export_dir=str(tmp_path_factory.mktemp("sharded")),
    )
    prompts = ["The Eiffel Tower is located in the city of", "Water boils at", "The capital of Japan is"]
    with model.trace(temperature=0.0, max_tokens=1) as tracer:
        for prompt in prompts:
            with tracer.invoke(prompt):
                where, kept = [], []
                for layer in model.model.layers[::6]:
                    where.append(layer.export(lambda out: out[0]))
                    kept.append(layer.output[0].clone())
                where, kept = nnsight.save(where), nnsight.save(kept)
    model.export_flush()
    assert len(where) == len(prompts) and len({len(tensors[0]) for tensors in kept}) > 1
    for handles, tensors in zip(where, kept):
        for handle, tensor in zip(handles, tensors):
            assert handle["shape"] == list(tensor.shape) and torch.equal(read(handle), tensor.cpu())
