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
