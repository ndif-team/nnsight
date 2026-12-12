"""`store.export`: tensors leave the worker through a file instead of the collect reply."""

import os
import threading
import time

import pytest
import torch

import nnsight
from nnsight.modeling.vllm.store import Store, export, read, records


def test_tensors_come_back_as_written_after_the_ring_wraps(tmp_path):
    store = Store(str(tmp_path), capacity=3 * 4096)
    kinds = [(3, torch.float32), (7, torch.bfloat16), (1, torch.float16)] * 20
    tensors = [torch.randn(rows, 37, dtype=dtype) for rows, dtype in kinds]
    tensors.append(torch.empty(0, 37))
    where = [store.put(tensor) for tensor in tensors]
    store.flush()
    for tensor, record in zip(tensors, where):
        assert torch.equal(read(record), tensor)
    assert records(store.paths[0]) == where


def test_the_bytes_between_tensors_are_zero(tmp_path):
    store = Store(str(tmp_path), capacity=4096)
    first = store.put(torch.full((1000,), 7, dtype=torch.uint8))
    second = store.put(torch.full((10,), 9, dtype=torch.uint8))
    store.flush()
    with open(store.paths[0], "rb") as file:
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
    assert records(store.paths[0]) == [before, *where, after]


def test_a_batch_of_strided_rows_is_written_row_major(tmp_path):
    store = Store(str(tmp_path))
    packed = torch.randn(6, 8)[:, ::2]
    where = store.put_batch(packed, [[2, 4], [4, 4]])
    store.flush()
    assert torch.equal(read(where[0]), packed[:2]) and torch.equal(read(where[1]), packed[2:])


def test_a_batch_whose_shapes_do_not_fill_the_tensor_is_refused(tmp_path):
    with pytest.raises(ValueError, match="hold 8 elements"):
        Store(str(tmp_path)).put_batch(torch.zeros(3, 4), [[2, 4]])


def test_writes_go_to_the_files_in_turn_and_read_back_after_the_ring_wraps(tmp_path):
    store = Store(str(tmp_path), capacity=6 * 4096, shards=4)
    kinds = [(3, torch.float32), (7, torch.bfloat16), (5, torch.float16)] * 12
    tensors = [torch.randn(rows, 37, dtype=dtype) for rows, dtype in kinds]
    where = [store.put(tensor, key=["probe", index]) for index, tensor in enumerate(tensors)]
    store.flush()
    assert [record["file"] for record in where] == [store.paths[index % 4] for index in range(len(tensors))]
    for index, (tensor, record) in enumerate(zip(tensors, where)):
        assert torch.equal(read(record), tensor)
        assert torch.equal(read({"key": ["probe", index]}, directory=str(tmp_path)), tensor)
    assert [records(path) for path in store.paths] == [where[shard::4] for shard in range(4)]


def test_a_store_of_no_files_is_refused(tmp_path):
    with pytest.raises(ValueError, match="at least one file"):
        Store(str(tmp_path), shards=0)


def test_a_sysfs_cpulist_names_every_cpu_in_its_ranges():
    from nnsight.modeling.vllm.store import _cpus

    assert _cpus("0-3,8,10-12\n") == {0, 1, 2, 3, 8, 10, 11, 12}
    assert _cpus("\n") == set()


class _CloneFails(torch.Tensor):
    is_cuda = True

    def clone(self, *args, **kwargs):
        raise torch.cuda.OutOfMemoryError("CUDA out of memory")


class _ContiguousFails(torch.Tensor):
    def contiguous(self, *args, **kwargs):
        raise RuntimeError("cannot materialize")


@pytest.mark.parametrize("failing", [_CloneFails, _ContiguousFails], ids=["device_copy", "host_copy"])
def test_a_write_whose_copy_fails_leaves_the_store_writing(tmp_path, failing):
    store = Store(str(tmp_path), capacity=2 * 4096, shards=2)
    first = store.put(torch.arange(10.0))
    with pytest.raises(RuntimeError):
        store.put(torch.ones(300).as_subclass(failing))
    # A region the failed write left queued would fill the two-block ring and hold these.
    after = []
    writing = threading.Thread(
        target=lambda: (after.extend(store.put(torch.full((500,), float(value))) for value in range(3)), store.flush())
    )
    writing.start()
    writing.join(5)
    assert not writing.is_alive() and store.staged_bytes == 0 and store.error is None
    assert [record["file"] for record in [first, *after]] == [store.paths[shard] for shard in (0, 1, 0, 1)]
    assert torch.equal(read(first), torch.arange(10.0))
    assert all(torch.equal(read(record), torch.full((500,), float(value))) for value, record in enumerate(after))


def _within(seconds, ready):
    deadline = time.monotonic() + seconds
    while not ready():
        assert time.monotonic() < deadline
        time.sleep(0.01)


def _finishes(seconds, work):
    outcome = []

    def run():
        try:
            outcome.append(work())
        except BaseException as error:
            outcome.append(error)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(seconds)
    assert not thread.is_alive()
    if isinstance(outcome[0], BaseException):
        raise outcome[0]
    return outcome[0]


def test_a_watermark_holds_writes_until_they_fill_it_then_writes_them_all(tmp_path):
    # Half of an eight-block ring: the fourth one-block write crosses it.
    store = Store(str(tmp_path), capacity=8 * 4096, watermark=0.5)
    blocks = [torch.randn(1024) for _ in range(8)]
    where = [store.put(block) for block in blocks[:3]]
    time.sleep(0.3)
    assert os.path.getsize(store.paths[0]) == 0 and store.buffered == 3 * 4096
    where.append(store.put(blocks[3]))
    _within(5, lambda: os.path.getsize(store.paths[0]) == 4 * 4096 and not store.pending)
    assert store.buffered == 0 and not store.flushing
    # The second half-ring is held the same way.
    where += [store.put(block) for block in blocks[4:7]]
    time.sleep(0.3)
    assert os.path.getsize(store.paths[0]) == 4 * 4096
    where.append(store.put(blocks[7]))
    _within(5, lambda: os.path.getsize(store.paths[0]) == 8 * 4096 and not store.pending)
    store.flush()
    assert records(store.paths[0]) == where
    assert all(torch.equal(read(record), block) for record, block in zip(where, blocks))


@pytest.mark.parametrize("watermark", [0.5, 0.9])
def test_a_caller_waiting_for_room_has_the_writers_write_below_the_watermark(tmp_path, watermark):
    store = Store(str(tmp_path), capacity=3 * 4096, shards=2, watermark=watermark)
    # One, three, two and one blocks: a write the ring cannot take while below the watermark.
    kinds = [(3, torch.float32), (30, torch.float64), (40, torch.float32), (7, torch.bfloat16)] * 15
    tensors = [torch.randn(rows, 37, dtype=dtype) for rows, dtype in kinds]
    where = _finishes(10, lambda: [store.put(tensor) for tensor in tensors])
    _finishes(10, store.flush)
    assert store.error is None and store.reserve_waiters == 0
    assert all(torch.equal(read(record), tensor) for record, tensor in zip(where, tensors))


def test_flush_writes_what_the_watermark_holds(tmp_path):
    store = Store(str(tmp_path), capacity=16 * 4096, shards=2, watermark=0.9)
    tensors = [torch.randn(5, 3), torch.arange(7), torch.randn(2, 2, dtype=torch.bfloat16)]
    where = [store.put(tensor) for tensor in tensors]
    time.sleep(0.3)
    assert [os.path.getsize(path) for path in store.paths] == [0, 0]
    _finishes(5, store.flush)
    assert store.flush_waiters == 0 and [records(path) for path in store.paths] == [where[0::2], where[1::2]]
    assert all(torch.equal(read(record), tensor) for record, tensor in zip(where, tensors))


@pytest.mark.parametrize("watermark", [-0.1, 1.0, float("nan"), float("inf"), float("-inf"), False, True])
def test_a_watermark_outside_zero_to_one_is_refused(tmp_path, watermark):
    with pytest.raises(ValueError, match="watermark"):
        Store(str(tmp_path), watermark=watermark)


@pytest.mark.parametrize("waiting", ["for_room", "for_flush"])
def test_a_writer_failing_under_the_watermark_raises_in_the_caller_it_holds(tmp_path, monkeypatch, waiting):
    store = Store(str(tmp_path), capacity=4 * 4096, watermark=0.9)
    gate = threading.Event()

    def full(*args):
        gate.wait()
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(os, "pwrite", full)
    # Three of four blocks: below the watermark, so nothing is written yet.
    store.put(torch.zeros(3 * 1024))
    if waiting == "for_room":
        work, waiters = (lambda: store.put(torch.zeros(2 * 1024))), (lambda: store.reserve_waiters)
    else:
        work, waiters = store.flush, (lambda: store.flush_waiters)
    outcome = []
    caller = threading.Thread(target=lambda: outcome.append(pytest.raises(RuntimeError, work)), daemon=True)
    caller.start()
    _within(5, lambda: waiters() == 1)
    gate.set()
    caller.join(5)
    assert not caller.is_alive() and isinstance(outcome[0].value.__cause__, OSError)
    assert waiters() == 0 and store.staged_bytes == 0


def test_a_put_on_a_failed_store_with_room_in_its_ring_raises(tmp_path, monkeypatch):
    store = Store(str(tmp_path), capacity=4 * 4096)

    def full(*args):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(os, "pwrite", full)
    store.put(torch.zeros(1024))
    _within(5, lambda: store.error is not None)
    with pytest.raises(RuntimeError, match="failed") as raised:
        _finishes(5, lambda: store.put(torch.ones(10)))
    assert isinstance(raised.value.__cause__, OSError) and len(store.pending) == 1


_DIRECT = "-direct"


def _direct(file):
    import fcntl

    return bool(fcntl.fcntl(file, fcntl.F_GETFL) & os.O_DIRECT)


@pytest.fixture(params=["tmp_path", "direct"])
def written_dir(request, tmp_path):
    """``tmp_path``, or a directory beside this file when its filesystem takes direct I/O."""
    if request.param == "tmp_path":
        yield str(tmp_path)
        return
    if not hasattr(os, "O_DIRECT"):
        pytest.skip("os.O_DIRECT is not available")
    import tempfile

    try:
        temp = tempfile.TemporaryDirectory(suffix=_DIRECT, dir=os.path.dirname(__file__))
    except OSError:
        pytest.skip("test directory is not writable")
    with temp as directory:
        try:
            os.close(os.open(os.path.join(directory, "probe"), os.O_WRONLY | os.O_CREAT | os.O_DIRECT))
        except OSError:
            pytest.skip("this filesystem has no direct I/O")
        yield directory


def _counted(monkeypatch, short=None):
    if not hasattr(os, "pwritev"):
        pytest.skip("os.pwritev is not available")
    calls = {"pwrite": [], "pwritev": []}
    pwrite, pwritev = os.pwrite, os.pwritev

    def counted_pwrite(file, data, offset):
        calls["pwrite"].append((file, len(data)))
        return pwrite(file, data, offset)

    def counted_pwritev(file, views, offset):
        calls["pwritev"].append((file, [len(view) for view in views]))
        if short is not None:
            # Whole views up to ``short`` bytes, then the part of the next that fits.
            left, kept = short, []
            for view in views:
                if left > 0:
                    kept.append(view[:left])
                    left -= len(kept[-1])
            views = kept
        return pwritev(file, views, offset)

    monkeypatch.setattr(os, "pwrite", counted_pwrite)
    monkeypatch.setattr(os, "pwritev", counted_pwritev)
    return calls


def test_regions_of_one_file_apart_in_the_ring_go_out_in_one_vectored_write(written_dir, monkeypatch):
    calls = _counted(monkeypatch)
    store = Store(written_dir, capacity=16 * 4096, shards=2, watermark=0.5)
    # Eight one-block writes fill half the ring; each file takes every other one.
    kinds = [(1024, torch.float32), (100, torch.int64), (210, torch.bfloat16), (4096, torch.uint8)] * 2
    tensors = [torch.randn(size).to(dtype) for size, dtype in kinds]
    where = [store.put(tensor) for tensor in tensors]
    _finishes(5, store.flush)
    assert not written_dir.endswith(_DIRECT) or all(_direct(file) for file in store.files)
    assert calls["pwrite"] == [] and sorted(calls["pwritev"]) == sorted((file, [4096] * 4) for file in store.files)
    for path in store.paths:
        assert [record["offset"] for record in records(path)] == [0, 4096, 8192, 12288]
        assert os.path.getsize(path) == 4 * 4096
    assert all(torch.equal(read(record), tensor) for record, tensor in zip(where, tensors))


def test_a_short_vectored_write_continues_from_inside_the_view_it_stopped_in(written_dir, monkeypatch):
    calls = _counted(monkeypatch, short=3 * 4096)
    store = Store(written_dir, capacity=24 * 4096, shards=2, watermark=0.5)
    # Six two-block writes fill half the ring: three per file, apart in the ring.
    kinds = [(2048, torch.float32), (1024, torch.float64), (4096, torch.bfloat16)] * 2
    tensors = [torch.randn(size).to(dtype) for size, dtype in kinds]
    where = [store.put(tensor) for tensor in tensors]
    _finishes(5, store.flush)
    assert not written_dir.endswith(_DIRECT) or all(_direct(file) for file in store.files)
    # Three blocks of six: the first view and half the second, then the rest from there.
    assert calls["pwrite"] == []
    for file in store.files:
        assert [views for written, views in calls["pwritev"] if written == file] == [[8192] * 3, [4096, 8192]]
    assert all(torch.equal(read(record), tensor) for record, tensor in zip(where, tensors))


def test_the_watermark_is_read_from_the_environment(tmp_path, monkeypatch):
    from nnsight.modeling.vllm import store

    monkeypatch.setattr(store, "_store", None)
    monkeypatch.setenv(store.EXPORT_DIR, str(tmp_path))
    monkeypatch.setenv(store.EXPORT_BUFFER, str(8 * 4096))
    monkeypatch.setenv(store.EXPORT_SHARDS, "1")
    monkeypatch.setenv(store.EXPORT_WB_THRESHOLD, "0.25")
    assert store._ensure_store(1).threshold == 2 * 4096


def test_a_failed_sync_raises_from_flush_after_every_file_has_synced(tmp_path, monkeypatch):
    store = Store(str(tmp_path), shards=3)
    store.put(torch.arange(5))
    synced, fsync = [], os.fsync

    def sync(file):
        if file == store.files[0]:
            raise OSError(5, "Input/output error")
        time.sleep(0.2)
        synced.append(file)
        fsync(file)

    monkeypatch.setattr(os, "fsync", sync)
    with pytest.raises(OSError, match="Input/output"):
        store.flush()
    expected = {store.files[1], store.files[2], store.indices[1].fileno(), store.indices[2].fileno()}
    assert set(synced) == expected and len(synced) == 4


@pytest.mark.parametrize("failed", ["before_the_put", "during_the_device_copy"])
def test_a_device_put_on_a_failed_store_gives_its_staging_back(tmp_path, monkeypatch, failed):
    if not torch.cuda.is_available():
        pytest.skip("the device copy needs a GPU")
    store = Store(str(tmp_path), capacity=8 * 4096, staging=4 * 4096)
    gate = threading.Event()

    def full(*args):
        gate.wait()
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(os, "pwrite", full)
    store.put(torch.zeros(1024))

    def fail():
        gate.set()
        _within(5, lambda: store.error is not None)

    class _FailsWhileCopying(torch.Tensor):
        def clone(self, *args, **kwargs):
            fail()
            return super().clone(*args, **kwargs)

    tensor = torch.randn(64, 16, device="cuda")
    if failed == "before_the_put":
        fail()
    else:
        tensor = tensor.as_subclass(_FailsWhileCopying)
    with pytest.raises(RuntimeError, match="failed"):
        store.put(tensor)
    assert store.staged_bytes == 0 and not store.staged and len(store.pending) == 1


def test_device_copies_drain_in_batches_to_several_files_under_a_watermark(tmp_path):
    if not torch.cuda.is_available():
        pytest.skip("the drain needs a GPU")
    store = Store(str(tmp_path), capacity=8 * 4096, staging=64 * 4096, shards=3, watermark=0.5)
    kinds = [(3, torch.float32), (17, torch.bfloat16), (60, torch.float16), (1, torch.int64)] * 25
    tensors = [torch.randn(rows, 33, device="cuda").to(dtype) for rows, dtype in kinds]
    tensors[7] = tensors[7].cpu()  # a host tensor between device ones
    where = _finishes(20, lambda: [store.put(tensor, key=["gpu", index]) for index, tensor in enumerate(tensors)])
    _finishes(20, store.flush)
    assert store.error is None and store.staged_bytes == 0 and store.buffered == 0
    assert [record["file"] for record in where] == [store.paths[index % 3] for index in range(len(tensors))]
    for index, (record, tensor) in enumerate(zip(where, tensors)):
        assert torch.equal(read(record), tensor.cpu())
        assert torch.equal(read({"key": ["gpu", index]}, str(tmp_path)), tensor.cpu())


def test_cpus_are_bound_only_when_known_and_a_refusal_is_ignored(monkeypatch):
    from nnsight.modeling.vllm.store import _bind

    calls = []
    monkeypatch.setattr(os, "sched_setaffinity", lambda pid, cpus: calls.append(cpus))
    _bind(None)
    _bind(set())
    assert calls == []

    def refuse(pid, cpus):
        raise PermissionError(1, "Operation not permitted")

    monkeypatch.setattr(os, "sched_setaffinity", refuse)
    _bind({0, 1})


@pytest.mark.parametrize("numa", [None, {0}], ids=["node_unknown", "binding_refused"])
def test_a_store_on_a_gpu_writes_wherever_its_cpus_could_not_be_bound(tmp_path, monkeypatch, numa):
    from nnsight.modeling.vllm import store as module

    if not torch.cuda.is_available():
        pytest.skip("the pinned ring needs a GPU")
    calls = []

    def refuse(pid, cpus):
        calls.append(cpus)
        raise OSError(22, "Invalid argument")

    monkeypatch.setattr(module, "_numa_cpus", lambda: numa)
    monkeypatch.setattr(os, "sched_setaffinity", refuse)
    store = Store(str(tmp_path), capacity=4096)
    tensor = torch.randn(7, 9, device="cuda")
    where = store.put(tensor)
    store.flush()
    assert store.error is None and torch.equal(read(where), tensor.cpu())
    # Unknown: never bound. Refused: the ring's allocation, its restore, the drain and the writer each try once.
    assert calls == ([] if numa is None else [numa, os.sched_getaffinity(0), numa, numa])


def test_a_line_still_being_appended_is_left_out_until_it_ends(tmp_path):
    store = Store(str(tmp_path))
    first = store.put(torch.arange(4), key=["resid", 0])
    store.flush()
    index = store.paths[0].removesuffix(".bin") + ".idx"
    assert records(store.paths[0]) == [first] and read({"key": ["resid", 0]}, str(tmp_path)).tolist() == [0, 1, 2, 3]
    with open(index, "a") as file:
        file.write('{"key": ["resid", 1], "file": ')
    assert records(store.paths[0]) == [first]
    with pytest.raises(KeyError):
        read({"key": ["resid", 1]}, str(tmp_path))
    with open(index, "a") as file:
        file.write(f'"{store.paths[0]}", "offset": 0, "shape": [2], "dtype": "torch.int64"}}\n')
    assert read({"key": ["resid", 1]}, str(tmp_path)).tolist() == [0, 1]


def test_reads_by_key_see_writes_made_after_the_last_read_and_a_rewritten_directory(tmp_path):
    store = Store(str(tmp_path), shards=2)
    store.put(torch.zeros(3), key=["mlp", 0])
    store.flush()
    assert read({"key": ["mlp", 0]}, str(tmp_path)).tolist() == [0, 0, 0]
    store.put(torch.ones(3), key=["mlp", 1])
    store.put(torch.full((3,), 2.0), key=["mlp", 2])
    store.flush()
    assert [read({"key": ["mlp", step]}, str(tmp_path)).tolist() for step in (1, 2)] == [[1, 1, 1], [2, 2, 2]]

    for name in os.listdir(tmp_path):
        os.remove(tmp_path / name)
    with pytest.raises(KeyError):
        read({"key": ["mlp", 0]}, str(tmp_path))
    rewritten = Store(str(tmp_path))
    rewritten.put(torch.full((2,), 5.0), key=["mlp", 0])
    rewritten.flush()
    assert read({"key": ["mlp", 0]}, str(tmp_path)).tolist() == [5, 5]


def test_reads_from_several_threads_find_each_record_once(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    from nnsight.modeling.vllm.store import find

    store = Store(str(tmp_path), shards=4)
    tensors = [torch.full((5, 3), float(step)) for step in range(64)]
    for step, tensor in enumerate(tensors):
        store.put(tensor, key=["mlp_out", step])
    store.flush()
    directory = str(tmp_path)
    steps = [step % 64 for step in range(1024)]
    with ThreadPoolExecutor(16) as pool:
        got = list(pool.map(lambda step: read({"key": ["mlp_out", step]}, directory), steps))
    assert all(torch.equal(tensor, tensors[step]) for step, tensor in zip(steps, got))
    assert all(len(find(["mlp_out", step], directory)) == 1 for step in range(64))


def test_a_handle_names_its_own_leaf_and_must_agree_with_its_record(tmp_path):
    store = Store(str(tmp_path))
    query, value = torch.randn(4, 8), torch.randn(4, 2, dtype=torch.float16)
    for leaf, tensor in enumerate((query, value)):
        store.put(tensor, key=["attn", 3], leaf=leaf)
    store.flush()
    directory = str(tmp_path)
    both = read({"key": ["attn", 3]}, directory)
    assert torch.equal(both[0], query) and torch.equal(both[1], value)
    named = {"key": ["attn", 3], "leaf": 1, "shape": [4, 2], "dtype": "torch.float16"}
    assert torch.equal(read(named, directory), value)
    with pytest.raises(KeyError, match="leaf 2"):
        read({"key": ["attn", 3], "leaf": 2}, directory)
    with pytest.raises(ValueError, match="shape"):
        read({"key": ["attn", 3], "leaf": 0, "shape": [4, 2]}, directory)
    with pytest.raises(ValueError, match="dtype"):
        read({"key": ["attn", 3], "leaf": 1, "dtype": "torch.float32"}, directory)
    # A handle of rows says the shape of the whole write, checked before the rows are taken.
    rows = {"key": ["attn", 3], "leaf": 0, "shape": [4, 8], "dtype": "torch.float32", "rows": [1, 2]}
    assert torch.equal(read(rows, directory), query[1:3])
    with pytest.raises(ValueError, match="shape"):
        read({**rows, "shape": [2, 8]}, directory)


def test_each_engine_names_its_writes_when_it_starts_and_a_worker_wrapping_its_module_does_not(tmp_path, monkeypatch):
    pytest.importorskip("vllm")
    from nnsight.modeling.vllm import VLLM, store

    monkeypatch.setenv(store.EXPORT_RUN, "running")
    monkeypatch.delenv(store.EXPORT_DIR, raising=False)

    def started(self, repo_id, **kwargs):
        return os.environ[store.EXPORT_DIR], os.environ[store.EXPORT_RUN]

    monkeypatch.setattr(VLLM, "_load_sync", started)
    first, second = (VLLM(torch.nn.Sequential(torch.nn.Linear(2, 2)), export_dir=str(tmp_path / name)) for name in "ab")
    # What a worker builds over the module its engine loaded.
    VLLM(torch.nn.Sequential(torch.nn.Linear(2, 2)))
    assert os.environ[store.EXPORT_RUN] == "running" and store.EXPORT_DIR not in os.environ

    first._load("first")
    second._load("second")
    assert [first.vllm_entrypoint[0], second.vllm_entrypoint[0]] == [str(tmp_path / "a"), str(tmp_path / "b")]
    assert len({first.vllm_entrypoint[1], second.vllm_entrypoint[1], "running"}) == 3


def test_tensor_parallel_ranks_take_turns_writing_and_the_first_rank_names_every_write(tmp_path, monkeypatch):
    from types import SimpleNamespace

    pytest.importorskip("vllm")
    import vllm.distributed.parallel_state as parallel_state

    from nnsight.modeling.vllm import store
    from nnsight.modeling.vllm.vectorized import Handles

    monkeypatch.setenv(store.EXPORT_DIR, str(tmp_path))
    monkeypatch.setenv(store.EXPORT_RUN, "engine")
    monkeypatch.setenv(store.EXPORT_SHARDS, "2")
    monkeypatch.setenv(store.EXPORT_BUFFER, str(8 * 4096))
    monkeypatch.setattr(parallel_state, "get_pp_group", lambda: SimpleNamespace(rank_in_group=1))
    ranks = 3
    # Each rank is a process of its own: a store, a count of writes, a pid.
    state = [{"_store": None, "_step": 0, "_puts": 0} for _ in range(ranks)]

    # Run ``write`` as every rank does, in lockstep; return what the first rank got.
    def everywhere(write):
        got = []
        for rank in range(ranks):
            group = SimpleNamespace(rank_in_group=rank, world_size=ranks)
            monkeypatch.setattr(parallel_state, "get_tp_group", lambda group=group: group)
            monkeypatch.setattr(os, "getpid", lambda rank=rank: 7000 + rank)
            for name, value in state[rank].items():
                monkeypatch.setattr(store, name, value)
            got.append(write())
            state[rank] = {"_store": store._store, "_step": store._step, "_puts": store._puts}
        assert all(item is None or item == [None] * len(item) for item in got[1:])
        return got[0]

    singles = [torch.randn(rows, 16, dtype=torch.bfloat16) for rows in (5, 1, 9, 2, 4)]
    packed = torch.randn(10, 8)
    pair = (torch.randn(3, 4), torch.arange(6).view(2, 3))
    handles = [everywhere(lambda tensor=tensor: store.write(tensor, site="resid")) for tensor in singles]
    batch = everywhere(lambda: store.put(packed, [[4, 8], [6, 8]], site="mlp"))
    leaves = everywhere(lambda: store.export_value(pair, export=store.write))
    staged = everywhere(lambda: store.write(packed, key=["stage", 0]))
    for process in state:
        process["_store"].flush()

    # Write n falls to rank n % 3. Writes 0-4 are the singles, 5 the batch (two
    # records), 6 and 7 the pair's leaves, 8 the staged one.
    written = [[record["rank"] for path in process["_store"].paths for record in records(path)] for process in state]
    assert written == [[0] * 3, [1] * 3, [2] * 4]
    assert [handle["shape"] for handle in handles] == [list(tensor.shape) for tensor in singles]
    assert "file" in handles[0] and all("file" not in handle for handle in handles[1:3])
    assert [handle["rank"] for handle in handles] == [0, 1, 2, 0, 1]
    for handle, tensor in zip(handles, singles):
        assert handle["site"] == "resid" and torch.equal(read(handle), tensor)
    assert torch.equal(read(batch[0]), packed[:4]) and torch.equal(read(batch[1]), packed[4:])
    assert all(torch.equal(read(handle), tensor) for handle, tensor in zip(leaves, pair))
    assert staged["key"] == ["stage", 0] and staged["rank"] == 2 and torch.equal(read(staged), packed)
    # A vectorized edit's requests each take their rows of a write another rank made.
    rows = Handles(handles[2], [0, 4], [4, 5], None).records()
    assert torch.equal(read(rows[0]), singles[2][:4]) and torch.equal(read(rows[1]), singles[2][4:])


def test_a_rank_that_misses_a_write_writes_the_next_step_under_the_keys_the_first_rank_names(tmp_path, monkeypatch):
    from types import SimpleNamespace

    pytest.importorskip("vllm")
    import vllm.distributed.parallel_state as parallel_state

    from nnsight.modeling.vllm import store

    monkeypatch.setenv(store.EXPORT_DIR, str(tmp_path))
    monkeypatch.setenv(store.EXPORT_RUN, "engine")
    monkeypatch.setenv(store.EXPORT_SHARDS, "1")
    monkeypatch.setenv(store.EXPORT_BUFFER, str(8 * 4096))
    monkeypatch.setattr(parallel_state, "get_pp_group", lambda: SimpleNamespace(rank_in_group=0))
    state = [{"_store": None, "_step": 0, "_puts": 0} for _ in range(2)]

    # Run ``work`` as the process of tensor-parallel rank ``rank`` of two.
    def on(rank, work):
        group = SimpleNamespace(rank_in_group=rank, world_size=2)
        monkeypatch.setattr(parallel_state, "get_tp_group", lambda: group)
        monkeypatch.setattr(os, "getpid", lambda: 7000 + rank)
        for name, value in state[rank].items():
            monkeypatch.setattr(store, name, value)
        result = work()
        state[rank] = {"_store": store._store, "_step": store._step, "_puts": store._puts}
        return result

    # One step: rank 1's block raises (out of memory) before its second export, so
    # it counts one write fewer than rank 0.
    before = [torch.randn(3, 8), torch.randn(6, 8)]
    for rank in (0, 1):
        on(rank, store.begin_step)
    kept = on(0, lambda: [store.write(tensor) for tensor in before])
    on(1, lambda: store.write(before[0]))
    # The next step starts both counts over.
    after = [torch.randn(rows, 8, dtype=torch.bfloat16) for rows in (2, 5, 1, 4)]
    for rank in (0, 1):
        on(rank, store.begin_step)
    handles = on(0, lambda: [store.write(tensor) for tensor in after])
    on(1, lambda: [store.write(tensor) for tensor in after])
    for process in state:
        process["_store"].flush()

    assert [handle["rank"] for handle in handles] == [0, 1, 0, 1]
    assert all(torch.equal(read(handle), tensor) for handle, tensor in zip(handles, after))
    assert torch.equal(read(kept[0]), before[0])


@pytest.fixture
def one_rank(tmp_path, monkeypatch):
    """This process as a worker's first rank, with a store of its own."""
    from types import SimpleNamespace

    pytest.importorskip("vllm")
    import vllm.distributed.parallel_state as parallel_state

    from nnsight.modeling.vllm import store

    rank = SimpleNamespace(rank_in_group=0, world_size=1)
    monkeypatch.setattr(parallel_state, "get_tp_group", lambda: rank)
    monkeypatch.setattr(parallel_state, "get_pp_group", lambda: SimpleNamespace(rank_in_group=0))
    monkeypatch.setenv(store.EXPORT_DIR, str(tmp_path))
    monkeypatch.setenv(store.EXPORT_RUN, "engine")
    monkeypatch.setattr(store, "_store", None)
    monkeypatch.setattr(store, "_step", 0)
    monkeypatch.setattr(store, "_puts", 0)
    return rank


def _coalesced(tensors, **tags):
    """What each of several workers exporting at one point of a step is resumed with."""
    import types

    from nnsight.intervention.coalesce import Coalescer
    from nnsight.intervention.interleaver import Call
    from nnsight.modeling.vllm.store import EXPORTS

    coalescer = Coalescer()
    coalescer.register(EXPORTS, "span")
    # Workers of no nnsight-serve request (a local trace's).
    workers = [types.SimpleNamespace(export_requests=(), export_rows=None) for _ in tensors]
    outcomes = coalescer.run([(worker, Call(EXPORTS, (tensor,), tags)) for worker, tensor in zip(workers, tensors)])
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
    monkeypatch.setattr(
        Store,
        "put_batch",
        lambda self, packed, shapes, **tags: batches.append(packed) or put_batch(self, packed, shapes, **tags),
    )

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
    monkeypatch.setattr(
        Store,
        "put_batch",
        lambda self, packed, shapes, **tags: batches.append(shapes) or put_batch(self, packed, shapes, **tags),
    )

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


def test_a_rank_other_than_the_first_resumes_every_request_with_none(one_rank):
    from nnsight.modeling.vllm import store

    one_rank.rank_in_group, one_rank.world_size = 1, 2
    hidden = torch.randn(8, 16)
    assert _coalesced([hidden[0:3], hidden[3:8]]) == [None, None]
    store.flush()
    assert not any(records(path) for path in store._store.paths)
    # The second write is this rank's turn: it writes, and still resumes with None.
    assert _coalesced([hidden[0:3], hidden[3:8]]) == [None, None]
    store.flush()
    written = [record for path in store._store.paths for record in records(path)]
    assert [(record["rank"], record["key"][2:]) for record in written] == [(1, [0, 1, 0]), (1, [0, 1, 1])]
    assert torch.equal(read(written[0]), hidden[0:3]) and torch.equal(read(written[1]), hidden[3:8])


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


def test_an_export_tagged_with_a_key_is_refused():
    # Records are found by key; one two blocks share would mix their bytes.
    with pytest.raises(ValueError, match="key"):
        export(torch.zeros(3), key="acts")


class _Request:
    """A request of an nnsight-serve engine, as the store sees one."""

    tracked = True


@pytest.fixture
def sink_dir(tmp_path, monkeypatch):
    import json

    from nnsight.modeling.vllm import store
    from nnsight.sink import LocalSink

    objects = tmp_path / "objects"
    monkeypatch.setenv(store.EXPORT_SINK, json.dumps(LocalSink(str(objects)).spec))
    monkeypatch.setattr(store, "_sink", None)
    return objects


def _settled(store, *pairs):
    for request, key in pairs:
        store.settle(request, key)
    store.uploads.join()


def test_a_settled_request_uploads_only_its_rows_and_the_region_goes_with_the_last_request(tmp_path, sink_dir):
    from safetensors.torch import load_file

    store = Store(str(tmp_path / "staging"), capacity=64 * 4096)
    kept, dropped = _Request(), _Request()
    rows = torch.randn(1024, 16)  # 64 KiB: whole blocks to free
    store.put_batch(rows, [[1024, 16]], keys=[["run", 0]], parts=[[(kept, 0, 700), (dropped, 700, 324)]])
    allocated = lambda: os.stat(store.paths[0]).st_blocks
    _settled(store, (kept, "owner/req/0/w.safetensors"))
    stored = load_file(str(sink_dir / "owner/req/0/w.safetensors"))
    assert list(stored) == ["run.0"] and torch.equal(stored["run.0"], rows[:700])
    # The other request's rows are still in the region.
    assert allocated() > 0
    _settled(store, (dropped, None))
    assert allocated() == 0
    assert sorted(os.listdir(sink_dir / "owner/req/0")) == ["w.safetensors"]


def test_a_region_holding_rows_of_no_request_is_kept(tmp_path, sink_dir):
    store = Store(str(tmp_path / "staging"), capacity=64 * 4096)
    request = _Request()
    store.put_batch(torch.randn(2048, 8), [[1024, 8], [1024, 8]], keys=[["a"], ["b"]], parts=[[(request, 0, None)], []])
    _settled(store, (request, None))
    assert os.stat(store.paths[0]).st_blocks > 0


def test_a_restarted_worker_uploads_what_a_finished_one_listed_and_deletes_its_files(tmp_path, sink_dir, monkeypatch):
    import json
    import subprocess
    import sys

    from safetensors.torch import load_file

    from nnsight.modeling.vllm import store

    staging = tmp_path / "staging"
    (staging / "commits").mkdir(parents=True)
    gone = subprocess.run([sys.executable, "-c", "import os; print(os.getpid())"], capture_output=True, text=True)
    pid = int(gone.stdout)
    written = torch.randn(5, 3)
    shard = staging / f"{store._HOST}.{pid}.0.bin"
    shard.write_bytes(b"\0" * 4096 + written.numpy().tobytes())
    (staging / f"{store._HOST}.{pid}.0.idx").write_text("")
    listed = {"key": "owner/req/0/w.safetensors", "tensors": [["run.4", str(shard), 4096, written.nbytes, [5, 3], "torch.float32"]]}
    (staging / "commits" / f"{store._HOST}.{pid}.1.json").write_text(json.dumps(listed))
    # A live worker's file on this host, and a file of another host on a shared filesystem.
    live = staging / f"{store._HOST}.{os.getppid()}.0.bin"
    other = staging / f"elsewhere.{pid}.0.bin"
    live.write_bytes(b"x")
    other.write_bytes(b"x")
    monkeypatch.setenv(store.EXPORT_DIR, str(staging))
    assert store.recover() == store._HOST
    assert torch.equal(load_file(str(sink_dir / "owner/req/0/w.safetensors"))["run.4"], written)
    assert sorted(os.listdir(staging)) == sorted(["commits", live.name, other.name, f".{store._HOST}.lock"])
    assert not os.listdir(staging / "commits")
