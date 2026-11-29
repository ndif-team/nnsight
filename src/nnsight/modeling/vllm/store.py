"""Bulk export of activations from a vLLM worker to disk.

A value kept with ``.save()`` stays on the GPU until its request finishes and
then returns to the client in the collect reply, which the engine waits on.
That suits values a trace computes with; it does not suit exporting every
token of many layers. `export` copies a tensor to pinned host memory where the
block reads it, hands it to a writer thread, and returns a small record of
where the bytes will be, so nothing is held on the GPU and the reply carries
no tensor::

    from nnsight.modeling.vllm.store import export, read

    model = VLLM("...", export_dir="/data/acts")
    with model.trace(prompt):
        where = nnsight.save([export(layer.output[0]) for layer in model.model.layers])
    model.export_flush()
    first = read(where[0])

The stages follow DMI-Lib (arXiv 2605.11093): a copy on the device, an
asynchronous transfer to pinned host memory, and a writer. The device side
here is the allocator's own pool under a byte budget in place of a ring.
"""

from __future__ import annotations

import json
import os
import threading
from collections import deque
from typing import Any, Optional

import torch

#: Directory the workers write to. Set by ``VLLM(..., export_dir=...)`` before
#: the engine starts; the worker processes inherit it.
EXPORT_DIR = "NNSIGHT_VLLM_EXPORT_DIR"
#: Bytes of pinned host memory between the copy and the writer (default 4 GiB).
EXPORT_BUFFER = "NNSIGHT_VLLM_EXPORT_BUFFER"

#: Bytes of device memory that may hold tensors waiting for their copy (default 2 GiB).
EXPORT_STAGING = "NNSIGHT_VLLM_EXPORT_STAGING"

# Direct I/O needs the memory address, the length and the file offset of every
# write to be multiples of the device's block size.
_BLOCK = 4096


class Store:
    """One process's append-only file of exported tensors.

    Three stages, each bounded, so a slow stage slows the one before it
    instead of growing memory:

    1. `put` copies the tensor on its own device (a kernel the forward does
       not wait for), reserves a region of a pinned host ring and a file
       offset, and returns.
    2. A drain thread copies each staged tensor to its region on a stream of
       its own, so the forward's stream never carries the transfer.
    3. A writer thread writes the ring's regions to the file in the order
       they were reserved, with direct I/O where the filesystem has it:
       the bytes go from pinned memory to the device without a pass through
       the page cache.
    """

    def __init__(self, directory: str, capacity: int = 4 << 30, staging: int = 2 << 30) -> None:
        os.makedirs(directory, exist_ok=True)
        self.path = os.path.join(directory, f"{os.getpid()}.bin")
        try:
            self.file = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_DIRECT, 0o644)
        except OSError:
            # A filesystem without direct I/O (tmpfs): through the page cache.
            self.file = os.open(self.path, os.O_WRONLY | os.O_CREAT, 0o644)
        self.offset = -(-os.fstat(self.file).st_size // _BLOCK) * _BLOCK
        # One line per tensor, appended once its bytes are written: what the
        # file holds is what the index lists, whatever happened to the process.
        self.index = open(self.path.removesuffix(".bin") + ".idx", "a")
        self.capacity = capacity // _BLOCK * _BLOCK
        self.arena = torch.empty(self.capacity, dtype=torch.uint8)
        self.stream = None
        if torch.cuda.is_available():
            self.arena = self.arena.pin_memory()
            self.stream = torch.cuda.Stream()
        self.bytes = memoryview(self.arena.numpy())
        self.head = 0
        # Regions not yet on disk, oldest first: [start, room, file offset, copied, record].
        self.pending: deque[list] = deque()
        # Tensors copied on the device and waiting for the drain: (entry, tensor, event).
        self.staged: deque[tuple] = deque()
        self.staging, self.staged_bytes = staging, 0
        self.changed = threading.Condition()
        self.error: Optional[BaseException] = None
        for stage in (self._drain, self._write):
            threading.Thread(target=self._guard, args=(stage,), daemon=True, name=f"nnsight-export{stage.__name__}").start()

    def _reserve(self, room: int) -> Optional[int]:
        """Where ``room`` bytes fit in the ring now, or ``None`` while they do not."""
        if not self.pending:
            return 0
        tail = self.pending[0][0]
        if self.head > tail:
            if self.head + room <= self.capacity:
                return self.head
            return 0 if room <= tail else None
        return self.head if self.head + room <= tail else None

    def _wait(self, ready) -> None:
        """Wait, holding `changed`, until ``ready()`` or a stage has failed."""
        while not ready() and self.error is None:
            self.changed.wait()
        if self.error is not None:
            raise RuntimeError("the export store failed") from self.error

    def put(self, tensor: torch.Tensor, **tags: Any) -> dict:
        """Take ``tensor``; return its record. ``tags`` go into the record and
        so into the index, which is how a record is found by name (see `find`)."""
        size = tensor.numel() * tensor.element_size()
        room = max(-(-size // _BLOCK) * _BLOCK, _BLOCK)
        if room > self.capacity:
            raise ValueError(f"a {size}-byte tensor does not fit the {self.capacity}-byte export buffer ({EXPORT_BUFFER})")
        with self.changed:
            found: list = []
            self._wait(lambda: found.append(self._reserve(room)) or found[-1] is not None)
            where = {"file": self.path, "offset": self.offset, "shape": list(tensor.shape), "dtype": str(tensor.dtype), **tags}
            entry = [found[-1], room, self.offset, False, where]
            self.pending.append(entry)
            self.head = entry[0] + room
            # The ring is reused, and a region is written whole: without this the
            # bytes after the tensor would be an earlier request's.
            self.arena[entry[0] + size : entry[0] + room].zero_()
            self.offset += room
            if tensor.is_cuda:
                self._wait(lambda: self.staged_bytes == 0 or self.staged_bytes + size <= self.staging)
                self.staged_bytes += size
        if tensor.is_cuda:
            copy = tensor.clone()
            done = torch.cuda.Event()
            done.record()
            with self.changed:
                self.staged.append((entry, copy, done))
                self.changed.notify_all()
            return where
        self._region(entry, tensor).copy_(tensor)
        with self.changed:
            entry[3] = True
            self.changed.notify_all()
        return where

    def _region(self, entry: list, tensor: torch.Tensor) -> torch.Tensor:
        size = tensor.numel() * tensor.element_size()
        return self.arena[entry[0] : entry[0] + size].view(tensor.dtype).view(tensor.shape)

    def _guard(self, stage) -> None:
        try:
            stage()
        except BaseException as error:
            with self.changed:
                self.error = error
                self.changed.notify_all()

    def _drain(self) -> None:
        while True:
            with self.changed:
                while not self.staged:
                    self.changed.wait()
                entry, copy, done = self.staged.popleft()
            # The transfer waits for the device copy and runs on this stream,
            # so nothing is queued on the forward's.
            with torch.cuda.stream(self.stream):
                done.wait(self.stream)
                self._region(entry, copy).copy_(copy, non_blocking=True)
            self.stream.synchronize()
            size = copy.numel() * copy.element_size()
            del copy
            with self.changed:
                entry[3] = True
                self.staged_bytes -= size
                self.changed.notify_all()

    def _write(self) -> None:
        while True:
            with self.changed:
                while not (self.pending and self.pending[0][3]):
                    self.changed.wait()
                # Every copied region that follows the first one in the ring goes in one write.
                start, room, offset, _, _ = self.pending[0]
                count, end = 1, start + room
                while count < len(self.pending) and self.pending[count][3] and self.pending[count][0] == end:
                    end += self.pending[count][1]
                    count += 1
            data = self.bytes[start:end]
            while data:
                written = os.pwrite(self.file, data, offset)
                data, offset = data[written:], offset + written
            with self.changed:
                for _ in range(count):
                    self.index.write(json.dumps(self.pending.popleft()[4]) + "\n")
                self.changed.notify_all()

    def flush(self) -> None:
        """Return once every tensor handed to `put` is in the file."""
        with self.changed:
            self._wait(lambda: not self.pending)
            self.index.flush()
        os.fsync(self.file)
        os.fsync(self.index.fileno())


_store: Optional[Store] = None


def export(tensor: torch.Tensor, **tags: Any) -> Optional[dict]:
    """Write ``tensor`` to this worker's export file; return where it is, for `read`.

    Called inside a trace on an engine built with ``export_dir``. Under tensor
    parallelism every rank runs the block and holds the whole value, so only
    the first rank writes; the others return ``None``, and the first rank's
    saves are the ones a trace returns. ``tags`` go into the record.
    """
    from vllm.distributed.parallel_state import get_tp_group

    if get_tp_group().rank_in_group != 0:
        return None
    global _store
    if _store is None:
        _store = Store(
            os.environ[EXPORT_DIR],
            int(os.environ.get(EXPORT_BUFFER, 4 << 30)),
            int(os.environ.get(EXPORT_STAGING, 2 << 30)),
        )
    return _store.put(tensor, **tags)


def export_value(value: Any, **tags: Any) -> Any:
    """`export` for what a module returns: a tensor, or a tuple or list of tensors.

    A sequence gives one record per tensor, each tagged with its position
    (``leaf``), so a read by name returns them in order.
    """
    if isinstance(value, torch.Tensor):
        return export(value, **tags)
    if not isinstance(value, (tuple, list)) or not all(isinstance(item, torch.Tensor) for item in value):
        raise TypeError(
            f"export takes a tensor or a sequence of tensors, got {type(value).__name__}; "
            "pass select= to pick the tensors out of the module's output"
        )
    return [export(item, leaf=leaf, **tags) for leaf, item in enumerate(value)]


def flush() -> None:
    """Wait for this process's exports to reach the file (the worker's side of ``export_flush``)."""
    if _store is not None:
        _store.flush()


def records(path: str) -> list[dict]:
    """Every tensor written to the export file at ``path``, in order, from its index."""
    with open(path.removesuffix(".bin") + ".idx") as index:
        return [json.loads(line) for line in index]


def find(key: list, directory: Optional[str] = None) -> list[dict]:
    """The records written under ``key``, in the order of their tensors.

    ``directory`` is the engine's ``export_dir`` (the default is the one this
    process's engine was built with). A record is in an index once its bytes
    are in the file, so this is for after ``export_flush``.
    """
    directory = directory or os.environ[EXPORT_DIR]
    found = []
    # ponytail: reads every index file per call; keep a key -> record map per directory if reads of many handles get slow.
    for name in os.listdir(directory):
        if name.endswith(".idx"):
            found += [record for record in records(os.path.join(directory, name.removesuffix(".idx"))) if record.get("key") == key]
    if not found:
        raise KeyError(f"no exported tensor under {key} in {directory}; call export_flush() before reading")
    return sorted(found, key=lambda record: record.get("leaf", 0))


def read(where: dict, directory: Optional[str] = None) -> Any:
    """The tensor an `export` record points at, read from its file.

    ``where`` is a record, or the handle ``module.export()`` returns under
    pipeline parallelism, which names the records by ``key``: that gives the
    tensor, or the list of tensors when the exported value was a sequence.
    """
    if "file" not in where:
        found = find(where["key"], directory)
        return [read(record) for record in found] if "leaf" in found[0] else read(found[0])
    dtype = getattr(torch, where["dtype"].removeprefix("torch."))
    size = torch.empty(0, dtype=dtype).element_size()
    for extent in where["shape"]:
        size *= extent
    with open(where["file"], "rb") as file:
        file.seek(where["offset"])
        data = bytearray(file.read(size))
    return torch.frombuffer(data, dtype=dtype).view(where["shape"]) if size else torch.empty(where["shape"], dtype=dtype)
