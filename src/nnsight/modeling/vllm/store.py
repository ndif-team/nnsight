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

The design follows DMI-Lib (arXiv 2605.11093), without its device-side ring:
the copy to host memory here is synchronous.
"""

from __future__ import annotations

import os
import threading
from collections import deque
from typing import Optional

import torch

#: Directory the workers write to. Set by ``VLLM(..., export_dir=...)`` before
#: the engine starts; the worker processes inherit it.
EXPORT_DIR = "NNSIGHT_VLLM_EXPORT_DIR"
#: Bytes of pinned host memory between the copy and the writer (default 4 GiB).
EXPORT_BUFFER = "NNSIGHT_VLLM_EXPORT_BUFFER"

_ALIGN = 8


class Store:
    """One process's append-only file of exported tensors.

    `put` reserves a region of a pinned ring, copies the tensor into it and
    returns; one thread writes the regions to the file in the order they were
    reserved, so a tensor's file offset is known when `put` returns. A full
    ring blocks `put`, which holds the forward to the disk's rate instead of
    growing host memory.
    """

    def __init__(self, directory: str, capacity: int = 4 << 30) -> None:
        os.makedirs(directory, exist_ok=True)
        self.path = os.path.join(directory, f"{os.getpid()}.bin")
        self.file = open(self.path, "ab")
        self.offset = self.file.tell()
        self.capacity = capacity
        self.arena = torch.empty(capacity, dtype=torch.uint8)
        if torch.cuda.is_available():
            self.arena = self.arena.pin_memory()
        self.bytes = memoryview(self.arena.numpy())
        self.head = 0
        # Regions not yet on disk, oldest first: [start, size, copied].
        self.pending: deque[list] = deque()
        self.changed = threading.Condition()
        self.error: Optional[BaseException] = None
        threading.Thread(target=self._write, daemon=True, name="nnsight-export").start()

    def _reserve(self, size: int) -> Optional[int]:
        """Where ``size`` bytes fit in the ring now, or ``None`` while they do not."""
        if not self.pending:
            return 0
        tail = self.pending[0][0]
        if self.head > tail:
            if self.head + size <= self.capacity:
                return self.head
            return 0 if size <= tail else None
        return self.head if self.head + size <= tail else None

    def put(self, tensor: torch.Tensor) -> dict:
        size = tensor.numel() * tensor.element_size()
        room = -(-size // _ALIGN) * _ALIGN
        if room > self.capacity:
            raise ValueError(f"a {size}-byte tensor does not fit the {self.capacity}-byte export buffer ({EXPORT_BUFFER})")
        with self.changed:
            while (start := self._reserve(room)) is None and self.error is None:
                self.changed.wait()
            if self.error is not None:
                raise RuntimeError("the export writer failed") from self.error
            entry = [start, size, False]
            self.pending.append(entry)
            self.head = start + room
            where = {"file": self.path, "offset": self.offset, "shape": list(tensor.shape), "dtype": str(tensor.dtype)}
            self.offset += size
        if size:
            self.arena[start : start + size].view(tensor.dtype).view(tensor.shape).copy_(tensor)
        with self.changed:
            entry[2] = True
            self.changed.notify_all()
        return where

    def _write(self) -> None:
        try:
            while True:
                with self.changed:
                    while not (self.pending and self.pending[0][2]):
                        self.changed.wait()
                    start, size, _ = self.pending[0]
                self.file.write(self.bytes[start : start + size])
                with self.changed:
                    self.pending.popleft()
                    self.changed.notify_all()
        except BaseException as error:
            with self.changed:
                self.error = error
                self.changed.notify_all()

    def flush(self) -> None:
        """Return once every tensor handed to `put` is in the file."""
        with self.changed:
            while self.pending and self.error is None:
                self.changed.wait()
            if self.error is not None:
                raise RuntimeError("the export writer failed") from self.error
        self.file.flush()


_store: Optional[Store] = None


def export(tensor: torch.Tensor) -> Optional[dict]:
    """Write ``tensor`` to this worker's export file; return where it is, for `read`.

    Called inside a trace on an engine built with ``export_dir``. Under tensor
    parallelism every rank runs the block and holds the whole value, so only
    the first rank writes; the others return ``None``, and the first rank's
    saves are the ones a trace returns.
    """
    from vllm.distributed.parallel_state import get_tp_group

    if get_tp_group().rank_in_group != 0:
        return None
    global _store
    if _store is None:
        _store = Store(os.environ[EXPORT_DIR], int(os.environ.get(EXPORT_BUFFER, 4 << 30)))
    return _store.put(tensor)


def flush() -> None:
    """Wait for this process's exports to reach the file (the worker's side of ``export_flush``)."""
    if _store is not None:
        _store.flush()


def read(where: dict) -> torch.Tensor:
    """The tensor an `export` record points at, read from its file."""
    dtype = getattr(torch, where["dtype"].removeprefix("torch."))
    size = torch.empty(0, dtype=dtype).element_size()
    for extent in where["shape"]:
        size *= extent
    with open(where["file"], "rb") as file:
        file.seek(where["offset"])
        data = bytearray(file.read(size))
    return torch.frombuffer(data, dtype=dtype).view(where["shape"]) if size else torch.empty(where["shape"], dtype=dtype)
