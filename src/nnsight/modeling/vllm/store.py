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

The requests of an engine step export at the same points, each its own rows
of one layer output. On an engine with a coalescer (the default) those exports
are written as one: `export` parks the block as a module call does
(``intervention/coalesce.py``), and the coalescer hands `Exports` the rows of
every request, which go through the stages below once (`Store.put_batch`).
Each request's record points at its own rows of that write.

The stages follow DMI-Lib (arXiv 2605.11093): a copy on the device, an
asynchronous transfer to pinned host memory, and a writer. The device side
here is the allocator's own pool under a byte budget in place of a ring.

A worker writes several files side by side (``NNSIGHT_VLLM_EXPORT_SHARDS``),
each with a writer thread of its own, and hands successive writes to them in
turn: a file takes one write at a time, and an array of NVMe devices runs at
its rate only with several in flight. The host ring sits on the GPU's NUMA
node and the threads that fill and empty it run there, so neither the
transfer into it nor the write out of it crosses the link between sockets.
Under tensor parallelism the ranks take turns writing (`put`).

By default a region is written as soon as its bytes are in the ring. With a
write-back watermark (``NNSIGHT_VLLM_EXPORT_WB_THRESHOLD``, a fraction of the
ring) the writers hold copied regions until they fill that fraction and then
write until none are left, while later exports fill the rest of the ring: no
write runs while the ring fills below the watermark, and each write covers every
copied region of its file it can, which follow each other in the file wherever
they sit in the ring (one ``os.pwritev``). A caller that finds no room in the
ring, and `flush`, have the writers write whatever is held, so the watermark
never holds a caller.

On an nnsight-serve engine (``NNSIGHT_VLLM_EXPORT_SINK`` set) the files are
only staging. Each request carries where its exports go
(``extra_args["nnsight_export"]``), every write notes which requests' rows it
holds, and when a request ends (`settle`) the worker that wrote them packs the
request's rows into one object of the sink, then frees a write's region of the
file once every request in it is settled. A request that failed, or one sent
with ``nnsight_export=None``, has its rows freed without an upload. Every worker
uploads what it wrote itself, so the workers of an engine need not share a disk.
"""

from __future__ import annotations

import contextlib
import ctypes
import errno
import fcntl
import hashlib
import json
import logging
import math
import os
import queue
import socket
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Optional, TextIO

import torch

from .vectorized import Value, exported

#: Directory the workers write to. Set by ``VLLM(..., export_dir=...)`` when
#: the engine starts; the worker processes inherit it.
EXPORT_DIR = "NNSIGHT_VLLM_EXPORT_DIR"
#: Bytes of pinned host memory between the copy and the writer, per worker.
#: Default 4 GiB divided by the tensor-parallel size, rounded down to a power
#: of two and at least 1 GiB: the pinned allocator rounds a request up to a
#: power of two, so any other size pins more than it uses.
EXPORT_BUFFER = "NNSIGHT_VLLM_EXPORT_BUFFER"
#: Bytes of device memory that may hold tensors waiting for their transfer, per
#: worker. Default 2 GiB divided by the tensor-parallel size, at least 1 GiB.
EXPORT_STAGING = "NNSIGHT_VLLM_EXPORT_STAGING"
#: Files, each with a writer thread, a worker writes side by side. Default 8
#: divided by the tensor-parallel size, at least 1.
EXPORT_SHARDS = "NNSIGHT_VLLM_EXPORT_SHARDS"
#: Names one engine's writes under tensor parallelism. Set by ``VLLM(...)``
#: when the engine starts; the ranks agree on it because they inherit it.
EXPORT_RUN = "NNSIGHT_VLLM_EXPORT_RUN"
#: Fraction of the export buffer, in ``[0, 1)``, that copied regions fill
#: before the writers write them (`Store`'s ``watermark``). Default 0: each
#: region is written once it is copied.
EXPORT_WB_THRESHOLD = "NNSIGHT_VLLM_EXPORT_WB_THRESHOLD"
#: The sink finished requests' exports go to, as JSON (a sink's ``spec``; see
#: ``nnsight.sink.open_sink``). Set by nnsight-serve.
EXPORT_SINK = "NNSIGHT_VLLM_EXPORT_SINK"

#: Names this host in export file names: on a filesystem several nodes share,
#: two workers with one pid would otherwise append to one file.
_HOST = socket.gethostname()

# Direct I/O needs the memory address, the length and the file offset of every
# write to be multiples of the device's block size.
_BLOCK = 4096
# Writer threads one engine's tensor-parallel ranks share by default: enough
# writes in flight for an array of NVMe devices.
_WRITERS = 8
def _iov_max() -> int:
    try:
        limit = os.sysconf("SC_IOV_MAX")
    except (AttributeError, OSError, ValueError):
        return 1024
    return min(limit, 1024) if limit > 0 else 1024


# Separate stretches of the ring one write may take (``os.pwritev``'s limit).
_IOV_MAX = _iov_max()


def _open(path: str) -> int:
    try:
        return os.open(path, os.O_WRONLY | os.O_CREAT | os.O_DIRECT, 0o644)
    except OSError:
        # A filesystem without direct I/O (tmpfs): through the page cache.
        return os.open(path, os.O_WRONLY | os.O_CREAT, 0o644)


def _write_all(file: int, views: list[memoryview], offset: int) -> None:
    """Write ``views`` end to end into ``file`` at ``offset``, again from where a short write stopped."""
    while views:
        if len(views) == 1 or not hasattr(os, "pwritev"):
            written = os.pwrite(file, views[0], offset)
        else:
            written = os.pwritev(file, views, offset)
        offset += written
        while views and written >= len(views[0]):
            written -= len(views.pop(0))
        if written:
            views[0] = views[0][written:]


def _cpus(listed: str) -> set[int]:
    """The CPUs of a sysfs cpulist (``"0-3,8,10-12"``)."""
    cpus: set[int] = set()
    for part in filter(None, listed.strip().split(",")):
        first, _, last = part.partition("-")
        cpus.update(range(int(first), int(last or first) + 1))
    return cpus


def _numa_cpus() -> set[int] | None:
    """The CPUs this process may run on that sit on the current GPU's NUMA node; ``None`` when the node is unknown."""
    device = torch.cuda.get_device_properties(torch.cuda.current_device())
    bus = f"{device.pci_domain_id:04x}:{device.pci_bus_id:02x}:{device.pci_device_id:02x}.0"
    try:
        with open(f"/sys/bus/pci/devices/{bus}/numa_node") as file:
            node = int(file.read())
        if node < 0:  # firmware that does not say, or a machine of one node
            return None
        with open(f"/sys/devices/system/node/node{node}/cpulist") as file:
            listed = file.read()
    except OSError:  # a container without the PCI or node tree in /sys
        return None
    return _cpus(listed) & os.sched_getaffinity(0) or None


def _bind(cpus: set[int] | None) -> None:
    """Run the calling thread on ``cpus`` when they are known.

    Where the kernel refuses (a container that forbids the call, a CPU taken
    offline since it was listed), the thread stays where it is: the store
    works from any CPU, only further from the GPU.
    """
    if cpus:
        with contextlib.suppress(OSError):
            os.sched_setaffinity(0, cpus)


class Store:
    """One process's append-only files of exported tensors.

    Three stages, each bounded, so a slow stage slows the one before it
    instead of growing memory:

    1. `put` copies the tensor on its own device (a kernel the forward does
       not wait for), reserves a region of a pinned host ring, picks the
       next of the ``shards`` files in turn and reserves an offset in it,
       and returns.
    2. A drain thread copies each staged tensor to its region on a stream of
       its own, so the forward's stream never carries the transfer.
    3. A writer thread per file writes that file's regions in the order they
       were reserved, every copied one at once (one ``os.pwritev`` of the
       stretches of the ring they sit in), with direct I/O where the
       filesystem has it: the bytes go from pinned memory to the device
       without a pass through the page cache. The files are written in
       parallel.

    With ``watermark`` above 0 the writers wait until the copied regions not
    yet written fill that fraction of the ring, then write until none are
    left; a caller waiting for room in the ring and `flush` have them write
    sooner.
    """

    def __init__(
        self,
        directory: str,
        capacity: int = 4 << 30,
        staging: int = 2 << 30,
        shards: int = 1,
        watermark: float = 0.0,
    ) -> None:
        if shards < 1:
            raise ValueError(f"the export store needs at least one file ({EXPORT_SHARDS}), got {shards!r}")
        if isinstance(watermark, bool) or not 0.0 <= watermark < 1.0:  # also refuses NaN
            raise ValueError(f"the write-back watermark ({EXPORT_WB_THRESHOLD}) must be in [0, 1), got {watermark!r}")
        os.makedirs(directory, exist_ok=True)
        self.directory = directory
        self.paths = [os.path.join(directory, f"{_HOST}.{os.getpid()}.{shard}.bin") for shard in range(shards)]
        self.files: list[int] = []
        # One line per tensor, appended once its bytes are written: what the
        # file holds is what the index lists, whatever happened to the process.
        self.indices: list[TextIO] = []
        try:
            for path in self.paths:
                self.files.append(_open(path))
                self.indices.append(open(path.removesuffix(".bin") + ".idx", "a"))
            self.offsets = [-(-os.fstat(file).st_size // _BLOCK) * _BLOCK for file in self.files]
            self.capacity = capacity // _BLOCK * _BLOCK
            self.stream, self.cpus = None, None
            if torch.cuda.is_available():
                self.cpus = _numa_cpus()
                # Pinning faults the ring's pages in on the node of the thread
                # that allocates it; on the GPU's own node, the transfer into the
                # ring and the direct I/O out of it stay off the link between sockets.
                allowed = os.sched_getaffinity(0)
                _bind(self.cpus)
                try:
                    self.arena = torch.empty(self.capacity, dtype=torch.uint8, pin_memory=True)
                finally:
                    if self.cpus:
                        _bind(allowed)
                self.stream = torch.cuda.Stream()
            else:
                # Direct I/O needs a block-aligned address, which pinned memory
                # has (it is page-aligned) and the CPU allocator does not promise.
                arena = torch.empty(self.capacity + _BLOCK, dtype=torch.uint8)
                self.arena = arena[-arena.data_ptr() % _BLOCK :][: self.capacity]
        except BaseException:
            for file in self.files:
                os.close(file)
            for index in self.indices:
                index.close()
            raise
        self.next_shard = 0
        self.bytes = memoryview(self.arena.numpy())
        self.head = 0
        # Regions the ring still holds, in the order it reserved them, and per
        # file the regions not yet written, in file order:
        # [start, room, file offset, copied, records, written, region], where
        # ``region`` is the requests whose rows the write holds (`settle`).
        self.pending: deque[list] = deque()
        self.queues: list[deque[list]] = [deque() for _ in self.paths]
        # Tensors copied on the device and waiting for the drain: (entry, tensor, event).
        self.staged: deque[tuple] = deque()
        self.staging, self.staged_bytes = staging, 0
        # The write-back watermark: ring bytes copied and not yet written
        # (`buffered`), the count at which the writers start (`threshold`, 0
        # to write each region at once), whether they write until `buffered`
        # is 0 (`flushing`), and the callers waiting on the writers for room
        # in the ring or for `flush`, who have them write whatever is held.
        self.threshold = int(self.capacity * watermark)
        self.buffered, self.flushing = 0, False
        self.reserve_waiters, self.flush_waiters = 0, 0
        self.changed = threading.Condition()
        self.error: Optional[BaseException] = None
        # On nnsight-serve: each request still running -> the pieces of its rows
        # this process wrote, ``(record, first row, rows, entry)`` (``None`` rows:
        # the whole tensor); and the settled requests waiting for the uploader.
        self.held: dict[Any, list] = {}
        self.uploads: queue.Queue = queue.Queue()
        self.uploader: Optional[threading.Thread] = None
        self.journals = 0
        threading.Thread(target=self._guard, args=(self._drain,), daemon=True, name="nnsight-export_drain").start()
        for shard in range(shards):
            threading.Thread(
                target=self._guard, args=(self._write, shard), daemon=True, name=f"nnsight-export_write{shard}"
            ).start()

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

    def _wait(self, ready: Callable[[], bool]) -> None:
        """Wait, holding `changed`, until ``ready()`` or a stage has failed."""
        while not ready() and self.error is None:
            self.changed.wait()
        if self.error is not None:
            raise RuntimeError("the export store failed") from self.error

    def put(self, tensor: torch.Tensor, **tags: Any) -> dict:
        """Take ``tensor``; return its record. ``tags`` go into the record and
        so into the index, which is how a record is found by name (see `find`)."""
        return self.put_batch(tensor, [list(tensor.shape)], **tags)[0]

    def _room(self, packed: torch.Tensor, shapes: list[list[int]]) -> int:
        """The bytes of the ring ``packed`` takes; raise when it cannot be written as ``shapes``."""
        size = packed.numel() * packed.element_size()
        room = max(-(-size // _BLOCK) * _BLOCK, _BLOCK)
        if room > self.capacity:
            raise ValueError(
                f"a {size}-byte write does not fit the {self.capacity}-byte export buffer ({EXPORT_BUFFER})"
            )
        held = sum(math.prod(shape) for shape in shapes)
        if held != packed.numel():
            raise ValueError(f"shapes {shapes} hold {held} elements and the tensor has {packed.numel()}")
        return room

    def put_batch(
        self,
        packed: torch.Tensor,
        shapes: list[list[int]],
        keys: list[list] | None = None,
        parts: list[list[tuple]] | None = None,
        **tags: Any,
    ) -> list[dict]:
        """Take several tensors laid end to end in ``packed``; return one record each.

        ``shapes[i]`` is tensor ``i``'s shape, and its elements follow tensor
        ``i - 1``'s in ``packed``'s row-major order. The whole of ``packed``
        takes one region of the ring, one copy on the device, one transfer and
        one write; each record points at its own tensor's bytes inside the
        region, so `read` takes it like any other. ``tags`` go into every record,
        and ``keys[i]``, when given, is record ``i``'s ``key`` (see `find`).
        ``parts[i]``, when given, lists the requests whose rows tensor ``i``
        holds, as ``(request, first row, rows)`` (see `settle`).
        """
        room = self._room(packed, shapes)
        item = packed.element_size()
        size = packed.numel() * item
        staged = packed.is_cuda
        if staged:
            with self.changed:
                self._wait(lambda: self.staged_bytes == 0 or self.staged_bytes + size <= self.staging)
                self.staged_bytes += size
        # Everything that can fail (the copy, the wait for room) comes before the
        # write is queued: a queued region is one the writers and `flush` wait
        # for, and the staging budget is given back only by the drain.
        try:
            if staged:
                # Row-major, whatever ``packed``'s strides: the records' offsets count on it.
                copy = packed.clone(memory_format=torch.contiguous_format)
                done = torch.cuda.Event()
                done.record(torch.cuda.current_stream(packed.device))
            else:
                copy = packed.contiguous().reshape(-1).view(torch.uint8)
            with self.changed:
                # A failed store would never write the region.
                if self.error is not None:
                    raise RuntimeError("the export store failed") from self.error
                found = [self._reserve(room)]
                if found[-1] is None:
                    # The writers may be holding the ring's regions under the watermark.
                    self.reserve_waiters += 1
                    self.changed.notify_all()
                    try:
                        self._wait(lambda: found.append(self._reserve(room)) or found[-1] is not None)
                    finally:
                        self.reserve_waiters -= 1
                start = found[-1]
                # The ring is reused, and a region is written whole: without this
                # the bytes after the tensors would be an earlier request's.
                self.arena[start + size : start + room].zero_()
                if not staged:
                    self.arena[start : start + size].copy_(copy)
                shard = self.next_shard
                records, offset = [], self.offsets[shard]
                for index, shape in enumerate(shapes):
                    named = {} if keys is None else {"key": keys[index]}
                    record = {"file": self.paths[shard], "offset": offset, "shape": list(shape)}
                    records.append({**record, "dtype": str(packed.dtype), **tags, **named})
                    offset += math.prod(shape) * item
                region = None
                if parts is not None:
                    # Freed once every request in it is settled; a tensor that is
                    # no request's (a local trace's) keeps the region for good.
                    region = {"shard": shard, "left": {request for each in parts for request, *_ in each}, "keep": not all(parts)}
                entry = [start, room, self.offsets[shard], False, records, False, region]
                for record, each in zip(records, parts or ()):
                    for request, first, rows in each:
                        self.held.setdefault(request, []).append((dict(record), first, rows, entry))
                self.pending.append(entry)
                self.queues[shard].append(entry)
                if staged:
                    self.staged.append((entry, copy, done))
                else:
                    self._copied(entry)
                self.head = start + room
                self.next_shard = (shard + 1) % len(self.paths)
                self.offsets[shard] += room
                self.changed.notify_all()
        except BaseException:
            if staged:
                with self.changed:
                    self.staged_bytes -= size
                    self.changed.notify_all()
            raise
        return records

    def _region(self, entry: list, tensor: torch.Tensor) -> torch.Tensor:
        size = tensor.numel() * tensor.element_size()
        return self.arena[entry[0] : entry[0] + size].view(tensor.dtype).view(tensor.shape)

    def _guard(self, stage: Callable[..., None], *args: Any) -> None:
        try:
            stage(*args)
        except BaseException as error:
            with self.changed:
                self.error = error
                self.changed.notify_all()

    def _copied(self, entry: list) -> None:
        """Mark ``entry``'s region copied into the ring, holding `changed`; start the writers at the watermark."""
        entry[3] = True
        self.buffered += entry[1]
        if self.threshold and self.buffered >= self.threshold:
            self.flushing = True
        self.changed.notify_all()

    def _drain(self) -> None:
        _bind(self.cpus)
        while True:
            with self.changed:
                while not self.staged:
                    self.changed.wait()
                batch = list(self.staged)
                self.staged.clear()
            # Every transfer waits for its device copy and runs on this stream,
            # so nothing is queued on the forward's. They are all queued before
            # the first is waited on, so the link carries them back to back.
            copying: deque[tuple] = deque()
            with torch.cuda.stream(self.stream):
                for entry, copy, done in batch:
                    done.wait(self.stream)
                    self._region(entry, copy).copy_(copy, non_blocking=True)
                    landed = torch.cuda.Event()
                    landed.record(self.stream)
                    copying.append((entry, copy, landed))
            del batch, copy
            # `copying` holds each device copy until its transfer has run, so
            # the allocator cannot hand its memory out under the transfer.
            while copying:
                entry, copy, landed = copying.popleft()
                landed.synchronize()
                size = copy.numel() * copy.element_size()
                del copy
                with self.changed:
                    self.staged_bytes -= size
                    self._copied(entry)

    def _write(self, shard: int) -> None:
        _bind(self.cpus)
        queue, file, index = self.queues[shard], self.files[shard], self.indices[shard]
        while True:
            with self.changed:
                while not (
                    queue
                    and queue[0][3]
                    and (not self.threshold or self.flushing or self.reserve_waiters or self.flush_waiters)
                ):
                    self.changed.wait()
                # Every copied region at the head of this file's queue goes in one
                # write: in the file they follow each other. In the ring they are
                # apart when several files take turns and where the ring wraps, so
                # each stretch of the ring they fill is one buffer of the write.
                spans: list[list[int]] = []
                count, offset = 0, queue[0][2]
                while count < len(queue) and queue[count][3]:
                    start, room = queue[count][:2]
                    if spans and spans[-1][1] == start:
                        spans[-1][1] += room
                    elif len(spans) < _IOV_MAX:
                        spans.append([start, start + room])
                    else:
                        break
                    count += 1
            _write_all(file, [self.bytes[start:end] for start, end in spans], offset)
            with self.changed:
                for _ in range(count):
                    entry = queue.popleft()
                    entry[5] = True
                    self.buffered -= entry[1]
                    for record in entry[4]:
                        index.write(json.dumps(record) + "\n")
                # `buffered` counts the regions other writers are still writing,
                # so the writers stop only once every one of them is done.
                if not self.buffered:
                    self.flushing = False
                # The ring frees space from its oldest region on (`_reserve`), so a
                # region written ahead of an older one of another file waits for it.
                while self.pending and self.pending[0][5]:
                    self.pending.popleft()
                self.changed.notify_all()

    def settle(self, request: Any, key: Optional[str]) -> None:
        """``request`` is over: upload the rows of it this process wrote to the sink as object ``key``, then free them.

        ``key`` ``None`` frees them without an upload. The upload runs on a
        thread of its own once the rows are in their files; a write's region
        of the file is freed when every request whose rows it holds is settled.
        """
        with self.changed:
            held = self.held.pop(request, None)
        if not held:
            return
        if self.uploader is None:
            self.uploader = threading.Thread(target=self._upload_loop, daemon=True, name="nnsight-export_upload")
            self.uploader.start()
        self.uploads.put((request, key, held))

    def _upload_loop(self) -> None:
        while True:
            request, key, held = self.uploads.get()
            try:
                entries = list({id(entry): entry for *_, entry in held}.values())
                with self.changed:
                    # Have the writers write what they hold below the watermark.
                    self.flush_waiters += 1
                    self.changed.notify_all()
                    try:
                        self._wait(lambda: all(entry[5] for entry in entries))
                    finally:
                        self.flush_waiters -= 1
                if key is not None:
                    # Listed before the upload, once the bytes are in the files:
                    # a restarted worker uploads what this one did not (`recover`).
                    self.journals += 1
                    journal = os.path.join(self.directory, "commits", f"{_HOST}.{os.getpid()}.{self.journals}.json")
                    os.makedirs(os.path.dirname(journal), exist_ok=True)
                    tensors = [_piece(*piece[:3]) for piece in held]
                    with open(journal, "w") as file:
                        json.dump({"key": key, "tensors": tensors}, file)
                    _upload(key, tensors)
                    os.unlink(journal)
                self._release(request, entries)
            except Exception:
                # The rows stay in the files, and a listed upload is tried again by `recover`.
                _logger.exception("Failed to settle the exports of request %s (object %s)", request, key)
            finally:
                self.uploads.task_done()

    def _release(self, request: Any, entries: list) -> None:
        """Take ``request`` out of the regions of ``entries``; free each region no request is left in."""
        freed = []
        with self.changed:
            for entry in entries:
                region = entry[6]
                region["left"].discard(request)
                if not region["left"] and not region["keep"]:
                    freed.append((region["shard"], entry[2], entry[1]))
        for shard, offset, room in freed:
            _free(self.files[shard], self.paths[shard], offset, room)

    def flush(self) -> None:
        """Return once every tensor handed to `put` is in its file."""
        with self.changed:
            # Below the watermark the writers hold what is copied.
            self.flush_waiters += 1
            self.changed.notify_all()
            try:
                self._wait(lambda: not self.pending)
            finally:
                self.flush_waiters -= 1
            for index in self.indices:
                index.flush()

        def sync(file: int, index: TextIO) -> None:
            os.fsync(file)
            os.fsync(index.fileno())

        if len(self.files) == 1:
            sync(self.files[0], self.indices[0])
            return
        # The files sync at once rather than one after another; `map` raises the
        # first failure once every sync has returned.
        with ThreadPoolExecutor(len(self.files)) as pool:
            list(pool.map(sync, self.files, self.indices))


_store: Store | None = None
#: Engine steps begun in this process (`begin_step`).
_step = 0
#: How many writes `put` has been asked for in this step. The tensor-parallel
#: ranks run the same blocks in lockstep and ask for the same writes in the same
#: order, so the step and the count name one write on every rank.
_puts = 0


def begin_step() -> None:
    """Start counting writes for a new engine step.

    Every tensor-parallel rank calls this once at the start of every engine
    step. A rank whose write failed partway through a step (an out-of-memory
    copy) has counted fewer writes than the others; restarting the count here
    keeps that from shifting the keys and turns of later steps and traces.
    """
    global _step, _puts
    _step, _puts = _step + 1, 0


def _ensure_store(ranks: int) -> Store:
    global _store
    if _store is None:
        # Every rank of the group writes, so the default ring, staging budget
        # and writer threads are split across them. The ring is a power of two
        # because the pinned allocator rounds up to one (`EXPORT_BUFFER`).
        _store = Store(
            os.environ[EXPORT_DIR],
            int(os.environ.get(EXPORT_BUFFER, 1 << max(30, ((4 << 30) // ranks).bit_length() - 1))),
            int(os.environ.get(EXPORT_STAGING, max(1 << 30, (2 << 30) // ranks))),
            int(os.environ.get(EXPORT_SHARDS, max(1, _WRITERS // ranks))),
            float(os.environ.get(EXPORT_WB_THRESHOLD, 0.0)),
        )
    return _store


def _parts(caller: Any) -> list[tuple]:
    """``(request, first row, rows)`` of each request on nnsight-serve whose rows a tensor ``caller`` exports holds.

    A worker of one request holds the whole tensor (``rows`` ``None``). A
    worker for several requests (a batched or vectorized edit's) says which
    rows are whose while it exports (``export_rows``); without that each of
    its requests is given the whole tensor.
    """
    if caller is None:
        return []
    requests = caller.export_requests
    if caller.export_rows is None:
        return [(request, 0, None) for request in requests if request.tracked]
    starts, lengths = caller.export_rows
    return [(request, start, length) for request, start, length in zip(requests, starts, lengths) if request.tracked]


def put(packed: torch.Tensor, shapes: list[list[int]], callers: Optional[list] = None, **tags: Any) -> list[dict | None]:
    """Write the tensors in ``packed`` to a worker's export files (`Store.put_batch`).

    Under tensor parallelism every rank runs the block and holds the value,
    and the ranks take turns writing: write ``n`` of engine step ``s``
    (`begin_step`) falls to rank ``(s + n) % size``, so the transfers and writes spread over every rank's GPU link and NUMA
    node with no message between ranks. The first rank's saves are the ones
    a trace returns, so for a write another rank makes it returns a handle
    naming the write by ``key`` (the caller's own ``key`` tag when it gives
    one), which `read` finds in that rank's index; the other ranks return
    ``None`` for each tensor. A value that differs between ranks (a weight
    slice) is written as the rank whose turn it is holds it, and its records
    and handles say which rank that was (``rank``). Every record has a key,
    which names its tensor in its request's sink object (`tensor_name`).

    ``callers[i]`` is the worker that exports tensor ``i`` (by default the one
    running), which says whose rows the tensor holds (`settle`).
    """
    from ...intervention.interleaver import Mediator
    from vllm.distributed.parallel_state import get_pp_group, get_tp_group

    global _puts
    group = get_tp_group()
    store = _ensure_store(group.world_size)
    # Every rank checks the write before it takes a turn, so a refused one
    # raises on the first rank, whose errors the trace reports, and leaves the
    # ranks' counts alike.
    store._room(packed, shapes)
    turn, _puts = _puts, _puts + 1
    # Offset by the step so the turns rotate across steps even when a trace
    # makes one write per step.
    writer = (_step + turn) % group.world_size
    keys = None
    if "key" not in tags:  # a pipeline stage names its exports itself
        run = os.environ.get(EXPORT_RUN, "")
        keys = [[run, get_pp_group().rank_in_group, _step, turn, index] for index in range(len(shapes))]
    parts = None
    if group.rank_in_group == writer:
        parts = [_parts(caller) for caller in (callers or [Mediator.running()] * len(shapes))]
        parts = parts if any(parts) else None
    if group.world_size == 1:
        return store.put_batch(packed, shapes, keys=keys, parts=parts, **tags)
    tags = {**tags, "rank": writer}
    if group.rank_in_group == writer:
        written = store.put_batch(packed, shapes, keys=keys, parts=parts, **tags)
        if writer == 0:
            return written
    if group.rank_in_group != 0:
        return [None] * len(shapes)
    keys = keys or [tags["key"]] * len(shapes)
    return [{"key": key, "shape": list(shape), "dtype": str(packed.dtype), **tags} for key, shape in zip(keys, shapes)]


class Exports:
    """The callee of an export that goes through the engine's coalescer.

    Registered with the coalescer as a ``rows="span"`` module (see
    ``intervention/coalesce.py``), which it stands in for: the coalescer gives
    `_run` the rows of every worker exporting at this point of the step as one
    tensor and each worker's row count, and resumes each worker with its item
    of the list returned. Every tensor-parallel rank's workers park on the
    call, so the ranks' workers stay in step; `put` writes on the rank whose
    turn it is. The coalescer also passes the workers (``callers``), so the
    write knows whose rows each tensor is.
    """

    #: Asks the coalescer for ``callers=``.
    takes_callers = True

    def __init__(self) -> None:
        # What the coalescer keys a call by and looks up in its registry.
        self._module = self

    def _run(self, rows: torch.Tensor, sizes: list[int], callers: list, **tags: Any) -> list[Optional[dict]]:
        return put(rows, [[size, *rows.shape[1:]] for size in sizes], callers=callers, **tags)


#: The one callee of every coalesced export in this process.
EXPORTS = Exports()


def export(tensor: torch.Tensor, **tags: Any) -> Optional[dict]:
    """Write ``tensor`` to this worker's export file; return where it is, for `read`.

    Called inside a trace on an engine built with ``export_dir``. ``tags`` go
    into the record. Under tensor parallelism the ranks take turns writing;
    the first rank returns the record or a handle naming it, and the others
    return ``None`` (see `put`).

    On an engine with a coalescer (the default; see ``coalesce.COALESCE``) the
    block parks here until the other requests of the step have run as far, and
    the tensors they export at this point, when they agree in dtype and in the
    shape of a row, are written as one (`Store.put_batch`). The record returned
    is this request's own either way.
    """
    from ...intervention.interleaver import Mediator

    if "key" in tags:
        # Records are found by key (`find`), so a key two blocks share would let
        # one read or free the other's bytes; the engine names its keys itself.
        raise ValueError("export reserves the key tag for the engine's own handles; tag the export by another name")
    if isinstance(tensor, Value):  # a vectorized edit's value: one write for its requests
        return exported(tensor, export, tags)
    running = Mediator.running()
    if (
        running is not None
        and running.interleaver.interleaving
        and running.interleaver.coalescer is not None
        and tensor.ndim > 0
    ):
        return Mediator.call(EXPORTS, (tensor,), tags)
    return write(tensor, **tags)


def write(tensor: torch.Tensor, **tags: Any) -> Optional[dict]:
    """`export` without the coalescer: ``tensor`` is written on its own, now."""
    if isinstance(tensor, Value):
        return exported(tensor, write, tags)
    return put(tensor, [list(tensor.shape)], **tags)[0]


def export_value(value: Any, export: Callable[..., Optional[dict]] = export, **tags: Any) -> Any:
    """`export` for what a module returns: a tensor, or a tuple or list of tensors.

    A sequence gives one record per tensor, each tagged with its position
    (``leaf``), so a read by name returns them in order. ``export`` is what
    writes each tensor: `export`, or `write` to keep it out of the coalescer.
    """
    tensor = (torch.Tensor, Value)  # a vectorized edit's value stands for one request's tensor
    if isinstance(value, tensor):
        return export(value, **tags)
    if not isinstance(value, (tuple, list)) or not all(isinstance(item, tensor) for item in value):
        raise TypeError(
            f"export takes a tensor or a sequence of tensors, got {type(value).__name__}; "
            "pass select= to pick the tensors out of the module's output"
        )
    return [export(item, leaf=leaf, **tags) for leaf, item in enumerate(value)]


def flush() -> None:
    """Wait for this process's exports to reach the file, and its settled requests' to reach the sink (the worker's side of ``export_flush``)."""
    if _store is not None:
        _store.flush()
        _store.uploads.join()


def settle(request: Any, key: Optional[str]) -> None:
    """``request`` is over: send what this process wrote of it to the sink as object ``key`` (``None``: free it). See `Store.settle`."""
    if _store is not None:
        _store.settle(request, key)


def object_key(target: str, index: int) -> str:
    """The sink object of what this process wrote for sequence ``index`` of the request sent with ``target``.

    A request's tensors are spread over the workers that wrote them (the
    tensor-parallel ranks take turns; each pipeline stage writes its own), so
    each worker uploads an object of its own under ``target/index/``.
    """
    worker = hashlib.sha256(f"{_HOST}:{os.getpid()}".encode()).hexdigest()[:16]
    return f"{target}/{index}/{worker}.safetensors"


def tensor_name(record: dict) -> str:
    """The name a record's tensor has in its request's sink object; a handle without ``leaf`` names a sequence."""
    name = ".".join(str(part) for part in record["key"])
    return f"{name}.{record['leaf']}" if "leaf" in record else name


def _piece(record: dict, first: int, rows: Optional[int]) -> list:
    """``[name, file, offset, length, shape, dtype]`` of a request's rows of a record (``rows`` ``None``: all of it)."""
    shape, dtype = list(record["shape"]), record["dtype"]
    item = _itemsize(dtype)
    if rows is None:
        return [tensor_name(record), record["file"], record["offset"], math.prod(shape) * item, shape, dtype]
    row = math.prod(shape[1:]) * item
    return [tensor_name(record), record["file"], record["offset"] + first * row, rows * row, [rows, *shape[1:]], dtype]


_sink: Any = None


def _upload(key: str, tensors: list) -> None:
    """Write ``[name, file, offset, length, shape, dtype]`` tensors to the sink as one safetensors object."""
    from ...sink import open_sink, tensors_object

    global _sink
    if _sink is None:
        _sink = open_sink(json.loads(os.environ[EXPORT_SINK]))
    stream, size = tensors_object([(name, (path, offset, length), shape, dtype) for name, path, offset, length, shape, dtype in tensors])
    with stream:
        _sink.put(key, stream, size)


def _dead(name: str) -> bool:
    """Whether the process a ``{host}.{pid}.{n}.{ext}`` file is named after is a finished one on this host."""
    host, pid, *_ = name.rsplit(".", 3)
    if host != _HOST or not pid.isdigit() or int(pid) == os.getpid():
        return False
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return True
    except PermissionError:
        pass
    return False


def recover() -> str:
    """Upload what this host's finished workers settled and never uploaded, then delete their files; return the host's name.

    For nnsight-serve, which calls it on every worker as it starts. A worker
    lists a settled request's tensors in ``commits/`` before it uploads them,
    and removes the list once they are in the sink. The files of a previous
    run hold nothing else anyone has a handle on: a request still running
    when it stopped never returned one.
    """
    directory = os.environ.get(EXPORT_DIR)
    if directory is None or EXPORT_SINK not in os.environ:
        return _HOST
    os.makedirs(directory, exist_ok=True)
    commits = os.path.join(directory, "commits")
    # The workers of this host start together; one at a time recovers.
    with open(os.path.join(directory, f".{_HOST}.lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        kept = set()
        for name in sorted(os.listdir(commits)) if os.path.isdir(commits) else ():
            if not name.endswith(".json") or not _dead(name):
                continue
            path = os.path.join(commits, name)
            try:
                with open(path) as file:
                    listed = json.load(file)
                _upload(listed["key"], listed["tensors"])
                os.unlink(path)
            except Exception:
                _logger.exception("Failed to upload the exports listed in %s; keeping its files", path)
                kept.add(name.rsplit(".", 3)[1])
        for name in os.listdir(directory):
            if name.endswith((".bin", ".idx")) and _dead(name) and name.rsplit(".", 3)[1] not in kept:
                os.unlink(os.path.join(directory, name))
    return _HOST


def records(path: str) -> list[dict]:
    """Every tensor written to the export file at ``path``, in order, from its index.

    A line without its newline is one a writer has not finished appending, and
    is left out.
    """
    with open(path.removesuffix(".bin") + ".idx") as index:
        return [json.loads(line) for line in index if line.endswith("\n")]


#: Per export directory, what `find` has read of its index files: per file its
#: inode and the bytes read, and every keyed record by its key (as JSON). Never
#: evicted: it holds one entry per export directory read in this process, and
#: one record per tensor written there.
_indexed: dict[str, tuple[dict[str, tuple[int, int]], dict[str, list[dict]]]] = {}
#: Held while `_keyed` reads and extends `_indexed`, so reads from several
#: threads do not append the same lines twice.
_indexed_lock = threading.Lock()


def _keyed(directory: str) -> dict[str, list[dict]]:
    """Every keyed record in ``directory``'s index files by key, reading only the lines added since the last call.

    The writers only append, so a file that shrank, was replaced or is gone
    means the directory was rewritten, and it is read again from the start.
    """
    with _indexed_lock:
        files, keys = _indexed.setdefault(directory, ({}, {}))
        stats = {name: os.stat(os.path.join(directory, name)) for name in os.listdir(directory) if name.endswith(".idx")}
        if any(
            name not in stats or stats[name].st_ino != inode or stats[name].st_size < done
            for name, (inode, done) in files.items()
        ):
            files, keys = _indexed[directory] = ({}, {})
        for name, stat in stats.items():
            done = files.get(name, (stat.st_ino, 0))[1]
            if stat.st_size == done:
                continue
            with open(os.path.join(directory, name), "rb") as index:
                index.seek(done)
                data = index.read()
            # Up to the last newline: a line without one is still being appended.
            data = data[: data.rfind(b"\n") + 1]
            for line in data.splitlines():
                record = json.loads(line)
                if "key" in record:
                    keys.setdefault(json.dumps(record["key"]), []).append(record)
            files[name] = (stat.st_ino, done + len(data))
        return keys


def find(key: list, directory: Optional[str] = None) -> list[dict]:
    """The records written under ``key``, in the order of their tensors.

    ``directory`` is the engine's ``export_dir`` (the default is the one this
    process's engine was built with). A record is in an index once its bytes
    are in the file, so this is for after ``export_flush``.
    """
    directory = directory or os.environ[EXPORT_DIR]
    found = _keyed(directory).get(json.dumps(key), [])
    if not found:
        raise KeyError(f"no exported tensor under {key} in {directory}; call export_flush() before reading")
    return sorted(found, key=lambda record: record.get("leaf", 0))


def _itemsize(dtype: str) -> int:
    return torch.empty(0, dtype=getattr(torch, dtype.removeprefix("torch."))).element_size()


# fallocate(2) modes: free a range inside a file, keeping its size.
_PUNCH_HOLE = 0x02 | 0x01  # FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE
_libc = None
_logger = logging.getLogger("nnsight.export")


def _punch(file: int, offset: int, length: int) -> None:
    global _libc
    if _libc is None:
        _libc = ctypes.CDLL(None, use_errno=True)
        _libc.fallocate.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_long, ctypes.c_long]
    if _libc.fallocate(file, _PUNCH_HOLE, offset, length) != 0:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code))


def _free(file: int, path: str, offset: int, room: int) -> None:
    """Free a written region of an export file (block-aligned, as `Store` lays regions out).

    The bytes are punched out (``fallocate`` with ``FALLOC_FL_PUNCH_HOLE``),
    so every other record keeps its offset, and the region reads as zeros. On
    a filesystem that cannot punch holes the space stays, with a warning.
    """
    try:
        _punch(file, offset, room)
    except OSError as error:
        if error.errno not in (errno.EOPNOTSUPP, errno.ENOSYS):
            raise
        _logger.warning("%s cannot punch holes (%s); freed exports keep their space", path, error)


def read(where: dict, directory: Optional[str] = None) -> Any:
    """The tensor an `export` record points at, read from its file.

    ``where`` is a record, or a handle that names the records by ``key`` (what
    ``module.export()`` returns under pipeline parallelism, and under tensor
    parallelism for a write another rank made): that gives the tensor, or the
    list of tensors when the exported value was a sequence. A handle that says
    the ``shape`` and ``dtype`` of one tensor is checked against the record
    found, so a key that names another write raises instead of reading it.
    """
    if "file" not in where:
        found = find(where["key"], directory)
        if "leaf" in where:  # one tensor of a sequence (a tensor-parallel write of one leaf)
            found = [record for record in found if record.get("leaf") == where["leaf"]]
            if not found:
                raise KeyError(f"no exported tensor under {where['key']} at leaf {where['leaf']}")
        if "leaf" in found[0] and "leaf" not in where:  # every tensor of a sequence
            return [read(record) for record in found]
        record = found[0]
        # A handle of rows carries the shape and dtype of the whole write.
        for name in ("shape", "dtype"):
            if name in where and where[name] != record[name]:
                raise ValueError(
                    f"the handle under {where['key']} has {name} {where[name]}; its record has {record[name]}"
                )
        if "rows" in where:  # one request's rows of a batched or vectorized edit's write
            start, length = where["rows"]
            return read(record)[start : start + length]
        return read(record)
    dtype = getattr(torch, where["dtype"].removeprefix("torch."))
    size = torch.empty(0, dtype=dtype).element_size()
    for extent in where["shape"]:
        size *= extent
    with open(where["file"], "rb") as file:
        file.seek(where["offset"])
        data = bytearray(file.read(size))
    if not size:
        return torch.empty(where["shape"], dtype=dtype)
    return torch.frombuffer(data, dtype=dtype).view(where["shape"])
