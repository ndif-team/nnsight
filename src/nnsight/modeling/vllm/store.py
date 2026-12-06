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
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import threading
from collections import deque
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

# Direct I/O needs the memory address, the length and the file offset of every
# write to be multiples of the device's block size.
_BLOCK = 4096
# Writer threads one engine's tensor-parallel ranks share by default: enough
# writes in flight for an array of NVMe devices.
_WRITERS = 8


def _open(path: str) -> int:
    try:
        return os.open(path, os.O_WRONLY | os.O_CREAT | os.O_DIRECT, 0o644)
    except OSError:
        # A filesystem without direct I/O (tmpfs): through the page cache.
        return os.open(path, os.O_WRONLY | os.O_CREAT, 0o644)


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
       were reserved, with direct I/O where the filesystem has it: the bytes
       go from pinned memory to the device without a pass through the page
       cache. The files are written in parallel.
    """

    def __init__(self, directory: str, capacity: int = 4 << 30, staging: int = 2 << 30, shards: int = 1) -> None:
        if shards < 1:
            raise ValueError(f"the export store needs at least one file ({EXPORT_SHARDS}), got {shards!r}")
        os.makedirs(directory, exist_ok=True)
        self.paths = [os.path.join(directory, f"{os.getpid()}.{shard}.bin") for shard in range(shards)]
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
        # [start, room, file offset, copied, records, written].
        self.pending: deque[list] = deque()
        self.queues: list[deque[list]] = [deque() for _ in self.paths]
        # Tensors copied on the device and waiting for the drain: (entry, tensor, event).
        self.staged: deque[tuple] = deque()
        self.staging, self.staged_bytes = staging, 0
        self.changed = threading.Condition()
        self.error: Optional[BaseException] = None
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
        self, packed: torch.Tensor, shapes: list[list[int]], keys: list[list] | None = None, **tags: Any
    ) -> list[dict]:
        """Take several tensors laid end to end in ``packed``; return one record each.

        ``shapes[i]`` is tensor ``i``'s shape, and its elements follow tensor
        ``i - 1``'s in ``packed``'s row-major order. The whole of ``packed``
        takes one region of the ring, one copy on the device, one transfer and
        one write; each record points at its own tensor's bytes inside the
        region, so `read` takes it like any other. ``tags`` go into every record,
        and ``keys[i]``, when given, is record ``i``'s ``key`` (see `find`).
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
                found: list = []
                self._wait(lambda: found.append(self._reserve(room)) or found[-1] is not None)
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
                entry = [start, room, self.offsets[shard], not staged, records, False]
                self.pending.append(entry)
                self.queues[shard].append(entry)
                if staged:
                    self.staged.append((entry, copy, done))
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

    def _drain(self) -> None:
        _bind(self.cpus)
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

    def _write(self, shard: int) -> None:
        _bind(self.cpus)
        queue, file, index = self.queues[shard], self.files[shard], self.indices[shard]
        while True:
            with self.changed:
                while not (queue and queue[0][3]):
                    self.changed.wait()
                # Every copied region of this file that follows the first one in
                # the ring goes in one write; in the file they follow each other.
                start, room, offset = queue[0][:3]
                count, end = 1, start + room
                while count < len(queue) and queue[count][3] and queue[count][0] == end:
                    end += queue[count][1]
                    count += 1
            data = self.bytes[start:end]
            while data:
                written = os.pwrite(file, data, offset)
                data, offset = data[written:], offset + written
            with self.changed:
                for _ in range(count):
                    entry = queue.popleft()
                    entry[5] = True
                    for record in entry[4]:
                        index.write(json.dumps(record) + "\n")
                # The ring frees space from its oldest region on (`_reserve`), so a
                # region written ahead of an older one of another file waits for it.
                while self.pending and self.pending[0][5]:
                    self.pending.popleft()
                self.changed.notify_all()

    def flush(self) -> None:
        """Return once every tensor handed to `put` is in its file."""
        with self.changed:
            self._wait(lambda: not self.pending)
            for index in self.indices:
                index.flush()
        for file, index in zip(self.files, self.indices):
            os.fsync(file)
            os.fsync(index.fileno())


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
        )
    return _store


def put(packed: torch.Tensor, shapes: list[list[int]], **tags: Any) -> list[dict | None]:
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
    and handles say which rank that was (``rank``).
    """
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
    if group.world_size == 1:
        return store.put_batch(packed, shapes, **tags)
    tags = {**tags, "rank": writer}
    keys = None
    if "key" not in tags:  # a pipeline stage names its exports itself
        run = os.environ.get(EXPORT_RUN, "")
        keys = [[run, get_pp_group().rank_in_group, _step, turn, index] for index in range(len(shapes))]
    if group.rank_in_group == writer:
        written = store.put_batch(packed, shapes, keys=keys, **tags)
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
    turn it is.
    """

    def __init__(self) -> None:
        # What the coalescer keys a call by and looks up in its registry.
        self._module = self

    def _run(self, rows: torch.Tensor, sizes: list[int], **tags: Any) -> list[Optional[dict]]:
        return put(rows, [[size, *rows.shape[1:]] for size in sizes], **tags)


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
    """Wait for this process's exports to reach the file (the worker's side of ``export_flush``)."""
    if _store is not None:
        _store.flush()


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
