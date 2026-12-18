"""An untrusted intervention in a spawned process, driven by the host without blocking.

`SandboxWorkerClient` starts the process and talks to it over a pipe in
msgpack messages that carry tensors as raw bytes:

* worker -> host: ``WAIT_SITE(site)``, ``EDIT(site, tensor)``, ``SAVE(name, tensor)``, ``END()``, ``ERROR(msg)``
* host -> worker: ``PROVIDE(site, tensor)``

Each step the worker visits its sites in order: it announces ``WAIT_SITE``,
receives the site's value in ``PROVIDE``, runs the intervention, and sends
its ``SAVE``s and then the ``EDIT``. After its last step it sends ``END``.
Every host read takes a timeout (``Connection.poll``), so a slow or hung
worker never stalls the host. The isolation is the process boundary: the
worker holds no reference to the host's model or tensors. It applies no
syscall filtering.

`run_mixed_with_sandbox` schedules verified ``ProgramIR`` requests and such
sandboxed requests together through `SandboxSuspensionManager`: a sandboxed
request whose worker misses the wait budget is parked with its token
discarded, and once the reply arrives it replays that token with the edits
it already received (the leftover edits) and continues.
"""

from __future__ import annotations

import math
import multiprocessing
import time
from functools import partial
from multiprocessing.connection import wait
from typing import Any, Callable, Union

import msgspec
import torch

from .dsl import TraceFallback
from .executor import BatchLayout, RequestOutput, StepExecutor, validate_request_bindings
from .ir import ProgramIR
from .sandbox import SandboxSuspensionManager

_DTYPES = {
    str(dtype).removeprefix("torch."): dtype
    for dtype in (
        torch.bool, torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64,
        torch.float16, torch.bfloat16, torch.float32, torch.float64,
    )
}


class WaitSite(msgspec.Struct, frozen=True, tag="WAIT_SITE"):
    """Worker -> host: the worker waits for the value at ``site``."""

    site: str


class Edit(msgspec.Struct, frozen=True, tag="EDIT"):
    """Worker -> host: the value the forward continues with at ``site``."""

    site: str
    tensor_bytes: bytes
    shape: tuple[int, ...]
    dtype: str


class Save(msgspec.Struct, frozen=True, tag="SAVE"):
    """Worker -> host: a value the intervention saved under ``name``."""

    name: str
    tensor_bytes: bytes
    shape: tuple[int, ...]
    dtype: str


class End(msgspec.Struct, frozen=True, tag="END"):
    """Worker -> host: the worker ran all its steps and exits."""


class Error(msgspec.Struct, frozen=True, tag="ERROR"):
    """Worker -> host: the intervention raised; the worker exits."""

    msg: str


class Provide(msgspec.Struct, frozen=True, tag="PROVIDE"):
    """Host -> worker: the value at ``site``."""

    site: str
    tensor_bytes: bytes
    shape: tuple[int, ...]
    dtype: str


WorkerMessage = Union[WaitSite, Edit, Save, End, Error]
# What a sandboxed request is submitted under: no verified program, so the manager treats it as untrusted.
_UNTRUSTED = TraceFallback(reason="runs in a sandbox worker", rule="sandboxed", source_line=0)
_MAX_DIM = 1 << 30
# Errors a malformed worker message raises while it is decoded; each aborts only that worker's request.
_WORKER_FAULTS = (ValueError, OverflowError, RuntimeError)
_FROM_WORKER = msgspec.msgpack.Decoder(WorkerMessage)
_FROM_HOST = msgspec.msgpack.Decoder(Provide)
_ENCODER = msgspec.msgpack.Encoder()


def _fields(tensor: torch.Tensor) -> dict[str, Any]:
    flat = tensor.detach().to("cpu").contiguous()
    data = flat.reshape(-1).view(torch.uint8).numpy().tobytes()
    return {"tensor_bytes": data, "shape": tuple(flat.shape), "dtype": str(flat.dtype).removeprefix("torch.")}


def _tensor(message: Edit | Save | Provide) -> torch.Tensor:
    # Checked before use: the host decodes what an untrusted worker sent. The bound keeps torch.empty from
    # overflowing on a zero-size shape whose other dims are huge.
    if message.dtype not in _DTYPES or any(size < 0 or size > _MAX_DIM for size in message.shape):
        raise RuntimeError(f"sandbox message carries dtype {message.dtype!r} and shape {message.shape}, which cannot be decoded")
    dtype = _DTYPES[message.dtype]
    count = math.prod(message.shape)
    if len(message.tensor_bytes) != count * dtype.itemsize:
        raise RuntimeError(f"sandbox message for shape {message.shape} {message.dtype} carries {len(message.tensor_bytes)} bytes")
    if not count:
        return torch.empty(message.shape, dtype=dtype)
    return torch.frombuffer(bytearray(message.tensor_bytes), dtype=torch.uint8).view(dtype).reshape(message.shape)


# ---------------------------------------------------------------------------
# Worker process
# ---------------------------------------------------------------------------


def _intervention(fn: Callable | str) -> Callable:
    if not isinstance(fn, str):
        return fn
    namespace: dict[str, Any] = {"__name__": "nnengine_sandbox"}
    exec(compile(fn, "<sandbox>", "exec"), namespace)
    return namespace["intervene"]


def _send_save(name: str, value: torch.Tensor, *, conn: Any) -> None:
    # The intervention's `save(name, value)`, positional as the intervention calls it.
    conn.send_bytes(_ENCODER.encode(Save(name=name, **_fields(torch.as_tensor(value)))))


def _serve(conn: Any, fn: Callable | str, sites: tuple[str, ...], steps: int) -> None:
    # The worker's main loop; an error ends it with ERROR, a closed pipe ends it silently.
    try:
        intervene = _intervention(fn)
        save = partial(_send_save, conn=conn)
        for _ in range(steps):
            for site in sites:
                conn.send_bytes(_ENCODER.encode(WaitSite(site=site)))
                given = _FROM_HOST.decode(conn.recv_bytes())
                if given.site != site:
                    raise RuntimeError(f"host provided {given.site!r} while the worker waited at {site!r}")
                value = _tensor(given)
                out = intervene(site, value, save)
                out = value if out is None else torch.as_tensor(out)
                conn.send_bytes(_ENCODER.encode(Edit(site=site, **_fields(out))))
        conn.send_bytes(_ENCODER.encode(End()))
    except (EOFError, BrokenPipeError):
        return
    except Exception as error:
        conn.send_bytes(_ENCODER.encode(Error(msg=f"{type(error).__name__}: {error}")))
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Host handle
# ---------------------------------------------------------------------------


class SandboxWorkerClient:
    """The host's handle on one sandbox worker process; no call waits longer than the timeout it is given.

    ``fn`` is a picklable top-level callable or Python source defining
    ``intervene``; either is called as ``intervene(site, value, save)`` and
    returns the edited value (or None to keep it), calling ``save(name,
    tensor)`` for anything to return. ``sites`` are visited in this order
    every step, for ``steps`` steps. ``saves`` collects what arrived.

    A worker message over ``max_message_bytes``, or more than
    ``max_saves_per_step`` SAVEs before one EDIT, fails the worker.
    """

    def __init__(
        self,
        fn: Callable | str,
        *,
        sites: tuple[str, ...],
        steps: int,
        max_message_bytes: int = 64 * 1024 * 1024,
        max_saves_per_step: int = 64,
    ) -> None:
        self.max_message_bytes, self.max_saves_per_step = max_message_bytes, max_saves_per_step
        self._step_saves = 0  # SAVEs received since the last PROVIDE
        context = multiprocessing.get_context("spawn")
        self.conn, child = context.Pipe(duplex=True)
        self.process = context.Process(target=_serve, args=(child, fn, tuple(sites), steps), daemon=True)
        self.process.start()
        child.close()
        self.ready_site: str | None = None  # the site the worker announced and has not been given yet
        self.ended = False
        self.saves: dict[str, list[torch.Tensor]] = {}
        self._sent: Provide | None = None  # the PROVIDE awaiting its EDIT

    def _receive(self, timeout_sec: float) -> WorkerMessage | None:
        if not self.conn.poll(timeout_sec):
            return None
        try:
            message = _FROM_WORKER.decode(self.conn.recv_bytes(self.max_message_bytes))
        except EOFError as error:
            raise RuntimeError(f"sandbox worker exited (exit code {self.process.exitcode})") from error
        except OSError as error:  # also what recv_bytes raises, before reading the body, for a message over the limit
            raise RuntimeError(f"sandbox worker connection failed ({error}; message limit {self.max_message_bytes} bytes)") from error
        except msgspec.DecodeError as error:  # ValidationError included
            raise RuntimeError(f"sandbox worker sent an undecodable message: {error}") from error
        if isinstance(message, Error):
            raise RuntimeError(f"sandbox worker failed: {message.msg}")
        return message

    def poll_ready(self, timeout_sec: float) -> str | None:
        """The site the worker waits at, or None if it announced none within ``timeout_sec`` (or ended)."""
        if self.ready_site is None and not self.ended and self._sent is None:
            message = self._receive(timeout_sec)
            if isinstance(message, WaitSite):
                self.ready_site = message.site
            elif isinstance(message, End):
                self.ended = True
            elif message is not None:
                raise RuntimeError(f"sandbox worker sent {type(message).__name__} where WAIT_SITE was due")
        return self.ready_site

    def send_site(self, site: str, tensor: torch.Tensor) -> None:
        """Give the worker the value at ``site``, which must be the site it waits at."""
        if site != self.ready_site:
            raise RuntimeError(f"sandbox worker waits at {self.ready_site!r}; the host reached {site!r}")
        self._sent = Provide(site=site, **_fields(tensor))
        self._step_saves = 0
        # The worker is blocked reading this pipe, so a value larger than the pipe buffer does not stall here.
        try:
            self.conn.send_bytes(_ENCODER.encode(self._sent))
        except OSError as error:  # BrokenPipeError: the worker died after announcing the site
            raise RuntimeError(f"sandbox worker exited (exit code {self.process.exitcode})") from error
        self.ready_site = None

    def poll_reply(self, timeout_sec: float) -> torch.Tensor | None:
        """The edited value for the site last sent, or None if it did not arrive within ``timeout_sec``."""
        if self._sent is None:
            raise RuntimeError("no site was sent to the sandbox worker")
        deadline = time.monotonic() + timeout_sec
        while True:
            message = self._receive(max(0.0, deadline - time.monotonic()))
            if message is None:
                return None
            if isinstance(message, Save):
                self._step_saves += 1
                if self._step_saves > self.max_saves_per_step:
                    raise RuntimeError(f"sandbox worker sent more than {self.max_saves_per_step} SAVEs for {self._sent.site!r}")
                self.saves.setdefault(message.name, []).append(_tensor(message))
                # A worker that keeps the pipe full must not hold the host past its timeout.
                if time.monotonic() >= deadline:
                    return None
                continue
            if not isinstance(message, Edit) or message.site != self._sent.site:
                raise RuntimeError(f"sandbox worker sent {type(message).__name__} where EDIT of {self._sent.site!r} was due")
            if (message.shape, message.dtype) != (self._sent.shape, self._sent.dtype):
                raise RuntimeError(
                    f"An edit of {message.site!r} must keep shape {self._sent.shape} and dtype {self._sent.dtype}; "
                    f"got {message.shape} {message.dtype}"
                )
            self._sent = None
            return _tensor(message)

    def close(self, *, grace_sec: float = 0.5) -> None:
        """Stop the worker: it exits on its own, else it is terminated, else killed."""
        self.conn.close()
        self.process.join(grace_sec)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join(grace_sec)
        if self.process.is_alive():
            self.process.kill()
            self.process.join()


# ---------------------------------------------------------------------------
# Mixed scheduling on a flat-batch model
# ---------------------------------------------------------------------------


class SandboxProgram(msgspec.Struct, frozen=True):
    """An untrusted intervention: ``fn`` (see `SandboxWorkerClient`) edits the output of each module path in ``sites``, in forward order."""

    sites: tuple[str, ...]
    fn: Any


class MixedRun(msgspec.Struct, frozen=True):
    """What `run_mixed_with_sandbox` returns.

    ``outputs`` holds every request that completed; ``aborted`` maps each
    other request to why; ``finish_order`` lists completions in order;
    ``parks`` counts how often each sandboxed request was parked.
    """

    outputs: dict[str, RequestOutput]
    aborted: dict[str, str]
    finish_order: tuple[str, ...]
    parks: dict[str, int]


class _Parked(Exception):
    def __init__(self, *, site: str, value: torch.Tensor | None) -> None:
        super().__init__(site)
        self.site = site
        self.value = value  # the site's value, still to be sent; None once sent


class _Run:
    # The scheduling loop's state.

    def __init__(self, model: torch.nn.Module, *, executor: StepExecutor, prompts: dict, budget: float, total: int) -> None:
        self.model, self.executor, self.prompts, self.budget, self.total = model, executor, prompts, budget, total
        self.device = next(model.parameters()).device
        self.manager = SandboxSuspensionManager()
        self.kv: dict = {}
        self.tokens: dict[str, list[int]] = {req: [] for req in prompts}
        self.clients: dict[str, SandboxWorkerClient] = {}
        self.pending: dict[str, _Parked] = {}
        self.parks: dict[str, int] = {}
        self.aborted: dict[str, str] = {}
        self.order: list[str] = []
        self.outputs: dict[str, RequestOutput] = {}


def _layout(run: _Run, *, req_ids: list[str], steps: list[int]) -> tuple[torch.Tensor, BatchLayout]:
    # Step 0 is the prefill of the whole prompt; step k > 0 is decode step k - 1.
    decode = steps[0] > 0
    lengths = [len(run.prompts[req]) for req in req_ids]
    if decode:
        ids = torch.tensor([run.tokens[req][-1] for req in req_ids])
        spans = tuple((g, g + 1) for g in range(len(req_ids)))
        starts = tuple(n + s - 1 for n, s in zip(lengths, steps))
    else:
        ids = torch.cat([run.prompts[req] for req in req_ids])
        ends = torch.tensor(lengths).cumsum(0).tolist()
        spans, starts = tuple(zip([0, *ends[:-1]], ends)), (0,) * len(req_ids)
    layout = BatchLayout(
        req_ids=tuple(req_ids), spans=spans, prompt_lengths=tuple(lengths), chunk_starts=starts,
        is_decode=decode, decode_steps=tuple(s - 1 for s in steps) if decode else (),
    )
    return ids.to(run.device), layout


def _step_trusted(run: _Run, *, req_ids: list[str], bindings: dict) -> set[str]:
    # One executor step per phase; returns the requests that completed.
    completed: set[str] = set()
    steps = {req: run.manager.get_record(request_id=req).computed_tokens for req in req_ids}
    for phase in ([r for r in req_ids if steps[r] == 0], [r for r in req_ids if steps[r] > 0]):
        if not phase:
            continue
        ids, layout = _layout(run, req_ids=phase, steps=[steps[r] for r in phase])
        result = run.executor.step(input_ids=ids, layout=layout, bindings=bindings, kv=run.kv)
        for g, req in enumerate(phase):
            run.tokens[req].append(int(result.samples[g]))
            if steps[req] + 1 == run.total or req in result.stopped:
                completed.add(req)
    return completed


def _sandbox_hook(module: torch.nn.Module, args: tuple, output: torch.Tensor, *, run: _Run, req: str, site: str, step: int) -> torch.Tensor:
    cached = run.manager.get_cached_edit(request_id=req, token_pos=step, site=site)
    if cached is not None:  # a leftover edit: this token is a replay
        return cached.to(output.device)
    client = run.clients[req]
    deadline = time.monotonic() + run.budget
    if client.poll_ready(run.budget) is None:
        raise _Parked(site=site, value=output.detach().clone())
    client.send_site(site, output)
    edit = client.poll_reply(max(0.0, deadline - time.monotonic()))
    if edit is None:
        raise _Parked(site=site, value=None)
    run.manager.cache_edit(request_id=req, token_pos=step, site=site, edited_tensor=edit)
    return edit.to(output.device)


def _step_sandboxed(run: _Run, *, req: str, program: SandboxProgram) -> bool:
    # One batch-of-one forward; True: the token committed. Parking raises _Parked with the KV restored.
    step = run.manager.get_record(request_id=req).computed_tokens
    ids, layout = _layout(run, req_ids=[req], steps=[step])
    # ponytail: restores the whole KV dict, so a model must replace its KV entries rather than edit them in place.
    kv_before = dict(run.kv)
    handles = [
        run.model.get_submodule(site).register_forward_hook(partial(_sandbox_hook, run=run, req=req, site=site, step=step))
        for site in program.sites
    ]
    try:
        with torch.no_grad():
            logits = run.model(ids, layout, run.kv)
    except BaseException:
        run.kv.clear()
        run.kv.update(kv_before)
        raise
    finally:
        for handle in handles:
            handle.remove()
    run.tokens[req].append(int(logits[-1].argmax()))
    return step + 1 == run.total


def _finish(run: _Run, *, req: str, aborted: str | None = None) -> None:
    run.pending.pop(req, None)
    if req in run.clients:  # a sandboxed request: its saves came from its worker
        client = run.clients.pop(req)
        client.close()
        output = RequestOutput(saves=client.saves, exports={}, tokens=run.tokens[req])
    else:
        executor = run.executor
        output = RequestOutput(
            saves=executor.saves.get(req, {}), exports=executor.exports.get(req, {}), tokens=run.tokens[req], stopped=req in executor.stopped
        )
    if aborted is not None:
        run.aborted[req] = aborted
        return
    run.order.append(req)
    run.outputs[req] = output


def _poll_waiting(run: _Run) -> None:
    # Hand a parked request's site to its worker once ready, and deliver the reply once it arrives.
    for req, parked in list(run.pending.items()):
        client = run.clients[req]
        try:
            if parked.value is not None:
                if client.poll_ready(0.0) is None:
                    continue
                client.send_site(parked.site, parked.value)
                run.pending[req] = parked = _Parked(site=parked.site, value=None)
            edit = client.poll_reply(0.0)
        except _WORKER_FAULTS as error:
            run.manager.abort(request_id=req)
            _finish(run, req=req, aborted=str(error))
            continue
        if edit is not None:
            step = run.manager.get_record(request_id=req).computed_tokens
            run.manager.deliver_sandbox_result(request_id=req, site=parked.site, token_pos=step, edited_tensor=edit)
            del run.pending[req]


def _schedule_once(run: _Run, *, trusted_bindings: dict, programs: dict[str, SandboxProgram]) -> None:
    # One scheduling iteration: run every READY request one token, then commit.
    batch = run.manager.select_batch(max_batch_size=len(run.prompts))
    if not batch:  # everything left waits on a worker: sleep until one writes, at most one budget
        wait([run.clients[req].conn for req in run.pending], timeout=run.budget)
        return
    trusted = [req for req in batch if req not in programs]
    completed = _step_trusted(run, req_ids=trusted, bindings=trusted_bindings) if trusted else set()
    committed = list(trusted)
    for req in batch:
        if req not in programs:
            continue
        try:
            if _step_sandboxed(run, req=req, program=programs[req]):
                completed.add(req)
        except _Parked as parked:
            run.manager.mark_suspended(request_id=req, site=parked.site, now_sec=time.monotonic())
            run.pending[req] = parked
            run.parks[req] += 1
        except _WORKER_FAULTS as error:
            run.manager.abort(request_id=req)
            _finish(run, req=req, aborted=str(error))
            continue
        committed.append(req)
    run.manager.commit_step(batch_ids=committed, completed_ids=tuple(completed))
    for req in committed:
        if req in completed:
            _finish(run, req=req)


def run_mixed_with_sandbox(
    model: torch.nn.Module,
    *,
    trusted_ir: ProgramIR,
    trusted_prompts: dict[str, torch.Tensor],
    trusted_bindings: dict[str, dict[str, Any]],
    sandbox_prompts: dict[str, torch.Tensor],
    sandbox_fns: dict[str, SandboxProgram],
    wait_budget_sec: float = 0.005,
    max_new_tokens: int = 2,
    timeout_sec: float = 30.0,
) -> MixedRun:
    """Prefill and greedily decode trusted ``ProgramIR`` requests and sandboxed requests on one model.

    ``model`` follows the executor's flat-batch contract: ``model(input_ids,
    layout, kv)`` returns one logits row per input row. Trusted requests run
    batched through a `StepExecutor`, exactly as `run_program_on_model` runs
    them. Each sandboxed request runs its own forward with its worker's
    edits at its sites; a site whose edit does not arrive within
    ``wait_budget_sec`` parks the request (`SandboxSuspensionManager`)
    while the other requests go on, and the request replays the token once
    the edit arrives. A request waiting longer than ``timeout_sec``, or whose
    worker fails, is aborted and its worker stopped.
    """
    for req, prompt in trusted_prompts.items():
        validate_request_bindings(trusted_ir, trusted_bindings[req], prompt_len=len(prompt))
    overlap = set(trusted_prompts) & set(sandbox_prompts)
    if overlap:
        raise ValueError(f"Request ids {sorted(overlap)} are both trusted and sandboxed")
    run = _Run(
        model, executor=StepExecutor(model, trusted_ir), prompts={**trusted_prompts, **sandbox_prompts},
        budget=wait_budget_sec, total=1 + max_new_tokens,
    )
    try:
        for req in trusted_prompts:
            run.manager.submit(request_id=req, ir_hash=trusted_ir.ir_hash, fallback=None, initial_tokens=0)
        for req, program in sandbox_fns.items():
            run.clients[req] = SandboxWorkerClient(program.fn, sites=program.sites, steps=run.total)
            run.manager.submit(request_id=req, ir_hash="", fallback=_UNTRUSTED, initial_tokens=0)
            run.parks[req] = 0
        while len(run.outputs) + len(run.aborted) < len(run.prompts):
            for req in run.manager.evict_timed_out(now_sec=time.monotonic(), timeout_sec=timeout_sec):
                _finish(run, req=req, aborted=f"timed out after {timeout_sec}s waiting on its sandbox")
            _poll_waiting(run)
            _schedule_once(run, trusted_bindings=trusted_bindings, programs=sandbox_fns)
    finally:
        for client in run.clients.values():
            client.close()
    return MixedRun(outputs=run.outputs, aborted=run.aborted, finish_order=tuple(run.order), parks=run.parks)

