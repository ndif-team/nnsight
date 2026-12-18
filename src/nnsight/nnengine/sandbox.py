"""Non-blocking step-level suspension manager for sandboxed requests.

A program that traced to a TraceFallback (or is otherwise untrusted) runs its
interventions in a sandbox. When a step reaches a site whose sandbox result
is not ready, the request is parked (WAITING_SANDBOX) with its token cursor
unchanged and the rest of the batch commits; the delivered edit is cached and
the request retries the same token in a later batch.
"""

from __future__ import annotations

from collections import deque
from enum import Enum
from typing import Deque, Dict, Optional, Sequence, Tuple

import msgspec
import torch
from msgspec.structs import replace

from .dsl import TraceFallback


class SandboxReqStatus(Enum):
    """Where a request is in the scheduling cycle."""

    READY = "ready"
    RUNNING = "running"
    WAITING_SANDBOX = "waiting_sandbox"
    COMPLETED = "completed"
    ABORTED = "aborted"


class SandboxReqRecord(msgspec.Struct, frozen=True):
    """A request's scheduling state; ``fallback_rule`` is empty for a verified program."""

    request_id: str
    is_trusted: bool
    status: SandboxReqStatus
    ir_hash: str
    fallback_rule: str
    computed_tokens: int
    suspended_site: Optional[str] = None
    suspended_at_sec: Optional[float] = None


class SandboxSuspensionManager:
    """Coordinates step-level suspension so slow untrusted sandboxes never stall trusted traffic."""

    def __init__(self) -> None:
        self._records: Dict[str, SandboxReqRecord] = {}
        self._ready_queue: Deque[str] = deque()
        self._suspended_in_step: set[str] = set()
        self._cached_edits: Dict[str, Dict[Tuple[int, str], torch.Tensor]] = {}

    def submit(
        self,
        *,
        request_id: str,
        ir_hash: str,
        fallback: TraceFallback | None,
        initial_tokens: int,
    ) -> None:
        """Queue a request; ``fallback`` is None for a verified program (trusted) and its refusal otherwise."""
        if not request_id:
            raise ValueError("request_id must be non-empty")
        if request_id in self._records:
            raise ValueError(f"Duplicate request_id: {request_id}")
        if initial_tokens < 0:
            raise ValueError(f"initial_tokens must be >= 0, got {initial_tokens}")
        self._records[request_id] = SandboxReqRecord(
            request_id=request_id,
            is_trusted=fallback is None,
            status=SandboxReqStatus.READY,
            ir_hash=ir_hash,
            fallback_rule="" if fallback is None else fallback.rule,
            computed_tokens=initial_tokens,
        )
        self._ready_queue.append(request_id)
        self._cached_edits[request_id] = {}

    def get_record(self, *, request_id: str) -> SandboxReqRecord:
        """The request's current record."""
        return self._records[request_id]

    def get_cached_edit(
        self,
        *,
        request_id: str,
        token_pos: int,
        site: str,
    ) -> Optional[torch.Tensor]:
        """The sandbox's delivered edit for ``site`` at ``token_pos``, or None if none is cached."""
        return self._cached_edits[request_id].get((token_pos, site))

    def cache_edit(
        self,
        *,
        request_id: str,
        token_pos: int,
        site: str,
        edited_tensor: torch.Tensor,
    ) -> None:
        """Keep an edit a running request received within its budget, so a replay of this token reuses it."""
        rec = self._records[request_id]
        if rec.status != SandboxReqStatus.RUNNING or token_pos != rec.computed_tokens:
            raise ValueError(f"Request '{request_id}' is not running token {token_pos}")
        self._cached_edits[request_id][(token_pos, site)] = edited_tensor.detach()

    def select_batch(self, *, max_batch_size: int) -> Tuple[str, ...]:
        """Move up to ``max_batch_size`` READY requests to RUNNING, in queue order."""
        if max_batch_size <= 0:
            raise ValueError(f"max_batch_size must be > 0, got {max_batch_size}")
        selected: list[str] = []
        while self._ready_queue and len(selected) < max_batch_size:
            rid = self._ready_queue.popleft()
            rec = self._records[rid]
            if rec.status != SandboxReqStatus.READY:
                continue
            self._records[rid] = replace(rec, status=SandboxReqStatus.RUNNING)
            selected.append(rid)
        return tuple(selected)

    def mark_suspended(
        self,
        *,
        request_id: str,
        site: str,
        now_sec: float,
    ) -> None:
        """Mark a running sandboxed request as waiting on ``site``; it parks at the next commit."""
        rec = self._records[request_id]
        if rec.is_trusted:
            raise ValueError("Trusted requests cannot enter WAITING_SANDBOX")
        if rec.status != SandboxReqStatus.RUNNING:
            raise ValueError(
                f"Cannot suspend request '{request_id}' in status {rec.status.value}"
            )
        self._suspended_in_step.add(request_id)
        self._records[request_id] = replace(
            rec,
            suspended_site=site,
            suspended_at_sec=now_sec,
        )

    def commit_step(
        self,
        *,
        batch_ids: Sequence[str],
        completed_ids: Sequence[str] = (),
    ) -> Tuple[str, ...]:
        """Advance committed token cursors for non-suspended requests; park suspended ones."""
        if len(set(batch_ids)) != len(batch_ids):
            raise ValueError("batch_ids must not contain duplicate request IDs")
        for rid in batch_ids:
            rec = self._records[rid]
            if rec.status != SandboxReqStatus.RUNNING:
                raise ValueError(
                    f"Cannot commit request '{rid}' in status {rec.status.value}"
                )

        completed_set = set(completed_ids)
        advanced: list[str] = []
        for rid in batch_ids:
            rec = self._records[rid]
            if rid in self._suspended_in_step:
                self._suspended_in_step.remove(rid)
                # Leave computed_tokens unchanged so the next batch retries this exact token.
                self._records[rid] = replace(
                    rec, status=SandboxReqStatus.WAITING_SANDBOX
                )
                continue

            next_tokens = rec.computed_tokens + 1
            self._cached_edits[rid] = {
                key: val
                for key, val in self._cached_edits[rid].items()
                if key[0] != rec.computed_tokens
            }
            if rid in completed_set:
                self._records[rid] = replace(
                    rec,
                    status=SandboxReqStatus.COMPLETED,
                    computed_tokens=next_tokens,
                    suspended_site=None,
                    suspended_at_sec=None,
                )
                self._cached_edits[rid].clear()
            else:
                self._records[rid] = replace(
                    rec,
                    status=SandboxReqStatus.READY,
                    computed_tokens=next_tokens,
                    suspended_site=None,
                    suspended_at_sec=None,
                )
                self._ready_queue.append(rid)
            advanced.append(rid)
        return tuple(advanced)

    def deliver_sandbox_result(
        self,
        *,
        request_id: str,
        site: str,
        token_pos: int,
        edited_tensor: torch.Tensor,
    ) -> bool:
        """Cache a sandbox edit and re-enqueue the request if waiting on this exact site."""
        rec = self._records[request_id]
        if rec.status != SandboxReqStatus.WAITING_SANDBOX:
            return False
        if token_pos != rec.computed_tokens or site != rec.suspended_site:
            return False
        self._cached_edits[request_id][(token_pos, site)] = edited_tensor.detach()
        self._records[request_id] = replace(
            rec,
            status=SandboxReqStatus.READY,
            suspended_site=None,
            suspended_at_sec=None,
        )
        self._ready_queue.append(request_id)
        return True

    def abort(self, *, request_id: str) -> None:
        """End a request whose sandbox failed; it is never scheduled again."""
        rec = self._records[request_id]
        if rec.status in (SandboxReqStatus.COMPLETED, SandboxReqStatus.ABORTED):
            raise ValueError(f"Cannot abort request '{request_id}' in status {rec.status.value}")
        self._suspended_in_step.discard(request_id)
        self._records[request_id] = replace(rec, status=SandboxReqStatus.ABORTED, suspended_site=None, suspended_at_sec=None)
        self._cached_edits[request_id].clear()

    def evict_timed_out(
        self,
        *,
        now_sec: float,
        timeout_sec: float,
    ) -> Tuple[str, ...]:
        """Abort every request that has waited on its sandbox for at least ``timeout_sec``."""
        if timeout_sec <= 0:
            raise ValueError(f"timeout_sec must be > 0, got {timeout_sec}")
        evicted: list[str] = []
        for rid, rec in list(self._records.items()):
            if (
                rec.status == SandboxReqStatus.WAITING_SANDBOX
                and rec.suspended_at_sec is not None
                and (now_sec - rec.suspended_at_sec) >= timeout_sec
            ):
                self._records[rid] = replace(
                    rec,
                    status=SandboxReqStatus.ABORTED,
                    suspended_site=None,
                    suspended_at_sec=None,
                )
                self._cached_edits[rid].clear()
                evicted.append(rid)
        return tuple(evicted)
