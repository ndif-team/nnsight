"""Scope a worker to its own request's tokens inside a scheduled step.

A stacked-tensor model gives each invoke a row range that is fixed the moment the
trace is written. vLLM gives neither. It packs every request the scheduler picked
for a step into one flat ``[total_tokens, hidden]`` slab — a whole prompt's tokens
on prefill, a single token per decode step — and which requests are in that slab
changes from step to step as they arrive and finish.

So a worker's group is a *token span*, recomputed every step by
[`NNsightGPUModelRunner`][nnsight.modeling.vllm.model_runners.GPUModelRunner.NNsightGPUModelRunner]
rather than assigned once up front. The row math itself is the base
[`Batcher`][nnsight.intervention.batching.Batcher]'s, moved off dim 0 onto
whichever axis carries tokens: dim 0 for a model vLLM has its own definition
for, dim 1 for one served through vLLM's Transformers backend (see
`VLLMBatcher._token_dim`).

What narrowing serves is a *view* of the value it is given. vLLM's fused kernels
overwrite activation buffers in place, so `VLLMInterleaver.handle` hands this
batcher a copy of the slab made once per visit, and copies it back afterwards so
an in-place edit lands where the model will read it.

Gathering a sharded value is *not* here — see
[`fragments`][nnsight.modeling.vllm.fragments]. The split is the point: narrowing
happens once per parked worker, while a collective must happen once per value
however many workers read it.
"""

from __future__ import annotations

from typing import Any, Optional

import torch

from ...intervention.batching import Batcher, SkipParts, SwapParts, concat
from ...util import apply
from .batched import Gathered


class VLLMBatcher(Batcher):
    """A [`Batcher`][nnsight.intervention.batching.Batcher] over vLLM's flat token axis."""

    @property
    def batching(self) -> bool:
        """Whether narrowing applies — always.

        The base skips narrowing for a lone invoke, because one invoke *is* the
        whole batch. That never holds here: the engine fills a step with whatever it
        has, so a request's tokens sit alongside other requests' — another trace's,
        another tenant's, or a decode of a request whose own block already finished.
        A worker is only ever entitled to its own span, so there is no case in which
        handing it the whole slab is right.
        """
        return True

    def _token_dim(self, tensor: torch.Tensor) -> Optional[int]:
        """The axis of ``tensor`` the token spans index, or ``None`` if it has none.

        A model vLLM has its own definition for emits 2-D activations
        ``[total_tokens, hidden]``, so tokens are dim 0 — the base layout.

        A model without one is served through vLLM's Transformers backend, which
        runs the HuggingFace module with a leading singleton batch dim
        (``inputs_embeds[None, ...]``). Its decoder layers emit
        ``[1, total_tokens, hidden]``, so tokens are dim 1. Reading dim 0 there
        finds ``1 != total``, calls the activation unbatched, and hands the block
        every request's tokens while dropping its writes — silently, since a
        passthrough looks exactly like a tensor that legitimately isn't batched.

        Anything matching neither really isn't batched (a per-layer constant, a
        weight) and passes through.
        """
        if tensor.shape[0] == self.total:
            return 0
        if tensor.ndim >= 2 and tensor.shape[0] == 1 and tensor.shape[1] == self.total:
            return 1
        return None

    def _narrow_tensor(self, tensor: torch.Tensor, group: list) -> torch.Tensor:
        """Slice one slab down to ``group``'s token span.

        A view, so an in-place edit by the block lands in the slab the model goes
        on to read. The base marks its view ``_nnsight_batch`` for the backward
        pass to redirect through; nothing does that here, because backward isn't
        supported on the vLLM path at all.
        """
        dim = self._token_dim(tensor)
        if dim is None:
            return tensor
        if isinstance(group, Gathered):
            return tensor.index_select(dim, group.index)
        start, size = group
        return tensor.narrow(dim, start, size)

    def narrow(self, value: Any, group: Any) -> Any:
        """Narrow, noting what a `Gathered` group was handed: a copy, written back once its block parks again."""
        served = super().narrow(value, group)
        if isinstance(group, Gathered):
            group.pending = (value.base if isinstance(value, SwapParts) else value, served)
        return served

    def _assemble_tensor(self, full: torch.Tensor, parts: list) -> torch.Tensor:
        """Write every worker's replacement into ``full`` with one concatenation.

        Spans are disjoint ranges of the token axis, so the result is the
        replacements in span order with the model's own tokens between them. The
        base would copy the whole slab once per replacing worker.
        """
        dim = self._token_dim(full)
        if dim is None:
            return full
        # A gathered group's tokens are scattered; written first, out of place.
        for group, edited in parts:
            if isinstance(group, Gathered):
                full = full.index_copy(dim, group.index, edited)
        parts = [part for part in parts if not isinstance(part[0], Gathered)]
        # Concatenated because a replacement is often a view of ``full``, and
        # writing a tensor into a slice of itself aliases.
        pieces, covered = [], 0
        for (start, size), edited in parts:
            if start > covered:
                pieces.append(full.narrow(dim, covered, start - covered))
            pieces.append(edited)
            covered = start + size
        if covered < self.total:
            pieces.append(full.narrow(dim, covered, self.total - covered))
        return torch.cat(pieces, dim=dim)

    def assemble_skip(self, running: Any) -> Any:
        """Build the full output from skip replacements when a group's rows are `Gathered`.

        The base expects the groups to tile the slab in order, which scattered
        rows do not. Here the replacements are concatenated in the order their
        groups were collected and each row is copied to its place in the slab
        with one ``index_copy``. The groups must cover every token exactly once.
        """
        if not isinstance(running, SkipParts) or not any(isinstance(group, Gathered) for group, _ in running.parts):
            return super().assemble_skip(running)
        rows = torch.cat([
            group.index.cpu() if isinstance(group, Gathered) else torch.arange(group[0], group[0] + group[1])
            for group, _ in running.parts
        ])
        if not torch.equal(rows.sort().values, torch.arange(self.total)):
            raise ValueError(
                "A batched `.skip()` has to cover every row: skip the module in "
                "every request, or none: a shared forward can't run for only the "
                "rows a request left unskipped."
            )
        combined = concat([replacement for _, replacement in running.parts])

        def place(tensor: torch.Tensor) -> torch.Tensor:
            if tensor.shape[0] != self.total:
                return tensor
            return torch.empty_like(tensor).index_copy_(0, rows.to(tensor.device), tensor)

        return apply(combined, place, torch.Tensor)
