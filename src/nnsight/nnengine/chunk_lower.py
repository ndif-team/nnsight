"""Lower a prefill phase for chunked prefill as streaming monoids.

Each ``segment_reduce`` over the prompt becomes a monoid: every chunk
computes its partial statistics (count, sum, centered sum of squares, max
with position), merges them into the accumulator kept in the request's
ContinuationState (the per-chunk update step), and finalizes the merged
statistics into the reduction's value. That value is complete in the chunk
that holds the request's last prompt token; ``final_nodes`` lists the nodes
downstream of it (the finalization step). The executor runs every node in
every chunk and commits each request's per-request saves, exports and state
writes only in its last chunk, which covers every node in ``final_nodes``;
per-token saves concatenate across chunks.

The whole-prompt executor runs the same partial and finalize functions with
no merge, so a chunked run differs from a whole-prompt run only by the
merge's rounding.
"""

from __future__ import annotations

import msgspec
import torch

from .ir import PhaseGraph, ProgramIR
from .ops import STREAMABLE
from .policy import ExecutionContract, Factorizability, derive_contract
from .verify import later_token_nodes


class MonoidSpec(msgspec.Struct, frozen=True):
    """One streaming reduction: the node it computes and how."""

    node_id: int
    reduce: str
    dim: int | None
    correction: float = 1.0


class ChunkedPhasePlan(msgspec.Struct, frozen=True):
    """A prefill graph run once per chunk; ``monoids`` accumulate, ``final_nodes`` commit at the last chunk."""

    graph: PhaseGraph
    monoids: tuple[MonoidSpec, ...]
    final_nodes: frozenset[int]


def lower_chunked_prefill(ir: ProgramIR, *, contract: ExecutionContract | None = None) -> ChunkedPhasePlan | None:
    """The chunked plan for ``ir.prefill``, or ``None`` when the prefill must see the whole prompt."""
    if ir.prefill is None:
        return None
    contract = contract or derive_contract(ir)
    if contract.prefill_factorizability is Factorizability.HOLISTIC:
        return None
    monoids: list[MonoidSpec] = []
    for node in ir.prefill.nodes:
        if node.op == "segment_reduce":
            if node.attrs["reduce"] not in STREAMABLE:
                return None
            correction = node.attrs.get("correction", 1.0)  # present only for var/std
            monoids.append(MonoidSpec(node_id=node.id, reduce=node.attrs["reduce"], dim=node.attrs["dim"], correction=correction))
    return ChunkedPhasePlan(graph=ir.prefill, monoids=tuple(monoids), final_nodes=later_token_nodes(ir.prefill.nodes))


# Monoid statistics. Every tensor has a leading request axis of size G.


_ROW_REDUCE = {"amax": torch.amax, "amin": torch.amin}


def _segment_sum(rows: torch.Tensor, owner: torch.Tensor, size: int) -> torch.Tensor:
    return rows.new_zeros((size, *rows.shape[1:])).index_add_(0, owner, rows)


def _over(counts: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    return counts.view(-1, *[1] * (like.dim() - 1)).to(like.dtype)


def partial_stats(x: torch.Tensor, *, spec: MonoidSpec, owner: torch.Tensor, positions: torch.Tensor, size: int) -> dict:
    """One chunk's statistics for ``spec`` over rows ``x`` owned by ``owner`` (``positions``: absolute token positions)."""
    rows = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
    if spec.reduce == "sum" and not (rows.dtype.is_floating_point or rows.dtype.is_complex):
        rows = rows.long()  # an integer sum is int64, as PyTorch's is
    if spec.dim is None:
        rows = rows.reshape(len(rows), -1)
    each = rows.shape[1] if spec.dim is None else 1
    n = torch.bincount(owner, minlength=size).to(torch.float64) * each
    if spec.reduce in ("sum", "mean", "var", "std"):
        s = _segment_sum(rows.sum(1) if spec.dim is None else rows, owner, size)
        if spec.reduce == "sum":
            return {"s": s}
        if spec.reduce == "mean":
            return {"n": n, "s": s}
        mean = s / _over(n.clamp(min=1), s)  # a request with no rows in this chunk has mean 0, not 0/0
        centered = rows - (mean[owner, None] if spec.dim is None else mean[owner])
        squares = centered.abs().square()
        return {"n": n, "mean": mean, "m2": _segment_sum(squares.sum(1) if spec.dim is None else squares, owner, size)}
    if rows.dtype == torch.bool:  # index_reduce_ has no bool kernel; finalize_stats casts back
        rows = rows.to(torch.uint8)
    reduce = spec.reduce if spec.reduce in ("amax", "amin") else f"a{spec.reduce}"
    flat = _ROW_REDUCE[reduce](rows, 1) if spec.dim is None else rows
    v = flat.new_zeros((size, *flat.shape[1:])).index_reduce_(0, owner, flat, reduce, include_self=False)
    if spec.reduce in ("amax", "amin") or spec.dim is None:
        return {"n": n, "v": v}
    # torch.max(dim) returns the index of the first NaN, and NaN never equals itself.
    hit = (rows == v[owner]) | (rows.isnan() & v[owner].isnan())
    big = torch.full_like(rows, torch.iinfo(torch.int64).max, dtype=torch.int64)
    at = torch.where(hit, positions.view(-1, *[1] * (rows.dim() - 1)).expand_as(rows), big)
    i = torch.zeros_like(v, dtype=torch.int64).index_reduce_(0, owner, at, "amin", include_self=False)
    return {"n": n, "v": v, "i": i}


def identity_stats(part: dict, *, spec: MonoidSpec) -> dict:
    """The monoid's identity, shaped like ``part``; ``n == 0`` marks max/min statistics as holding no value yet."""
    del spec  # every statistic's identity is zeros: a max/min merge takes the other side while n is 0
    return {key: torch.zeros_like(value) for key, value in part.items()}


def merge_stats(acc: dict, part: dict, *, spec: MonoidSpec) -> dict:
    """``acc`` (earlier tokens) combined with ``part`` (later tokens)."""
    if spec.reduce == "sum":
        return {"s": acc["s"] + part["s"]}
    if spec.reduce == "mean":
        return {"n": acc["n"] + part["n"], "s": acc["s"] + part["s"]}
    if spec.reduce in ("var", "std"):
        n = acc["n"] + part["n"]
        delta = part["mean"] - acc["mean"]
        weight = _over(part["n"] / n.clamp(min=1), delta)  # two empty sides merge to the identity, not 0/0
        mean = acc["mean"] + delta * weight
        m2 = acc["m2"] + part["m2"] + delta.square() * _over(acc["n"], delta) * weight
        return {"n": n, "mean": mean, "m2": m2}
    better = part["v"] > acc["v"] if spec.reduce in ("amax", "max") else part["v"] < acc["v"]
    better = better | (part["v"].isnan() & ~acc["v"].isnan())  # NaN propagates, as in torch.max
    # A side with no rows holds no value; on a tie the earlier side's index stays.
    take = _over(part["n"] > 0, better) & (_over(acc["n"] == 0, better) | better)
    merged = {"n": acc["n"] + part["n"], "v": torch.where(take, part["v"], acc["v"])}
    if "i" in part:
        merged["i"] = torch.where(take, part["i"], acc["i"])
    return merged


def finalize_stats(stats: dict, *, spec: MonoidSpec, dtype: torch.dtype) -> torch.Tensor | tuple:
    """The reduction's value from merged statistics, in the dtype PyTorch's reduction gives."""
    if spec.reduce == "sum":
        out = stats["s"]
        return out if not (dtype.is_floating_point or dtype.is_complex) else out.to(dtype)
    if spec.reduce == "mean":
        return (stats["s"] / _over(stats["n"], stats["s"])).to(dtype)
    if spec.reduce in ("var", "std"):
        m2 = stats["m2"]
        out = m2 / _over((stats["n"] - spec.correction).clamp(min=0), m2)
        return (out.sqrt() if spec.reduce == "std" else out).to(dtype)
    if "i" in stats:
        return stats["v"].to(dtype), stats["i"]
    return stats["v"].to(dtype)
