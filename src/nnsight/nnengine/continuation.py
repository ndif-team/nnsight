"""Per-request ContinuationState: program state and streaming accumulators between steps.

A request's state survives preemption, prefill/decode disaggregation and
forking as one binary payload: a typed msgpack header followed by the raw
little-endian tensor bytes. No pickle is involved.
"""

from __future__ import annotations

import hashlib
import math
import struct
import sys
from collections import OrderedDict
from typing import Annotated, Protocol

import msgspec
import torch

_WIRE_MAGIC = b"NNEC02"

_DTYPES: dict[str, torch.dtype] = {
    str(dtype): dtype
    for dtype in (
        torch.bool, torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64,
        torch.float16, torch.bfloat16, torch.float32, torch.float64,
    )
}

_NonNegative = Annotated[int, msgspec.Meta(ge=0)]


class ContinuationState(msgspec.Struct, frozen=True):
    """One request's resumable state, tied to the program it belongs to by ``ir_hash``."""

    request_id: str
    ir_hash: str
    step: int
    computed_tokens: int
    state: dict[str, torch.Tensor]


class _TensorMeta(msgspec.Struct, frozen=True):
    name: Annotated[str, msgspec.Meta(min_length=1)]
    shape: tuple[_NonNegative, ...]
    dtype: str
    nbytes: _NonNegative


class _Header(msgspec.Struct, frozen=True):
    request_id: str
    ir_hash: str
    step: _NonNegative
    computed_tokens: _NonNegative
    tensors: tuple[_TensorMeta, ...]


def _check_little_endian() -> None:
    if sys.byteorder != "little":
        raise RuntimeError("Continuation wire format requires a little-endian host")


def fork_continuation(*, state: ContinuationState, new_request_id: str) -> ContinuationState:
    """A copy of ``state`` for a counterfactual branch, with its own tensors."""
    if not new_request_id:
        raise ValueError("new_request_id must be non-empty")
    tensors = {name: tensor.detach().clone() for name, tensor in state.state.items()}
    return msgspec.structs.replace(state, request_id=new_request_id, state=tensors)


def serialize_continuation(*, state: ContinuationState) -> bytes:
    """``state`` as bytes for transfer or preemption."""
    _check_little_endian()
    metas, blobs = [], []
    for name in sorted(state.state):
        tensor = state.state[name].detach().to(device="cpu").contiguous()
        if str(tensor.dtype) not in _DTYPES:
            raise ValueError(f"Unsupported tensor dtype for serialization: {tensor.dtype}")
        raw = tensor.reshape(-1).view(torch.uint8).numpy().tobytes()
        metas.append(_TensorMeta(name=name, shape=tuple(tensor.shape), dtype=str(tensor.dtype), nbytes=len(raw)))
        blobs.append(raw)
    header = msgspec.msgpack.encode(
        _Header(request_id=state.request_id, ir_hash=state.ir_hash, step=state.step, computed_tokens=state.computed_tokens, tensors=tuple(metas))
    )
    return _WIRE_MAGIC + struct.pack("<I", len(header)) + header + b"".join(blobs)


def deserialize_continuation(*, payload: bytes, device: torch.device) -> ContinuationState:
    """Parse a payload from ``serialize_continuation`` onto ``device``; raises ValueError on a malformed one."""
    _check_little_endian()
    prefix = len(_WIRE_MAGIC) + 4
    if len(payload) < prefix or payload[: len(_WIRE_MAGIC)] != _WIRE_MAGIC:
        raise ValueError("Invalid continuation wire header")
    (header_len,) = struct.unpack("<I", payload[len(_WIRE_MAGIC) : prefix])
    offset = prefix + header_len
    if offset > len(payload):
        raise ValueError("Truncated continuation header")
    try:
        header = msgspec.msgpack.decode(payload[prefix:offset], type=_Header)
    except msgspec.DecodeError as exc:  # ValidationError is a DecodeError
        raise ValueError(f"Malformed continuation header: {exc}") from exc
    tensors: dict[str, torch.Tensor] = {}
    for meta in header.tensors:
        if meta.name in tensors:
            raise ValueError(f"Duplicate tensor name in continuation payload: {meta.name}")
        if meta.dtype not in _DTYPES:
            raise ValueError(f"Unsupported serialized dtype: {meta.dtype!r}")
        dtype = _DTYPES[meta.dtype]
        expected = math.prod(meta.shape) * dtype.itemsize
        if meta.nbytes != expected or offset + expected > len(payload):
            raise ValueError(f"Corrupted tensor '{meta.name}' byte length: {meta.nbytes} vs expected {expected}")
        if expected == 0:
            tensors[meta.name] = torch.empty(meta.shape, dtype=dtype, device=device)
        else:
            raw = torch.frombuffer(bytearray(payload[offset : offset + expected]), dtype=torch.uint8)
            tensors[meta.name] = raw.view(dtype).reshape(meta.shape).to(device=device)
        offset += expected
    if offset != len(payload):
        raise ValueError(f"Trailing bytes in continuation payload: {len(payload) - offset}")
    return ContinuationState(
        request_id=header.request_id, ir_hash=header.ir_hash, step=header.step, computed_tokens=header.computed_tokens, state=tensors
    )


# ---------------------------------------------------------------------------
# Checkpoints at prefix-cache block boundaries
# ---------------------------------------------------------------------------


class CheckpointEvictedError(RuntimeError):
    """A request's prefill resumes at a cached prefix whose ContinuationState is not stored (or not trusted)."""


class CheckpointKey(msgspec.Struct, frozen=True):
    """Where a ContinuationState was taken: after the first ``prefix_len`` prompt tokens, under one cache salt."""

    salt: str
    prefix_len: int
    prefix_hash: str  # `prefix_hash` of token_ids[:prefix_len]


def _token_bytes(token_ids: tuple[int, ...] | list[int]) -> bytes:
    return struct.pack(f"<{len(token_ids)}q", *token_ids)


def prefix_hash(token_ids: tuple[int, ...] | list[int]) -> str:
    """SHA-256 of the token ids as little-endian int64, hex."""
    return hashlib.sha256(_token_bytes(token_ids)).hexdigest()


def prefix_hashes(token_ids: tuple[int, ...] | list[int], *, block_size: int) -> list[str]:
    """``prefix_hash(token_ids[:k * block_size])`` for k = 1, 2, ... while the prefix fits, in one pass."""
    hasher, out = hashlib.sha256(), []
    for end in range(block_size, len(token_ids) + 1, block_size):
        hasher.update(_token_bytes(token_ids[end - block_size : end]))
        out.append(hasher.copy().hexdigest())
    return out


class CheckpointStore(Protocol):
    """ContinuationStates keyed by the cached prefix they resume."""

    def put(self, key: CheckpointKey, state: ContinuationState) -> None: ...

    def get(self, key: CheckpointKey) -> ContinuationState | None: ...

    def match_prefix(self, *, salt: str, token_ids: tuple[int, ...], block_size: int) -> tuple[int, ContinuationState] | None: ...

    def evict(self, key: CheckpointKey) -> None: ...

    def clear(self) -> None: ...


class LRUCheckpointStore:
    """A `CheckpointStore` holding serialized states in host memory, evicting the least recently used.

    ``max_entries`` and ``max_bytes`` bound it; ``get`` returns tensors on ``device``.
    """

    def __init__(self, *, max_entries: int = 1024, max_bytes: int = 256 * 1024 * 1024, device: torch.device | str = "cpu") -> None:
        self.max_entries, self.max_bytes, self.device = max_entries, max_bytes, torch.device(device)
        self.entries: OrderedDict[CheckpointKey, bytes] = OrderedDict()
        self.total_bytes = 0

    def __len__(self) -> int:
        return len(self.entries)

    def put(self, key: CheckpointKey, state: ContinuationState) -> None:
        """Store ``state`` under ``key`` (replacing what it held), then evict down to the bounds."""
        self.evict(key)
        payload = serialize_continuation(state=state)
        self.entries[key] = payload
        self.total_bytes += len(payload)
        while self.entries and (len(self.entries) > self.max_entries or self.total_bytes > self.max_bytes):
            self.evict_oldest()

    def get(self, key: CheckpointKey) -> ContinuationState | None:
        """The state stored under ``key`` (now the most recently used), or None."""
        if key not in self.entries:
            return None
        self.entries.move_to_end(key)
        return deserialize_continuation(payload=self.entries[key], device=self.device)

    def match_prefix(self, *, salt: str, token_ids: tuple[int, ...], block_size: int) -> tuple[int, ContinuationState] | None:
        """The longest block-aligned prefix ``k * block_size < len(token_ids)`` with a stored state, as ``(prefix_len, state)``."""
        hashes = prefix_hashes(token_ids[: len(token_ids) - 1], block_size=block_size)
        for k in range(len(hashes), 0, -1):
            state = self.get(CheckpointKey(salt=salt, prefix_len=k * block_size, prefix_hash=hashes[k - 1]))
            if state is not None:
                return k * block_size, state
        return None

    def evict(self, key: CheckpointKey) -> None:
        """Forget ``key``, if stored."""
        payload = self.entries.pop(key, None)
        if payload is not None:
            self.total_bytes -= len(payload)

    def evict_oldest(self) -> None:
        """Forget the least recently used entry."""
        _, payload = self.entries.popitem(last=False)
        self.total_bytes -= len(payload)

    def clear(self) -> None:
        """Forget every entry."""
        self.entries.clear()
        self.total_bytes = 0
