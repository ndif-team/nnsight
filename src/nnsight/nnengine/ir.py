"""Declarative ProgramIR: what a traced program does, one phase graph per phase.

Every structure is a frozen ``msgspec.Struct`` and round-trips through JSON
and msgpack. ``ir_hash`` is a SHA-256 over the canonical JSON of the program
with ``ir_hash`` itself blanked, so two traces of the same program agree.
"""

from __future__ import annotations

import hashlib
from enum import Enum
from typing import Any

import msgspec


class ValueKind(str, Enum):
    """How a value is laid out over a batch: one row per token, one entry per request, or shared."""

    TOKENS = "tokens"
    REQUESTS = "requests"
    CONST = "const"


class SiteRef(msgspec.Struct, frozen=True):
    """A place in the model's forward: ``port`` of ``module_path`` (``""`` is the root)."""

    module_path: str
    port: str  # "output" | "input" | "skip" | "logits" | "samples" | "kernel"
    kernel_site: str | None = None
    kernel_slice: dict[str, Any] = msgspec.field(default_factory=dict)


class BindingSpec(msgspec.Struct, frozen=True):
    """A value each request supplies at submission: a tensor, a per-token tensor, a scalar, or a module."""

    name: str
    kind: str  # "tensor" | "token_tensor" | "scalar" | "module"
    dtype: str | None = None
    shape: tuple[int | str, ...] = ()
    module_mode: str | None = None  # "tokenwise" | "span" | None
    bounds: tuple[int | str, int | str] | None = None  # a scalar's admitted [low, high)


class StateSpec(msgspec.Struct, frozen=True):
    """Per-request state that persists across steps."""

    name: str
    shape: tuple[int, ...]
    dtype: str
    init_value: float | int | bool = 0


class IRNode(msgspec.Struct, frozen=True):
    """One operation. ``inputs`` are ids of earlier nodes in the same phase."""

    id: int
    op: str
    inputs: tuple[int, ...] = ()
    attrs: dict[str, Any] = msgspec.field(default_factory=dict)
    out_kind: ValueKind = ValueKind.TOKENS
    source_line: int = 0


class PhaseGraph(msgspec.Struct, frozen=True):
    """The straight-line node list of one phase; a decode phase may run only on some decode steps.

    ``step_window`` ``(start, stop)`` covers steps ``start <= s < stop`` (``stop`` ``None``: no end);
    ``step_indices`` lists the steps. At most one is set; neither means every step.
    """

    nodes: tuple[IRNode, ...]
    backward_mode: str | None = None  # "standard_dx" | "batched_vjp" | "linearized_dx"
    step_window: tuple[int, int | None] | None = None
    step_indices: tuple[int, ...] | None = None

    def runs_on(self, step: int) -> bool:
        """Whether the phase runs on decode step ``step``."""
        if self.step_indices is not None:
            return step in self.step_indices
        if self.step_window is not None:
            start, stop = self.step_window
            return step >= start and (stop is None or step < stop)
        return True


class ProgramIR(msgspec.Struct, frozen=True):
    """A whole program: bindings, state, and the graph of each phase it defines."""

    name: str
    bindings: tuple[BindingSpec, ...]
    states: tuple[StateSpec, ...]
    prefill: PhaseGraph | None = None
    decode: PhaseGraph | None = None
    backward: PhaseGraph | None = None
    ir_hash: str = ""

    def phases(self) -> tuple[tuple[str, PhaseGraph], ...]:
        """The defined phases in execution order, by name."""
        named = (("prefill", self.prefill), ("decode", self.decode), ("backward", self.backward))
        return tuple((name, graph) for name, graph in named if graph is not None)


def compute_ir_hash(ir: ProgramIR) -> str:
    """SHA-256 of the canonical JSON of ``ir`` with ``ir_hash`` blanked."""
    blank = msgspec.structs.replace(ir, ir_hash="")
    return hashlib.sha256(msgspec.json.encode(blank, order="sorted")).hexdigest()


def with_hash(ir: ProgramIR) -> ProgramIR:
    """``ir`` with its ``ir_hash`` filled in."""
    return msgspec.structs.replace(ir, ir_hash=compute_ir_hash(ir))


def encode_ir(ir: ProgramIR, *, fmt: str = "json") -> bytes:
    """Serialize ``ir`` as ``"json"`` or ``"msgpack"``."""
    if fmt == "json":
        return msgspec.json.encode(ir, order="sorted")
    if fmt == "msgpack":
        return msgspec.msgpack.encode(ir)
    raise ValueError(f"Unknown IR format: {fmt!r}")


def decode_ir(payload: bytes, *, fmt: str = "json") -> ProgramIR:
    """Deserialize and type-check a ProgramIR; raises if ``ir_hash`` is missing or does not match the content."""
    if fmt == "json":
        ir = msgspec.json.decode(payload, type=ProgramIR)
    elif fmt == "msgpack":
        ir = msgspec.msgpack.decode(payload, type=ProgramIR)
    else:
        raise ValueError(f"Unknown IR format: {fmt!r}")
    if ir.ir_hash != compute_ir_hash(ir):  # an empty hash never matches, so an unhashed payload is refused
        raise ValueError("ir_hash does not match the decoded program")
    return ir
