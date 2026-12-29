"""The frozen intermediate representation a traced interpretability program becomes.

A program written with the DSL (see ``program/dsl.py``) never runs as Python on
the machine that serves the model. It is traced once into a **ProgramIR**: a
straight-line graph of *nodes* per phase (prefill, decode, backward), plus the
per-request *bindings* it expects and the per-request *state* it keeps. The IR
is plain data, so it can be hashed, verified (``program/verify.py``), shipped
without pickle (``program/codec.py``), and executed by an interpreter that only
knows a closed set of ops.

Every value a node produces has a *kind*, its layout over a batch of requests:

- ``TOKENS``: one row per token of every request, back to back (``[N, ...]``
  with ``N`` the sum of the requests' token counts);
- ``REQUESTS``: one entry per request (``[B, ...]``);
- ``CONST``: one value shared by every request.

A user module that is not part of the model (an SAE, a lens, a probe) is
traced the same way into a **ModuleIR**: a graph that starts at one
``module_input`` node and reads its weights through ``module_tensor`` nodes
naming entries of a tensor table that travels beside it.

.. code-block:: python

    ir = trace_program(steer(layer=3), schema)
    payload = encode_ir(ir)
    assert decode_ir(payload) == ir

Every structure is a frozen ``msgspec.Struct``. ``ir_hash`` is a SHA-256 over
the canonical (sorted-key) msgpack encoding of the structure with ``ir_hash``
itself blanked, so two traces of one program agree and a decoded payload whose
hash does not match its content is refused.
"""

from __future__ import annotations

import hashlib
from enum import Enum
from typing import Any

import msgspec


class ValueKind(str, Enum):
    """How a value is laid out over a batch: per token, per request, or shared."""

    TOKENS = "tokens"
    REQUESTS = "requests"
    CONST = "const"


class SiteRef(msgspec.Struct, frozen=True):
    """A place in the model's forward: ``port`` of ``module_path`` (``""`` is the root).

    Ports are ``"input"``, ``"output"`` and ``"skip"`` on a module, and
    ``"logits"`` and ``"samples"`` on the root.
    """

    module_path: str
    port: str


class BindingSpec(msgspec.Struct, frozen=True):
    """A value each request supplies: ``"tensor"``, ``"token_tensor"``, ``"scalar"`` or ``"module"``."""

    name: str
    kind: str
    dtype: str | None = None
    shape: tuple[int | str, ...] = ()
    module_mode: str | None = None  # "tokenwise" | "span" for a module binding
    bounds: tuple[int | str, int | str] | None = None  # a scalar's admitted [low, high)


class StateSpec(msgspec.Struct, frozen=True):
    """Per-request state that persists from step to step."""

    name: str
    shape: tuple[int, ...]
    dtype: str
    init_value: float | int | bool = 0


class IRNode(msgspec.Struct, frozen=True):
    """One operation; ``inputs`` are ids of earlier nodes of the same graph."""

    id: int
    op: str
    inputs: tuple[int, ...] = ()
    attrs: dict[str, Any] = msgspec.field(default_factory=dict)
    kind: ValueKind = ValueKind.TOKENS
    source_line: int = 0


class PhaseGraph(msgspec.Struct, frozen=True):
    """The node list of one phase; a decode phase may run on some decode steps only.

    ``step_window`` ``(start, stop)`` covers steps ``start <= s < stop`` (``stop``
    ``None``: no end); ``step_indices`` lists the steps. At most one is set;
    neither means every step.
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
    """A whole program: its bindings, its state, and the graph of each phase it defines."""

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


class TensorSpec(msgspec.Struct, frozen=True):
    """One entry of an uploaded module's tensor table: its name, dtype and shape."""

    name: str
    dtype: str
    shape: tuple[int, ...]


class ModuleIR(msgspec.Struct, frozen=True):
    """A traced user module: a pure graph from ``module_input`` to node ``output_id``.

    ``mode`` is ``"tokenwise"`` (each token row maps to one output row on its
    own) or ``"span"`` (the module sees one request's rows together).
    ``tensors`` declares the weights the ``module_tensor`` nodes name; their
    bytes travel separately, beside the IR.
    """

    name: str
    mode: str
    input_kind: ValueKind
    output_id: int
    nodes: tuple[IRNode, ...]
    tensors: tuple[TensorSpec, ...] = ()
    ir_hash: str = ""


def _digest(value: msgspec.Struct) -> str:
    blank = msgspec.structs.replace(value, ir_hash="")
    # Msgpack, not JSON: JSON collapses NaN and None to null, which would let
    # two distinct IRs share a hash and skip verification on a cache hit.
    return hashlib.sha256(msgspec.msgpack.encode(blank, order="sorted")).hexdigest()


def compute_ir_hash(ir: ProgramIR) -> str:
    """Hash ``ir`` as SHA-256 over its canonical msgpack encoding with ``ir_hash`` blanked."""
    return _digest(ir)


def compute_module_ir_hash(mir: ModuleIR) -> str:
    """Hash ``mir`` as SHA-256 over its canonical msgpack encoding with ``ir_hash`` blanked."""
    return _digest(mir)


def encode_ir(ir: ProgramIR) -> bytes:
    """Serialize ``ir`` as msgpack."""
    return msgspec.msgpack.encode(ir)


def decode_ir(payload: bytes) -> ProgramIR:
    """Deserialize and type-check a ProgramIR; raise ``ValueError`` if its hash does not match."""
    ir = msgspec.msgpack.decode(payload, type=ProgramIR)
    # An empty hash never matches, so an unhashed payload is refused.
    if ir.ir_hash != compute_ir_hash(ir):
        raise ValueError(f"ir_hash of program {ir.name!r} does not match its content")
    return ir


def encode_module_ir(mir: ModuleIR) -> bytes:
    """Serialize ``mir`` as msgpack."""
    return msgspec.msgpack.encode(mir)


def decode_module_ir(payload: bytes) -> ModuleIR:
    """Deserialize and type-check a ModuleIR; raise ``ValueError`` if its hash does not match.

    A server caches verified modules by hash, so the hash must be the
    content's: a module claiming a verified module's hash would skip the
    verifier.
    """
    mir = msgspec.msgpack.decode(payload, type=ModuleIR)
    if mir.ir_hash != compute_module_ir_hash(mir):
        raise ValueError(f"ir_hash of module {mir.name!r} does not match its content")
    return mir
