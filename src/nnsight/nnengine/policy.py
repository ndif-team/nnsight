"""The execution contract a verified ProgramIR implies for the serving engine.

Per phase: whether a chunked prefill can run it (factorizability) and what
its writes do to the KV cache (KV effect). With ``needs_grad`` and the
program's hash, ``resolve_cache_salt`` decides whether the request may share
prefix-cache blocks and whether it must recompute a cached prefix.
"""

from __future__ import annotations

import secrets
from enum import Enum

import msgspec

from .dsl import ModelSchema
from .ir import IRNode, PhaseGraph, ProgramIR, ValueKind
from .verify import later_token_nodes, site_of

_SALT_PREFIX = "nnengine:"


class Factorizability(str, Enum):
    """How a phase splits over a prompt cut into chunks."""

    STATELESS = "stateless"  # runs unchanged on each chunk
    STREAMING = "streaming"  # per-chunk monoid updates, finalized at the last prompt token
    HOLISTIC = "holistic"  # needs the whole prompt in one forward


class KVEffect(str, Enum):
    """What a phase's site writes do to the KV it produces."""

    READ_ONLY = "read_only"  # no token-site write: the KV equals unhooked serving's
    PURE_WRITE = "pure_write"  # a function of tokens, program and bindings: shareable under a salt
    STATEFUL_WRITE = "stateful_write"  # also reads causal state: shareable once the state is restored at the cached prefix
    OPAQUE_WRITE = "opaque_write"  # depends on the prompt length, later tokens or gradients: never shared


class ExecutionContract(msgspec.Struct, frozen=True):
    """Serving decisions derived from a verified ProgramIR."""

    prefill_factorizability: Factorizability
    decode_factorizability: Factorizability
    prefill_kv_effect: KVEffect
    decode_kv_effect: KVEffect
    needs_grad: bool
    backward_mode: str | None
    ir_hash: str
    prefill_observes: bool = False  # the prefill returns or stores something computed from prompt tokens
    prefill_token_observes: bool = False  # ... one row per prompt token, which a resumed prefill cannot return for cached rows


_HOLISTIC_SEGMENTS = {"median"}
_OBSERVING = {"save", "export", "keep_for_backward", "backward_root", "write_state", "stop_if"}
# Values a write may not depend on and stay a function of (tokens, program, bindings) at its own row.
_OPAQUE_SOURCES = {"segment_reduce", "select_flag", "read_grad"}
_KV_RANK = {"read_only": 0, "pure_write": 1, "stateful_write": 2, "opaque_write": 3}


def _holistic(nodes: tuple[IRNode, ...]) -> bool:
    for node in nodes:
        if node.op == "read_site" and site_of(node).port == "kernel":
            return True  # kernel sites need the eager whole-prompt attention path
        if node.op in ("keep_for_backward", "backward_root"):
            return True  # the autograd graph spans the whole forward
    return False


def _whole_prompt(nodes: tuple[IRNode, ...], span_modules: frozenset[str]) -> bool:
    late = later_token_nodes(nodes)
    written: set[str] = set()
    for node in nodes:
        op = node.op
        if op in ("save", "export") and node.out_kind is ValueKind.TOKENS and any(i in late for i in node.inputs):
            return True  # earlier chunks' rows (or their mask) would see only part of the prompt
        if op == "segment_reduce" and node.attrs["reduce"] in _HOLISTIC_SEGMENTS:
            return True
        if (op == "select_flag" and node.attrs["which"] == "first_prompt") or (
            op == "index_tokens" and node.attrs["token"] in ("0", ":1")
        ):
            return True  # ponytail: the first chunk's row could be carried in state
        if op == "call_module" and "binding" in node.attrs and node.attrs["binding"] in span_modules:
            return True  # a span module sees a request's whole prompt at once
        if op == "read_state" and node.attrs["name"] in written:
            return True  # a chunk would read a store that only the last chunk makes
        if op == "write_state":
            written.add(node.attrs["name"])
    return False


def factorizability(graph: PhaseGraph | None, *, prefill: bool, span_modules: frozenset[str] = frozenset()) -> Factorizability:
    """Classify one phase graph (``None``: an absent phase is STATELESS); ``span_modules`` are span-mode bindings.

    A decode step is one token per request, so only kernel sites and
    gradients make it HOLISTIC; a prefill is also HOLISTIC when a chunk
    cannot reproduce what the whole prompt computes.
    """
    if graph is None:
        return Factorizability.STATELESS
    if _holistic(graph.nodes) or (prefill and _whole_prompt(graph.nodes, span_modules)):
        return Factorizability.HOLISTIC
    streaming = {"segment_reduce", "select_flag", "read_state", "write_state"}
    if any(n.op in streaming or (n.op == "index_tokens" and n.attrs["token"] != ":") for n in graph.nodes):
        return Factorizability.STREAMING
    return Factorizability.STATELESS


def _opaque_source(node: IRNode, prefill: bool, span_modules: frozenset[str]) -> bool:
    if node.op in _OPAQUE_SOURCES:
        return True
    if not prefill:  # a decode step has one row per request, so no selector or flag reaches another row
        return False
    if node.op == "index_tokens":
        return node.attrs["token"] != ":"
    if node.op == "ctx_flag":
        # A position is the same in every prompt that shares the prefix; the prompt length is not
        # (so neither is is_last_prompt, positions == prompt_len - 1).
        return node.attrs["flag"] == "prompt_len"
    # A span module sees the request's whole prompt.
    return node.op == "call_module" and "binding" in node.attrs and node.attrs["binding"] in span_modules


def kv_effect(graph: PhaseGraph | None, *, prefill: bool = True, span_modules: frozenset[str] = frozenset()) -> KVEffect:
    """Classify one phase graph's site writes (``span_modules``: span-mode module bindings).

    A write that reads state is STATEFUL_WRITE, unless the state it reads was
    stored in this phase from an opaque value, which makes it OPAQUE_WRITE.
    """
    if graph is None:
        return KVEffect.READ_ONLY
    opaque: list[bool] = []
    stateful: list[bool] = []
    opaque_stores: set[str] = set()
    effect = KVEffect.READ_ONLY
    for node in graph.nodes:
        reads = node.op == "read_state"
        opaque.append(
            _opaque_source(node, prefill, span_modules)
            or (reads and node.attrs["name"] in opaque_stores)
            or any(opaque[i] for i in node.inputs)
        )
        stateful.append(reads or any(stateful[i] for i in node.inputs))
        if node.op == "write_state" and opaque[-1]:
            opaque_stores.add(node.attrs["name"])
        if node.op in ("write_site", "skip_site") and site_of(node).port not in ("logits", "samples"):
            if opaque[-1]:
                return KVEffect.OPAQUE_WRITE
            found = KVEffect.STATEFUL_WRITE if stateful[-1] else KVEffect.PURE_WRITE
            effect = max(effect, found, key=lambda e: _KV_RANK[e.value])
    return effect


def derive_contract(ir: ProgramIR, *, schema: ModelSchema | None = None) -> ExecutionContract:
    """The contract of a verified ``ir`` (``schema`` is accepted for symmetry with the verifier)."""
    del schema  # the classification reads only the IR
    needs_grad = ir.backward is not None
    span = frozenset(b.name for b in ir.bindings if b.module_mode == "span")
    return ExecutionContract(
        prefill_factorizability=factorizability(ir.prefill, prefill=True, span_modules=span),
        decode_factorizability=factorizability(ir.decode, prefill=False, span_modules=span),
        prefill_kv_effect=kv_effect(ir.prefill, prefill=True, span_modules=span),
        decode_kv_effect=kv_effect(ir.decode, prefill=False, span_modules=span),
        needs_grad=needs_grad,
        backward_mode=ir.backward.backward_mode if needs_grad else None,
        ir_hash=ir.ir_hash,
        prefill_observes=ir.prefill is not None and any(n.op in _OBSERVING for n in ir.prefill.nodes),
        prefill_token_observes=ir.prefill is not None
        and any(n.op in ("save", "export") and n.out_kind is ValueKind.TOKENS for n in ir.prefill.nodes),
    )


def resolve_cache_salt(
    contract: ExecutionContract, *, binding_hash: str = "", request_id: str = "", has_checkpoint: bool = False
) -> tuple[str | None, bool]:
    """``(cache_salt, skip_reading_prefix_cache)`` for one request.

    The salt follows the strongest of the prefill's and the decode's KV
    effect, since decode writes land in blocks the prefix cache also stores:
    ``None`` (native sharing) when both are read-only, a key over the program
    hash and binding hash for a pure or stateful write, and unique to the
    request for an opaque write.

    A prefill that needs the whole prompt, takes gradients, or returns one
    row per prompt token never reads a cached prefix: those positions would
    not run. One that observes prompt tokens, streams monoid statistics or
    reads state reads it only when ``has_checkpoint`` says a ContinuationState
    is stored at the cached prefix boundary (`continuation.CheckpointStore`),
    which the engine restores before the rest of the prompt runs.
    """
    effect = max(contract.prefill_kv_effect, contract.decode_kv_effect, key=lambda e: _KV_RANK[e.value])
    if effect is KVEffect.OPAQUE_WRITE:
        return f"{_SALT_PREFIX}opaque:{request_id or secrets.token_hex(16)}", True
    never = contract.needs_grad or contract.prefill_token_observes or contract.prefill_factorizability is Factorizability.HOLISTIC
    resumable = not (
        contract.prefill_observes or effect is KVEffect.STATEFUL_WRITE or contract.prefill_factorizability is Factorizability.STREAMING
    )
    skip = never or not (resumable or has_checkpoint)
    if effect is KVEffect.READ_ONLY:
        return None, skip
    return f"{_SALT_PREFIX}{contract.ir_hash}:{binding_hash}", skip


def needs_checkpoint(contract: ExecutionContract) -> bool:
    """Whether a prefix-cache hit for this contract is sound only with a ContinuationState restored at the hit."""
    _, cold = resolve_cache_salt(contract, request_id="-")
    _, warm = resolve_cache_salt(contract, request_id="-", has_checkpoint=True)
    return cold and not warm
