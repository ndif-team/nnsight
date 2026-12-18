"""Verifier rules, execution contracts, cache salts, continuation state, and sandbox suspension."""

from __future__ import annotations

import msgspec
import pytest
import torch

from _nnengine_tiny import HEADS, SCHEMA, VOCAB, WIDTH, LogitLens, Monitor, PooledReadout, Steer, attribution
from nnsight.nnengine import (
    CheckpointKey,
    CompiledProgram,
    ContinuationState,
    LRUCheckpointStore,
    Factorizability,
    KVEffect,
    ModuleHandle,
    SandboxReqStatus,
    SandboxSuspensionManager,
    State,
    Tensor,
    TraceFallback,
    ValueKind,
    backward,
    backward_root,
    decode,
    derive_contract,
    deserialize_continuation,
    fork_continuation,
    keep_for_backward,
    needs_checkpoint,
    prefill,
    prefix_hash,
    prefix_hashes,
    program,
    resolve_cache_salt,
    save,
    serialize_continuation,
    step,
    trace_program,
    verify_program,
)

STATELESS, STREAMING, HOLISTIC = Factorizability.STATELESS, Factorizability.STREAMING, Factorizability.HOLISTIC
READ_ONLY, PURE_WRITE, OPAQUE_WRITE = KVEffect.READ_ONLY, KVEffect.PURE_WRITE, KVEffect.OPAQUE_WRITE
STATEFUL_WRITE = KVEffect.STATEFUL_WRITE
TOKENS, REQUESTS = ValueKind.TOKENS, ValueKind.REQUESTS


def line_of(marker: str) -> int:
    with open(__file__) as handle:
        return next(number for number, line in enumerate(handle, 1) if marker in line and "line_of(" not in line)


def refused(bound, *, schema=SCHEMA) -> TraceFallback:
    result = bound.trace(schema=schema)
    assert isinstance(result, TraceFallback), result
    return result


# Programs that each break one rule, on the marked line.


@program
class TokenSiteGetsRequestValue:
    @prefill
    def body(self, model):
        h = model.decoder_blocks[0].output
        model.decoder_blocks[0].output = h[-1]  # <request value to token site>


@program
class LastPromptInDecode:
    @decode
    def body(self, model):
        save("x", model.decoder_blocks[0].output.last_prompt())  # <last prompt in decode>


@program
class SoftmaxOverTokens:
    @step
    def body(self, model):
        save("x", model.decoder_blocks[1].output.softmax(0))  # <softmax over tokens>


@program
class TokensIntoLogits:
    @prefill
    def body(self, model):
        h = model.decoder_blocks[1].output
        model.logits = model.output_projection(h)  # <tokens into logits>


@program
class TokensIntoState:
    total = State(shape=(24,), dtype="float64")

    @prefill
    def body(self, model, state):
        state["total"] = model.decoder_blocks[1].output * 2  # <tokens into state>


@program
class ContractOverTokens:
    @prefill
    def body(self, model):
        h = model.decoder_blocks[1].output
        save("gram", torch.ones(4, 4, dtype=torch.float64) @ h.T)  # <contract over tokens>


@program
class SoftmaxOverTokensByKeyword:
    @prefill
    def body(self, model):
        save("p", torch.softmax(input=model.decoder_blocks[0].output, dim=0))  # <keyword softmax over tokens>


@program
class CosineOverTokensSecondOperand:
    direction: Tensor[("d",), "float64"]

    @prefill
    def body(self, model):
        h = model.decoder_blocks[0].output
        save("c", torch.nn.functional.cosine_similarity(self.direction, h, dim=0))  # <cosine over tokens, second operand>


@program
class ReshapeFoldsTokens:
    @prefill
    def body(self, model):
        save("x", model.decoder_blocks[0].output.reshape(2, -1))  # <reshape folds tokens>


@program
class WriteBeforeRead:
    @prefill
    def body(self, model):
        h = model.decoder_blocks[2].output
        model.decoder_blocks[1].output = h  # <earlier site after later>


@program
class BlockAfterLogits:
    @prefill
    def body(self, model):
        save("l", model.logits)
        save("h", model.decoder_blocks[0].output)  # <block after logits>


@program
class MeanIntoEveryToken:
    @prefill
    def body(self, model):
        h = model.decoder_blocks[0].output
        model.decoder_blocks[0].output = h - h.mean(0)  # <mean into every token>


@program
class LastTokenIntoEveryToken:
    @prefill
    def body(self, model):
        h = model.decoder_blocks[0].output
        model.decoder_blocks[1].output = model.decoder_blocks[1].output + h[-1]  # <last token into every token>


@program
class SumThroughState:
    total = State(shape=(24,), dtype="float64")

    @prefill
    def body(self, model, state):
        h = model.decoder_blocks[0].output
        state["total"] = h.sum(0)
        model.decoder_blocks[0].output = h + state["total"]  # <sum through state into every token>


@program
class GatherByPosition:
    vec: Tensor[("d",), "float64"]

    @prefill
    def body(self, model, ctx):
        save("gathered", self.vec[ctx.positions])  # <per-token index into per-request value>


@program
class GatedMean:
    @step
    def body(self, model, ctx):
        h = model.decoder_blocks[0].output
        model.decoder_blocks[0].output = torch.where(ctx.is_last_prompt, h - h.mean(0), h)


@program
class DecodeMean:
    @decode
    def body(self, model):
        h = model.decoder_blocks[0].output
        model.decoder_blocks[0].output = h - h.mean(0)


@program
class CallsWholeBlock:
    @prefill
    def body(self, model):
        save("x", model.decoder_blocks[1](model.decoder_blocks[0].output))  # <whole block call>


@program
class UnknownModule:
    @prefill
    def body(self, model):
        save("x", model.encoder.output)  # <unknown module>


@program
class UndeclaredKernel:
    @prefill
    def body(self, model):
        save("x", model.decoder_blocks[0].mixer.kernel.scores())  # <undeclared kernel>


@program
class UndeclaredState:
    @decode
    def body(self, model, state):
        state["missing"] = model.logits.max(-1)[0]  # <undeclared state>


@program
class GradOfUnkept:
    @prefill
    def forward(self, model):
        keep_for_backward("h", model.decoder_blocks[0].output)
        backward_root("loss", model.logits.logsumexp(-1))

    @backward(mode="standard_dx")
    def grads_of(self, grads):
        save("g", grads["other"])  # <grad of unkept>


@program
class GradWriteInVjpMode:
    @prefill
    def forward(self, model):
        keep_for_backward("h", model.decoder_blocks[0].output)
        backward_root("loss", model.logits.logsumexp(-1))

    @backward(mode="batched_vjp")
    def grads_of(self, grads):
        grads["h"] = grads["h"] * 2  # <grad write in vjp mode>


@pytest.mark.parametrize(
    ("bound", "rule", "marker"),
    [
        (TokenSiteGetsRequestValue(), "kind_soundness", "<request value to token site>"),
        (LastPromptInDecode(), "kind_soundness", "<last prompt in decode>"),
        (SoftmaxOverTokens(), "request_isolation", "<softmax over tokens>"),
        (SoftmaxOverTokensByKeyword(), "request_isolation", "<keyword softmax over tokens>"),
        (CosineOverTokensSecondOperand(), "request_isolation", "<cosine over tokens, second operand>"),
        (TokensIntoLogits(), "request_isolation", "<tokens into logits>"),
        (TokensIntoState(), "request_isolation", "<tokens into state>"),
        (ContractOverTokens(), "request_isolation", "<contract over tokens>"),
        (ReshapeFoldsTokens(), "request_isolation", "<reshape folds tokens>"),
        (WriteBeforeRead(), "site_order", "<earlier site after later>"),
        (BlockAfterLogits(), "site_order", "<block after logits>"),
        (MeanIntoEveryToken(), "causality", "<mean into every token>"),
        (LastTokenIntoEveryToken(), "causality", "<last token into every token>"),
        (SumThroughState(), "causality", "<sum through state into every token>"),
        (GatherByPosition(), "request_isolation", "<per-token index into per-request value>"),
        (CallsWholeBlock(), "allowlist", "<whole block call>"),
        (UnknownModule(), "allowlist", "<unknown module>"),
        (UndeclaredKernel(), "allowlist", "<undeclared kernel>"),
        (UndeclaredState(), "state_backward_safety", "<undeclared state>"),
        (GradOfUnkept(), "state_backward_safety", "<grad of unkept>"),
        (GradWriteInVjpMode(), "state_backward_safety", "<grad write in vjp mode>"),
    ],
)
def test_each_rule_refuses_with_its_source_line(bound, rule, marker):
    result = refused(bound)
    assert (result.rule, result.source_line) == (rule, line_of(marker))


def test_backward_gradients_must_run_in_reverse_forward_order():
    @program
    class ForwardOrderGrads:
        @prefill
        def forward(self, model):
            keep_for_backward("early", model.decoder_blocks[0].output)
            keep_for_backward("late", model.decoder_blocks[2].output)
            backward_root("loss", model.logits.logsumexp(-1))

        @backward(mode="standard_dx")
        def grads_of(self, grads):
            save("early", grads["early"])
            save("late", grads["late"])  # <late grad after early>

    result = refused(ForwardOrderGrads())
    assert (result.rule, result.source_line) == ("site_order", line_of("<late grad after early>"))


@pytest.mark.parametrize(
    "bound",
    [Steer(layer=1), LogitLens(layer=2), PooledReadout(layer=0), Monitor(layer=1), GatedMean(), DecodeMean(), attribution("standard_dx")(layer=0, cut=True)],
)
def test_sound_programs_pass_every_rule(bound):
    assert verify_program(trace_program(bound), schema=SCHEMA).ok


def test_module_calls_need_a_schema_declaring_them_tokenwise():
    ir = trace_program(LogitLens(layer=0))
    result = verify_program(ir, schema=None)
    assert (result.ok, result.rule) == (False, "allowlist")


def _replace_node(ir, index, **changes):
    nodes = list(ir.prefill.nodes)
    nodes[index] = msgspec.structs.replace(nodes[index], **changes)
    return msgspec.structs.replace(ir, prefill=msgspec.structs.replace(ir.prefill, nodes=tuple(nodes)))


def test_hand_built_ir_is_checked_for_structure_kinds_and_ops():
    ir = trace_program(Steer(layer=1))
    assert verify_program(_replace_node(ir, 2, id=7), schema=SCHEMA).rule == "bounded_work"
    assert verify_program(_replace_node(ir, 3, inputs=(4, 1)), schema=SCHEMA).rule == "bounded_work"
    assert verify_program(ir, schema=SCHEMA, max_nodes=len(ir.prefill.nodes) - 1).rule == "bounded_work"
    marked_requests = _replace_node(ir, 4, out_kind=ir.prefill.nodes[3].out_kind)
    assert verify_program(marked_requests, schema=SCHEMA).rule == "kind_soundness"
    outside = _replace_node(ir, 4, attrs={**ir.prefill.nodes[4].attrs, "fn": "torch.cumprod"})
    assert verify_program(outside, schema=SCHEMA).rule == "allowlist"


def _first(ir, op):
    return next(node.id for node in ir.prefill.nodes if node.op == op)


def test_crafted_ir_is_refused_without_crashing():
    steer = trace_program(Steer(layer=1))  # nodes: vec, alpha, read, alpha * vec, h + that, write
    add = steer.prefill.nodes[4]
    cases = {
        "negative input ref": (_replace_node(steer, 4, attrs={**add.attrs, "args": [{"$in": -1}, {"$in": 1}]}), "bounded_work"),
        "undeclared binding": (_replace_node(steer, 0, attrs={"name": "not_declared"}), "allowlist"),
        "call without fn": (_replace_node(steer, 4, attrs={"args": add.attrs["args"], "kwargs": {}}), "bounded_work"),
        "args not a list": (_replace_node(steer, 4, attrs={**add.attrs, "args": 3}), "bounded_work"),
        "site missing": (_replace_node(steer, 2, attrs={}), "bounded_work"),
        "site of wrong shape": (_replace_node(steer, 2, attrs={"site": {"module_path": 7}}), "bounded_work"),
    }
    lens = trace_program(LogitLens(layer=1))
    pick = _first(lens, "index_tokens")
    for token in ("2", "1:", "::-1"):
        cases[f"token {token}"] = (_replace_node(lens, pick, attrs={"token": token, "rest": []}), "request_isolation")
    cases["traced index in rest"] = (_replace_node(lens, pick, attrs={"token": "-1", "rest": [{"$in": 0}]}), "request_isolation")
    for name, (ir, rule) in cases.items():
        result = verify_program(ir, schema=SCHEMA)
        assert (result.ok, result.rule) == (False, rule), (name, result)


@program
class PositionGatedSteer:
    vec: Tensor[("d",), "float64"]

    @prefill
    def body(self, model, ctx):
        h = model.decoder_blocks[1].output
        model.decoder_blocks[1].output = torch.where(ctx.positions == 2, h + self.vec, h)


@program
class LastPromptGatedSteer:
    vec: Tensor[("d",), "float64"]

    @prefill
    def body(self, model, ctx):
        h = model.decoder_blocks[1].output
        model.decoder_blocks[1].output = torch.where(ctx.is_last_prompt, h + self.vec, h)


@program
class SpanProbeWrite:
    probe: ModuleHandle["span"]

    @prefill
    def body(self, model):
        model.decoder_blocks[0].output = self.probe(model.decoder_blocks[0].output)


@program
class DecodeAddsLastRow:
    @decode
    def body(self, model):
        h = model.decoder_blocks[0].output
        model.decoder_blocks[0].output = h + h[-1]


def test_writes_that_depend_on_the_prompt_length_are_opaque():
    # A position is the same in every prompt sharing the prefix; the prompt length is not.
    assert derive_contract(trace_program(PositionGatedSteer())).prefill_kv_effect is PURE_WRITE
    for bound in (LastPromptGatedSteer(), SpanProbeWrite()):
        assert derive_contract(trace_program(bound)).prefill_kv_effect is OPAQUE_WRITE, type(bound).__name__
    decode_row = derive_contract(trace_program(DecodeAddsLastRow()))
    assert (decode_row.prefill_kv_effect, decode_row.decode_kv_effect) == (READ_ONLY, PURE_WRITE)


@program
class PooledLogitBias:
    @prefill
    def body(self, model):
        model.logits = model.logits + model.decoder_blocks[0].output.mean(0).sum()


@program
class DecodeOnlySteer:
    vec: Tensor[("d",), "float64"]

    @decode
    def body(self, model):
        model.decoder_blocks[0].output = model.decoder_blocks[0].output + self.vec


def test_cache_salt_covers_streaming_prefills_and_decode_writes():
    pooled = derive_contract(trace_program(PooledLogitBias()))
    assert (pooled.prefill_factorizability, pooled.prefill_kv_effect, pooled.prefill_observes) == (STREAMING, READ_ONLY, False)
    assert resolve_cache_salt(pooled) == (None, True)  # a cached prefix would skip the mean's first chunks
    steer = derive_contract(trace_program(DecodeOnlySteer()))
    assert (steer.prefill_kv_effect, steer.decode_kv_effect) == (READ_ONLY, PURE_WRITE)
    assert resolve_cache_salt(steer, binding_hash="b3") == (f"nnengine:{steer.ir_hash}:b3", False)
    monitor = derive_contract(trace_program(Monitor(layer=1)))
    assert (monitor.prefill_kv_effect, monitor.decode_kv_effect) == (READ_ONLY, OPAQUE_WRITE)
    assert resolve_cache_salt(monitor, request_id="r9") == ("nnengine:opaque:r9", True)


def test_contracts_of_the_five_examples():
    steer = derive_contract(trace_program(Steer(layer=1)))
    assert (steer.prefill_factorizability, steer.decode_factorizability) == (STATELESS, STATELESS)
    assert (steer.prefill_kv_effect, steer.decode_kv_effect, steer.needs_grad) == (PURE_WRITE, PURE_WRITE, False)
    lens = derive_contract(trace_program(LogitLens(layer=1)))
    assert (lens.prefill_factorizability, lens.prefill_kv_effect, lens.prefill_observes) == (STREAMING, READ_ONLY, True)
    pooled = derive_contract(trace_program(PooledReadout(layer=0)))
    assert (pooled.prefill_factorizability, pooled.prefill_kv_effect) == (STREAMING, OPAQUE_WRITE)
    monitor = derive_contract(trace_program(Monitor(layer=1)))
    assert (monitor.prefill_factorizability, monitor.prefill_kv_effect) == (STREAMING, READ_ONLY)
    assert (monitor.decode_factorizability, monitor.decode_kv_effect) == (STREAMING, OPAQUE_WRITE)
    grads = derive_contract(trace_program(attribution("linearized_dx")(layer=0, cut=False)))
    assert (grads.prefill_factorizability, grads.needs_grad, grads.backward_mode) == (HOLISTIC, True, "linearized_dx")


@program
class KernelReader:
    @step
    def body(self, model):
        save("probs", model.decoder_blocks[0].mixer.kernel.probs(heads=[0, 2]))


@program
class MedianReader:
    @prefill
    def body(self, model):
        save("median", model.decoder_blocks[0].output.median(0)[0])


@program
class CenteredRows:
    @prefill
    def body(self, model):
        h = model.decoder_blocks[0].output
        save("centered", h - h.mean(0))


@program
class SpanProbe:
    probe: ModuleHandle["span"]

    @prefill
    def body(self, model):
        save("probe", self.probe(model.decoder_blocks[0].output))


@program
class DecodeOnlyReadout:
    @decode
    def body(self, model):
        save("top", model.logits.topk(3)[1])


@pytest.mark.parametrize(
    ("bound", "prefill_class", "decode_class"),
    [
        (KernelReader(), HOLISTIC, HOLISTIC),
        (MedianReader(), HOLISTIC, STATELESS),
        (CenteredRows(), HOLISTIC, STATELESS),
        (SpanProbe(), HOLISTIC, STATELESS),
        (DecodeOnlyReadout(), STATELESS, STATELESS),
    ],
)
def test_factorizability_of_whole_prompt_constructs(bound, prefill_class, decode_class):
    contract = derive_contract(trace_program(bound))
    assert (contract.prefill_factorizability, contract.decode_factorizability) == (prefill_class, decode_class)


def test_cache_salt_follows_the_prefill_kv_effect_and_what_it_observes():
    steer = derive_contract(trace_program(Steer(layer=1)))
    assert resolve_cache_salt(steer, binding_hash="b1") == (f"nnengine:{steer.ir_hash}:b1", False)
    assert resolve_cache_salt(steer, binding_hash="b2")[0] != resolve_cache_salt(steer, binding_hash="b1")[0]
    assert resolve_cache_salt(derive_contract(trace_program(LogitLens(layer=1)))) == (None, True)
    assert resolve_cache_salt(derive_contract(trace_program(DecodeOnlyReadout()))) == (None, False)
    pooled = derive_contract(trace_program(PooledReadout(layer=0)))
    assert resolve_cache_salt(pooled, request_id="r7") == ("nnengine:opaque:r7", True)
    anonymous = {resolve_cache_salt(pooled)[0] for _ in range(3)}
    assert len(anonymous) == 3
    grads = derive_contract(trace_program(attribution("standard_dx")(layer=0, cut=False)))
    assert resolve_cache_salt(grads) == (None, True)


@program
class GainFromState:
    """A prefill write scaled by state it then stores from the pooled rows."""

    gain = State(shape=(), dtype="float64", init=2.0)

    @prefill
    def warm(self, model, state):
        h = model.decoder_blocks[1].output
        model.decoder_blocks[1].output = h * (0.3 * state["gain"] + 0.1)
        state["gain"] = model.decoder_blocks[2].output.mean(0).norm()


@program
class WriteFromStoredMean:
    """The state a write reads was stored in the same prefill from a pooled (opaque) value."""

    offset = State(shape=(WIDTH,), dtype="float64")

    @prefill
    def warm(self, model, state):
        h = model.decoder_blocks[0].output
        state["offset"] = h.mean(0)
        model.decoder_blocks[0].output = h + state["offset"]


@program
class PoolAndKeepRows:
    @prefill
    def body(self, model):
        h = model.decoder_blocks[0].output
        save("mean", h.mean(0))
        save("rows", h)


@program
class DecodeGainFromState:
    seen = State(shape=(), dtype="float64")

    @step
    def body(self, model, state):
        h = model.decoder_blocks[0].output
        model.decoder_blocks[0].output = h * (1.0 + state["seen"])
        state["seen"] = state["seen"] + 1.0


def test_writes_that_read_state_are_stateful_unless_the_state_came_from_an_opaque_value():
    gain = derive_contract(trace_program(GainFromState()))
    assert (gain.prefill_factorizability, gain.prefill_kv_effect, gain.decode_kv_effect) == (STREAMING, STATEFUL_WRITE, READ_ONLY)
    stepped = derive_contract(trace_program(DecodeGainFromState()))
    assert (stepped.prefill_kv_effect, stepped.decode_kv_effect) == (STATEFUL_WRITE, STATEFUL_WRITE)
    stored = derive_contract(trace_program(WriteFromStoredMean()))
    assert (stored.prefill_factorizability, stored.prefill_kv_effect) == (HOLISTIC, OPAQUE_WRITE)
    assert derive_contract(trace_program(Steer(layer=0))).prefill_kv_effect is PURE_WRITE


def test_a_checkpoint_lets_streaming_observing_and_stateful_prefills_read_the_cache():
    gain = derive_contract(trace_program(GainFromState()))
    salt = f"nnengine:{gain.ir_hash}:b1"
    assert resolve_cache_salt(gain, binding_hash="b1") == (salt, True)
    assert resolve_cache_salt(gain, binding_hash="b1", has_checkpoint=True) == (salt, False)
    lens = derive_contract(trace_program(LogitLens(layer=1)))
    assert resolve_cache_salt(lens, has_checkpoint=True) == (None, False) and needs_checkpoint(lens)
    # A checkpoint holds no prompt rows, no autograd graph and no whole prompt; an opaque write is never shared.
    rows = derive_contract(trace_program(PoolAndKeepRows()))
    assert rows.prefill_token_observes and resolve_cache_salt(rows, has_checkpoint=True) == (None, True)
    grads = derive_contract(trace_program(attribution("standard_dx")(layer=0, cut=False)))
    assert resolve_cache_salt(grads, has_checkpoint=True) == (None, True)
    opaque = derive_contract(trace_program(PooledReadout(layer=0)))
    assert resolve_cache_salt(opaque, request_id="r1", has_checkpoint=True) == ("nnengine:opaque:r1", True)
    # A prefill that runs unchanged on any suffix needs no checkpoint.
    steer = derive_contract(trace_program(Steer(layer=0)))
    assert resolve_cache_salt(steer, binding_hash="b2")[1] is False and not needs_checkpoint(steer)
    assert not any(needs_checkpoint(c) for c in (rows, grads, opaque))


def _state(tag: float, width: int = 4) -> ContinuationState:
    return ContinuationState(request_id="r", ir_hash="h", step=1, computed_tokens=0, state={"__acc3.s": torch.full((width,), tag)})


def test_prefix_hashes_are_the_hashes_of_each_block_aligned_prefix():
    ids = list(range(100, 141))
    assert prefix_hashes(ids, block_size=16) == [prefix_hash(ids[:16]), prefix_hash(ids[:32])]
    assert prefix_hash(ids[:16]) != prefix_hash(ids[1:17])


def test_checkpoint_store_matches_the_longest_stored_prefix_shorter_than_the_prompt():
    store, ids = LRUCheckpointStore(), tuple(range(7, 47))  # 40 tokens
    for end, tag in ((8, 1.0), (16, 2.0), (40, 4.0)):
        store.put(CheckpointKey(salt="s", prefix_len=end, prefix_hash=prefix_hash(ids[:end])), _state(tag))
    length, state = store.match_prefix(salt="s", token_ids=ids[:30], block_size=8)
    assert length == 16 and float(state.state["__acc3.s"][0]) == 2.0
    # The whole prompt is never a hit (its last token always runs); another salt or another token is a miss.
    assert store.match_prefix(salt="s", token_ids=ids, block_size=8)[0] == 16
    assert store.match_prefix(salt="t", token_ids=ids, block_size=8) is None
    assert store.match_prefix(salt="s", token_ids=(0, *ids[1:]), block_size=8) is None
    store.evict(CheckpointKey(salt="s", prefix_len=16, prefix_hash=prefix_hash(ids[:16])))
    assert store.match_prefix(salt="s", token_ids=ids[:30], block_size=8)[0] == 8


def test_checkpoint_store_evicts_the_least_recently_used_by_count_and_bytes():
    keys = [CheckpointKey(salt="s", prefix_len=16 * (i + 1), prefix_hash=str(i)) for i in range(4)]
    store = LRUCheckpointStore(max_entries=2)
    store.put(keys[0], _state(0.0))
    store.put(keys[1], _state(1.0))
    assert store.get(keys[0]) is not None  # now the most recent
    store.put(keys[2], _state(2.0))
    assert store.get(keys[1]) is None and len(store) == 2
    one = len(next(iter(store.entries.values())))
    sized = LRUCheckpointStore(max_bytes=2 * one + 1)
    for key in keys[:3]:
        sized.put(key, _state(1.0))
    assert [k.prefix_len for k in sized.entries] == [32, 48] and sized.total_bytes == 2 * one
    sized.put(keys[3], _state(1.0, width=1024))  # larger than the bound alone: nothing stays
    assert len(sized) == 0 and sized.total_bytes == 0
    store.clear()
    assert len(store) == 0 and store.total_bytes == 0
    # Stored as bytes on the host: what comes back is a copy.
    store.put(keys[0], _state(5.0))
    got = store.get(keys[0])
    got.state["__acc3.s"].zero_()
    assert float(store.get(keys[0]).state["__acc3.s"][0]) == 5.0


def test_continuation_round_trip_and_fork():
    state = ContinuationState(
        request_id="r1",
        ir_hash="abc",
        step=3,
        computed_tokens=17,
        state={
            "counter": torch.tensor(4.0, dtype=torch.float64),
            "__acc5.m2": torch.randn(2, 3),
            "mask": torch.tensor([True, False]),
            "half": torch.randn(4, dtype=torch.bfloat16),
            "empty": torch.zeros(0, 5),
        },
    )
    back = deserialize_continuation(payload=serialize_continuation(state=state), device=torch.device("cpu"))
    assert (back.request_id, back.ir_hash, back.step, back.computed_tokens) == ("r1", "abc", 3, 17)
    assert back.state.keys() == state.state.keys()
    assert all(torch.equal(back.state[k], v) and back.state[k].dtype == v.dtype for k, v in state.state.items())
    child = fork_continuation(state=state, new_request_id="r1/b")
    child.state["counter"].add_(1)
    assert child.request_id == "r1/b" and state.state["counter"].item() == 4.0


def test_malformed_continuation_payloads_raise_value_error():
    payload = serialize_continuation(state=ContinuationState(request_id="r", ir_hash="h", step=0, computed_tokens=0, state={"x": torch.ones(3)}))
    for bad in (b"XXXX" + payload[4:], payload[:12], payload + b"\0", payload[:-1]):
        with pytest.raises(ValueError):
            deserialize_continuation(payload=bad, device=torch.device("cpu"))


def test_sandbox_parks_a_waiting_request_without_blocking_the_batch():
    manager = SandboxSuspensionManager()
    fallback = TraceFallback(reason="branch", rule="data_dependent_control_flow", source_line=9)
    manager.submit(request_id="trusted", ir_hash="h1", fallback=None, initial_tokens=4)
    manager.submit(request_id="sandboxed", ir_hash="h2", fallback=fallback, initial_tokens=6)
    assert manager.get_record(request_id="sandboxed").fallback_rule == "data_dependent_control_flow"
    batch = manager.select_batch(max_batch_size=8)
    with pytest.raises(ValueError):
        manager.mark_suspended(request_id="trusted", site="decoder_blocks.0.output", now_sec=0.0)
    manager.mark_suspended(request_id="sandboxed", site="decoder_blocks.0.output", now_sec=1.0)
    assert manager.commit_step(batch_ids=batch) == ("trusted",)
    parked = manager.get_record(request_id="sandboxed")
    assert (parked.status, parked.computed_tokens) == (SandboxReqStatus.WAITING_SANDBOX, 6)
    assert manager.select_batch(max_batch_size=8) == ("trusted",)
    edit = torch.ones(2)
    assert not manager.deliver_sandbox_result(request_id="sandboxed", site="decoder_blocks.1.output", token_pos=6, edited_tensor=edit)
    assert manager.deliver_sandbox_result(request_id="sandboxed", site="decoder_blocks.0.output", token_pos=6, edited_tensor=edit)
    assert torch.equal(manager.get_cached_edit(request_id="sandboxed", token_pos=6, site="decoder_blocks.0.output"), edit)
    manager.commit_step(batch_ids=("trusted",))
    retry = manager.select_batch(max_batch_size=8)
    assert set(retry) == {"trusted", "sandboxed"}
    manager.commit_step(batch_ids=retry, completed_ids=("trusted",))
    assert manager.get_record(request_id="sandboxed").computed_tokens == 7
    assert manager.get_cached_edit(request_id="sandboxed", token_pos=6, site="decoder_blocks.0.output") is None
    assert manager.get_record(request_id="trusted").status is SandboxReqStatus.COMPLETED


def test_sandbox_evicts_requests_waiting_past_the_timeout():
    manager = SandboxSuspensionManager()
    fallback = TraceFallback(reason="loop", rule="data_dependent_control_flow", source_line=3)
    manager.submit(request_id="slow", ir_hash="h", fallback=fallback, initial_tokens=0)
    batch = manager.select_batch(max_batch_size=1)
    manager.mark_suspended(request_id="slow", site="decoder_blocks.2.output", now_sec=10.0)
    manager.commit_step(batch_ids=batch)
    assert manager.evict_timed_out(now_sec=14.0, timeout_sec=5.0) == ()
    assert manager.evict_timed_out(now_sec=15.0, timeout_sec=5.0) == ("slow",)
    assert manager.get_record(request_id="slow").status is SandboxReqStatus.ABORTED


# Shapes and constant indices (rule shape_bounds), checked when the schema declares sizes.

SHAPED = msgspec.structs.replace(
    SCHEMA,
    dims={"d": WIDTH, "vocab": VOCAB, "heads": HEADS, "ctx": 8},
    site_shapes={
        "decoder_blocks.*.mixer.kernel.probs": ("heads", "ctx"),
        "decoder_blocks.*.output": ("d",),
        "final_norm.output": ("d",),
        "output_projection.output": ("vocab",),
    },
    activation_dtype="float64",
)


@program
class AddsVocabRowToHidden:
    bias: Tensor[("vocab",), "float64"]

    @prefill
    def body(self, model):
        model.decoder_blocks[0].output = model.decoder_blocks[0].output + self.bias  # <broadcast mismatch>


@program
class ProjectsWithWrongWidth:
    @prefill
    def body(self, model):
        save("p", model.decoder_blocks[1].output @ torch.ones(WIDTH + 1, 2, dtype=torch.float64))  # <matmul mismatch>


@program
class WritesDoubledWidth:
    @prefill
    def body(self, model):
        h = model.decoder_blocks[1].output
        model.decoder_blocks[1].output = torch.cat([h, h], dim=-1)  # <site write mismatch>


@program
class StoresHiddenInNarrowState:
    acc = State(shape=(3,), dtype="float64")

    @prefill
    def body(self, model, state):
        state["acc"] = model.decoder_blocks[2].output[-1]  # <state mismatch>


@program
class ReadsTokenPastVocab:
    @prefill
    def body(self, model):
        save("logit", model.logits[VOCAB])  # <constant index past vocab>


@program
class ReadsNegativeTokenPastVocab:
    @prefill
    def body(self, model):
        save("logit", model.logits[-VOCAB - 1])  # <negative constant index>


@program
class ReadsHiddenUnitsPastWidth:
    @prefill
    def body(self, model):
        save("units", model.decoder_blocks[0].output[:, [0, WIDTH]])  # <constant list index>


@program
class ReadsMissingHead:
    @prefill
    def body(self, model):
        save("probs", model.decoder_blocks[1].mixer.kernel.probs(heads=[0, HEADS]))  # <missing head>


@pytest.mark.parametrize(
    ("bound", "marker"),
    [
        (AddsVocabRowToHidden(), "<broadcast mismatch>"),
        (ProjectsWithWrongWidth(), "<matmul mismatch>"),
        (WritesDoubledWidth(), "<site write mismatch>"),
        (StoresHiddenInNarrowState(), "<state mismatch>"),
        (ReadsTokenPastVocab(), "<constant index past vocab>"),
        (ReadsNegativeTokenPastVocab(), "<negative constant index>"),
        (ReadsHiddenUnitsPastWidth(), "<constant list index>"),
        (ReadsMissingHead(), "<missing head>"),
    ],
)
def test_shape_mismatches_and_constant_out_of_range_indices_are_refused(bound, marker):
    assert isinstance(bound.trace(schema=SCHEMA), CompiledProgram)  # without sizes, only the structural rules run
    result = refused(bound, schema=SHAPED)
    assert (result.rule, result.source_line) == ("shape_bounds", line_of(marker)), result


def test_well_shaped_programs_pass_the_shape_check():
    for bound in (Steer(layer=1), LogitLens(layer=2), PooledReadout(layer=0), KernelReader(), attribution("standard_dx")(layer=0, cut=True)):
        assert isinstance(bound.trace(schema=SHAPED), CompiledProgram), type(bound).__name__
    # A request's own module has no declared shape: that phase is left to the runtime guards.
    assert isinstance(SpanProbeWrite().trace(schema=SHAPED), CompiledProgram)
    unsized = msgspec.structs.replace(SHAPED, site_shapes={})
    assert isinstance(WritesDoubledWidth().trace(schema=unsized), CompiledProgram)


# The context primitives: positions and prompt_len.


@program
class EveryContextFlag:
    @step
    def body(self, model, ctx):
        for name in ("is_first_prompt", "is_last_prompt", "is_generated", "decode_step"):
            save(name, getattr(ctx, name))


def test_context_flags_record_only_positions_and_prompt_len():
    ir = trace_program(EveryContextFlag())
    for graph in (ir.prefill, ir.decode):
        assert {n.attrs["flag"] for n in graph.nodes if n.op == "ctx_flag"} == {"positions", "prompt_len"}
    last = [n for n in ir.prefill.nodes if n.op == "call_torch"][1:3]  # is_last_prompt: prompt_len - 1, then ==
    assert [n.attrs["fn"] for n in last] == ["torch.sub", "torch.eq"]
    kinds = {n.attrs["flag"]: (n.out_kind, m.out_kind) for n, m in zip(ir.prefill.nodes, ir.decode.nodes) if n.op == "ctx_flag"}
    assert kinds == {"positions": (TOKENS, REQUESTS), "prompt_len": (REQUESTS, REQUESTS)}  # decode: one row per request


@program
class SteersFifthToken:
    vec: Tensor[("d",), "float64"]

    @prefill
    def body(self, model, ctx):
        h = model.decoder_blocks[1].output
        model.decoder_blocks[1].output = torch.where(ctx.positions == 5, h + self.vec, h)


@program
class CentersAtHandWrittenLastToken:
    @prefill
    def body(self, model, ctx):
        h = model.decoder_blocks[0].output
        model.decoder_blocks[0].output = torch.where(ctx.positions == ctx.prompt_len - 1, h - h.mean(0), h)


@program
class ScalesByPromptLength:
    @prefill
    def body(self, model, ctx):
        model.decoder_blocks[0].output = model.decoder_blocks[0].output * ctx.prompt_len  # <ungated prompt length>


@program
class PatchesSecondToLastToken:
    vec: Tensor[("d",), "float64"]

    @prefill
    def body(self, model, ctx):
        h = model.decoder_blocks[0].output
        model.decoder_blocks[0].output = torch.where(ctx.positions == ctx.prompt_len - 2, self.vec, h)


@program
class CentersSecondToLastToken:
    @prefill
    def body(self, model, ctx):
        h = model.decoder_blocks[0].output
        model.decoder_blocks[0].output = torch.where(ctx.positions == ctx.prompt_len - 2, h - h.mean(0), h)  # <not the last token>


def test_positions_are_prefix_invariant_and_prompt_length_is_not():
    assert derive_contract(trace_program(SteersFifthToken())).prefill_kv_effect is PURE_WRITE
    gated = CentersAtHandWrittenLastToken().trace(schema=SCHEMA)
    assert isinstance(gated, CompiledProgram) and gated.contract.prefill_kv_effect is OPAQUE_WRITE
    for prog in (ScalesByPromptLength(), PatchesSecondToLastToken()):
        compiled = prog.trace(schema=SCHEMA)
        assert isinstance(compiled, CompiledProgram)
        assert compiled.contract.prefill_factorizability is STATELESS
        assert compiled.contract.prefill_kv_effect is OPAQUE_WRITE


def test_future_activation_reaches_token_sites_only_at_the_last_prompt_token():
    result = refused(CentersSecondToLastToken())
    assert (result.rule, result.source_line) == ("causality", line_of("<not the last token>"))
