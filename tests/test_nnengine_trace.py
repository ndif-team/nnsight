"""Symbolic tracing of the NNEngine DSL into ProgramIR, fallbacks, and IR serialization."""

from __future__ import annotations

import msgspec
import pytest
import torch
import torch.nn.functional as F

from _nnengine_tiny import SCHEMA, LogitLens, Monitor, PooledReadout, Steer, attribution
from nnsight.nnengine import (
    CompiledProgram,
    ModuleHandle,
    Scalar,
    State,
    Tensor,
    TraceFallback,
    TraceFallbackError,
    ValueKind,
    compute_ir_hash,
    decode,
    decode_ir,
    decode_program,
    encode_ir,
    export,
    prefill,
    prefill_program,
    program,
    save,
    step,
    step_program,
    stop_if,
)

TOKENS, REQUESTS, CONST = ValueKind.TOKENS, ValueKind.REQUESTS, ValueKind.CONST


def line_of(marker: str) -> int:
    with open(__file__) as handle:
        return next(number for number, line in enumerate(handle, 1) if marker in line and "line_of(" not in line)


def ops(graph) -> list[tuple[str, ValueKind]]:
    return [(node.op, node.out_kind) for node in graph.nodes]


def saved_kinds(graph) -> dict[str, ValueKind]:
    return {node.attrs["name"]: node.out_kind for node in graph.nodes if node.op == "save"}


def compiled(bound) -> CompiledProgram:
    result = bound.trace(schema=SCHEMA)
    assert isinstance(result, CompiledProgram), result
    return result


def test_steering_traces_the_same_body_into_prefill_and_decode():
    ir = compiled(Steer(layer=2)).ir
    expected = [
        ("binding", REQUESTS), ("binding", REQUESTS), ("read_site", TOKENS),
        ("call_torch", REQUESTS), ("call_torch", TOKENS), ("write_site", TOKENS),
    ]
    assert ops(ir.prefill) == ops(ir.decode) == expected
    assert ir.prefill.nodes[2].attrs["site"]["module_path"] == "decoder_blocks.2"
    assert [b.name for b in ir.bindings] == ["vec", "alpha"] and ir.bindings[0].shape == ("d",)
    assert ir.backward is None and ir.states == ()


def test_logit_lens_selects_the_last_token_and_calls_declared_modules():
    nodes = compiled(LogitLens(layer=1)).ir.prefill.nodes
    lens = [n for n in nodes if n.op in ("index_tokens", "call_module")]
    assert [(n.op, n.out_kind) for n in lens] == [("index_tokens", REQUESTS), ("call_module", REQUESTS), ("call_module", REQUESTS)]
    assert lens[0].attrs["token"] == "-1"
    assert [n.attrs["module"] for n in lens[1:]] == ["final_norm", "output_projection"]


def test_pooled_readout_records_segment_reductions_and_a_gated_write():
    nodes = compiled(PooledReadout(layer=0)).ir.prefill.nodes
    reductions = [(n.attrs["reduce"], n.attrs["dim"]) for n in nodes if n.op == "segment_reduce"]
    assert reductions == [("mean", 0), ("var", 0), ("std", 0), ("sum", 0), ("amax", 0), ("amin", None), ("max", 0)]
    assert [n.attrs["correction"] for n in nodes if n.op == "segment_reduce" and "correction" in n.attrs] == [1.0, 0.0]
    assert [n.attrs["index"] for n in nodes if n.op == "getitem_tuple"] == [0, 1]
    where = next(n for n in nodes if n.op == "call_torch" and n.attrs["fn"] == "torch.where")
    assert where.out_kind is TOKENS and nodes[-1].op == "write_site"


def test_monitor_declares_state_and_a_module_binding():
    ir = compiled(Monitor(layer=1)).ir
    assert [(s.name, s.dtype) for s in ir.states] == [("fired", "float64"), ("peak", "float64")]
    assert [(b.name, b.kind, b.module_mode) for b in ir.bindings] == [("sae", "module", "tokenwise"), ("threshold", "scalar", None)]
    assert [n.attrs["name"] for n in ir.decode.nodes if n.op == "write_state"] == ["fired", "peak"]
    assert {n.attrs["binding"] for n in ir.decode.nodes if n.op == "call_module"} == {"sae"}


@pytest.mark.parametrize("cut", [False, True])
def test_attribution_traces_a_backward_phase(cut):
    ir = compiled(attribution("standard_dx")(layer=0, cut=cut)).ir
    assert [n.attrs["name"] for n in ir.prefill.nodes if n.op == "keep_for_backward"] == ["h", "h_next"]
    assert ir.backward.backward_mode == "standard_dx"
    grad_ops = [(n.op, n.attrs["name"]) for n in ir.backward.nodes if n.op in ("read_grad", "write_grad")]
    expected = [("read_grad", "h_next")] + ([("read_grad", "h_next"), ("write_grad", "h_next")] if cut else []) + [("read_grad", "h")]
    assert grad_ops == expected


@program
class KindTable:
    vec: Tensor[("d",), "float64"]

    @prefill
    def body(self, model, ctx):
        h = model.decoder_blocks[0].output
        for name, value in {
            "scaled": h * 2,
            "softmax": h.softmax(-1),
            "row_norm": h.norm(dim=-1),
            "topk_values": h.topk(3, dim=-1)[0],
            "concat": torch.cat([h, h], dim=-1),
            "einsum": torch.einsum("td,d->t", h, self.vec),
            "where": torch.where(ctx.is_generated, h, 0.0),
            "heads": h.reshape(-1, 4, 6),
            "all_rows": h[:],
            "cosine": F.cosine_similarity(h, self.vec, dim=-1),
            "token_sum": h.sum(0),
            "token_mean": h.mean(),
            "token_max_values": h.max(0)[0],
            "token_max_where": h.max(0)[1],
            "last": h[-1],
            "first_slice": h[:1, 2:5],
            "last_prompt": h.last_prompt(),
            "per_request": self.vec * 2,
            "per_request_norm": self.vec.norm(),
            "shared": torch.ones(3),
        }.items():
            save(name, value)


def test_kinds_follow_the_tokens_requests_const_rules():
    kinds = saved_kinds(compiled(KindTable()).ir.prefill)
    tokens = {"scaled", "softmax", "row_norm", "topk_values", "concat", "einsum", "where", "heads", "all_rows", "cosine"}
    assert {name for name, kind in kinds.items() if kind is TOKENS} == tokens
    assert kinds["shared"] is CONST
    assert all(kinds[name] is REQUESTS for name in kinds.keys() - tokens - {"shared"})


@program
class BranchOnValue:
    @prefill
    def body(self, model):
        h = model.decoder_blocks[0].output
        if h.sum() > 0:  # <branch on a value>
            save("h", h)


@program
class FloatOfValue:
    @prefill
    def body(self, model):
        save("x", model.decoder_blocks[0].output[-1] * float(model.logits.max()))  # <float of a value>


@program
class LoopOverTokens:
    @step
    def body(self, model):
        for row in model.decoder_blocks[1].output:  # <loop over tokens>
            save("row", row)


@program
class MiddleToken:
    @prefill
    def body(self, model):
        save("x", model.decoder_blocks[0].output[3])  # <middle token>


@program
class ShapeOfValue:
    @prefill
    def body(self, model):
        h = model.decoder_blocks[0].output
        save("x", h.reshape(h.shape[0], 4, 6))  # <shape of a value>


@program
class OutsideAllowlist:
    @prefill
    def body(self, model):
        save("x", torch.cumprod(model.decoder_blocks[0].output, -1))  # <outside allowlist>


@pytest.mark.parametrize(
    ("bound", "rule", "marker"),
    [
        (BranchOnValue(), "data_dependent_control_flow", "<branch on a value>"),
        (FloatOfValue(), "data_dependent_control_flow", "<float of a value>"),
        (LoopOverTokens(), "data_dependent_control_flow", "<loop over tokens>"),
        (MiddleToken(), "request_isolation", "<middle token>"),
        (ShapeOfValue(), "unsupported_op", "<shape of a value>"),
        (OutsideAllowlist(), "unsupported_op", "<outside allowlist>"),
    ],
)
def test_refused_constructs_fall_back_with_rule_and_line(bound, rule, marker):
    result = bound.trace(schema=SCHEMA)
    assert isinstance(result, TraceFallback)
    assert (result.rule, result.source_line) == (rule, line_of(marker))


def test_strict_trace_raises_with_the_fallback():
    with pytest.raises(TraceFallbackError) as raised:
        BranchOnValue().trace(schema=SCHEMA, strict=True)
    assert raised.value.fallback.rule == "data_dependent_control_flow"
    assert raised.value.fallback.source_line == line_of("<branch on a value>")


@program
class Annotated:
    plain: Tensor
    gain: Scalar
    probe: ModuleHandle
    span_probe: ModuleHandle["span"]
    width: int
    running = State(shape=(3,), dtype="float32", init=1.5)
    renamed = State(shape=(), dtype="int64", name="counter")

    @prefill
    def body(self, model, state):
        state["running"] = self.plain * self.gain
        state[self.renamed] = state["counter"] + self.width


def test_annotations_declare_bindings_and_states():
    ir = compiled(Annotated(width=4)).ir
    assert [(b.name, b.kind, b.module_mode) for b in ir.bindings] == [
        ("plain", "tensor", None), ("gain", "scalar", None), ("probe", "module", "tokenwise"), ("span_probe", "module", "span"),
    ]
    assert [(s.name, s.shape, s.init_value) for s in ir.states] == [("running", (3,), 1.5), ("counter", (), 0)]
    assert [n.attrs["name"] for n in ir.prefill.nodes if n.op == "write_state"] == ["running", "counter"]


@pytest.mark.parametrize("fmt", ["json", "msgpack"])
@pytest.mark.parametrize("bound", [Steer(layer=1), PooledReadout(layer=2), Monitor(layer=0), attribution("batched_vjp")(layer=0, cut=False)])
def test_ir_round_trips_and_keeps_its_hash(bound, fmt):
    ir = compiled(bound).ir
    back = decode_ir(encode_ir(ir, fmt=fmt), fmt=fmt)
    assert back == ir and back.ir_hash == compute_ir_hash(back) == ir.ir_hash


def test_ir_hash_is_deterministic_and_content_addressed():
    first, again = compiled(Steer(layer=1)).ir, compiled(Steer(layer=1)).ir
    assert first.ir_hash == again.ir_hash and encode_ir(first) == encode_ir(again)
    assert compiled(Steer(layer=2)).ir.ir_hash != first.ir_hash
    tampered = msgspec.json.decode(encode_ir(first))
    tampered["prefill"]["nodes"][2]["attrs"]["site"]["module_path"] = "decoder_blocks.0"
    with pytest.raises(ValueError, match="ir_hash"):
        decode_ir(msgspec.json.encode(tampered))
    tampered["ir_hash"] = ""  # a tampered program with its hash blanked is refused too
    with pytest.raises(ValueError, match="ir_hash"):
        decode_ir(msgspec.json.encode(tampered))


@step_program
def steer_fn(model, vec: Tensor[("d",), "float64"], alpha: Scalar["float64"], *, layer: int = 0):
    h = model.decoder_blocks[layer].output
    model.decoder_blocks[layer].output = h + alpha * vec


def without_lines(graph):
    return [msgspec.structs.replace(node, source_line=0) for node in graph.nodes]


@pytest.mark.parametrize("layer", [0, 2])
def test_a_flat_step_program_traces_like_the_class_form(layer):
    flat, cls = compiled(steer_fn(layer=layer)).ir, compiled(Steer(layer=layer)).ir
    assert flat.bindings == cls.bindings and flat.name == "steer_fn"
    for phase in ("prefill", "decode"):
        assert without_lines(getattr(flat, phase)) == without_lines(getattr(cls, phase))
    assert without_lines(compiled(steer_fn()).ir.decode) == without_lines(compiled(Steer(layer=0)).ir.decode)


def test_flat_prefill_and_decode_programs_trace_one_phase():
    @prefill_program
    def lens_at(model, *, depth: int):
        save("h", model.decoder_blocks[depth].output[-1])

    @decode_program(steps=[4, 1, 4])
    def late_reader(model, ctx):
        save("step", ctx.decode_step)

    lens, late = compiled(lens_at(depth=1)).ir, compiled(late_reader()).ir
    assert lens.decode is None and lens.prefill.nodes[0].attrs["site"]["module_path"] == "decoder_blocks.1"
    assert late.prefill is None and late.decode.step_indices == (1, 4) and late.decode.step_window is None


def test_decode_step_windows_are_recorded_and_hashed():
    @program
    class Windowed:
        @decode(steps=slice(0, 2))
        def body(self, model):
            save("h", model.decoder_blocks[0].output)

    ir = compiled(Windowed()).ir
    assert ir.decode.step_window == (0, 2) and ir.decode.runs_on(1) and not ir.decode.runs_on(2)
    assert decode_ir(encode_ir(ir)) == ir
    unbounded = msgspec.structs.replace(ir, decode=msgspec.structs.replace(ir.decode, step_window=(0, None)))
    assert compute_ir_hash(unbounded) != ir.ir_hash
    with pytest.raises(ValueError, match="window"):
        decode(steps=slice(3, 1))


@program
class MaskedDumps:
    flag: Scalar["bool"]

    @prefill
    def body(self, model, ctx):
        h = model.decoder_blocks[0].output
        save("rows", h, where=ctx.positions > 2)
        export("peak", h.amax(), where=self.flag)
        stop_if(self.flag)


def test_where_masks_and_stop_if_are_recorded_as_inputs():
    nodes = compiled(MaskedDumps()).ir.prefill.nodes
    rows, peak, stop = (next(n for n in nodes if n.op == op) for op in ("save", "export", "stop_if"))
    assert [nodes[i].out_kind for i in rows.inputs] == [TOKENS, TOKENS]
    assert [nodes[i].out_kind for i in peak.inputs] == [REQUESTS, REQUESTS] and peak.out_kind is REQUESTS
    assert nodes[stop.inputs[0]].op == "binding" and stop.out_kind is REQUESTS


@program
class TokenMaskOnRequestValue:
    @prefill
    def body(self, model, ctx):
        save("peak", model.decoder_blocks[0].output.amax(), where=ctx.is_generated)  # <per-token mask, per-request value>


@program
class ConstMask:
    @prefill
    def body(self, model):
        save("h", model.decoder_blocks[0].output, where=torch.tensor(True))  # <shared mask>


@program
class StopOnTokens:
    @decode
    def body(self, model):
        stop_if(model.decoder_blocks[0].output.sum(-1) > 0)  # <per-token stop>


@pytest.mark.parametrize(
    "bound, marker",
    [(TokenMaskOnRequestValue(), "<per-token mask, per-request value>"), (ConstMask(), "<shared mask>"), (StopOnTokens(), "<per-token stop>")],
)
def test_masks_and_stop_conditions_of_the_wrong_kind_are_refused(bound, marker):
    fallback = bound.trace(schema=SCHEMA)
    assert isinstance(fallback, TraceFallback) and fallback.rule == "kind_soundness", fallback
    assert fallback.source_line == line_of(marker)
