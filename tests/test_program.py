"""Programs on a small model: the verifier's rules, guarded indexing, uploaded modules, backward, decode, the codec."""

import hashlib
import os
import pathlib
import pickle
import subprocess
import sys
import threading
import types

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import msgspec
import pytest
import torch

from nnsight import NNsight
from nnsight.intervention.backends.remote import RemoteBackend
from nnsight.program import codec, hf_executor
from nnsight.program.bindings import validate_request_bindings
from nnsight.program.client import make_result_decoder
from nnsight.program.codec import (
    MAX_TENSORS,
    PROGRAM_PAYLOAD_MAGIC,
    ProgramPayload,
    WireInputs,
    WireTensor,
    decode_payload,
    decode_result_frame,
    decode_tensor,
    encode_payload,
    encode_result_frame,
    encode_tensor,
)
from nnsight.program.dsl import (
    ModuleHandle,
    ProgramOutput,
    Scalar,
    State,
    Tensor,
    TokenTensor,
    TraceFallback,
    TraceFallbackError,
    VerificationError,
    backward,
    backward_root,
    build_schema,
    decode,
    decode_program,
    keep_for_backward,
    prefill,
    prefill_program,
    program,
    save,
    step,
    step_program,
    stop_if,
)
from nnsight.program.hf_executor import execute_program_payload, linearized_mode, run_hf_program
from nnsight.program.ir import BindingSpec, StateSpec, ValueKind, compute_module_ir_hash, decode_ir, encode_ir
from nnsight.program.ops import safe_gather, safe_getitem, safe_index_select, safe_scatter
from nnsight.program.trace import trace_program, trace_uploaded_module
from nnsight.program.verify import _PhaseChecker, verify_module_ir, verify_program

D, V = 8, 11
SRC = pathlib.Path(__file__).resolve().parent.parent / "src" / "nnsight"


class _Block(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.pre_norm = torch.nn.LayerNorm(D)
        self.mix = torch.nn.Linear(D, D)

    def forward(self, x):
        return x + self.mix(self.pre_norm(x))


class _Toy(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.config = types.SimpleNamespace(hidden_size=D, vocab_size=V, num_hidden_layers=2)
        self.token_table = torch.nn.Embedding(V, D)
        self.decoder_blocks = torch.nn.ModuleList([_Block(), _Block()])
        self.final_norm = torch.nn.LayerNorm(D)
        self.output_projection = torch.nn.Linear(D, V)

    def forward(self, input_ids, attention_mask=None):
        x = self.token_table(input_ids)
        for block in self.decoder_blocks:
            x = block(x)
        return self.output_projection(self.final_norm(x))


@pytest.fixture
def toy():
    torch.manual_seed(0)
    return NNsight(_Toy())


@pytest.fixture
def schema(toy):
    # Row shapes given outright, so the shape_bounds rule runs whatever the meta probe infers.
    rows = {f"decoder_blocks.{i}.{port}": ("d_model",) for i in (0, 1) for port in ("input", "output")}
    rows |= {"final_norm.input": ("d_model",), "final_norm.output": ("d_model",)}
    rows |= {"output_projection.input": ("d_model",), "output_projection.output": ("vocab_size",)}
    return msgspec.structs.replace(toy.schema(), site_shapes=rows)


IDS = torch.tensor([[1, 2, 3, 4], [0, 0, 5, 6]])
MASK = torch.tensor([[1, 1, 1, 1], [0, 0, 1, 1]])


def _hidden(toy, ids, layer):
    # Eager reference: the residual stream after block `layer`, for unpadded ids.
    x = toy._module.token_table(ids)
    for block in toy._module.decoder_blocks[: layer + 1]:
        x = block(x)
    return x


class TestVerifierRules:
    def test_bounded_work_refuses_too_many_nodes(self, toy, schema):
        @step_program
        def many(model):
            h = model.decoder_blocks[0].output
            for _ in range(10):
                h = h + 1
            save("h", h)

        with pytest.raises(VerificationError, match="bounded_work"):
            verify_program(trace_program(many, schema), schema, max_nodes=5)

    def test_allowlist_refuses_an_op_outside_the_table(self, schema):
        ir = trace_program(_steer, schema, layer=0)
        node = next(n for n in ir.prefill.nodes if n.op == "call_torch")
        bad = msgspec.structs.replace(node, attrs={**node.attrs, "fn": "torch.load"})
        nodes = tuple(bad if n.id == node.id else n for n in ir.prefill.nodes)
        with pytest.raises(VerificationError, match="allowlist"):
            verify_program(msgspec.structs.replace(ir, prefill=msgspec.structs.replace(ir.prefill, nodes=nodes)), schema)

    def test_allowlist_refuses_a_module_the_model_lacks(self, schema):
        @step_program
        def ghost(model):
            save("h", model.encoder_layers[0].output)

        with pytest.raises(VerificationError, match="allowlist"):
            verify_program(trace_program(ghost, schema), schema)

    def test_allowlist_refuses_host_call_to_a_non_tokenwise_module(self, schema):
        ir = trace_program(_lens, schema)
        node = next(n for n in ir.prefill.nodes if n.op == "call_host_module")
        bad = msgspec.structs.replace(node, attrs={"site_path": "decoder_blocks.1"})
        nodes = tuple(bad if n.id == node.id else n for n in ir.prefill.nodes)
        with pytest.raises(VerificationError, match="token-wise"):
            verify_program(msgspec.structs.replace(ir, prefill=msgspec.structs.replace(ir.prefill, nodes=nodes)), schema)

    def test_kind_soundness_refuses_per_request_value_at_token_site(self, schema):
        @step_program
        def last_only(model):
            h = model.decoder_blocks[0].output
            model.decoder_blocks[0].output = h[-1]

        with pytest.raises(VerificationError, match="kind_soundness"):
            verify_program(trace_program(last_only, schema), schema)

    def test_kind_soundness_refuses_a_mislabelled_node(self, schema):
        ir = trace_program(_steer, schema, layer=0)
        nodes = tuple(msgspec.structs.replace(n, kind=ValueKind.CONST) if n.op == "read_site" else n for n in ir.prefill.nodes)
        with pytest.raises(VerificationError, match="kind_soundness"):
            verify_program(msgspec.structs.replace(ir, prefill=msgspec.structs.replace(ir.prefill, nodes=nodes)), schema)

    def test_request_isolation_refuses_softmax_over_tokens(self, schema):
        @step_program
        def mixer(model):
            h = model.decoder_blocks[0].output
            model.decoder_blocks[0].output = h.softmax(0)

        with pytest.raises(VerificationError, match="request_isolation"):
            verify_program(trace_program(mixer, schema), schema)

    def test_request_isolation_refuses_indexing_a_middle_token(self, schema):
        @step_program
        def middle(model):
            save("h", model.decoder_blocks[0].output[2])

        with pytest.raises(TraceFallbackError,match="request_isolation"):
            trace_program(middle, schema)

    def test_site_order_refuses_writing_an_earlier_layer(self, schema):
        @step_program
        def backwards(model):
            h = model.decoder_blocks[1].output
            model.decoder_blocks[0].output = h

        with pytest.raises(VerificationError, match="site_order"):
            verify_program(trace_program(backwards, schema), schema)

    def test_site_order_refuses_child_output_after_parent_output(self, schema):
        @step_program
        def inside_out(model):
            save("a", model.decoder_blocks[0].output)
            save("b", model.decoder_blocks[0].mix.output)

        with pytest.raises(VerificationError, match="site_order"):
            verify_program(trace_program(inside_out, schema), schema)

    def test_causality_refuses_a_prompt_mean_written_to_every_token(self, schema):
        @prefill_program
        def leak(model):
            h = model.decoder_blocks[0].output
            model.decoder_blocks[0].output = h + h.mean(0)

        with pytest.raises(VerificationError, match="causality"):
            verify_program(trace_program(leak, schema), schema)

    def test_causality_admits_the_last_prompt_gate(self, schema):
        @prefill_program
        def gated(model, ctx):
            h = model.decoder_blocks[0].output
            model.decoder_blocks[0].output = torch.where(ctx.is_last_prompt, h + h.mean(0), h)

        verify_program(trace_program(gated, schema), schema)

    def test_state_backward_safety_refuses_undeclared_state(self, schema):
        @step_program
        def stateless(model, state):
            state["missing"] = model.logits.max()

        with pytest.raises(VerificationError, match="state_backward_safety"):
            verify_program(trace_program(stateless, schema), schema)

    def test_state_backward_safety_refuses_backward_without_root(self, schema):
        @program
        class NoRoot:
            @prefill
            def forward(self, model):
                keep_for_backward("h", model.decoder_blocks[0].output)

            @backward(mode="standard_dx")
            def grad(self, grads):
                save("g", grads["h"])

        with pytest.raises(VerificationError, match="state_backward_safety"):
            verify_program(trace_program(NoRoot, schema), schema)

    def test_shape_bounds_refuses_a_mismatched_binding(self, schema):
        @step_program
        def wrong_width(model, vec: Tensor[(D + 1,), "float32"]):
            h = model.decoder_blocks[0].output
            model.decoder_blocks[0].output = h + vec

        with pytest.raises(VerificationError, match="shape_bounds"):
            verify_program(trace_program(wrong_width, schema), schema)

    def test_shape_bounds_refuses_a_constant_index_out_of_range(self, schema):
        @step_program
        def far(model):
            save("h", model.decoder_blocks[0].output[:, [0, D + 3]])

        with pytest.raises(VerificationError, match="IndexError"):
            verify_program(trace_program(far, schema), schema)

    def test_shape_bounds_refuses_a_constant_gather_index_out_of_range(self, schema):
        @step_program
        def far(model):
            save("h", model.decoder_blocks[0].output[-1].gather(0, torch.tensor([D + 1])))

        with pytest.raises(VerificationError, match="IndexError"):
            verify_program(trace_program(far, schema), schema)

    def test_kind_soundness_refuses_tuple_indexing_a_plain_tensor(self, schema):
        @step_program
        def pair(model):
            h = model.decoder_blocks[0].output
            save("i", h.max(-1)[1])

        ir = trace_program(pair, schema)
        read = next(n for n in ir.prefill.nodes if n.op == "read_site")
        nodes = tuple(
            msgspec.structs.replace(n, inputs=(read.id,)) if n.op == "getitem_tuple" else n for n in ir.prefill.nodes
        )
        with pytest.raises(VerificationError, match="not a \\(values, indices\\) pair"):
            verify_program(msgspec.structs.replace(ir, prefill=msgspec.structs.replace(ir.prefill, nodes=nodes)), schema)

    def test_data_dependent_branch_falls_back(self, schema):
        @step_program
        def branchy(model):
            h = model.decoder_blocks[0].output
            if h.sum() > 0:
                save("h", h)

        with pytest.raises(TraceFallbackError,match="data_dependent_control_flow"):
            trace_program(branchy, schema)

    def test_ir_round_trips_and_refuses_a_wrong_hash(self, schema):
        ir = trace_program(_steer, schema, layer=1)
        assert decode_ir(encode_ir(ir)) == ir
        with pytest.raises(ValueError, match="ir_hash"):
            decode_ir(encode_ir(msgspec.structs.replace(ir, name="Other")))


class TestIndexGuards:
    def test_getitem_clamps_a_tensor_index_on_device(self):
        x = torch.arange(5) * 10
        assert safe_getitem(x, torch.tensor([7, -9])).tolist() == [40, 0]

    def test_getitem_checks_a_constant_list_on_host(self):
        with pytest.raises(IndexError):
            safe_getitem(torch.arange(5), [1, 5])

    def test_gather_clamps_out_of_range_indices(self):
        x = torch.tensor([[1.0, 2.0, 3.0]])
        assert safe_gather(x, 1, torch.tensor([[5, -7]])).tolist() == [[3.0, 1.0]]

    def test_scatter_clamps_out_of_range_indices(self):
        out = safe_scatter(torch.zeros(1, 3), 1, torch.tensor([[9]]), torch.tensor([[1.0]]))
        assert out.tolist() == [[0.0, 0.0, 1.0]]

    def test_index_select_clamps_out_of_range_indices(self):
        assert safe_index_select(torch.arange(4), 0, torch.tensor([100, -100])).tolist() == [3, 0]

    @pytest.mark.parametrize("op", ["getitem", "gather", "index_select"])
    def test_an_empty_dimension_raises_index_error(self, op):
        empty, index = torch.zeros(0), torch.tensor([0])
        call = {
            "getitem": lambda: safe_getitem(empty, index),
            "gather": lambda: safe_gather(empty, 0, index),
            "index_select": lambda: safe_index_select(empty, 0, index),
        }[op]
        with pytest.raises(IndexError):
            call()

    def test_a_bound_index_is_clamped_when_the_program_runs(self, toy):
        @step_program
        def pick(model, idx: Tensor[(1,), "int64"]):
            save("x", model.decoder_blocks[0].output[-1].index_select(0, idx))

        out = toy.run_program(pick, {"input_ids": IDS[0]}, idx=torch.tensor([100]))
        expected = _hidden(toy, IDS[:1], 0)[0, -1, -1]
        torch.testing.assert_close(out.saves["x"][0], expected.reshape(1))


@step_program
def _steer(model, vec: Tensor[("d_model",), "float32"], *, layer: int = 0):
    h = model.decoder_blocks[layer].output
    model.decoder_blocks[layer].output = h + vec
    save("h", h)


@step_program
def _lens(model):
    h = model.decoder_blocks[0].output
    save("lens", model.output_projection(model.final_norm(h))[-1])


@prefill_program
def _apply(model, probe: ModuleHandle["tokenwise"]):
    h = model.decoder_blocks[0].output
    save("h", h)
    save("out", probe(h))


class _ReLUSAE(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.W_enc = torch.nn.Parameter(torch.randn(D, 16))
        self.b_enc = torch.nn.Parameter(torch.randn(16))
        self.W_dec = torch.nn.Parameter(torch.randn(16, D))
        self.b_dec = torch.nn.Parameter(torch.randn(D))

    def forward(self, x):
        return torch.relu((x - self.b_dec) @ self.W_enc + self.b_enc) @ self.W_dec + self.b_dec


class _TopKSAE(torch.nn.Module):
    def __init__(self, k: int = 3) -> None:
        super().__init__()
        self.k = k
        self.encoder = torch.nn.Linear(D, 16)
        self.decoder = torch.nn.Linear(16, D)

    def forward(self, x):
        pre = self.encoder(x)
        values, indices = pre.topk(self.k, dim=-1)
        return self.decoder(torch.zeros_like(pre).scatter(-1, indices, torch.relu(values)))


class _TunedLens(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.translator = torch.nn.Linear(D, D)

    def forward(self, h):
        return h + self.translator(h)


class TestUploadedModules:
    @pytest.mark.parametrize(
        "make",
        [
            lambda: torch.nn.Linear(D, 3),
            lambda: torch.nn.Sequential(torch.nn.LayerNorm(D), torch.nn.Linear(D, 5), torch.nn.GELU(), torch.nn.Linear(5, 2)),
            lambda: torch.nn.Sequential(torch.nn.RMSNorm(D), torch.nn.Dropout(0.5), torch.nn.Linear(D, 4)),
            _ReLUSAE,
            _TopKSAE,
        ],
        ids=["linear", "mlp", "rmsnorm-dropout", "relu-sae", "topk-sae"],
    )
    def test_uploaded_module_matches_its_eager_forward(self, toy, make):
        module = make()
        out = toy.run_program(_apply, {"input_ids": IDS, "attention_mask": MASK}, probe=module)
        for request in out:
            with torch.no_grad():
                torch.testing.assert_close(request.saves["out"][0], module.eval()(request.saves["h"][0]))

    def test_tuned_lens_composes_with_host_modules(self, toy):
        @prefill_program
        def tuned(model, lens: ModuleHandle["tokenwise"]):
            h = model.decoder_blocks[0].output
            save("h", h)
            save("logits", model.output_projection(model.final_norm(lens(h)))[-1])

        lens = _TunedLens()
        out = toy.run_program(tuned, {"input_ids": IDS[0]}, lens=lens)
        with torch.no_grad():
            m = toy._module
            expected = m.output_projection(m.final_norm(lens(out.saves["h"][0])))[-1]
        torch.testing.assert_close(out.saves["logits"][0], expected)

    def test_bfloat16_weights_round_trip_the_codec(self):
        tensor = torch.randn(3, 5).to(torch.bfloat16)
        wire = msgspec.msgpack.decode(msgspec.msgpack.encode(encode_tensor(tensor)), type=WireTensor)
        assert torch.equal(decode_tensor(wire), tensor)

    def test_bfloat16_module_runs_through_the_server_entry_point(self, toy):
        module = torch.nn.Linear(D, 3).to(torch.bfloat16)
        ir = trace_program(_apply, toy.schema())
        upload = trace_uploaded_module(module, name="probe", mode="tokenwise")
        assert {spec.dtype for spec in upload[0].tensors} == {"bfloat16"}
        blob = encode_payload(ir=ir, inputs={"input_ids": IDS[0]}, bindings={"probe": upload})
        out = decode_result_frame(execute_program_payload(toy, blob))
        expected = torch.nn.functional.linear(out.saves["h"][0], module.weight.detach().float(), module.bias.detach().float())
        torch.testing.assert_close(out.saves["out"][0], expected)

    def test_data_dependent_forward_falls_back(self):
        class Branchy(torch.nn.Module):
            def forward(self, x):
                return x if x.sum() > 0 else -x

        with pytest.raises(TraceFallbackError,match="data_dependent_control_flow"):
            trace_uploaded_module(Branchy(), name="m", mode="tokenwise")

    def test_forward_writing_to_its_module_falls_back(self):
        class Stash(torch.nn.Linear):
            def forward(self, x):
                self.last = x
                return super().forward(x)

        with pytest.raises(TraceFallbackError,match="side_effect"):
            trace_uploaded_module(Stash(D, D), name="m", mode="tokenwise")

    def test_forward_returning_a_tuple_falls_back(self):
        class Pair(torch.nn.Linear):
            def forward(self, x):
                return super().forward(x), x

        with pytest.raises(TraceFallbackError,match="not one traced tensor"):
            trace_uploaded_module(Pair(D, D), name="m", mode="tokenwise")

    def test_tokenwise_module_that_mixes_tokens_is_refused(self):
        class Centered(torch.nn.Module):
            def forward(self, x):
                return x - x.mean(0)

        mir, _ = trace_uploaded_module(Centered(), name="m", mode="tokenwise")
        with pytest.raises(VerificationError, match="request_isolation"):
            verify_module_ir(mir, expected_mode="tokenwise", width=D)

    def test_tampered_module_ir_is_refused(self):
        mir, _ = trace_uploaded_module(torch.nn.Linear(D, 3), name="m", mode="tokenwise")
        node = mir.nodes[-1]
        swapped = msgspec.structs.replace(node, attrs={**node.attrs, "fn": "torch.exp"})
        tampered = msgspec.structs.replace(mir, nodes=(*mir.nodes[:-1], swapped))
        with pytest.raises(VerificationError, match="ir_hash"):
            verify_module_ir(tampered, expected_mode="tokenwise")
        site = msgspec.structs.replace(node, op="read_site", inputs=(), attrs={"site": {"module_path": "", "port": "logits"}})
        rehashed = msgspec.structs.replace(mir, nodes=(*mir.nodes[:-1], site))
        rehashed = msgspec.structs.replace(rehashed, ir_hash=compute_module_ir_hash(rehashed))
        with pytest.raises(VerificationError, match="allowlist"):
            verify_module_ir(rehashed, expected_mode="tokenwise")

    def test_server_refuses_a_tampered_upload(self, toy):
        ir = trace_program(_apply, toy.schema())
        mir, tensors = trace_uploaded_module(torch.nn.Linear(D, 3), name="probe", mode="tokenwise")
        tampered = msgspec.structs.replace(mir, name="other")
        blob = encode_payload(ir=ir, inputs={"input_ids": IDS[0]}, bindings={"probe": (tampered, tensors)})
        with pytest.raises(ValueError, match="ir_hash"):
            execute_program_payload(toy, blob)

    def test_server_rechecks_a_hash_it_has_cached(self, toy):
        ir, cache = trace_program(_apply, toy.schema()), {}
        mir, tensors = trace_uploaded_module(torch.nn.Linear(D, 3), name="probe", mode="tokenwise")
        execute_program_payload(toy, encode_payload(ir=ir, inputs={"input_ids": IDS[0]}, bindings={"probe": (mir, tensors)}), schema_cache=cache)
        node = mir.nodes[-1]
        swapped = msgspec.structs.replace(mir, nodes=(*mir.nodes[:-1], msgspec.structs.replace(node, attrs={**node.attrs, "fn": "torch.exp"})))
        blob = encode_payload(ir=ir, inputs={"input_ids": IDS[0]}, bindings={"probe": (swapped, tensors)})
        with pytest.raises(ValueError, match="ir_hash"):
            execute_program_payload(toy, blob, schema_cache=cache)

    def test_temporary_tensors_keep_their_own_table_entries(self):
        class Affine(torch.nn.Module):
            def forward(self, x):
                return x * torch.full((D,), 2.0) + torch.full((D,), 3.0)

        mir, tensors = trace_uploaded_module(Affine(), name="m", mode="tokenwise")
        assert sorted(t[0].item() for t in tensors.values()) == [2.0, 3.0]

    def test_server_refuses_weights_that_do_not_match_the_table(self, toy):
        ir = trace_program(_apply, toy.schema())
        mir, tensors = trace_uploaded_module(torch.nn.Linear(D, 3), name="probe", mode="tokenwise")
        tensors = {**tensors, "t0": torch.zeros(4, D)}
        blob = encode_payload(ir=ir, inputs={"input_ids": IDS[0]}, bindings={"probe": (mir, tensors)})
        with pytest.raises(ValueError, match="not float32 of shape"):
            execute_program_payload(toy, blob)


class TestHostModules:
    def test_logit_lens_calls_the_models_own_head(self, toy):
        out = toy.run_program(_lens, {"input_ids": IDS[0]})
        with torch.no_grad():
            m = toy._module
            expected = m.output_projection(m.final_norm(_hidden(toy, IDS[:1], 0)))[0, -1]
        torch.testing.assert_close(out.saves["lens"][0], expected)

    def test_a_submodule_bound_to_a_module_handle_runs_in_place(self, toy):
        out = toy.run_program(_apply, {"input_ids": IDS[0]}, probe=toy.final_norm)
        with torch.no_grad():
            torch.testing.assert_close(out.saves["out"][0], toy._module.final_norm(out.saves["h"][0]))


def _grad_reference(toy, *, layer: int, target: int, linearized: bool = False) -> torch.Tensor:
    ids = IDS[:1]
    x = toy._module.token_table(ids)
    blocks = toy._module.decoder_blocks
    with linearized_mode() if linearized else torch.enable_grad():
        for block in blocks[: layer + 1]:
            x = block(x)
        h = x.detach().requires_grad_(True)
        y = h
        for block in blocks[layer + 1 :]:
            y = block(y)
        root = toy._module.output_projection(toy._module.final_norm(y))[0, -1, target]
    (grad,) = torch.autograd.grad(root, h)
    return grad[0]


def _gradient_program(mode: str):
    @program
    class Grad:
        @prefill
        def forward(self, model):
            keep_for_backward("h", model.decoder_blocks[0].output)
            backward_root("root", model.logits[3])

        @backward(mode=mode)
        def grad(self, grads):
            save("g", grads["h"])

    return Grad


class TestBackward:
    def test_standard_dx_reads_the_gradient(self, toy):
        out = toy.run_program(_gradient_program("standard_dx"), {"input_ids": IDS[0]})
        torch.testing.assert_close(out.saves["g"][0], _grad_reference(toy, layer=0, target=3))

    def test_standard_dx_gradient_write_reaches_earlier_values(self, toy):
        @program
        class Zeroed:
            @prefill
            def forward(self, model):
                keep_for_backward("early", model.decoder_blocks[0].output)
                keep_for_backward("late", model.decoder_blocks[1].output)
                backward_root("root", model.logits[3])

            @backward(mode="standard_dx")
            def grad(self, grads):
                grads["late"] = grads["late"] * 0
                save("early", grads["early"])

        out = toy.run_program(Zeroed, {"input_ids": IDS[0]})
        assert torch.count_nonzero(out.saves["early"][0]) == 0

    def test_batched_vjp_gives_one_gradient_per_root_component(self, toy):
        @program
        class Jacobian:
            @prefill
            def forward(self, model):
                keep_for_backward("h", model.decoder_blocks[0].output)
                backward_root("root", model.logits[:2])

            @backward(mode="batched_vjp")
            def grad(self, grads):
                save("g", grads["h"])

        out = toy.run_program(Jacobian, {"input_ids": IDS[0]})
        grads = out.saves["g"][0]
        assert grads.shape == (IDS.shape[1], 2, D)
        torch.testing.assert_close(grads[:, 1], _grad_reference(toy, layer=0, target=1))

    def test_linearized_dx_holds_norm_scales_constant(self, toy):
        out = toy.run_program(_gradient_program("linearized_dx"), {"input_ids": IDS[0]})
        linear = _grad_reference(toy, layer=0, target=3, linearized=True)
        torch.testing.assert_close(out.saves["g"][0], linear)
        assert not torch.allclose(linear, _grad_reference(toy, layer=0, target=3))

    def test_gradient_flows_through_an_uploaded_sae(self, toy):
        @program
        class ThroughSAE:
            sae: ModuleHandle["tokenwise"]

            @prefill
            def forward(self, model):
                h = model.decoder_blocks[0].output
                keep_for_backward("h", h)
                backward_root("root", self.sae(h)[-1].sum())

            @backward(mode="standard_dx")
            def grad(self, grads):
                save("g", grads["h"])

        sae = _ReLUSAE()
        out = toy.run_program(ThroughSAE, {"input_ids": IDS[0]}, sae=sae)
        h = _hidden(toy, IDS[:1], 0)[0].detach().requires_grad_(True)
        (expected,) = torch.autograd.grad(sae(h)[-1].sum(), h)
        torch.testing.assert_close(out.saves["g"][0], expected)


class TestDecode:
    def test_decode_positions_follow_the_prompt(self, toy):
        @decode_program
        def where(model, ctx):
            save("pos", ctx.positions)

        out = toy.run_program(where, {"input_ids": IDS, "attention_mask": MASK}, max_new_tokens=3)
        assert [[int(p) for p in request.saves["pos"]] for request in out] == [[4, 5, 6], [2, 3, 4]]
        assert [len(request.tokens) for request in out] == [4, 4]

    def test_stop_if_ends_a_request_after_state_counts_up(self, toy):
        @program
        class Countdown:
            steps = State(shape=(), dtype="int64", init=0)
            limit: Scalar["int64"]

            @step
            def body(self, model, state):
                state["steps"] = state["steps"] + 1
                save("count", state["steps"])
                stop_if(state["steps"] >= self.limit)

        out = toy.run_program(
            Countdown, {"input_ids": IDS, "attention_mask": MASK}, bindings=[{"limit": 2}, {"limit": 4}], max_new_tokens=5
        )
        assert [int(c) for c in out[0].saves["count"]] == [1, 2]
        assert [int(c) for c in out[1].saves["count"]] == [1, 2, 3, 4]
        assert out[0].stopped and out[1].stopped
        assert [len(request.tokens) for request in out] == [2, 4]

    def test_a_request_with_no_tokens_is_refused(self, toy):
        with pytest.raises(ValueError, match="at least one token"):
            toy.run_program(_lens, {"input_ids": IDS, "attention_mask": torch.tensor([[1, 1, 1, 1], [0, 0, 0, 0]])})

    def test_input_ids_outside_the_vocabulary_are_refused(self, toy):
        with pytest.raises(ValueError, match="input_ids"):
            toy.run_program(_lens, {"input_ids": torch.tensor([1, V + 5])})

    def test_written_samples_outside_the_vocabulary_are_refused(self, toy):
        @step_program
        def overflow(model):
            model.samples = model.samples + 1000

        with pytest.raises(ValueError, match="model.samples"):
            toy.run_program(overflow, {"input_ids": IDS[0]}, max_new_tokens=1)

    def test_decode_window_limits_the_steps_a_phase_runs(self, toy):
        @decode_program(steps=slice(1, 3))
        def window(model, ctx):
            save("pos", ctx.positions)

        out = toy.run_program(window, {"input_ids": IDS[0]}, max_new_tokens=4)
        assert [int(p) for p in out.saves["pos"]] == [5, 6]


class TestCodec:
    def test_payload_decodes_without_pickle(self, toy, monkeypatch):
        ir = trace_program(_steer, toy.schema(), layer=0)
        blob = encode_payload(ir=ir, inputs=[[1, 2], [3]], bindings=[{"vec": torch.ones(D)}, {"vec": torch.zeros(D)}])

        def refuse(*args, **kwargs):
            raise AssertionError("unpickling during a program decode")

        monkeypatch.setattr(pickle, "loads", refuse)
        monkeypatch.setattr(pickle, "load", refuse)
        monkeypatch.setattr(torch, "load", refuse)
        payload = decode_payload(blob)
        assert payload.ir == ir and payload.inputs == [[1, 2], [3]]
        assert torch.equal(payload.bindings[0]["vec"], torch.ones(D))

    def test_result_frame_round_trips(self):
        outputs = [ProgramOutput(saves={"h": [torch.arange(3.0)]}, exports={}, tokens=[4, 5], stopped=True)]
        back = decode_result_frame(encode_result_frame(outputs))
        assert torch.equal(back[0].saves["h"][0], torch.arange(3.0)) and back[0].tokens == [4, 5] and back[0].stopped

    def test_frame_with_bad_magic_is_refused(self):
        with pytest.raises(ValueError, match="magic"):
            decode_payload(b"\x80\x04pickle")

    def test_tensor_with_wrong_byte_length_is_refused(self):
        with pytest.raises(ValueError, match="needs 12 bytes"):
            decode_tensor(WireTensor(dtype="float32", shape=(3,), data=b"\x00" * 8))

    def test_frame_with_too_many_tensors_is_refused(self, toy):
        ir = trace_program(_steer, toy.schema(), layer=0)
        bindings = [{"vec": torch.ones(D)} for _ in range(MAX_TENSORS + 1)]
        blob = encode_payload(ir=ir, inputs=[[1]] * (MAX_TENSORS + 1), bindings=bindings)
        assert blob.startswith(PROGRAM_PAYLOAD_MAGIC)
        with pytest.raises(ValueError, match="tensors"):
            decode_payload(blob)


def _with_nodes(ir, phase, nodes):
    return msgspec.structs.replace(ir, **{phase: msgspec.structs.replace(getattr(ir, phase), nodes=tuple(nodes))})


class _SpanSoftmax(torch.nn.Module):
    def forward(self, x):
        return x.softmax(0) * x


class TestRequestIsolation:
    def test_a_sort_pair_saved_whole_is_refused(self, schema):
        @step_program
        def ordered(model):
            save("v", model.decoder_blocks[0].output.sort(-1)[0])

        ir = trace_program(ordered, schema)
        sort = next(n for n in ir.prefill.nodes if n.op == "call_torch" and n.attrs["fn"] == "Tensor.sort")
        nodes = [msgspec.structs.replace(n, inputs=(sort.id,)) if n.op == "save" else n for n in ir.prefill.nodes]
        with pytest.raises(VerificationError, match="pair whole"):
            verify_program(_with_nodes(ir, "prefill", nodes), schema)

    def test_a_module_returning_a_pair_is_refused(self):
        class Ranked(torch.nn.Module):
            def forward(self, x):
                return x.topk(2, dim=-1)[0]

        mir, _ = trace_uploaded_module(Ranked(), name="m", mode="tokenwise")
        topk = next(n for n in mir.nodes if n.op == "call_torch")
        bad = msgspec.structs.replace(mir, output_id=topk.id)
        bad = msgspec.structs.replace(bad, ir_hash=compute_module_ir_hash(bad))
        with pytest.raises(VerificationError, match="pair"):
            verify_module_ir(bad, expected_mode="tokenwise", width=D)

    @pytest.mark.parametrize(
        "combine",
        [
            lambda h: h @ torch.ones(3, D, D),
            lambda h: torch.nn.functional.cosine_similarity(h, torch.ones(3, 1, D), dim=-1),
        ],
        ids=["matmul-rank3-constant", "cosine-rank3-constant"],
    )
    def test_a_higher_rank_constant_cannot_pair_rows_across_requests(self, toy, schema, combine):
        @step_program
        def mixed(model):
            save("y", combine(model.decoder_blocks[0].output))

        ir = trace_program(mixed, schema)
        with pytest.raises(VerificationError, match="pairs rows of different requests"):
            verify_program(ir, schema)
        with pytest.raises(RuntimeError, match="pairs rows of different requests"):
            run_hf_program(toy, ir, {"input_ids": IDS, "attention_mask": MASK})

    def test_max_against_a_higher_rank_constant_stays_per_row(self, toy):
        torch.manual_seed(2)
        c = torch.randn(3, 1, D)

        @step_program
        def peak(model):
            save("m", torch.max(model.decoder_blocks[0].output, c))

        batched = toy.run_program(peak, {"input_ids": IDS, "attention_mask": MASK})
        alone = toy.run_program(peak, {"input_ids": IDS[1, 2:]})
        h = _hidden(toy, IDS[1:, 2:], 0)[0]
        expected = torch.maximum(h[:, None, None, :], c)
        torch.testing.assert_close(batched[1].saves["m"][0], expected)
        torch.testing.assert_close(alone.saves["m"][0], expected)

    def test_a_span_module_on_per_request_values_is_refused(self, schema):
        @step_program
        def last_row(model, mixer: ModuleHandle["span"]):
            save("y", mixer(model.decoder_blocks[0].output[-1]))

        with pytest.raises(VerificationError, match="Span module"):
            verify_program(trace_program(last_row, schema), schema)

    def test_a_span_module_may_mix_one_requests_rows(self, toy):
        @prefill_program
        def spanned(model, mixer: ModuleHandle["span"]):
            h = model.decoder_blocks[0].output
            save("h", h)
            save("y", mixer(h))

        out = toy.run_program(spanned, {"input_ids": IDS, "attention_mask": MASK}, mixer=_SpanSoftmax())
        for request in out:
            h = request.saves["h"][0]
            torch.testing.assert_close(request.saves["y"][0], h.softmax(0) * h)


class TestDeclarations:
    @pytest.mark.parametrize(
        "states, bindings, reason",
        [
            ((StateSpec(name="s", shape=(2,), dtype="complex64"),), (), "unknown dtype"),
            ((StateSpec(name="s", shape=(-1,), dtype="float32"),), (), "has shape"),
            ((StateSpec(name="s", shape=(), dtype="float32", init_value=float("nan")),), (), "finite"),
            ((StateSpec(name="s", shape=(1 << 20, 64), dtype="float32"),), (), "bytes per request"),
            ((StateSpec(name="s", shape=(), dtype="int64"),) * 2, (), "twice"),
            ((), (BindingSpec(name="v", kind="file"),), "unknown kind"),
            ((), (BindingSpec(name="v", kind="tensor", dtype="complex64"),), "unknown dtype"),
            ((), (BindingSpec(name="v", kind="tensor", module_mode="span"),), "module mode"),
            ((), (BindingSpec(name="m", kind="module"),), "module mode"),
            ((), (BindingSpec(name="v", kind="tensor", shape=(-2,)),), "has shape"),
            ((), (BindingSpec(name="v", kind="scalar", bounds=(0, 1, 2)),), "bounds"),
        ],
        ids=[
            "state-dtype", "state-shape", "state-nan", "state-bytes", "state-twice", "binding-kind",
            "binding-dtype", "tensor-with-mode", "module-without-mode", "binding-shape", "binding-bounds",
        ],
    )
    def test_malformed_declarations_are_refused(self, schema, states, bindings, reason):
        ir = msgspec.structs.replace(trace_program(_lens, schema), states=states, bindings=bindings)
        with pytest.raises(VerificationError, match=reason):
            verify_program(ir, schema)

    def test_a_constant_whose_values_do_not_fill_its_shape_is_refused(self, schema):
        @step_program
        def scaled(model):
            save("x", model.decoder_blocks[0].output * torch.ones(D))

        ir = trace_program(scaled, schema)
        nodes = [
            msgspec.structs.replace(n, attrs={**n.attrs, "shape": [D + 1]}) if n.op == "const" and n.attrs["shape"] else n
            for n in ir.prefill.nodes
        ]
        with pytest.raises(VerificationError, match="A constant"):
            verify_program(_with_nodes(ir, "prefill", nodes), schema)


class TestBoundedWork:
    def test_an_outer_product_of_large_vectors_is_refused_before_it_allocates(self, toy, schema):
        @step_program
        def outer(model, scale: Scalar["float32"]):
            save("o", torch.outer(torch.ones(1 << 16) * scale, torch.ones(1 << 16)))

        ir = trace_program(outer, schema)
        with pytest.raises(VerificationError, match="bounded_work"):
            verify_program(ir, schema)
        with pytest.raises(VerificationError, match="bounded_work"):
            run_hf_program(toy, ir, {"input_ids": IDS[0]}, bindings={"scale": 1.0})

    def test_a_chain_of_doubling_concatenations_is_refused(self, schema):
        @step_program
        def doubling(model):
            x = model.decoder_blocks[0].output
            for _ in range(30):
                x = torch.cat([x, x], dim=-1)
            save("x", x)

        with pytest.raises(VerificationError, match="bounded_work"):
            verify_program(trace_program(doubling, schema), schema)


class _FloatSAE(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.W_enc = torch.nn.Parameter(torch.randn(D, 16))
        self.W_dec = torch.nn.Parameter(torch.randn(16, D))

    def forward(self, x):
        x = x.float()
        return torch.relu(x @ self.W_enc) @ self.W_dec


class TestDtypes:
    def test_float32_modules_and_vectors_run_on_a_bfloat16_model(self):
        torch.manual_seed(0)
        model = NNsight(_Toy().to(torch.bfloat16))

        @prefill_program
        def mixed(
            model,
            sae: ModuleHandle["tokenwise"],
            probe: ModuleHandle["tokenwise"],
            vec: Tensor[("d_model",), "float32"],
        ):
            h = model.decoder_blocks[0].output
            save("h", h)
            save("sae", sae(h))
            save("probe", probe(h))
            save("lens", model.output_projection(model.final_norm(h + vec))[-1])

        sae, probe, vec = _FloatSAE(), torch.nn.Linear(D, 3), torch.randn(D)
        out = model.run_program(mixed, {"input_ids": IDS[0]}, sae=sae, probe=probe, vec=vec)
        h, m = out.saves["h"][0], model._module
        assert h.dtype == torch.bfloat16
        with torch.no_grad():
            torch.testing.assert_close(out.saves["sae"][0], sae(h))
            torch.testing.assert_close(out.saves["probe"][0], torch.nn.functional.linear(h, probe.weight.bfloat16(), probe.bias.bfloat16()))
            expected = m.output_projection(m.final_norm((h.float() + vec).bfloat16()))[-1]
        torch.testing.assert_close(out.saves["lens"][0], expected)


class _Classifier(torch.nn.Module):
    def __init__(self, classes: int = 3) -> None:
        super().__init__()
        self.token_table = torch.nn.Embedding(V, D)
        self.encoder_layers = torch.nn.ModuleList([_Block()])
        self.head = torch.nn.Linear(D, classes)

    def forward(self, input_ids, attention_mask=None):
        x = self.token_table(input_ids)
        for layer in self.encoder_layers:
            x = layer(x)
        return self.head(x.mean(1))


class _Encoder(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.config = types.SimpleNamespace(d_model=D, num_layers=1, vocab_size=V)
        self.token_table = torch.nn.Embedding(V, D)
        self.encoder_layers = torch.nn.ModuleList([_Block()])

    def forward(self, input_ids, attention_mask=None):
        from transformers.modeling_outputs import BaseModelOutput

        x = self.token_table(input_ids)
        for layer in self.encoder_layers:
            x = layer(x)
        return BaseModelOutput(last_hidden_state=x)


class TestModelShapes:
    def test_a_sequence_classifier_serves_its_class_logits(self):
        torch.manual_seed(0)
        model = NNsight(_Classifier())

        @step_program
        def classify(model):
            save("logits", model.logits)

        out = model.run_program(classify, {"input_ids": IDS, "attention_mask": torch.ones_like(IDS)})
        with torch.no_grad():
            expected = model._module(IDS)
        for index, request in enumerate(out):
            torch.testing.assert_close(request.saves["logits"][0], expected[index])
            assert request.tokens == [int(expected[index].argmax())]

    def test_an_encoder_without_logits_runs_a_program_that_leaves_them_alone(self):
        torch.manual_seed(0)
        model = NNsight(_Encoder())

        @step_program
        def read(model):
            save("h", model.encoder_layers[0].output)

        out = model.run_program(read, {"input_ids": IDS[0]})
        with torch.no_grad():
            expected = model._module.encoder_layers[0](model._module.token_table(IDS[0]))
        torch.testing.assert_close(out.saves["h"][0], expected)
        assert out.tokens == []
        assert model.schema().dims["d_model"] == D and model.schema().dims["num_layers"] == 1

    def test_schema_probes_through_accelerate_hooks(self):
        from accelerate.hooks import AlignDevicesHook, add_hook_to_module

        torch.manual_seed(0)
        model = NNsight(_Toy())
        hooks = [AlignDevicesHook(execution_device="cpu") for _ in model._module.decoder_blocks]
        for block, hook in zip(model._module.decoder_blocks, hooks):
            add_hook_to_module(block, hook)
        assert build_schema(model).site_shapes["decoder_blocks.0.output"] == (D,)
        assert [block._hf_hook for block in model._module.decoder_blocks] == hooks
        out = model.run_program(_lens, {"input_ids": IDS[0]})
        with torch.no_grad():
            m = model._module
            torch.testing.assert_close(out.saves["lens"][0], m.output_projection(m.final_norm(_hidden(model, IDS[:1], 0)))[0, -1])


@step_program
def _token_bias(model, bias: TokenTensor[("d_model",), "float32"]):
    h = model.decoder_blocks[0].output
    model.decoder_blocks[0].output = h + bias
    save("h", h)


class TestBindingValues:
    def test_a_token_tensor_read_in_decode_is_refused(self, schema):
        with pytest.raises(VerificationError, match="TokenTensor `bias` is read in the decode phase"):
            verify_program(trace_program(_token_bias, schema), schema)

    def test_an_unread_token_tensor_does_not_block_decode(self, toy):
        @step_program
        def unread(model, bias: TokenTensor[("d_model",), "float32"]):
            save("h", model.decoder_blocks[0].output[-1])

        out = toy.run_program(unread, {"input_ids": IDS[0]}, bias=torch.zeros(4, D), max_new_tokens=2)
        assert len(out.saves["h"]) == 3

    def test_a_token_tensor_needs_one_row_per_unpadded_prompt_token(self, toy):
        @prefill_program
        def biased(model, bias: TokenTensor[("d_model",), "float32"]):
            h = model.decoder_blocks[0].output
            model.decoder_blocks[0].output = h + bias

        inputs = {"input_ids": IDS, "attention_mask": MASK}
        toy.run_program(biased, inputs, bindings=[{"bias": torch.ones(4, D)}, {"bias": torch.ones(2, D)}])
        with pytest.raises(ValueError, match="request 1 needs one row per prompt token \\(2\\)"):
            toy.run_program(biased, inputs, bindings=[{"bias": torch.ones(4, D)}, {"bias": torch.ones(4, D)}])

    def test_a_scalar_that_is_not_finite_is_refused(self, toy):
        @step_program
        def scaled(model, alpha: Scalar["float32"]):
            h = model.decoder_blocks[0].output
            model.decoder_blocks[0].output = h * alpha

        with pytest.raises(ValueError, match="not finite"):
            toy.run_program(scaled, {"input_ids": IDS[0]}, alpha=float("nan"))

    def test_a_bound_naming_an_unsized_dim_is_refused(self, toy):
        @step_program
        def expert(model, index: Scalar["int64", 0, "num_experts"]):
            save("i", index)

        with pytest.raises(ValueError, match="num_experts"):
            toy.run_program(expert, {"input_ids": IDS[0]}, index=1)

    def test_requests_uploading_different_modules_to_one_name_are_refused(self, toy):
        ir = trace_program(_apply, toy.schema())
        first = trace_uploaded_module(torch.nn.Linear(D, 3), name="probe", mode="tokenwise")
        second = trace_uploaded_module(torch.nn.Linear(D, 3), name="probe", mode="tokenwise")
        same = encode_payload(ir=ir, inputs=[[1, 2], [3]], bindings=[{"probe": first}, {"probe": first}])
        assert set(decode_payload(same).uploaded) == {"probe"}
        blob = encode_payload(ir=ir, inputs=[[1, 2], [3]], bindings=[{"probe": first}, {"probe": second}])
        with pytest.raises(ValueError, match="different modules"):
            decode_payload(blob)
        mixed = encode_payload(ir=ir, inputs=[[1, 2], [3]], bindings=[{"probe": "final_norm"}, {"probe": first}])
        with pytest.raises(ValueError, match="both to an uploaded module"):
            decode_payload(mixed)

    def test_a_binding_given_as_a_value_and_an_upload_is_refused(self, toy):
        ir = trace_program(_apply, toy.schema())
        upload = trace_uploaded_module(torch.nn.Linear(D, 3), name="probe", mode="tokenwise")
        with pytest.raises(ValueError, match="both as a value"):
            validate_request_bindings(ir, {"probe": "final_norm"}, schema=toy.schema(), uploaded_modules={"probe": upload})


class _Counted(_Block):
    def __init__(self, calls: list) -> None:
        super().__init__()
        self.calls = calls

    def forward(self, x):
        if x.device.type != "meta":  # the schema's shape probe runs every module on meta tensors
            self.calls.append(x.shape)
        return super().forward(x)


class TestSkip:
    def test_skipping_a_block_does_not_run_it(self):
        torch.manual_seed(0)
        calls: list = []
        module = _Toy()
        module.decoder_blocks[1] = _Counted(calls)
        model = NNsight(module)

        @step_program
        def bypass(model):
            model.decoder_blocks[1].skip(model.decoder_blocks[0].output)
            save("logits", model.logits)

        out = model.run_program(bypass, {"input_ids": IDS, "attention_mask": MASK})
        assert calls == []
        with torch.no_grad():
            for request, ids in zip(out, (IDS[:1], IDS[1:, 2:])):
                expected = module.output_projection(module.final_norm(_hidden(model, ids, 0)))[0, -1]
                torch.testing.assert_close(request.saves["logits"][0], expected)


class TestBackwardEdges:
    def test_a_frozen_model_differentiates_its_logits(self, toy):
        for parameter in toy._module.parameters():
            parameter.requires_grad_(False)

        @program
        class LogitGrad:
            @prefill
            def forward(self, model):
                logits = model.logits
                keep_for_backward("logits", logits)
                backward_root("root", logits[3])

            @backward(mode="standard_dx")
            def grad(self, grads):
                save("g", grads["logits"])

        out = toy.run_program(LogitGrad, {"input_ids": IDS[0]})
        torch.testing.assert_close(out.saves["g"][0], torch.nn.functional.one_hot(torch.tensor(3), V).float())

    def test_gradients_kept_at_one_site_are_read_latest_first(self, toy, schema):
        def kept_twice(order):
            @program
            class Twice:
                sae: ModuleHandle["tokenwise"]

                @prefill
                def forward(self, model):
                    h = model.decoder_blocks[0].output
                    keep_for_backward("h", h)
                    encoded = self.sae(h)
                    keep_for_backward("s", encoded)
                    backward_root("root", encoded[-1].sum())

                @backward(mode="standard_dx")
                def grad(self, grads):
                    for name in order:
                        save(name, grads[name])

            return Twice

        with pytest.raises(VerificationError, match="site_order") as caught:
            verify_program(trace_program(kept_twice(("h", "s")), schema), schema)
        assert isinstance(caught.value.__cause__, VerificationError)
        sae = _ReLUSAE()
        out = toy.run_program(kept_twice(("s", "h")), {"input_ids": IDS[0]}, sae=sae)
        h = _hidden(toy, IDS[:1], 0)[0].detach().requires_grad_(True)
        (expected,) = torch.autograd.grad(sae(h)[-1].sum(), h)
        torch.testing.assert_close(out.saves["h"][0], expected)

    def test_a_kept_value_the_root_does_not_reach_gets_a_zero_gradient(self, toy):
        @program
        class Unreached:
            @prefill
            def forward(self, model):
                h = model.decoder_blocks[0].output
                keep_for_backward("early", h)
                keep_for_backward("late", model.decoder_blocks[1].output)
                backward_root("root", h[-1].sum())

            @backward(mode="standard_dx")
            def grad(self, grads):
                save("late", grads["late"])
                save("early", grads["early"])

        out = toy.run_program(Unreached, {"input_ids": IDS[0]})
        assert torch.count_nonzero(out.saves["late"][0]) == 0
        expected = torch.zeros(IDS.shape[1], D)
        expected[-1] = 1
        torch.testing.assert_close(out.saves["early"][0], expected)

    def test_the_backward_phase_refuses_a_forward_site(self, schema):
        @program
        class Grad:
            @prefill
            def forward(self, model):
                keep_for_backward("h", model.decoder_blocks[0].output)
                backward_root("root", model.logits[2])

            @backward(mode="standard_dx")
            def grad(self, grads):
                save("g", grads["h"])

        ir = trace_program(Grad, schema)
        site = next(node for node in ir.prefill.nodes if node.op == "read_site")
        for op in ("read_site", "write_site"):
            inputs = (1,) if op == "write_site" else ()
            nodes = (*ir.backward.nodes, msgspec.structs.replace(site, id=len(ir.backward.nodes), op=op, inputs=inputs))
            bad = msgspec.structs.replace(ir, backward=msgspec.structs.replace(ir.backward, nodes=nodes))
            with pytest.raises(VerificationError, match=rf"state_backward_safety.*`{op}` inside the backward phase"):
                verify_program(bad, schema)

    def test_one_value_kept_under_two_names_is_read_in_keep_order(self, toy, schema):
        def kept_twice(order):
            @program
            class Twice:
                @prefill
                def forward(self, model):
                    h = model.decoder_blocks[0].output
                    keep_for_backward("first", h)
                    keep_for_backward("second", h)
                    backward_root("root", model.logits[1])

                @backward(mode="standard_dx")
                def grad(self, grads):
                    save(order[0], grads[order[0]])
                    grads[order[0]] = grads[order[0]] * 2.0
                    save(order[1], grads[order[1]])

            return Twice

        with pytest.raises(VerificationError, match="site_order"):
            verify_program(trace_program(kept_twice(("second", "first")), schema), schema)
        out = toy.run_program(kept_twice(("first", "second")), {"input_ids": IDS[0]})
        torch.testing.assert_close(out.saves["second"][0], out.saves["first"][0] * 2.0)

    def test_a_decode_root_backward_reads_only_what_decode_kept(self, schema):
        @program
        class Split:
            @prefill
            def forward(self, model):
                keep_for_backward("h", model.decoder_blocks[0].output)

            @decode
            def step(self, model):
                keep_for_backward("late", model.decoder_blocks[1].output)
                backward_root("root", model.logits[1])

            @backward(mode="standard_dx")
            def grad(self, grads):
                save("h", grads["h"])

        with pytest.raises(VerificationError, match="`h` was not kept.*phase backward"):
            verify_program(trace_program(Split, schema), schema)


class TestWire:
    def test_a_logits_write_of_the_wrong_width_is_refused(self, toy):
        @step_program
        def narrow(model):
            model.logits = model.logits[:3]

        ir = trace_program(narrow, toy.schema())
        with pytest.raises(VerificationError, match="shape"):
            verify_program(ir, toy.schema())
        with pytest.raises(RuntimeError, match="to model.logits"):
            run_hf_program(toy, ir, {"input_ids": IDS[0]})

    @pytest.mark.parametrize(
        "inputs, reason",
        [
            (WireInputs(kind="ids", ids=[[]]), "at least one token id"),
            (WireInputs(kind="text", texts=[]), "at least one prompt"),
            (WireInputs(kind="tensors", tensors={"input_ids": encode_tensor(torch.tensor([1, 2], dtype=torch.int16))}), "int32 or int64"),
        ],
        ids=["empty-ids", "no-texts", "int16-ids"],
    )
    def test_malformed_inputs_are_refused(self, schema, inputs, reason):
        payload = ProgramPayload(ir_bytes=encode_ir(trace_program(_lens, schema)), inputs=inputs, bindings=[{}])
        with pytest.raises(ValueError, match=reason):
            decode_payload(PROGRAM_PAYLOAD_MAGIC + msgspec.msgpack.encode(payload))

    def test_the_verified_hash_cache_stays_bounded(self, toy):
        cache = {("program", str(index)): True for index in range(4096)}
        ir = trace_program(_lens, toy.schema())
        execute_program_payload(toy, encode_payload(ir=ir, inputs={"input_ids": IDS[0]}), schema_cache=cache)
        key = (id(toy.schema()), "program", hashlib.sha256(encode_ir(ir)).hexdigest())
        assert len(cache) == 4096 + 1 and cache["schema"] is toy.schema()  # the hashes and the schema
        assert key in cache and ("program", "0") not in cache

    def test_a_cast_model_verifies_a_cached_program_again(self, toy, monkeypatch):
        cache: dict = {}
        payload = encode_payload(ir=trace_program(_lens, toy.schema()), inputs={"input_ids": IDS[0]})
        execute_program_payload(toy, payload, schema_cache=cache)
        verified = []
        monkeypatch.setattr(hf_executor, "verify_program", lambda ir, schema: verified.append(schema.activation_dtype))
        execute_program_payload(toy, payload, schema_cache=cache)
        toy._module.to(torch.float64)
        execute_program_payload(toy, payload, schema_cache=cache)
        assert verified == ["float64"]

    def test_a_compressed_frame_past_the_cap_is_refused(self, monkeypatch):
        zstandard = pytest.importorskip("zstandard")
        monkeypatch.setattr(codec, "MAX_PAYLOAD_BYTES", 1000)
        with pytest.raises(ValueError, match="over the limit"):
            codec.decompress(zstandard.ZstdCompressor().compress(b"\0" * 5000))

    def test_remote_backend_decodes_a_program_result_through_its_decoder(self):
        zstandard = pytest.importorskip("zstandard")
        backend = RemoteBackend()
        backend.compress = True
        backend.result_decoder = make_result_decoder(True)
        frame = encode_result_frame([ProgramOutput(saves={"h": [torch.arange(3.0)]}, exports={})])
        out = backend.finalize(zstandard.ZstdCompressor().compress(frame))
        assert torch.equal(out[0].saves["h"][0], torch.arange(3.0))
        with pytest.raises(ValueError, match="magic"):
            backend.finalize(zstandard.ZstdCompressor().compress(pickle.dumps({"h": 1})))
        assert "...program" not in (SRC / "intervention" / "backends" / "remote.py").read_text()


class TestConcurrency:
    def test_concurrent_runs_and_schema_builds_leave_forwards_intact(self, toy):
        before = {path: module.__dict__.get("forward") for path, module in toy._module.named_modules()}
        errors: list = []

        def work() -> None:
            try:
                for _ in range(5):
                    build_schema(toy)
                    toy.run_program(_lens, {"input_ids": IDS[0]})
            except Exception as error:  # noqa: BLE001 -- collected and asserted on below
                errors.append(error)

        threads = [threading.Thread(target=work) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert errors == []
        assert {path: module.__dict__.get("forward") for path, module in toy._module.named_modules()} == before

    def test_an_interrupted_run_leaves_the_interleaver_usable(self, toy):
        interleaver = toy.interleaver
        with pytest.raises(SystemExit):
            with hf_executor._handing_off(interleaver, lambda location, value: value):
                raise SystemExit  # what a server's kill_thread raises into a job's thread
        assert "handle" not in interleaver.__dict__ and not interleaver.interleaving and not interleaver.busy
        # A kill that lands inside the restore itself: the server's cleanup cancels.
        interleaver.handle, interleaver.interleaving, interleaver.busy = (lambda location, value: value), True, True
        interleaver.cancel()
        assert "handle" not in interleaver.__dict__ and not interleaver.interleaving and not interleaver.busy
        with toy.trace(IDS[:1]):
            h = toy.decoder_blocks[0].output.save()
        torch.testing.assert_close(h, _hidden(toy, IDS[:1], 0))

    def test_a_standard_dx_backward_runs_on_one_thread(self, toy, monkeypatch):
        seen = []
        drain = hf_executor._drain
        monkeypatch.setattr(hf_executor, "_drain", lambda *args: (seen.append(torch._C._is_multithreading_enabled()), drain(*args)))

        @program
        class Grad:
            @prefill
            def forward(self, model):
                keep_for_backward("h", model.decoder_blocks[0].output)
                backward_root("root", model.logits[2])

            @backward(mode="standard_dx")
            def grad(self, grads):
                save("g", grads["h"])

        toy.run_program(Grad, {"input_ids": IDS[0]})
        assert False in seen  # the hook's drain ran inside the single-threaded backward


class TestStyle:
    def test_trace_fallback_keeps_its_old_name(self):
        assert TraceFallback is TraceFallbackError

    def test_a_trace_fallback_names_its_rule_and_line(self, schema):
        @step_program
        def branchy(model):
            if model.decoder_blocks[0].output.sum() > 0:
                save("x", model.logits)

        with pytest.raises(TraceFallbackError, match=r"\[data_dependent_control_flow\] line [1-9]\d*: "):
            trace_program(branchy, schema)

    def test_no_shortcut_markers_in_the_program_package(self):
        found = subprocess.run(["grep", "-rn", "ponytail", str(SRC / "program")], capture_output=True, text=True)
        assert found.stdout == ""

    def test_tracing_objects_have_readable_reprs(self, schema):
        seen: list[str] = []

        @program
        class Shown:
            probe: ModuleHandle["tokenwise"]

            @prefill
            def body(self, model, ctx, state):
                h = model.decoder_blocks[0].output
                seen.extend(repr(item) for item in (model.decoder_blocks[0], self.probe, ctx, state, h._tracer))
                save("h", h)

        ir = trace_program(Shown, schema)
        seen.append(repr(_PhaseChecker(ir=ir, phase="prefill", graph=ir.prefill, schema=schema, kept={})))
        seen.append(repr(linearized_mode()))
        assert len(seen) == 7 and not any(" object at 0x" in text for text in seen)

    def test_schema_is_rebuilt_after_a_cast(self, toy):
        assert toy.schema().activation_dtype == "float32"
        toy._module.to(torch.float64)
        assert toy.schema().activation_dtype == "float64"

    def test_no_forward_hooks_in_the_package(self):
        found = subprocess.run(["grep", "-rn", "register_forward", str(SRC)], capture_output=True, text=True)
        assert found.stdout == ""

    def test_program_package_init_is_empty(self):
        assert (SRC / "program" / "__init__.py").stat().st_size == 0

    def test_schema_derives_names_from_the_module_tree(self, toy):
        schema = toy.schema()
        assert "decoder_blocks.1.mix" in schema.tokenwise_modules and "output_projection" in schema.tokenwise_modules
        assert "decoder_blocks.1" not in schema.tokenwise_modules
        assert schema.dims == {"d_model": D, "hidden_size": D, "vocab_size": V, "V": V, "num_layers": 2}

    def test_tensor_to_allows_dtype_and_refuses_device(self, toy):
        @step_program
        def cast_dtype(model):
            save("h", model.decoder_blocks[0].output.to(torch.float32))

        out = toy.run_program(cast_dtype, torch.tensor([1, 2]))
        assert out.saves["h"][0].dtype == torch.float32

        @step_program
        def move_device(model):
            save("h", model.decoder_blocks[0].output.to("cpu"))

        with pytest.raises(TraceFallbackError, match="dtype only"):
            toy.run_program(move_device, torch.tensor([[1, 2]]))

        import msgspec
        from nnsight.program.ir import IRNode, PhaseGraph, compute_ir_hash

        ir = trace_program(cast_dtype, toy.schema())
        tampered_nodes = [
            IRNode(
                id=n.id,
                op=n.op,
                inputs=n.inputs,
                kind=n.kind,
                attrs={**n.attrs, "args": [{"$in": 0}, "cpu"]} if n.op == "call_torch" else n.attrs,
            )
            for n in ir.decode.nodes
        ]
        bad = msgspec.structs.replace(ir, decode=PhaseGraph(nodes=tuple(tampered_nodes)))
        bad = msgspec.structs.replace(bad, ir_hash=compute_ir_hash(bad))
        with pytest.raises(VerificationError, match="dtype only"):
            verify_program(bad, toy.schema())
