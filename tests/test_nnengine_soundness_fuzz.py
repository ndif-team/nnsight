"""Property-based differential fuzzing of NNEngine's 3 soundness theorems.

Generates random valid ProgramIR graphs (covering pointwise ops, feature-dim
ops, streaming segment reductions, positions/prompt_len expressions, gated
last-prompt writes, conditional saves, and per-request bindings) and tests:

1. Theorem 1 (Non-Interference / Request Isolation):
   split_i(P_batch(x_1..x_B)) == P_single(x_i) for every request i.
2. Theorem 2 (Chunked-Prefill Equivalence):
   Whenever contract.prefill_factorizability in {STATELESS, STREAMING},
   P_chunked(C_1..C_m) == P_whole(x) across random chunk sizes.
3. Theorem 3 (Prefix-Cache Soundness):
   Whenever contract.prefill_kv_effect == PURE_WRITE,
   two prompts p || s_1 and p || s_2 sharing prefix p produce identical
   activations on positions 0..|p|-1 at every layer.
"""

from __future__ import annotations

import random

import msgspec
import pytest
import torch
import torch.nn as nn

from nnsight.nnengine import (
    BindingSpec,
    Factorizability,
    IRNode,
    KVEffect,
    ModelSchema,
    PhaseGraph,
    ProgramIR,
    StateSpec,
    ValueKind,
    compute_ir_hash,
    derive_contract,
    run_program_on_model,
    verify_program,
)

WIDTH = 8
VOCAB = 16
LAYERS = 3


class _CausalBlock(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.proj = nn.Linear(width, width, bias=False)
        self.mlp = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))

    def forward(self, x: torch.Tensor, req_ids: tuple[str, ...], spans: tuple[tuple[int, int], ...], layer_kv: dict) -> torch.Tensor:
        outs: list[torch.Tensor] = []
        for rid, (start, end) in zip(req_ids, spans, strict=True):
            seg = x[start:end]
            length = end - start
            q, k, v = self.qkv(seg).chunk(3, dim=-1)
            prev = layer_kv.get(rid)
            if prev is not None:
                k_all = torch.cat([prev[0], k], dim=0)
                v_all = torch.cat([prev[1], v], dim=0)
            else:
                k_all, v_all = k, v
            layer_kv[rid] = (k_all, v_all)
            past = k_all.shape[0] - length
            scores = (q @ k_all.T) / (WIDTH ** 0.5)
            mask = torch.triu(torch.ones(length, k_all.shape[0], dtype=torch.bool, device=x.device), diagonal=past + 1)
            scores = scores.masked_fill(mask, float("-inf"))
            attn = torch.softmax(scores, dim=-1) @ v_all
            h = seg + self.proj(attn)
            outs.append(h + self.mlp(h))
        return torch.cat(outs, dim=0)


class _CausalLM(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.embed = nn.Embedding(VOCAB, WIDTH)
        self.layers = nn.ModuleList([_CausalBlock(WIDTH) for _ in range(LAYERS)])
        self.norm = nn.LayerNorm(WIDTH)
        self.lm_head = nn.Linear(WIDTH, VOCAB, bias=False)
        self.double()

    def forward(self, input_ids: torch.Tensor, layout, kv: dict) -> torch.Tensor:
        h = self.embed(input_ids)
        for idx, layer in enumerate(self.layers):
            h = layer(h, layout.req_ids, layout.spans, kv.setdefault(idx, {}))
        h = self.norm(h)
        return self.lm_head(h)


SCHEMA = ModelSchema(
    layer_order=tuple(f"layers.{i}" for i in range(LAYERS)) + ("norm", "lm_head"),
    tokenwise_modules=frozenset({"norm", "lm_head"}),
    dims={"d": WIDTH, "vocab": VOCAB},
    site_shapes={
        "layers.*.output": ("d",),
        "norm.output": ("d",),
        "lm_head.output": ("vocab",),
    },
    activation_dtype="float64",
)


def _site(path: str, port: str = "output") -> dict:
    return {"module_path": path, "port": port, "kernel_site": None, "kernel_slice": {}}


def _random_program(rng: random.Random, seed: int) -> ProgramIR:
    nodes: list[IRNode] = []

    def emit(op: str, inputs: tuple[int, ...], attrs: dict, kind: ValueKind) -> int:
        nid = len(nodes)
        nodes.append(IRNode(id=nid, op=op, inputs=inputs, attrs=attrs, out_kind=kind, source_line=nid + 1))
        return nid

    bindings = (
        BindingSpec(name="vec", kind="tensor", dtype="float64", shape=("d",)),
        BindingSpec(name="scale", kind="scalar", dtype="float64"),
    )
    vec_id = emit("binding", (), {"name": "vec"}, ValueKind.REQUESTS)
    scale_id = emit("binding", (), {"name": "scale"}, ValueKind.REQUESTS)

    tok_vals: list[int] = []
    req_vals: list[int] = [vec_id]
    late_req_vals: list[int] = []

    # Optional positions / prompt_len flags
    pos_id = emit("ctx_flag", (), {"flag": "positions"}, ValueKind.TOKENS)
    plen_id = emit("ctx_flag", (), {"flag": "prompt_len"}, ValueKind.REQUESTS)
    one_sub = emit("call_torch", (plen_id,), {"fn": "torch.sub", "args": [{"$in": 0}, 1], "kwargs": {}}, ValueKind.REQUESTS)
    is_last = emit("call_torch", (pos_id, one_sub), {"fn": "torch.eq", "args": [{"$in": 0}, {"$in": 1}], "kwargs": {}}, ValueKind.TOKENS)

    for layer in range(LAYERS):
        if rng.random() < 0.25 and layer > 0:
            continue
        h = emit("read_site", (), {"site": _site(f"layers.{layer}")}, ValueKind.TOKENS)
        tok_vals.append(h)

        # Random row-wise transforms on h
        cur = h
        for _ in range(rng.randint(1, 3)):
            choice = rng.choice(["add_vec", "mul_scale", "norm_scale", "pos_mask", "silu"])
            if choice == "add_vec":
                cur = emit("call_torch", (cur, vec_id), {"fn": "torch.add", "args": [{"$in": 0}, {"$in": 1}], "kwargs": {}}, ValueKind.TOKENS)
            elif choice == "mul_scale":
                cur = emit("call_torch", (cur, scale_id), {"fn": "torch.mul", "args": [{"$in": 0}, {"$in": 1}], "kwargs": {}}, ValueKind.TOKENS)
            elif choice == "norm_scale":
                nrm = emit("call_torch", (cur,), {"fn": "torch.norm", "args": [{"$in": 0}], "kwargs": {"dim": -1, "keepdim": True}}, ValueKind.TOKENS)
                cur = emit("call_torch", (cur, nrm), {"fn": "torch.add", "args": [{"$in": 0}, {"$in": 1}], "kwargs": {}}, ValueKind.TOKENS)
            elif choice == "pos_mask":
                k = rng.randint(0, 3)
                cond = emit("call_torch", (pos_id,), {"fn": "torch.eq", "args": [{"$in": 0}, k], "kwargs": {}}, ValueKind.TOKENS)
                alt = emit("call_torch", (cur, vec_id), {"fn": "torch.add", "args": [{"$in": 0}, {"$in": 1}], "kwargs": {}}, ValueKind.TOKENS)
                cur = emit("call_torch", (cond, alt, cur), {"fn": "torch.where", "args": [{"$in": 0}, {"$in": 1}, {"$in": 2}], "kwargs": {}}, ValueKind.TOKENS)
            else:
                cur = emit("call_torch", (cur,), {"fn": "torch.nn.functional.silu", "args": [{"$in": 0}], "kwargs": {}}, ValueKind.TOKENS)
            tok_vals.append(cur)

        # Optional streaming segment reduction
        if rng.random() < 0.5:
            red = rng.choice(["sum", "mean", "var", "std", "amax", "amin"])
            r = emit("segment_reduce", (cur,), {"reduce": red, "dim": 0}, ValueKind.REQUESTS)
            late_req_vals.append(r)
            if rng.random() < 0.5:
                r = emit("call_module", (r,), {"module": "norm"}, ValueKind.REQUESTS)
                late_req_vals.append(r)
            emit("save", (r,), {"name": f"red_{layer}"}, ValueKind.REQUESTS)

        # Optional write back to site (either PURE_WRITE, prompt_len OPAQUE_WRITE, or gated last-prompt late write)
        write_mode = rng.choice(["none", "pure", "prompt_len_opaque", "gated_late"])
        if write_mode == "pure":
            emit("write_site", (cur,), {"site": _site(f"layers.{layer}")}, ValueKind.TOKENS)
        elif write_mode == "prompt_len_opaque":
            cond = emit("call_torch", (pos_id, one_sub), {"fn": "torch.eq", "args": [{"$in": 0}, {"$in": 1}], "kwargs": {}}, ValueKind.TOKENS)
            gated = emit("call_torch", (cond, cur, h), {"fn": "torch.where", "args": [{"$in": 0}, {"$in": 1}, {"$in": 2}], "kwargs": {}}, ValueKind.TOKENS)
            emit("write_site", (gated,), {"site": _site(f"layers.{layer}")}, ValueKind.TOKENS)
        elif write_mode == "gated_late" and late_req_vals:
            late = rng.choice(late_req_vals)
            shifted = emit("call_torch", (cur, late), {"fn": "torch.add", "args": [{"$in": 0}, {"$in": 1}], "kwargs": {}}, ValueKind.TOKENS)
            gated = emit("call_torch", (is_last, shifted, h), {"fn": "torch.where", "args": [{"$in": 0}, {"$in": 1}, {"$in": 2}], "kwargs": {}}, ValueKind.TOKENS)
            emit("write_site", (gated,), {"site": _site(f"layers.{layer}")}, ValueKind.TOKENS)

        # Optional predicated token save
        if rng.random() < 0.4:
            k = rng.randint(0, 2)
            mask = emit("call_torch", (pos_id,), {"fn": "torch.ge", "args": [{"$in": 0}, k], "kwargs": {}}, ValueKind.TOKENS)
            emit("save", (cur, mask), {"name": f"tok_{layer}"}, ValueKind.TOKENS)

    # Always save final logits so every program has an observable output
    lgt = emit("read_site", (), {"site": _site("", port="logits")}, ValueKind.REQUESTS)
    emit("save", (lgt,), {"name": "logits"}, ValueKind.REQUESTS)

    ir = ProgramIR(
        name=f"fuzz_{seed}",
        bindings=bindings,
        states=(),
        prefill=PhaseGraph(nodes=tuple(nodes)),
    )
    return msgspec.structs.replace(ir, ir_hash=compute_ir_hash(ir))


@pytest.fixture(scope="module")
def model() -> _CausalLM:
    return _CausalLM()


def test_differential_fuzz_all_three_soundness_theorems(model: _CausalLM):
    """Mechanically test Theorems 1, 2, and 3 across 120 randomly generated ProgramIRs."""
    checked_isolation = 0
    checked_chunked = 0
    checked_prefix = 0

    for seed in range(120):
        rng = random.Random(1000 + seed)
        ir = _random_program(rng, seed)
        vr = verify_program(ir, schema=SCHEMA)
        assert vr.ok, f"seed {seed} failed verification unexpectedly: {vr}"
        contract = derive_contract(ir, schema=SCHEMA)

        # Generate 3 random prompts of distinct lengths + distinct per-request bindings
        gen = torch.Generator().manual_seed(5000 + seed)
        req_ids = ["r0", "r1", "r2"]
        prompts = {
            rid: torch.randint(0, VOCAB, (rng.randint(3, 7),), generator=gen, dtype=torch.long)
            for rid in req_ids
        }
        bindings = {
            rid: {"vec": torch.randn(WIDTH, generator=gen, dtype=torch.float64) * 0.2, "scale": float(rng.uniform(0.5, 1.5))}
            for rid in req_ids
        }

        # Theorem 1: Batched == Single-Request (Non-Interference)
        batched = run_program_on_model(model, ir, prompts=prompts, bindings=bindings, max_new_tokens=1)
        for rid in req_ids:
            single = run_program_on_model(model, ir, prompts={rid: prompts[rid]}, bindings={rid: bindings[rid]}, max_new_tokens=1)[rid]
            assert batched[rid].tokens == single.tokens, f"seed {seed} req {rid}: token mismatch"
            assert set(batched[rid].saves) == set(single.saves)
            for name in single.saves:
                for a, b in zip(batched[rid].saves[name], single.saves[name], strict=True):
                    torch.testing.assert_close(a, b, rtol=1e-9, atol=1e-9)
        checked_isolation += 1

        # Theorem 2: Chunked Prefill == Whole Prompt for STATELESS / STREAMING
        if contract.prefill_factorizability in (Factorizability.STATELESS, Factorizability.STREAMING):
            chunk_size = rng.choice([1, 2, 3])
            chunked = run_program_on_model(
                model, ir, prompts=prompts, bindings=bindings, max_new_tokens=1, chunk_size=chunk_size
            )
            for rid in req_ids:
                assert chunked[rid].tokens == batched[rid].tokens, f"seed {seed} req {rid}: chunked token mismatch"
                assert set(chunked[rid].saves) == set(batched[rid].saves)
                for name in batched[rid].saves:
                    for a, b in zip(chunked[rid].saves[name], batched[rid].saves[name], strict=True):
                        torch.testing.assert_close(a, b, rtol=1e-9, atol=1e-9)
            checked_chunked += 1

        # Theorem 3: Prefix-Cache Soundness for PURE_WRITE / READ_ONLY
        if contract.prefill_kv_effect in (KVEffect.READ_ONLY, KVEffect.PURE_WRITE):
            prefix = torch.randint(0, VOCAB, (4,), generator=gen, dtype=torch.long)
            p1 = torch.cat([prefix, torch.randint(0, VOCAB, (2,), generator=gen, dtype=torch.long)])
            p2 = torch.cat([prefix, torch.randint(0, VOCAB, (4,), generator=gen, dtype=torch.long)])
            shared_binding = bindings["r0"]

            # Capture post-edit activations at every layer for p1 and p2
            captured: list[dict[int, torch.Tensor]] = [{}, {}]
            for run_idx, p in enumerate((p1, p2)):
                handles = [
                    model.layers[l].register_forward_hook(
                        lambda _m, _i, out, l=l, r=run_idx: captured[r].__setitem__(l, out[: len(prefix)].detach().clone())
                    )
                    for l in range(LAYERS)
                ]
                try:
                    run_program_on_model(model, ir, prompts={"p": p}, bindings={"p": shared_binding}, max_new_tokens=0)
                finally:
                    for handle in handles:
                        handle.remove()
            for l in range(LAYERS):
                assert captured[0][l].shape == (len(prefix), WIDTH)
                torch.testing.assert_close(captured[0][l], captured[1][l], rtol=1e-9, atol=1e-9)
            checked_prefix += 1

    assert checked_isolation == 120
    assert checked_chunked >= 100
    assert checked_prefix >= 20
