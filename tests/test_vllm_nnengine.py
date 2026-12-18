"""The vLLM bridge for nnengine programs, on the CPU, with no vLLM.

`FlatEngine` stands in for vLLM's V2 runner: it schedules requests under a
token budget (so prompts split into chunks and decodes share steps with
prefills), lays each step out as one ``[T, d]`` slab, fills an ``InputBatch``
with the fields the bridge reads, and calls the bridge where the runner does.
The model is token-wise (no attention), so a request's values must not
depend on what it was batched with or how its prompt was chunked.
"""

from __future__ import annotations

import asyncio
import types
from collections import OrderedDict

import msgspec
import numpy as np
import pytest
import torch
from torch import nn
from transformers import PretrainedConfig

from nnsight import NNsight
from nnsight.modeling.vllm import VLLM
from nnsight.modeling.vllm.nnengine import (
    PROGRAM_KEY,
    REGISTRATIONS_KEY,
    NNEngineRunnerBridge,
    _Binding,
    _Payload,
    _unpack_binding,
    build_model_schema,
    checkpoint_salt_of,
    compile_for,
    prepare_program_request,
)
from nnsight.nnengine import (
    Factorizability,
    KVEffect,
    ModuleHandle,
    Scalar,
    State,
    Tensor,
    TokenTensor,
    decode,
    decode_ir,
    prefill,
    prefill_program,
    program,
    save,
    step,
    step_program,
    stop_if,
)
from nnsight.nnengine.executor import _joined, _ModuleCall

VOCAB, WIDTH, EOS = 37, 8, 36


class Block(nn.Module):  # returns a tensor and keeps its input as the residual, like vLLM's GPT-2 block
    def __init__(self) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(WIDTH)
        self.fc = nn.Linear(WIDTH, WIDTH)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        residual = h
        return residual + torch.tanh(self.fc(self.norm(h)))


class Proj(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(WIDTH, WIDTH)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.fc(hidden_states))


class ResidualBlock(nn.Module):
    """Like vLLM's Llama layer: called as (positions, hidden_states, residual), adds into the residual
    in place (vLLM's fused add-norm), calls a submodule by keyword, and returns (hidden_states, residual)."""

    def __init__(self) -> None:
        super().__init__()
        self.proj = Proj()

    def forward(self, positions: torch.Tensor, hidden_states: torch.Tensor, residual: torch.Tensor | None) -> tuple:
        if residual is None:
            residual = hidden_states
        else:
            residual.add_(hidden_states)
        return self.proj(hidden_states=residual), residual


class FlatNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.Embedding(VOCAB, WIDTH)
        self.position = nn.Embedding(64, WIDTH)
        self.decoder_blocks = nn.ModuleList(Block() for _ in range(2))
        self.mixers = nn.ModuleList(ResidualBlock() for _ in range(2))
        self.final_norm = nn.LayerNorm(WIDTH)
        self.output_projection = nn.Linear(WIDTH, VOCAB)

    def forward(self, ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        h = self.embed(ids) + self.position(positions)
        for block in self.decoder_blocks:
            h = block(h)
        residual = None
        for mixer in self.mixers:
            h, residual = mixer(positions, h, residual)
        return self.final_norm(h + residual)


def flat_net() -> FlatNet:
    torch.manual_seed(0)
    net = FlatNet().double().eval()
    with torch.no_grad():
        net.output_projection.bias[EOS] = -1e9  # only a forced stop samples EOS
    return net


def schema_of(model):
    return build_model_schema(model, config=PretrainedConfig(hidden_size=WIDTH, vocab_size=VOCAB), tokenwise=(nn.Linear, nn.LayerNorm))


class Req:
    """The runner's Request, as far as the bridge reads it."""

    def __init__(self, request_id: str) -> None:
        self.id, self.eos, self.error = request_id, EOS, None

    def named(self, ids) -> bool:
        return self.id in ids

    def key(self, ids) -> tuple[str, int]:
        return (self.id, 0)


class Params:
    n = 1
    prompt_logprobs = None
    extra_args = None
    skip_reading_prefix_cache = None


def make_batch(rows: list[tuple[str, int]], *, ids: list[int], prefill: list[int], done: list[int]) -> types.SimpleNamespace:
    """The fields of vLLM's InputBatch the bridge reads, for ``rows`` of (request id, scheduled tokens)."""
    counts, prefill, done = np.array([n for _, n in rows]), np.array(prefill), np.array(done)
    return types.SimpleNamespace(
        req_ids=[rid for rid, _ in rows],
        num_scheduled_tokens=counts,
        query_start_loc_np=np.concatenate([[0], counts.cumsum()]),
        num_computed_tokens_np=done,
        prefill_len_np=prefill,
        is_prefilling_np=done < prefill,
        input_ids=torch.tensor(ids),
        num_tokens_after_padding=len(ids),
        cu_num_logits_np=np.arange(len(rows) + 1),
    )


class FlatEngine:
    """Schedules, lays out and samples like vLLM's V2 runner; ``order`` is the batch order of the requests."""

    def __init__(self, net: FlatNet, bridge: NNEngineRunnerBridge, *, budget: int, max_tokens: int) -> None:
        self.net, self.bridge, self.budget, self.max_tokens = net, bridge, budget, max_tokens

    def run(self, prompts: dict[str, list[int]], extra: dict[str, dict], *, cached: dict[str, int] | None = None) -> dict[str, list[int]]:
        """``cached``: request id -> the prompt tokens a prefix-cache hit computed before its first step."""
        requests = self.requests = {rid: Req(rid) for rid in prompts}
        for rid, args in extra.items():
            self.bridge.admit(requests[rid], args, prompt_len=len(prompts[rid]), prompt_token_ids=prompts[rid])
        computed = {rid: (cached or {}).get(rid, 0) for rid in prompts}
        tokens: dict[str, list[int]] = {rid: [] for rid in prompts}
        live = list(prompts)
        while live:
            left, rows = self.budget, []
            for rid in live:
                todo = len(prompts[rid]) - computed[rid]
                n = min(todo, left) if todo > 0 else (1 if left else 0)
                if n:
                    rows.append((rid, n))
                    left -= n
            self._step(rows, prompts, computed, tokens, requests)
            live = [rid for rid in live if not (tokens[rid] and (tokens[rid][-1] == EOS or len(tokens[rid]) >= self.max_tokens))]
        return tokens

    def _step(self, rows, prompts, computed, tokens, requests) -> None:
        ids, positions = [], []
        for rid, n in rows:
            start = computed[rid]
            ids += prompts[rid][start : start + n] if start < len(prompts[rid]) else [tokens[rid][-1]]
            positions += range(start, start + n)
        batch = make_batch(rows, ids=ids, prefill=[len(prompts[rid]) for rid, _ in rows], done=[computed[rid] for rid, _ in rows])
        for rid, n in rows:  # what the runner's refuse_chunked does for a program request
            if rid in self.bridge.live and not self.bridge.allow_chunked(requests[rid]) and computed[rid] + n < len(prompts[rid]):
                requests[rid].error = {"message": "split", "is_control_flow": False}
        self.bridge.begin_step(batch, self.net)
        try:
            hidden = self.net(batch.input_ids, torch.tensor(positions))
        finally:
            self.bridge.end_step()
        logits = self.bridge.on_logits(self.net.output_projection(hidden[batch.query_start_loc_np[1:] - 1]), batch)
        sampled = logits.argmax(-1).view(-1, 1)
        self.bridge.on_samples(sampled, batch)
        for row, (rid, n) in enumerate(rows):
            computed[rid] += n
            if computed[rid] >= len(prompts[rid]):  # a chunk short of the prompt's end samples nothing
                tokens[rid].append(int(sampled[row, 0]))


def run(model, prompts, programs, *, budget=64, max_tokens=4, bridge=None, cached=None):
    """``programs``: request id -> (compiled, bindings); the rest run untraced. Returns (tokens, collected, bridge)."""
    schema = schema_of(model)
    bridge = bridge or NNEngineRunnerBridge(schema=schema)
    extra = {rid: extra_of(compiled, bindings, rid, schema) for rid, (compiled, bindings) in programs.items()}
    tokens = FlatEngine(model._module, bridge, budget=budget, max_tokens=max_tokens).run(prompts, extra, cached=cached)
    return tokens, bridge.collect(list(prompts), list(prompts)), bridge


def extra_of(compiled, bindings, rid, schema):
    return prepare_program_request("x", Params(), compiled=compiled, bindings=bindings, request_id=rid, schema=schema)[1].extra_args


def assert_same(a, b):
    assert a.keys() == b.keys()
    for name in a:
        assert len(a[name]) == len(b[name])
        for x, y in zip(a[name], b[name]):
            torch.testing.assert_close(x, y, rtol=0, atol=1e-12)


# Programs, spelled against the stand-in's own module names.


@step_program
def steer(model, vec: Tensor[("d",), "float64"], alpha: Scalar["float64"], *, layer: int = 0):
    h = model.decoder_blocks[layer].output
    model.decoder_blocks[layer].output = h + alpha * vec


@prefill_program
def lens(model, *, layer: int = 0):
    h = model.decoder_blocks[layer].output
    save("lens", model.output_projection(model.final_norm(h[-1])))


@prefill_program
def pool(model):
    save("mean", model.mixers[1].output.mean(0))


@step_program
def dump(model, ctx):
    save("late", model.decoder_blocks[1].output, where=ctx.positions >= 3)


@step_program
def stream_steer(model, vec: Tensor[("d",), "float64"]):
    h = model.mixers[0].output
    save("stream", h)
    model.mixers[0].output = h + vec


@prefill_program
def first_row(model):
    save("first", model.decoder_blocks[0].output[0])


@step_program
def per_token(model, bias: TokenTensor[("d",), "float64"]):
    model.decoder_blocks[0].output = model.decoder_blocks[0].output + bias


@program
class Monitor:
    threshold: Scalar["float64"]
    limit: Scalar["float64"]
    seen = State(shape=(), dtype="float64")

    @decode
    def body(self, model, state):
        peak = model.mixers[0].output.amax()
        state["seen"] = state["seen"] + torch.where(peak > self.threshold, 1.0, 0.0)
        save("seen", state["seen"])
        stop_if(state["seen"] >= self.limit)


@program
class Damp:
    seen = State(shape=(), dtype="float64")

    @step
    def body(self, model, state):
        h = model.decoder_blocks[0].output
        model.decoder_blocks[0].output = h * (1.0 + state["seen"])
        state["seen"] = state["seen"] + 1.0


@prefill_program
def add_mean(model, ctx):
    h = model.decoder_blocks[0].output
    model.decoder_blocks[0].output = torch.where(ctx.is_last_prompt, h + h.mean(0), h)


@program
class Rescale:
    """A prefill write that reads state, pooled statistics, and a decode that reads what the prefill stored."""

    gain = State(shape=(), dtype="float64", init=2.0)

    @prefill
    def warm(self, model, state):
        h = model.decoder_blocks[0].output
        model.decoder_blocks[0].output = h * (0.3 * state["gain"] + 0.1)
        pooled = model.mixers[1].output
        save("mean", pooled.mean(0))
        state["gain"] = pooled.mean(0).norm()

    @decode
    def watch(self, model, state):
        save("gain", state["gain"])


def prompts_of(*lengths: int) -> dict[str, list[int]]:
    g = torch.Generator().manual_seed(1)
    return {f"r{i}": torch.randint(0, VOCAB - 1, (n,), generator=g).tolist() for i, n in enumerate(lengths)}


# The client side.


def test_schema_orders_blocks_and_reads_dims():
    schema = schema_of(NNsight(flat_net()))
    assert schema.layer_order == (
        "embed", "position", "decoder_blocks.0", "decoder_blocks.1", "mixers.0", "mixers.1", "final_norm", "output_projection",
    )
    assert {"final_norm", "output_projection", "decoder_blocks.1.norm", "mixers.0.proj.fc"} <= schema.tokenwise_modules
    assert "decoder_blocks.0" not in schema.tokenwise_modules
    assert schema.dims == {"d": WIDTH, "vocab": VOCAB}
    # A config with no width, or one that is no PretrainedConfig, gives no dims instead of failing the load.
    for config, dims in ((PretrainedConfig(vocab_size=VOCAB), {"vocab": VOCAB}), (object(), {})):
        assert build_model_schema(NNsight(flat_net()), config=config, tokenwise=(nn.Linear,)).dims == dims


def test_rename_aliases_resolve_to_the_models_own_paths():
    model = NNsight(flat_net(), rename={"decoder_blocks": "stack"})

    @step_program
    def aliased(model):
        model.stack[1].output = model.stack[1].output * 2

    compiled = compile_for(model, aliased, schema=schema_of(model), strict=True)
    paths = {node.attrs["site"]["module_path"] for node in compiled.ir.prefill.nodes if "site" in node.attrs}
    assert paths == {"decoder_blocks.1"}
    assert decode_ir(msgspec.json.encode(compiled.ir)).ir_hash == compiled.ir.ir_hash


def _prepared(program, bindings, *, request_id="req", prompt="hello"):
    model = NNsight(flat_net())
    schema = schema_of(model)
    compiled = compile_for(model, program, schema=schema, strict=True)
    return compiled, *prepare_program_request(prompt, Params(), compiled=compiled, bindings=bindings, request_id=request_id, schema=schema)


def test_prefix_cache_salt_follows_the_contract():
    vec = torch.ones(WIDTH, dtype=torch.float64)
    # A pure write is salted by program and bindings: equal bindings share, other bindings do not.
    compiled, prompt, params = _prepared(steer(layer=1), {"vec": vec, "alpha": 0.5})
    assert compiled.contract.prefill_kv_effect is KVEffect.PURE_WRITE
    assert prompt["cache_salt"].startswith(f"nnengine:{compiled.ir.ir_hash}:") and params.skip_reading_prefix_cache is False
    assert _prepared(steer(layer=1), {"vec": vec, "alpha": 0.5})[1]["cache_salt"] == prompt["cache_salt"]
    assert _prepared(steer(layer=1), {"vec": vec, "alpha": 0.25})[1]["cache_salt"] != prompt["cache_salt"]
    # Read-only and streaming: native sharing, but the prefill must run every position.
    compiled, prompt, params = _prepared(lens(layer=0), {})
    assert compiled.contract.prefill_kv_effect is KVEffect.READ_ONLY
    assert compiled.contract.prefill_factorizability is Factorizability.STREAMING
    assert "cache_salt" not in prompt and params.skip_reading_prefix_cache is True
    # A write that reads state is shared by program and bindings, and reads the cache only at a checkpoint.
    compiled, prompt, params = _prepared(Damp(), {}, request_id="r7", prompt={"prompt": "hi", "cache_salt": "tenant"})
    assert compiled.contract.prefill_kv_effect is KVEffect.STATEFUL_WRITE
    assert prompt["cache_salt"].startswith(f"nnengine:{compiled.ir.ir_hash}:") and prompt["cache_salt"].endswith(":tenant")
    assert params.skip_reading_prefix_cache is True
    warm = prepare_program_request("hi", Params(), compiled=compiled, bindings={}, request_id="r7", has_checkpoint=True)[1]
    assert warm.skip_reading_prefix_cache is False
    # A write that depends on the pooled prompt is never shared, checkpoint or not.
    compiled, prompt, params = _prepared(add_mean, {}, request_id="r7", prompt={"prompt": "hi", "cache_salt": "tenant"})
    assert compiled.contract.prefill_kv_effect is KVEffect.OPAQUE_WRITE
    assert prompt["cache_salt"] == "nnengine:opaque:r7:tenant" and params.skip_reading_prefix_cache is True
    # vLLM's own reason to skip the cache (prompt logprobs) survives; one request per sequence.
    logprobs = type("LogprobParams", (Params,), {"skip_reading_prefix_cache": True})()
    compiled = _prepared(steer(layer=1), {"vec": vec, "alpha": 0.5})[0]
    _, params = prepare_program_request("x", logprobs, compiled=compiled, bindings={"vec": vec, "alpha": 0.5}, request_id="")
    assert params.skip_reading_prefix_cache is True
    with pytest.raises(ValueError, match="n=1"):
        prepare_program_request("x", type("Many", (Params,), {"n": 2})(), compiled=compiled, bindings={"vec": vec, "alpha": 0.5}, request_id="")


def test_payload_is_typed_data():
    compiled, _, params = _prepared(steer(layer=0), {"vec": torch.arange(WIDTH, dtype=torch.float64), "alpha": 2.0})
    payload = msgspec.msgpack.decode(params.extra_args[PROGRAM_KEY], type=_Payload)
    assert decode_ir(payload.ir) == compiled.ir
    assert {b.name: (b.dtype, b.shape) for b in payload.bindings} == {"vec": ("float64", (WIDTH,)), "alpha": ("float64", ())}
    with pytest.raises(ValueError, match="needs shape"):
        _prepared(steer(layer=0), {"vec": torch.ones(WIDTH + 1, dtype=torch.float64), "alpha": 2.0})


# The worker side.


def test_mixed_batch_matches_each_request_run_alone():
    model = NNsight(flat_net())
    schema = schema_of(model)
    vec = torch.linspace(-1, 1, WIDTH, dtype=torch.float64)
    programs = {
        "r0": (compile_for(model, steer(layer=1), schema=schema, strict=True), {"vec": vec, "alpha": 0.7}),
        "r2": (compile_for(model, steer(layer=1), schema=schema, strict=True), {"vec": vec, "alpha": -1.3}),
        "r3": (compile_for(model, lens(layer=0), schema=schema, strict=True), {}),
        "r4": (compile_for(model, stream_steer, schema=schema, strict=True), {"vec": vec}),
    }
    prompts = prompts_of(3, 9, 4, 7, 5)  # r1 runs untraced between the two steering requests
    # A budget of 6 splits prompts into chunks and puts decodes in the same forward as prefill chunks.
    tokens, collected, bridge = run(model, prompts, programs, budget=6)
    assert not bridge.live and not bridge.open and not bridge.handles
    for rid, prompt in prompts.items():
        alone_tokens, alone, _ = run(model, {rid: prompt}, {rid: programs[rid]} if rid in programs else {})
        assert tokens[rid] == alone_tokens[rid]
        if rid in programs:
            assert_same(collected[rid]["saves"], alone[rid]["saves"])
    plain, _, _ = run(model, {"r1": prompts["r1"]}, {})
    steered, _, _ = run(model, {"r0": prompts["r0"]}, {"r0": (programs["r0"][0], {"vec": vec, "alpha": 40.0})})
    assert tokens["r1"] == plain["r1"] and steered["r0"] != plain_tokens(model, prompts["r0"])


def plain_tokens(model, prompt):
    return run(model, {"x": prompt}, {})[0]["x"]


def hidden(net, prompt, *, triple_norm_input=False):
    """The second decoder block's output for ``prompt``, computed by hand."""
    x = net.embed(torch.tensor(prompt)) + net.position(torch.arange(len(prompt)))
    first = net.decoder_blocks[0]
    x = x + torch.tanh(first.fc(first.norm(3 * x if triple_norm_input else x)))
    return net.decoder_blocks[1](x)


@step_program
def inputs(model):
    save("mixer_in", model.mixers[0].input)
    save("proj_out", model.mixers[0].proj.output)


@step_program
def triple_norm_input(model):
    model.decoder_blocks[0].norm.input = model.decoder_blocks[0].norm.input * 3.0
    save("block_out", model.decoder_blocks[1].output)


@step_program
def carry(model):
    held = model.decoder_blocks[1].output  # the next mixers add into this buffer in place
    model.mixers[1].output = model.mixers[1].output + held
    save("logits", model.logits)


def test_input_is_the_hidden_state_argument_and_keyword_calls_are_sites():
    model = NNsight(flat_net())
    prompt = prompts_of(5)["r0"]
    _, collected, _ = run(model, {"r0": prompt}, {"r0": (compile_for(model, inputs, schema=schema_of(model), strict=True), {})}, max_tokens=1)
    with torch.no_grad():
        h = hidden(model._module, prompt)
        torch.testing.assert_close(collected["r0"]["saves"]["mixer_in"][0], h, rtol=0, atol=1e-12)
        torch.testing.assert_close(collected["r0"]["saves"]["proj_out"][0], model._module.mixers[0].proj(h), rtol=0, atol=1e-12)


def test_an_input_write_replaces_the_argument_and_leaves_the_callers_residual():
    model = NNsight(flat_net())
    prompt = prompts_of(6)["r0"]
    compiled = compile_for(model, triple_norm_input, schema=schema_of(model), strict=True)
    _, collected, _ = run(model, {"r0": prompt}, {"r0": (compiled, {})}, max_tokens=1)
    with torch.no_grad():
        expected = hidden(model._module, prompt, triple_norm_input=True)
    torch.testing.assert_close(collected["r0"]["saves"]["block_out"][0], expected, rtol=0, atol=1e-12)


def test_a_read_held_across_sites_is_a_copy_whatever_the_batch():
    model = NNsight(flat_net())
    net, compiled = model._module, compile_for(model, carry, schema=schema_of(model), strict=True)
    prompts = prompts_of(5, 4, 6)
    alone = run(model, {"r0": prompts["r0"]}, {"r0": (compiled, {})}, max_tokens=1)[1]  # contiguous rows
    between = run(model, prompts, {"r0": (compiled, {}), "r2": (compiled, {})}, max_tokens=1)[1]  # r1 splits the group
    positions = torch.arange(5)
    with torch.no_grad():
        h = hidden(net, prompts["r0"])
        held = h.clone()
        out, residual = net.mixers[0](positions, h, None)
        out, residual = net.mixers[1](positions, out, residual)
        expected = net.output_projection(net.final_norm(out + residual + held))[-1]
    for collected in (alone, between):
        torch.testing.assert_close(collected["r0"]["saves"]["logits"][0], expected, rtol=0, atol=1e-12)


def test_a_preempted_request_fails_rather_than_rerunning_its_prefill():
    model = NNsight(flat_net())
    schema = schema_of(model)
    compiled = compile_for(model, pool, schema=schema, strict=True)
    bridge, request = NNEngineRunnerBridge(schema=schema), Req("r0")
    _, params = prepare_program_request("x", Params(), compiled=compiled, bindings={}, request_id="r0")
    bridge.admit(request, params.extra_args, prompt_len=5)
    # vLLM resumes a preempted request as a prefill of its prompt and the tokens it generated.
    bridge.begin_step(make_batch([("r0", 7)], ids=[1] * 7, prefill=[7], done=[0]), model._module)
    bridge.end_step()
    assert "preempted" in request.error["message"] and not bridge.open


def test_tensor_parallel_admits_block_sites_only():
    model = NNsight(flat_net())
    schema = schema_of(model)
    bridge = NNEngineRunnerBridge(schema=schema, tensor_parallel=True)

    @step_program
    def inner(model):
        save("piece", model.decoder_blocks[0].fc.output)

    for rid, program_, bindings in (("block", steer(layer=1), {"vec": torch.ones(WIDTH, dtype=torch.float64), "alpha": 1.0}), ("inner", inner, {})):
        _, params = prepare_program_request("x", Params(), compiled=compile_for(model, program_, schema=schema, strict=True), bindings=bindings, request_id=rid)
        bridge.admit(Req(rid), params.extra_args, prompt_len=4)
    assert bridge.live["block"].request.error is None
    assert "one rank's piece" in bridge.live["inner"].request.error["message"]


# Modules a request binds by the name VLLM.attach added them under.


@step_program
def sae_steer(model, sae: ModuleHandle["tokenwise"]):
    h = model.decoder_blocks[1].output
    features = sae(h)
    save("features", features)
    model.decoder_blocks[1].output = h + features


def _probe(seed: int) -> nn.Module:
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(WIDTH, WIDTH), nn.Tanh()).double()


def test_module_handle_resolves_an_attached_module_by_name():
    model = NNsight(flat_net())
    schema = schema_of(model)
    compiled = compile_for(model, sae_steer, schema=schema, strict=True)
    # The module travels as its attached name only; a module object is refused on the client.
    _, params = prepare_program_request("x", Params(), compiled=compiled, bindings={"sae": "feature_probe"}, request_id="r0", schema=schema)
    payload = msgspec.msgpack.decode(params.extra_args[PROGRAM_KEY], type=_Payload)
    assert payload.modules == (("sae", "feature_probe"),) and payload.bindings == ()
    with pytest.raises(ValueError, match="cannot be sent"):
        prepare_program_request("x", Params(), compiled=compiled, bindings={"sae": _probe(0)}, request_id="r0")
    with pytest.raises(ValueError, match="needs bindings"):
        prepare_program_request("x", Params(), compiled=compiled, bindings={}, request_id="r0")
    bridge = NNEngineRunnerBridge(schema=schema)
    probes = {"feature_probe": _probe(1), "other_probe": _probe(2)}
    bridge.attached = {
        "feature_probe": (probes["feature_probe"], "token"),
        "other_probe": (probes["other_probe"], "token"),
        "pooled_probe": (_probe(3), "span"),
        "unstated_probe": (_probe(4), None),
    }
    names = {"r0": "feature_probe", "r1": "missing_probe", "r2": "pooled_probe", "r3": "other_probe", "r4": "unstated_probe"}
    prompts = prompts_of(5, 4, 6, 7, 3)
    programs = {rid: (compiled, {"sae": name}) for rid, name in names.items()}
    tokens, collected, bridge = run(model, prompts, programs, bridge=bridge, max_tokens=2)
    # Two attached modules bound under one program run in groups of their own, each with its own module.
    net = model._module
    with torch.no_grad():
        for rid in ("r0", "r3"):
            expected = probes[names[rid]](hidden(net, prompts[rid]))
            torch.testing.assert_close(collected[rid]["saves"]["features"][0], expected, rtol=0, atol=1e-12)
    assert collected["r0"]["saves"]["features"][1].shape == (1, WIDTH)
    # A name no attach added, or a module attached with other rows than the mode needs, fails at admission:
    # its first sampled token is the end-of-sequence id.
    assert all(tokens[rid] == [EOS] for rid in ("r1", "r2", "r4")) and len(tokens["r0"]) == 2


def test_module_handle_admission_errors_name_the_problem_and_tensor_parallel_admits_attached_modules():
    model = NNsight(flat_net())
    schema = schema_of(model)
    compiled = compile_for(model, sae_steer, schema=schema, strict=True)
    bridge = NNEngineRunnerBridge(schema=schema, tensor_parallel=True)
    bridge.attached = {"feature_probe": (_probe(1), "token"), "pooled_probe": (_probe(3), "span")}
    for rid, name in (("ok", "feature_probe"), ("missing", "missing_probe"), ("span", "pooled_probe")):
        _, params = prepare_program_request("x", Params(), compiled=compiled, bindings={"sae": name}, request_id=rid)
        bridge.admit(Req(rid), params.extra_args, prompt_len=4)
    # An attached module is whole on every rank, so calling it is admitted under tensor parallelism.
    assert bridge.live["ok"].request.error is None and bridge.live["ok"].bindings["sae"] is bridge.attached["feature_probe"][0]
    assert "no VLLM.attach added" in bridge.live["missing"].request.error["message"]
    assert "rows='token'" in bridge.live["span"].request.error["message"]
    # Through nnsight-serve an owner binds its own name, which maps to the name the engine holds the module under,
    # or an operator's published name; another owner's held name is refused even though the engine holds it.
    bridge.attached["tenant_b_probe_9f3c"] = (_probe(5), "token")
    serve = {"nnsight_aliases": {"my_probe": "feature_probe"}, "nnsight_published": ["shared_probe"]}
    bridge.attached["shared_probe"] = (_probe(6), "token")
    for rid, name in (("owned", "my_probe"), ("published", "shared_probe"), ("foreign", "tenant_b_probe_9f3c")):
        _, params = prepare_program_request("x", Params(), compiled=compiled, bindings={"sae": name}, request_id=rid)
        bridge.admit(Req(rid), {**params.extra_args, **serve}, prompt_len=4)
    assert bridge.live["owned"].bindings["sae"] is bridge.attached["feature_probe"][0]
    assert bridge.live["published"].bindings["sae"] is bridge.attached["shared_probe"][0]
    assert "neither this owner's module" in bridge.live["foreign"].request.error["message"]


@step_program
def probe_difference(model, minuend: ModuleHandle["tokenwise"], subtrahend: ModuleHandle["tokenwise"]):
    h = model.decoder_blocks[1].output
    save("features", minuend(h) - subtrahend(h))


def test_module_bindings_listed_in_another_order_do_not_share_a_group():
    model = NNsight(flat_net())
    schema = schema_of(model)
    compiled = compile_for(model, probe_difference, schema=schema, strict=True)
    probes = {"probe_a": _probe(1), "probe_b": _probe(2)}
    bridge = NNEngineRunnerBridge(schema=schema)
    bridge.attached = {name: (probe, "token") for name, probe in probes.items()}
    prompts = prompts_of(5, 6)
    wanted = {"r0": ("probe_a", "probe_b"), "r1": ("probe_b", "probe_a")}
    extra = {rid: extra_of(compiled, {"minuend": a, "subtrahend": b}, rid, schema) for rid, (a, b) in wanted.items()}
    # r1's payload lists subtrahend first, so its modules come in the same order as r0's: probe_a, then probe_b.
    payload = msgspec.msgpack.decode(extra["r1"][PROGRAM_KEY], type=_Payload)
    swapped = msgspec.structs.replace(payload, modules=payload.modules[::-1])
    extra["r1"] = {**extra["r1"], PROGRAM_KEY: msgspec.msgpack.encode(swapped)}
    FlatEngine(model._module, bridge, budget=64, max_tokens=1).run(prompts, extra)
    collected = bridge.collect(list(prompts), list(prompts))
    with torch.no_grad():
        for rid, (a, b) in wanted.items():
            h = hidden(model._module, prompts[rid])
            torch.testing.assert_close(collected[rid]["saves"]["features"][0], probes[a](h) - probes[b](h), rtol=0, atol=1e-12)


def test_a_name_attached_again_while_a_request_runs_keeps_each_request_on_its_own_module():
    model = NNsight(flat_net())
    schema = schema_of(model)
    compiled = compile_for(model, sae_steer, schema=schema, strict=True)
    first, second = _probe(1), _probe(2)
    bridge = NNEngineRunnerBridge(schema=schema)
    bridge.attached = {"feature_probe": (first, "token")}
    prompts = prompts_of(5, 6)
    extra = {rid: extra_of(compiled, {"sae": "feature_probe"}, rid, schema) for rid in prompts}
    bridge.admit(Req("r0"), extra["r0"], prompt_len=len(prompts["r0"]))
    bridge.attached = {"feature_probe": (second, "token")}  # detached and attached again under the same name
    FlatEngine(model._module, bridge, budget=64, max_tokens=2).run(prompts, extra)  # r0 resumes with the module it was admitted with
    collected = bridge.collect(list(prompts), list(prompts))
    with torch.no_grad():
        for rid, probe in (("r0", first), ("r1", second)):
            torch.testing.assert_close(collected[rid]["saves"]["features"][0], probe(hidden(model._module, prompts[rid])), rtol=0, atol=1e-12)


class CountingProbe(nn.Module):
    """A token-wise probe that counts its calls and refuses rows past ``limit``."""

    def __init__(self, seed: int, *, limit: float = float("inf")) -> None:
        super().__init__()
        self.inner, self.limit, self.calls = _probe(seed), limit, 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        if bool((x.abs() > self.limit).any()):
            raise ValueError("rows past the probe's limit")
        return self.inner(x)


# Four programs, each its own group, that all call the probe while the forward is at decoder_blocks.1's output.
@step_program
def probe_rows(model, sae: ModuleHandle["tokenwise"]):
    save("features", sae(model.decoder_blocks[1].output))


@step_program
def probe_layer_delta(model, sae: ModuleHandle["tokenwise"]):
    early = model.decoder_blocks[0].output
    save("features", sae(model.decoder_blocks[1].output - early))


@step_program
def probe_steer(model, sae: ModuleHandle["tokenwise"]):
    h = model.decoder_blocks[1].output
    model.decoder_blocks[1].output = h + 0.5 * sae(h)


@step_program
def probe_last_row(model, sae: ModuleHandle["tokenwise"]):
    save("features", sae(2.0 * model.decoder_blocks[1].output[-1]))


@step_program
def probe_huge(model, sae: ModuleHandle["tokenwise"]):
    save("features", sae(1e6 * model.decoder_blocks[1].output))


def _probe_batch(model, probe, templates, *, prompts):
    """Run one program per prompt in one batch, all bound to ``probe``; returns (tokens, errors, collected)."""
    schema = schema_of(model)
    bridge = NNEngineRunnerBridge(schema=schema)
    bridge.attached = {"feature_probe": (probe, "token")}
    extra = {
        rid: extra_of(compile_for(model, template, schema=schema, strict=True), {"sae": "feature_probe"}, rid, schema)
        for rid, template in zip(prompts, templates)
    }
    engine = FlatEngine(model._module, bridge, budget=64, max_tokens=1)
    tokens = engine.run(prompts, extra)
    errors = {rid: engine.requests[rid].error for rid in prompts}
    return tokens, errors, bridge.collect(list(prompts), list(prompts))


def test_programs_calling_one_module_at_one_site_share_one_call_and_match_their_solo_runs():
    model = NNsight(flat_net())
    probe = CountingProbe(7)
    templates = (probe_rows, probe_layer_delta, probe_steer, probe_last_row)
    prompts = prompts_of(5, 3, 6, 4)
    tokens, errors, together = _probe_batch(model, probe, templates, prompts=prompts)
    # One prefill step over four groups: one call over every group's rows, per-token and per-request rows alike.
    assert probe.calls == 1 and not any(errors.values())
    for (rid, prompt), template in zip(prompts.items(), templates):
        alone_tokens, _, alone = _probe_batch(model, probe, (template,), prompts={rid: prompt})
        assert tokens[rid] == alone_tokens[rid]
        assert_same(together[rid]["saves"], alone[rid]["saves"])
    assert probe.calls == 5  # each solo run, one group at the site, calls the probe directly


def test_a_joined_call_that_fails_reruns_per_program_and_fails_only_the_bad_one():
    model = NNsight(flat_net())
    probe = CountingProbe(7, limit=1e3)
    templates = (probe_rows, probe_huge, probe_steer)
    prompts = prompts_of(5, 3, 6)
    tokens, errors, together = _probe_batch(model, probe, templates, prompts=prompts)
    assert probe.calls == 4  # the joined call, which raised, then one call per program on its own rows
    assert tokens["r1"] == [EOS] and "past the probe's limit" in errors["r1"]["message"]
    assert errors["r0"] is None and errors["r2"] is None
    for rid, template in (("r0", probe_rows), ("r2", probe_steer)):
        alone_tokens, _, alone = _probe_batch(model, CountingProbe(7), (template,), prompts={rid: prompts[rid]})
        assert tokens[rid] == alone_tokens[rid]
        assert_same(together[rid]["saves"], alone[rid]["saves"])


def test_a_joined_call_returning_out_and_bias_splits_the_rows_into_private_copies():
    # Two programs' rows, 2 + 3, joined: as many as the bias has features, which still is no row tensor.
    calls = [_ModuleCall(module=BiasedLinear(5).double(), tensor=torch.randn(n, WIDTH, dtype=torch.float64), mode="tokenwise") for n in (2, 3)]
    calls[1] = msgspec.structs.replace(calls[1], module=calls[0].module)
    pieces = _joined(calls)
    with torch.no_grad():
        for call, (out, bias) in zip(calls, pieces):
            alone, alone_bias = call.module(call.tensor)
            torch.testing.assert_close(out, alone, rtol=0, atol=1e-12)
            torch.testing.assert_close(bias, alone_bias, rtol=0, atol=0)
    # Each program's tensors are its own: writing one leaves the other program's and the module's untouched.
    pieces[0][0].zero_()
    pieces[0][1].zero_()
    assert pieces[1][0].abs().sum() > 0 and pieces[1][1].abs().sum() > 0 and calls[0].module.fc.bias.abs().sum() > 0
    assert all(out._base is None for out, _ in pieces)
    # A second item with rows of its own, such as an add-norm's (normed, residual), is not split: each program calls alone.
    norm = AddNormOne().double()
    assert _joined([msgspec.structs.replace(call, module=norm) for call in calls]) == [None, None]


class AddNormOne(nn.Module):  # an add-norm called with one tensor: (normed, residual), both one row per token
    def __init__(self) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(WIDTH)

    def forward(self, x: torch.Tensor) -> tuple:
        return self.norm(x), x


class RegistrationEntry:
    """A sync entrypoint as far as register_program and clear reach it: collective_rpc lands on one worker bridge."""

    def __init__(self, bridge: NNEngineRunnerBridge) -> None:
        self.bridge = bridge

    def collective_rpc(self, method, args=()):
        return [getattr(self.bridge, method.removeprefix("nnengine_"))(*args)]


def test_register_program_installs_once_runs_plain_requests_and_clear_removes_it(counted):
    net = flat_net()
    bridge = NNEngineRunnerBridge(schema=schema_of(NNsight(net)))
    model = EngineFree(net)
    model.vllm_entrypoint = RegistrationEntry(bridge)
    vec = torch.linspace(-1, 1, WIDTH, dtype=torch.float64)
    registration = model.register_program(stream_steer, name="steer", bindings={"vec": vec})
    assert list(bridge.registered) == [registration.id] and model._registration_for(None) is registration
    # A plain request carries only the registration's id and its contract's salt; the worker holds the payload.
    prompt, params = registration.bind("x", Params())
    assert params.extra_args == {REGISTRATIONS_KEY: [registration.id]} and prompt["cache_salt"]
    prompts = prompts_of(5, 7)
    tokens = FlatEngine(net, bridge, budget=64, max_tokens=3).run(prompts, {rid: params.extra_args for rid in prompts})
    collected = bridge.collect(list(prompts), list(prompts))
    ref_model = NNsight(net)
    compiled = compile_for(ref_model, stream_steer, schema=schema_of(ref_model), strict=True)
    ref_tokens, ref, _ = run(ref_model, prompts, {rid: (compiled, {"vec": vec}) for rid in prompts}, max_tokens=3)
    assert tokens == ref_tokens
    for rid in prompts:
        assert_same(collected[rid]["saves"], ref[rid]["saves"])
    # Two registrations need a name to choose; one named that is not registered is refused.
    other = model.register_program(pool, name="pool")
    assert model._registration_for(["pool"]) is other
    with pytest.raises(ValueError, match="a request runs one"):
        model._registration_for(None)
    with pytest.raises(ValueError, match="named"):
        model._registration_for(["lens"])
    with pytest.raises(ValueError, match=r"names 2 programs; a request runs one"):
        model._registration_for(["pool", "pool"])
    twin = model.register_program(pool, name="pool")
    with pytest.raises(ValueError, match="2 registered programs are named 'pool'"):
        model._registration_for(["pool"])
    twin.clear()
    registration.clear()
    other.clear()
    assert bridge.registered == {} and model._program_registrations == []
    # A request that reaches the engine after its registration was cleared, or names two, fails alone.
    engine = FlatEngine(net, bridge, budget=64, max_tokens=3)
    plain = engine.run(prompts, {"r0": params.extra_args, "r1": {REGISTRATIONS_KEY: ["a", "b"]}})
    assert plain == {"r0": [EOS], "r1": [EOS]}
    assert "was cleared" in engine.requests["r0"].error["message"] and "runs one" in engine.requests["r1"].error["message"]
    # A program the engine refuses is refused when registered, before any request names it.
    model.vllm_entrypoint = RegistrationEntry(NNEngineRunnerBridge(schema=schema_of(NNsight(net)), tensor_parallel=True))
    with pytest.raises(ValueError, match="one rank's piece"):
        model.register_program(lens)


# VLLM's client side, on a model with no engine.


class EngineFree(NNsight):
    """FlatNet behind VLLM's client-side nnengine methods; ``entrypoint`` stands in for the async engine."""

    schema = VLLM.schema
    _compiled_program = VLLM._compiled_program
    _forget_programs = VLLM._forget_programs
    _attached_as = VLLM._attached_as
    _detached = VLLM._detached
    _program_requests = VLLM._program_requests
    _program_outputs = staticmethod(VLLM._program_outputs)
    _prompt_list = staticmethod(VLLM._prompt_list)
    _registration_for = VLLM._registration_for
    _token_ids = VLLM._token_ids
    register_program = VLLM.register_program
    run_program = VLLM.run_program
    arun_program = VLLM.arun_program

    def __init__(self, net: nn.Module, *, entrypoint=None) -> None:
        super().__init__(net)
        self.hf_config = PretrainedConfig(hidden_size=WIDTH, vocab_size=VOCAB)
        self._attached = {}
        self._attach_ids = {}
        self._nnengine_schema = None
        self._nnengine_compiled = OrderedDict()
        self._program_registrations = []
        self._async_engine = entrypoint is not None
        self._installed_edits = []
        self.dispatched = True
        self.vllm_entrypoint = entrypoint

    def _prompt(self, prompt):
        return prompt


@pytest.fixture
def counted(monkeypatch):
    """Counts schema builds and program traces; the schema's token-wise classes are the stand-in's."""
    import nnsight.modeling.vllm.nnengine as client

    counts = {"schema": 0, "trace": 0}
    build, compile_ = client.build_model_schema, client.compile_for

    def build_counted(model, *, config):
        counts["schema"] += 1
        return build(model, config=config, tokenwise=(nn.Linear, nn.LayerNorm))

    def compile_counted(*args, **kwargs):
        counts["trace"] += 1
        return compile_(*args, **kwargs)

    monkeypatch.setattr(client, "build_model_schema", build_counted)
    monkeypatch.setattr(client, "compile_for", compile_counted)
    return counts


def test_schema_and_compiled_programs_are_cached_until_attach_changes_the_tree(counted, monkeypatch):
    model = EngineFree(flat_net())
    schema = model.schema()
    assert model.schema() is schema and counted["schema"] == 1
    first = model._compiled_program(steer(layer=1), strict=True)
    assert model._compiled_program(steer(layer=1), strict=True) is first and counted["trace"] == 1
    # Another compile-time kwarg, strictness or template is its own entry; a template without kwargs is cached too.
    assert model._compiled_program(steer(layer=0), strict=True).ir.ir_hash != first.ir.ir_hash
    model._compiled_program(steer(layer=1), strict=False)
    model._compiled_program(pool, strict=True)
    model._compiled_program(pool, strict=True)
    assert counted["trace"] == 4
    # Attaching a module changes the tree: the schema is rebuilt with it and programs are traced again.
    model._attached_as("feature_probe", "feature_probe", nn.Linear(WIDTH, 2), None, None)
    grown = model.schema()
    assert counted["schema"] == 2 and "feature_probe" in grown.tokenwise_modules and "feature_probe" not in schema.tokenwise_modules
    assert model._compiled_program(steer(layer=1), strict=True) is not first and counted["trace"] == 5
    model._detached("feature_probe")
    assert "feature_probe" not in model.schema().tokenwise_modules and counted["schema"] == 3
    # The cache keeps the most recently used entries.
    monkeypatch.setattr("nnsight.modeling.vllm.vllm._COMPILED_CACHE_SIZE", 2)
    for layer in (0, 1, 0, 1):
        model._compiled_program(steer(layer=layer), strict=True)
    assert counted["trace"] == 7
    model._compiled_program(pool, strict=True)  # evicts layer 0, the least recently used
    model._compiled_program(steer(layer=1), strict=True)
    model._compiled_program(steer(layer=0), strict=True)
    assert counted["trace"] == 9


def test_a_name_detached_and_attached_again_salts_its_requests_apart(counted):
    model = EngineFree(flat_net())

    def salts():
        # What `_program_requests` passes, without importing vLLM for its SamplingParams.
        compiled = model._compiled_program(sae_steer, strict=True)
        prompt, params = prepare_program_request(
            "x", Params(), compiled=compiled, bindings={"sae": "feature_probe"}, request_id="", attach_ids=model._attach_ids
        )
        return prompt["cache_salt"], checkpoint_salt_of(params)

    model._attached_as("feature_probe", "feature_probe", _probe(1), None, None)
    before = salts()
    assert salts() == before  # the same attach: requests share blocks and checkpoints
    model._detached("feature_probe")
    model._attached_as("feature_probe", "feature_probe", _probe(2), None, None)
    after = salts()
    assert after[0] != before[0] and after[1] != before[1]


def _registered_model(net):
    # A client and one worker bridge, wired as register_program and clear reach them.
    bridge = NNEngineRunnerBridge(schema=schema_of(NNsight(net)))
    model = EngineFree(net)
    model.vllm_entrypoint = RegistrationEntry(bridge)
    return model, bridge


def test_a_registration_binding_a_name_is_cleared_when_that_name_is_attached_or_detached(counted):
    net = flat_net()
    model, bridge = _registered_model(net)
    bridge.attached = {"feature_probe": (_probe(1), "token"), "late_probe": (_probe(2), "token")}
    model._attached_as("feature_probe", "feature_probe", _probe(1), None, None)
    bound = model.register_program(sae_steer, name="sae", bindings={"sae": "feature_probe"})
    unbound = model.register_program(stream_steer, name="steer", bindings={"vec": torch.zeros(WIDTH, dtype=torch.float64)})
    # A name the worker holds but this client has not attached yet (an operator's module bound before `published`).
    early = model.register_program(sae_steer, name="early", bindings={"sae": "late_probe"})
    model._attached_as("late_probe", "late_probe", _probe(2), None, None)
    assert model._program_registrations == [bound, unbound] and early.id not in bridge.registered
    model._detached("feature_probe")
    assert model._program_registrations == [unbound] and list(bridge.registered) == [unbound.id]


def test_registering_a_module_binding_the_worker_cannot_resolve_raises_at_the_client(counted):
    model, bridge = _registered_model(flat_net())
    bridge.attached = {"pooled_probe": (_probe(3), "span")}
    with pytest.raises(ValueError, match="no VLLM.attach added"):
        model.register_program(sae_steer, bindings={"sae": "missing_probe"})
    with pytest.raises(ValueError, match="rows='token'"):
        model.register_program(sae_steer, bindings={"sae": "pooled_probe"})
    assert bridge.registered == {} and model._program_registrations == []


def test_a_registration_keys_its_checkpoints_as_a_run_program_request_does(counted):
    # A writing program salts its requests by program and bindings, so a registered request and a run_program
    # request share cached blocks; their checkpoints and unwritten-block marks must share one key too.
    model, bridge = _registered_model(flat_net())
    rescale = Rescale()
    registration = model.register_program(rescale)
    held = msgspec.msgpack.decode(bridge.registered[registration.id], type=_Payload).checkpoint_salt
    compiled = model._compiled_program(rescale, strict=True)
    prompt, params = prepare_program_request("x", Params(), compiled=compiled, bindings={}, request_id="", schema=model.schema())
    assert prompt["cache_salt"] and held == checkpoint_salt_of(params)
    assert registration.bind("x", Params())[0]["cache_salt"] == prompt["cache_salt"]


class AsyncFlatEntry:
    """vLLM's AsyncLLM as far as arun_program reaches it: generate runs the stand-in engine through a real worker bridge.

    ``claim_checkpoints`` makes every checkpoint query answer yes, so a request can arrive to find none.
    """

    def __init__(self, net: nn.Module, bridge: NNEngineRunnerBridge, *, claim_checkpoints: bool = False) -> None:
        self.net, self.bridge, self.claim_checkpoints = net, bridge, claim_checkpoints
        self.errors: dict[str, dict | None] = {}
        self.submitted: list[bool] = []  # whether each submission read the prefix cache

    async def generate(self, prompt, params, request_id):
        ids = list(prompt["prompt_token_ids"])
        warm = not params.skip_reading_prefix_cache
        self.submitted.append(warm)
        engine = FlatEngine(self.net, self.bridge, budget=64, max_tokens=params.max_tokens)
        tokens = engine.run({request_id: ids}, {request_id: params.extra_args}, cached={request_id: 16} if warm else None)
        self.errors[request_id] = engine.requests[request_id].error
        await asyncio.sleep(0)
        yield types.SimpleNamespace(request_id=request_id, outputs=[types.SimpleNamespace(index=0, token_ids=tokens[request_id])])

    async def collective_rpc(self, method, args=()):
        from nnsight.modeling.vllm.wire import pack

        if method == "nnengine_has_checkpoint":
            return [self.claim_checkpoints or self.bridge.has_checkpoint(*args)]
        assert method == "collect_nnsight"
        wanted, finished = args[:2]
        entries = {
            rid: {"error": self.errors[rid], "saves": {}, "registered": {}, "sequences": {}, "nnengine": values}
            for rid, values in self.bridge.collect(wanted, finished).items()
        }
        meta, buffers = pack(entries)
        return [{"meta": meta, "buffers": buffers}]


def test_arun_program_matches_the_bridge_run_and_retries_an_evicted_checkpoint(counted):
    pytest.importorskip("vllm")
    net = flat_net()
    vec = torch.linspace(-1, 1, WIDTH, dtype=torch.float64)
    prompts = prompts_of(5, 20)
    sampling = type("Greedy", (Params,), {"max_tokens": 3})()
    bindings = [{"vec": vec}, {"vec": -vec}]
    entry = AsyncFlatEntry(net, NNEngineRunnerBridge(schema=schema_of(NNsight(net))))
    model = EngineFree(net, entrypoint=entry)
    requests = [{"prompt_token_ids": prompts[rid]} for rid in prompts]
    outputs = asyncio.run(model.arun_program(requests, stream_steer, bindings=bindings, sampling_params=sampling))
    ref_model = NNsight(net)
    compiled = compile_for(ref_model, stream_steer, schema=schema_of(ref_model), strict=True)
    for output, rid, given in zip(outputs, prompts, bindings):
        tokens, collected, _ = run(ref_model, {rid: prompts[rid]}, {rid: (compiled, given)}, max_tokens=3)
        assert list(output.outputs[0].token_ids) == tokens[rid] and not output.stopped and output.exports == {}
        assert_same(output.saves, collected[rid]["saves"])
    with pytest.raises(NotImplementedError, match="await arun_program"):
        model.run_program(requests, stream_steer, bindings=bindings, sampling_params=sampling)
    # A bad binding on the second prompt is refused before the first is submitted.
    entry.submitted.clear()
    with pytest.raises(ValueError, match="needs shape"):
        bad = [{"vec": vec}, {"vec": torch.ones(WIDTH + 1, dtype=torch.float64)}]
        asyncio.run(model.arun_program(requests, stream_steer, bindings=bad, sampling_params=sampling))
    assert entry.submitted == []
    # Told a checkpoint exists where the engine holds none, the warm request fails closed and is rerun cold.
    entry = AsyncFlatEntry(net, NNEngineRunnerBridge(schema=schema_of(NNsight(net))), claim_checkpoints=True)
    model = EngineFree(net, entrypoint=entry)
    output = asyncio.run(model.arun_program([requests[1]], pool, sampling_params=sampling))[0]
    assert entry.submitted == [True, False]
    tokens, collected, _ = run(ref_model, {"r1": prompts["r1"]}, {"r1": (compile_for(ref_model, pool, schema=schema_of(ref_model), strict=True), {})}, max_tokens=3)
    assert list(output.outputs[0].token_ids) == tokens["r1"]
    assert_same(output.saves, collected["r1"]["saves"])


def test_residual_stream_reads_the_sum_and_writes_it_exactly():
    model = NNsight(flat_net())
    vec = torch.full((WIDTH,), 0.25, dtype=torch.float64)
    compiled = compile_for(model, stream_steer, schema=schema_of(model), strict=True)
    prompt = prompts_of(5)["r0"]
    _, collected, _ = run(model, {"r0": prompt}, {"r0": (compiled, {"vec": vec})}, max_tokens=1)
    net, positions = model._module, torch.arange(5)
    with torch.no_grad():
        out, residual = net.mixers[0](positions, hidden(net, prompt), None)
        stream = out + residual
        torch.testing.assert_close(collected["r0"]["saves"]["stream"][0], stream, rtol=0, atol=1e-12)
        out, residual = net.mixers[1](positions, stream + vec, torch.zeros_like(stream))
        expected = net.output_projection(net.final_norm(out + residual))[-1].argmax()
    assert run(model, {"r0": prompt}, {"r0": (compiled, {"vec": vec})}, max_tokens=1)[0]["r0"] == [int(expected)]


def test_streaming_saves_agree_chunked_and_whole():
    model = NNsight(flat_net())
    schema = schema_of(model)
    programs = {
        "r0": (compile_for(model, pool, schema=schema, strict=True), {}),
        "r1": (compile_for(model, dump, schema=schema, strict=True), {}),
        "r2": (compile_for(model, pool, schema=schema, strict=True), {}),
    }
    prompts = prompts_of(9, 7, 11)
    whole = run(model, prompts, programs, budget=64)
    chunked = run(model, prompts, programs, budget=4)
    assert whole[0] == chunked[0]
    for rid in prompts:
        assert_same(chunked[1][rid]["saves"], whole[1][rid]["saves"])
    # `where` keeps only the rows at positions >= 3: the prompt's tail, then one row per later decode step.
    late = whole[1]["r1"]["saves"]["late"]
    assert late[0].shape == (4, WIDTH) and all(row.shape == (1, WIDTH) for row in late[1:])


def test_state_and_stop_if_end_requests_with_eos():
    model = NNsight(flat_net())
    compiled = compile_for(model, Monitor(), schema=schema_of(model), strict=True)
    prompts = prompts_of(4, 6)
    always, never = {"threshold": -1e9}, {"threshold": 1e9}
    programs = {"r0": (compiled, {**always, "limit": 2.0}), "r1": (compiled, {**never, "limit": 1.0})}
    tokens, collected, _ = run(model, prompts, programs, max_tokens=6)
    # r0 fires every decode step, so its second stops it: its sampled token becomes EOS.
    assert len(tokens["r0"]) == 3 and tokens["r0"][-1] == EOS and collected["r0"]["stopped"]
    assert [float(v) for v in collected["r0"]["saves"]["seen"]] == [1.0, 2.0]
    assert [float(v) for v in collected["r1"]["saves"]["seen"]] == [0.0] * 5
    assert len(tokens["r1"]) == 6 and not collected["r1"]["stopped"]


def test_holistic_prefill_runs_whole_and_is_refused_when_split():
    model = NNsight(flat_net())
    compiled = compile_for(model, first_row, schema=schema_of(model), strict=True)
    assert compiled.contract.prefill_factorizability is Factorizability.HOLISTIC
    prompts = prompts_of(8)
    tokens, collected, _ = run(model, prompts, {"r0": (compiled, {})}, budget=64)
    assert collected["r0"]["saves"]["first"][0].shape == (WIDTH,)
    bridge = NNEngineRunnerBridge(schema=schema_of(model))
    _, params = prepare_program_request("x", Params(), compiled=compiled, bindings={}, request_id="r0")
    engine = FlatEngine(model._module, bridge, budget=3, max_tokens=4)
    tokens = engine.run(prompts, {"r0": params.extra_args})
    assert tokens["r0"] == [EOS]  # the split request ends at once with its error
    assert not bridge.allow_chunked(bridge.live["r0"].request) and bridge.live["r0"].request.error is not None


def test_a_bad_payload_fails_only_its_request():
    model = NNsight(flat_net())
    schema = schema_of(model)
    compiled = compile_for(model, per_token, schema=schema, strict=True)
    bridge = NNEngineRunnerBridge(schema=schema)
    # A TokenTensor sized for another prompt passes the client (no prompt length there) and fails admission.
    _, params = prepare_program_request("x", Params(), compiled=compiled, bindings={"bias": torch.zeros(3, WIDTH, dtype=torch.float64)}, request_id="r0")
    prompts = prompts_of(5, 5, 4)
    extra = {"r0": params.extra_args, "r1": {PROGRAM_KEY: b"\x93not a payload"}}
    tokens = FlatEngine(model._module, bridge, budget=64, max_tokens=3).run(prompts, extra)
    assert tokens["r0"] == [EOS] and tokens["r1"] == [EOS]
    assert "TokenTensor" in bridge.live["r0"].request.error["message"]
    assert tokens["r2"] == plain_tokens(model, prompts["r2"])[:3]


# vLLM's tuple outputs outside a decoder block, and the residual a decoder block is called with.

PROMPT_LEN = 5  # also the probe's out_features: its bias has as many rows as the step has tokens


class AddNorm(nn.Module):  # like vLLM's RMSNorm called with a residual: returns (normed, residual)
    def __init__(self) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(WIDTH)

    def forward(self, hidden_states: torch.Tensor, residual: torch.Tensor) -> tuple:
        residual = hidden_states + residual
        return self.norm(residual), residual


class BiasedLinear(nn.Module):  # like vLLM's RowParallelLinear: returns (out, bias)
    def __init__(self, out_features: int) -> None:
        super().__init__()
        self.fc = nn.Linear(WIDTH, out_features)

    def forward(self, x: torch.Tensor) -> tuple:
        return self.fc(x), self.fc.bias


class PairNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.tok = nn.Embedding(VOCAB, WIDTH)
        self.trunk = nn.ModuleList(ResidualBlock() for _ in range(2))
        self.closing_norm = AddNorm()
        self.probe = BiasedLinear(PROMPT_LEN)
        self.output_projection = nn.Linear(WIDTH, VOCAB)

    def forward(self, ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        h, residual = self.tok(ids), None
        for block in self.trunk:
            h, residual = block(positions, h, residual)
        h, _ = self.closing_norm(h, residual)
        out, _ = self.probe(h)
        return h + out.mean(-1, keepdim=True)


def pair_net() -> PairNet:
    torch.manual_seed(0)
    return PairNet().double().eval()


@prefill_program
def pair_reads(model):
    save("trunk_in", model.trunk[1].input)
    save("normed", model.closing_norm.output)
    save("probe", model.probe.output)


@prefill_program
def double_trunk_input(model):
    model.trunk[1].input = model.trunk[1].input * 2.0
    save("trunk_out", model.trunk[1].output)


def test_unpack_binding_refuses_negative_shapes_and_missing_bytes():
    with pytest.raises(ValueError, match="negative"):
        _unpack_binding(_Binding(name="v", dtype="float64", shape=(-1, WIDTH), data=b""))
    with pytest.raises(ValueError, match="Empty buffer"):
        _unpack_binding(_Binding(name="v", dtype="float64", shape=(1 << 40,), data=b""))
    with pytest.raises(ValueError, match="Empty buffer"):
        _unpack_binding(_Binding(name="s", dtype="float64", shape=(), data=b""))
    assert _unpack_binding(_Binding(name="v", dtype="float64", shape=(0, WIDTH), data=b"")).shape == (0, WIDTH)


def test_norm_pair_shows_the_normed_slot_and_bias_never_counts_as_a_token_tensor():
    model = NNsight(pair_net())
    prompt = prompts_of(PROMPT_LEN)["r0"]
    compiled = compile_for(model, pair_reads, schema=schema_of(model), strict=True)
    _, collected, _ = run(model, {"r0": prompt}, {"r0": (compiled, {})}, max_tokens=1)
    saves, net, positions = collected["r0"]["saves"], model._module, torch.arange(PROMPT_LEN)
    with torch.no_grad():
        h, residual = net.trunk[0](positions, net.tok(torch.tensor(prompt)), None)
        torch.testing.assert_close(saves["trunk_in"][0], h + residual, rtol=0, atol=1e-12)
        h, residual = net.trunk[1](positions, h, residual)
        normed, _ = net.closing_norm(h, residual)
        torch.testing.assert_close(saves["normed"][0], normed, rtol=0, atol=1e-12)
        torch.testing.assert_close(saves["probe"][0], net.probe(normed)[0], rtol=0, atol=1e-12)


def test_decoder_input_write_reaches_the_block_as_the_whole_stream():
    model = NNsight(pair_net())
    prompt = prompts_of(PROMPT_LEN)["r0"]
    compiled = compile_for(model, double_trunk_input, schema=schema_of(model), strict=True)
    _, collected, _ = run(model, {"r0": prompt}, {"r0": (compiled, {})}, max_tokens=1)
    net, positions = model._module, torch.arange(PROMPT_LEN)
    with torch.no_grad():
        h, residual = net.trunk[0](positions, net.tok(torch.tensor(prompt)), None)
        stream = 2.0 * (h + residual)
        out, residual = net.trunk[1](positions, stream, torch.zeros_like(stream))
    torch.testing.assert_close(collected["r0"]["saves"]["trunk_out"][0], out + residual, rtol=0, atol=1e-12)


def test_a_request_admitted_twice_before_its_first_step_resumes_and_embeddings_are_not_mistaken():
    model = NNsight(flat_net())
    schema = schema_of(model)
    compiled = compile_for(model, pool, schema=schema, strict=True)
    bridge = NNEngineRunnerBridge(schema=schema)
    _, params = prepare_program_request("x", Params(), compiled=compiled, bindings={}, request_id="r0")
    bridge.admit(Req("r0"), params.extra_args, prompt_len=5)
    resumed = Req("r0")  # preempted before it ran: scheduled anew
    bridge.admit(resumed, params.extra_args, prompt_len=5)
    assert resumed.error is None and bridge.live["r0"].request is resumed
    # A prompt given as embeddings is admitted with no length; its prefill must not read as a preemption.
    embedded = Req("e0")
    bridge.admit(embedded, params.extra_args, prompt_len=0)
    bridge.begin_step(make_batch([("e0", 5)], ids=[1] * 5, prefill=[5], done=[0]), model._module)
    bridge.end_step()
    assert embedded.error is None and [group.req_ids for group in bridge.open.values()] == [("e0",)]


def _extend(prompt: list[int], n: int) -> list[int]:
    return [*prompt, *[(7 * i + 3) % (VOCAB - 1) for i in range(n)]]


def assert_near(a, b):
    # A resumed prefill merges a stored accumulator with the rest of the prompt: equal up to summation order.
    assert a.keys() == b.keys()
    for name in a:
        for x, y in zip(a[name], b[name], strict=True):
            torch.testing.assert_close(x, y, rtol=0, atol=1e-10)


@pytest.mark.parametrize("program_", [pool, Rescale()], ids=["streaming-read-only", "stateful-write"])
def test_a_prefill_at_a_cached_prefix_restores_its_checkpoint_and_matches_a_cold_run(program_):
    model = NNsight(flat_net())
    schema = schema_of(model)
    compiled = compile_for(model, program_, schema=schema, strict=True)
    salt = checkpoint_salt_of(prepare_program_request("x", Params(), compiled=compiled, bindings={}, request_id="", schema=schema)[1])
    bridge = NNEngineRunnerBridge(schema=schema, block_size=8)
    turn1 = prompts_of(20)["r0"]
    run(model, {"t1": turn1}, {"t1": (compiled, {})}, bridge=bridge)
    # 20 tokens in blocks of 8: a repeat of the prompt and a longer turn both resume at 16.
    for prompt in (turn1, _extend(turn1, 9)):
        assert bridge.has_checkpoint(salt, prompt)
        warm = run(model, {"t2": prompt}, {"t2": (compiled, {})}, bridge=bridge, cached={"t2": 16})
        cold = run(model, {"t2": prompt}, {"t2": (compiled, {})})
        assert warm[0] == cold[0]
        assert_near(warm[1]["t2"]["saves"], cold[1]["t2"]["saves"])
    assert not bridge.has_checkpoint(salt, _extend(turn1[:5], 30)) and not bridge.has_checkpoint("other", turn1)


def test_a_cached_prefix_with_no_checkpoint_fails_closed():
    model = NNsight(flat_net())
    schema = schema_of(model)
    compiled = compile_for(model, pool, schema=schema, strict=True)
    bridge = NNEngineRunnerBridge(schema=schema, block_size=8)
    turn1 = prompts_of(20)["r0"]
    run(model, {"t1": turn1}, {"t1": (compiled, {})}, bridge=bridge)
    bridge.clear_checkpoints()  # evicted between the client's check and the request's first step
    engine = FlatEngine(model._module, bridge, budget=64, max_tokens=4)
    for cached in (16, 12):  # gone, and never at a block boundary
        tokens = engine.run({"t2": _extend(turn1, 4)}, {"t2": extra_of(compiled, {}, "t2", schema)}, cached={"t2": cached})
        error = engine.requests["t2"].error
        assert tokens["t2"] == [EOS] and error["type_name"] == "CheckpointEvictedError"
        bridge.collect(["t2"], ["t2"])
    # A program whose prefill runs unchanged on any suffix needs no checkpoint.
    steered = compile_for(model, steer(layer=1), schema=schema, strict=True)
    vec = {"vec": torch.ones(WIDTH, dtype=torch.float64), "alpha": 0.5}
    warm = run(model, {"t3": turn1}, {"t3": (steered, vec)}, bridge=bridge, cached={"t3": 16})
    assert warm[0] == run(model, {"t3": turn1}, {"t3": (steered, vec)})[0]


def test_a_prefix_holding_a_block_a_writing_decode_filled_is_never_resumed():
    # vLLM caches the blocks decode fills. A prefill-only write leaves the decode rows unwritten, so a later prompt
    # holding them must not reuse that block, even where another request's prefill stored a checkpoint.
    model = NNsight(flat_net())
    schema = schema_of(model)
    for program_, refused in ((Rescale(), True), (pool, False)):
        compiled = compile_for(model, program_, schema=schema, strict=True)
        bridge = NNEngineRunnerBridge(schema=schema, block_size=8)
        first = prompts_of(13)["r0"]
        generated = run(model, {"a": first}, {"a": (compiled, {})}, bridge=bridge, max_tokens=6)[0]["a"]
        replay = first + generated[:3]  # 16 tokens: block [8, 16) held decode rows in the first request
        run(model, {"c": replay}, {"c": (compiled, {})}, bridge=bridge)  # stores a checkpoint at 16
        engine = FlatEngine(model._module, bridge, budget=64, max_tokens=3)
        tokens = engine.run({"b": _extend(replay, 5)}, {"b": extra_of(compiled, {}, "b", schema)}, cached={"b": 16})
        error = engine.requests["b"].error
        if refused:
            assert error["type_name"] == "CheckpointEvictedError" and "decode step" in error["message"]
        else:
            assert error is None and len(tokens["b"]) == 3


def test_rows_vllm_ran_after_a_writing_request_failed_are_never_resumed():
    # A request that fails at its first step still has the rest of its prompt computed, unwritten, under the shared salt.
    model = NNsight(flat_net())
    schema = schema_of(model)
    compiled = compile_for(model, Rescale(), schema=schema, strict=True)
    bridge = NNEngineRunnerBridge(schema=schema, block_size=8)
    turn1 = prompts_of(20)["r0"]
    run(model, {"t1": turn1}, {"t1": (compiled, {})}, bridge=bridge)
    bridge.clear_checkpoints()
    turn2 = _extend(turn1, 12)  # 32 tokens: fails at 16, then vLLM fills blocks [16, 24) and [24, 32) unwritten
    failed = run(model, {"t2": turn2}, {"t2": (compiled, {})}, bridge=bridge, cached={"t2": 16})
    assert failed[0]["t2"] == [EOS]
    run(model, {"t2": turn2}, {"t2": (compiled, {})}, bridge=bridge)  # the cold retry stores a checkpoint at 24
    engine = FlatEngine(model._module, bridge, budget=64, max_tokens=3)
    engine.run({"t3": _extend(turn2, 5)}, {"t3": extra_of(compiled, {}, "t3", schema)}, cached={"t3": 24})
    assert "failed request" in engine.requests["t3"].error["message"]
    # Blocks before the failure point were written by a prefill and stay usable once a checkpoint is stored there again.
    run(model, {"t1": turn1}, {"t1": (compiled, {})}, bridge=bridge)
    warm = run(model, {"t4": _extend(turn1, 3)}, {"t4": (compiled, {})}, bridge=bridge, cached={"t4": 16})
    assert len(warm[0]["t4"]) == 4 and EOS not in warm[0]["t4"]


def _preempt(bridge, extra, rid, prompt):
    # vLLM frees a preempted request's KV and schedules it anew: the runner admits it again.
    request = Req(rid)
    bridge.admit(request, extra, prompt_len=len(prompt), prompt_token_ids=prompt)
    return request


@pytest.mark.parametrize("program_", [pool, dump], ids=["pooled", "per-token"])
def test_a_request_preempted_mid_prefill_starts_over_cleanly(program_):
    model = NNsight(flat_net())
    schema = schema_of(model)
    compiled = compile_for(model, program_, schema=schema, strict=True)
    prompt = prompts_of(10)["r0"]
    reference = run(model, {"r0": prompt}, {"r0": (compiled, {})}, max_tokens=3)
    bridge, extra = NNEngineRunnerBridge(schema=schema), extra_of(compiled, {}, "r0", schema)
    engine, prompts = FlatEngine(model._module, bridge, budget=64, max_tokens=3), {"r0": prompt}
    requests = {"r0": _preempt(bridge, extra, "r0", prompt)}
    computed, tokens = {"r0": 0}, {"r0": []}
    engine._step([("r0", 4)], prompts, computed, tokens, requests)  # the first chunk
    requests["r0"], computed["r0"] = _preempt(bridge, extra, "r0", prompt), 0
    for rows in ([("r0", 10)], [("r0", 1)], [("r0", 1)]):
        engine._step(rows, prompts, computed, tokens, requests)
    assert requests["r0"].error is None and tokens["r0"] == reference[0]["r0"]
    assert_same(bridge.collect(["r0"], ["r0"])["r0"]["saves"], reference[1]["r0"]["saves"])


@pytest.mark.parametrize("cached", [0, 4], ids=["cold", "after-a-cache-hit"])
def test_a_read_only_request_preempted_mid_decode_resumes_and_a_writing_one_fails(cached):
    model = NNsight(flat_net())
    schema = schema_of(model)
    compiled = compile_for(model, Monitor(), schema=schema, strict=True)
    bindings = {"threshold": -1e9, "limit": 100.0}  # fires every decode step: `seen` counts them
    prompt = prompts_of(6)["r0"]
    reference = run(model, {"r0": prompt}, {"r0": (compiled, bindings)}, max_tokens=5)
    bridge, extra = NNEngineRunnerBridge(schema=schema), extra_of(compiled, bindings, "r0", schema)
    engine = FlatEngine(model._module, bridge, budget=64, max_tokens=5)
    requests = {"r0": _preempt(bridge, extra, "r0", prompt)}
    computed, tokens = {"r0": cached}, {"r0": []}  # a program needing no checkpoint may start at a cached prefix
    for rows in ([("r0", 6 - cached)], [("r0", 1)], [("r0", 1)]):
        engine._step(rows, {"r0": prompt}, computed, tokens, requests)
    requests["r0"] = _preempt(bridge, extra, "r0", prompt)
    # The recompute is one prefill of the prompt and the tokens generated so far, in two chunks here.
    resumed, computed["r0"] = {"r0": prompt + tokens["r0"]}, 0
    for rows in ([("r0", 4)], [("r0", 5)], [("r0", 1)]):
        engine._step(rows, resumed, computed, tokens, requests)
    assert requests["r0"].error is None and tokens["r0"] == reference[0]["r0"]
    assert_same(bridge.collect(["r0"], ["r0"])["r0"]["saves"], reference[1]["r0"]["saves"])
    # A steered request's recompute would write its KV unsteered: it fails instead.
    steered = compile_for(model, steer(layer=1), schema=schema, strict=True)
    vec = {"vec": torch.ones(WIDTH, dtype=torch.float64), "alpha": 0.5}
    extra = extra_of(steered, vec, "s0", schema)
    requests, computed, tokens = {"s0": _preempt(bridge, extra, "s0", prompt)}, {"s0": 0}, {"s0": []}
    for rows in ([("s0", 6)], [("s0", 1)]):
        engine._step(rows, {"s0": prompt}, computed, tokens, requests)
    requests["s0"] = _preempt(bridge, extra, "s0", prompt)
    assert "would not reproduce" in requests["s0"].error["message"]


def test_prompt_logprobs_are_refused_before_the_request_joins_a_group():
    model = NNsight(flat_net())
    schema = schema_of(model)
    compiled = compile_for(model, pool, schema=schema, strict=True)
    with pytest.raises(ValueError, match="prompt_logprobs"):
        prepare_program_request("x", type("Logprobs", (Params,), {"prompt_logprobs": 1})(), compiled=compiled, bindings={}, request_id="")
    bridge = NNEngineRunnerBridge(schema=schema)
    _, params = prepare_program_request("x", Params(), compiled=compiled, bindings={}, request_id="r0")
    asks, plain = Req("r0"), Req("r1")
    bridge.admit(asks, params.extra_args, prompt_len=4, prompt_logprobs=0)
    bridge.admit(plain, params.extra_args, prompt_len=4)
    bridge.begin_step(make_batch([("r0", 4), ("r1", 4)], ids=[1] * 8, prefill=[4, 4], done=[0, 0]), model._module)
    bridge.end_step()
    assert "prompt_logprobs" in asks.error["message"] and plain.error is None
    assert [group.req_ids for group in bridge.open.values()] == [("r1",)]
