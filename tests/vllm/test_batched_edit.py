"""``model.edit(batched=True)``: one worker per step over the requests running an edit.

CPU only, no engine. A toy flat-token model (``[total_tokens, d]``, as vLLM
lays a step out) runs under the real ``VLLMInterleaver``/``VLLMBatcher``/
``Coalescer`` and ``PPInterleaver``, and the runner's ``Requests`` table is
driven step by step the way ``NNsightGPUModelRunner`` drives it. Each case runs
the same steps twice, once with the edit installed per request and once
batched, and compares the model's output and every request's values bitwise.
"""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

pytest.importorskip("vllm")

import nnsight  # noqa: E402
from nnsight.intervention.coalesce import Coalescer  # noqa: E402
from nnsight.intervention.interleaver import Mediator  # noqa: E402
from nnsight.modeling.vllm import store  # noqa: E402
from nnsight.modeling.vllm.batched import Gathered  # noqa: E402
from nnsight.modeling.vllm.batching import VLLMBatcher  # noqa: E402
from nnsight.modeling.vllm.coalesce import tokenwise  # noqa: E402
from nnsight.modeling.vllm.interleaver import VLLMInterleaver  # noqa: E402
from nnsight.modeling.vllm.model_runners import GPUModelRunner as runner_module  # noqa: E402
from nnsight.modeling.vllm.model_runners.GPUModelRunner import Requests  # noqa: E402
from nnsight.modeling.vllm.pp import PPModuleMap  # noqa: E402
from nnsight.modeling.vllm.pp_interleaver import PPInterleaver  # noqa: E402
from nnsight.modeling.vllm.pp_transport import Kept  # noqa: E402
from nnsight.modeling.vllm.tracer import VLLMTracer  # noqa: E402
from nnsight.tracing.tracer import _local, inc  # noqa: E402

D, VOCAB = 8, 13


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.mix = nn.Linear(D, D)

    def forward(self, x):
        return torch.tanh(self.mix(x))


class Net(nn.Module):
    """Token-wise layers over a flat slab; ``layers`` is which of them this stage runs."""

    def __init__(self, layers=range(4)):
        super().__init__()
        torch.manual_seed(0)
        self.decoder_blocks = nn.ModuleList([Block() for _ in range(4)])
        self.output_projection = nn.Linear(D, VOCAB)
        self.layers = list(layers)

    def forward(self, x):
        for i in self.layers:
            x = self.decoder_blocks[i](x)
        return x


class Engine:
    """One engine (or one pipeline stage of one) and its request table."""

    def __init__(self, monkeypatch, interleaver=None, layers=range(4), pp=False):
        monkeypatch.setattr(runner_module, "loads", lambda payload, persistent_objects: payload)
        if not getattr(_local, "depth", 0):
            inc()  # the runner opens a trace scope on its thread; so does this
        interleaver = interleaver or VLLMInterleaver()
        self.model = nnsight.NNsight(Net(layers), interleaver=interleaver)
        interleaver.batcher = VLLMBatcher(None)
        interleaver.shared = True
        interleaver.defer_exceptions = True
        interleaver.coalescer = Coalescer(tokenwise())
        interleaver.coalescer.register(store.EXPORTS, "span")
        self.interleaver = interleaver
        self.requests = Requests(
            release=interleaver.finished if pp else None,
            enrol=interleaver.enrol if pp else None,
            serve=interleaver.serve if pp else None,
        )
        self.tracer = object.__new__(VLLMTracer)

    def install(self, rid, source, batched, **lcls):
        template = Mediator(compile(source, f"<{rid}>", "exec"), {"torch": torch, "nnsight": nnsight}, {"model": self.model, "tracer": self.tracer, **lcls})
        self.requests.register(rid, template, {}, batched=batched)

    def arrive(self, req_id, edits=(), trace=None):
        extra = {"nnsight_registrations": list(edits)}
        if trace is not None:
            extra["nnsight_mediator"] = Mediator(compile(trace, f"<{req_id}>", "exec"), {"torch": torch, "nnsight": nnsight}, {"model": self.model})
        params = SimpleNamespace(eos_token_id=None, extra_args=extra)
        self.requests.add([SimpleNamespace(req_id=req_id, sampling_params=params)], {})

    def step(self, spans, x):
        self.interleaver.mediators = []
        with self.interleaver:
            self.requests.scope(self.model, spans)
            return self.model._module(x)

    def finish(self, *req_ids):
        self.requests.harvest(set(req_ids))
        return {rid: self.requests.requests[rid] for rid in req_ids if rid in self.requests.requests}


def registered(request):
    """What the request's registered edits sent it, name -> value."""
    saves = {}
    for taken in request.harvested.values():
        assert taken["error"] is None, taken["error"]
        saves.update(taken["saves"])
    return saves


# A prefill of three prompts of different lengths, then two decode steps; the
# shortest request finishes after the first decode.
PREFILL = [("a", 3), ("b", 5), ("c", 2)]
DECODE = [[("a", 1), ("b", 1), ("c", 1)], [("a", 1), ("b", 1)]]


def run(monkeypatch, per_request, batched, schedule=None, **lcls):
    """Run the schedule with the edit installed per request, then batched; return both."""
    schedule = schedule or [PREFILL, *DECODE]
    torch.manual_seed(1)
    inputs = [torch.randn(sum(n for _, n in spans), D) for spans in schedule]
    results = []
    for source, is_batched in ((per_request, False), (batched, True)):
        engine = Engine(monkeypatch)
        engine.install("edit", source, is_batched, **lcls)
        for req_id, _ in schedule[0]:
            engine.arrive(req_id, edits=["edit"])
        outputs, finished = [], {}
        for spans, x in zip(schedule, inputs):
            outputs.append(engine.step(spans, x))
        for req_id, _ in schedule[0]:
            finished.update(engine.finish(req_id))
        results.append((outputs, {rid: registered(request) for rid, request in finished.items()}))
    return results


def assert_same(left, right):
    if isinstance(left, torch.Tensor):
        assert torch.equal(left, right), (left, right)
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            assert_same(a, b)
    else:
        assert left.keys() == right.keys()
        for key in left:
            assert_same(left[key], right[key])


@torch.no_grad()
def test_token_norm_steering_matches_per_request(monkeypatch):
    per_request = """
for step in tracer.all():
    h = model.decoder_blocks[1].output
    h[:] = h + 0.5 * h.norm(dim=-1, keepdim=True) * direction
"""
    batched = """
h = model.decoder_blocks[1].output
h[:] = h + 0.5 * h.norm(dim=-1, keepdim=True) * direction
tracer.batch.save("last", model.decoder_blocks[3].output[tracer.batch.ends])
"""
    direction = torch.randn(D)
    (ref_out, _), (out, saves) = run(monkeypatch, per_request, batched, direction=direction)
    assert_same(ref_out, out)
    clean = run(monkeypatch, "pass", "pass")[0][0]
    assert not torch.equal(clean[0], out[0])  # the steering landed
    # `save` replaces each step, so a request keeps its last step's row.
    for rid, row, last_step in (("a", 0, 2), ("b", 1, 2), ("c", 2, 1)):
        assert torch.equal(saves[rid]["last"], out[last_step][row])


@torch.no_grad()
def test_chunked_logit_lens_matches_per_request(monkeypatch):
    # Four layers read at the last token, unembedded two layers per call.
    per_request = """
lens = nnsight.save(list())
for step in tracer.all():
    hs = [model.decoder_blocks[i].output[-1] for i in range(4)]
    lens.append(torch.cat([model.output_projection(torch.stack(hs[c:c + 2])) for c in (0, 2)]))
"""
    batched = """
batch = tracer.batch
hs = [model.decoder_blocks[i].output[batch.ends] for i in range(4)]
chunks = [model.output_projection(torch.cat(hs[c:c + 2])).view(2, batch.size, -1) for c in (0, 2)]
batch.append("lens", torch.cat(chunks), dim=1)
"""
    (ref_out, ref_saves), (out, saves) = run(monkeypatch, per_request, batched)
    assert_same(ref_out, out)
    assert_same(ref_saves, saves)
    assert [len(saves[rid]["lens"]) for rid in "abc"] == [3, 3, 2]


@torch.no_grad()
def test_conditional_monitor_with_a_device_mask_matches_per_request(monkeypatch):
    # The flag stays a tensor: no .item(), no Python branch on it.
    per_request = """
flags = nnsight.save(list())
for step in tracer.all():
    h = model.decoder_blocks[1].output
    flag = (h[-1] * probe).sum(-1) > 0
    h[:] = h + flag.to(h.dtype) * direction
    flags.append(flag)
"""
    batched = """
batch = tracer.batch
h = model.decoder_blocks[1].output
flag = (h[batch.ends] * probe).sum(-1) > 0
h[:] = h + flag.to(h.dtype)[batch.token_to_req].unsqueeze(-1) * direction
batch.append("flags", flag)
"""
    torch.manual_seed(3)
    probe, direction = torch.randn(D), torch.randn(D)
    (ref_out, ref_saves), (out, saves) = run(monkeypatch, per_request, batched, probe=probe, direction=direction)
    assert_same(ref_out, out)
    assert_same(ref_saves, saves)
    flags = torch.stack([flag for rid in "abc" for flag in saves[rid]["flags"]])
    assert 0 < int(flags.sum()) < len(flags)  # both branches taken


@torch.no_grad()
def test_state_and_append_follow_each_request_across_steps(monkeypatch):
    # A running sum per request kept in batch.state, saved every step.
    per_request = """
seen = nnsight.save(list())
total = None
for step in tracer.all():
    h = model.decoder_blocks[2].output[-1]
    total = h if total is None else total + h
    seen.append(total)
"""
    batched = """
batch = tracer.batch
h = model.decoder_blocks[2].output[batch.ends]
for i, rid in enumerate(batch.req_ids):
    batch.state[rid] = h[i] if rid not in batch.state else batch.state[rid] + h[i]
batch.append("seen", torch.stack([batch.state[rid] for rid in batch.req_ids]))
"""
    (ref_out, ref_saves), (out, saves) = run(monkeypatch, per_request, batched)
    assert_same(ref_saves, saves)


@torch.no_grad()
def test_a_mixed_step_keeps_every_tenant_apart(monkeypatch):
    # [unhooked, edit A, traced, edit A, unhooked, edit B] in one step: A's two
    # requests are not adjacent, so its worker's span is gathered and scattered.
    edit_a = """
h = model.decoder_blocks[1].output
h[:] = h + 1
"""
    edit_b = """
model.decoder_blocks[1].output = model.decoder_blocks[1].output * 2
"""
    trace = """
seen = nnsight.save(model.decoder_blocks[1].output.clone())
model.decoder_blocks[2].output[:] = 0
"""
    spans = [("u0", 2), ("a1", 3), ("t2", 2), ("a3", 1), ("u4", 2), ("b5", 4)]
    torch.manual_seed(2)
    x = torch.randn(sum(n for _, n in spans), D)

    def mixed(batched):
        engine = Engine(monkeypatch)
        engine.install("A", edit_a, batched)
        engine.install("B", edit_b, batched)
        engine.arrive("u0")
        engine.arrive("a1", edits=["A"])
        engine.arrive("t2", trace=trace)
        engine.arrive("a3", edits=["A"])
        engine.arrive("u4")
        engine.arrive("b5", edits=["B"])
        out = engine.step(spans, x)
        if batched:
            (a_group, b_group) = engine.requests.groups
            assert [r.id for r in a_group.members] == ["a1", "a3"] and isinstance(a_group.batch_group, tuple)
            assert [r.id for r in b_group.members] == ["b5"]
        return out, engine.requests.requests["t2"].saves()["seen"]

    ref_out, ref_seen = mixed(False)
    out, seen = mixed(True)
    assert torch.equal(ref_out, out)
    assert torch.equal(ref_seen, seen)
    # The unhooked rows are what the model gives with nothing installed.
    clean = Engine(monkeypatch).step(spans, x)
    assert torch.equal(out[0:2], clean[0:2]) and torch.equal(out[8:10], clean[8:10])
    assert not torch.equal(out[2:5], clean[2:5]) and not torch.equal(out[7:8], clean[7:8])
    assert not torch.equal(out[10:], clean[10:])


@torch.no_grad()
def test_a_write_after_a_module_call_reaches_gathered_rows(monkeypatch):
    # A's requests are not adjacent, so its rows are a gathered copy; the block
    # calls the head on them and only then writes, after it parked on the call.
    edit = """
h = model.decoder_blocks[1].output
p = model.output_projection(h)
h[:] = h + p.sum(-1, keepdim=True)
"""
    spans = [("a1", 3), ("u", 2), ("a3", 2)]
    torch.manual_seed(5)
    x = torch.randn(7, D)

    def mixed(batched):
        engine = Engine(monkeypatch)
        engine.install("A", edit, batched)
        engine.arrive("a1", edits=["A"])
        engine.arrive("u")
        engine.arrive("a3", edits=["A"])
        out = engine.step(spans, x)
        if batched:
            (group,) = engine.requests.groups
            assert hasattr(group.batch_group, "index")  # gathered, not one range
        return out

    ref_out, out = mixed(False), mixed(True)
    assert torch.equal(ref_out, out)
    clean = Engine(monkeypatch).step(spans, x)
    assert not torch.equal(out[0:3], clean[0:3]) and not torch.equal(out[5:7], clean[5:7])
    assert torch.equal(out[3:5], clean[3:5])


def test_the_worker_forwards_batched_to_its_runner():
    from nnsight.modeling.vllm.workers.GPUWorker import NNsightGPUWorker

    calls = []
    worker = NNsightGPUWorker.__new__(NNsightGPUWorker)
    worker.model_runner = SimpleNamespace(nnsight_register=lambda *args, **kwargs: calls.append((args, kwargs)))
    # As `Registration` calls it over collective_rpc: positional, batched then vectorized last.
    worker.nnsight_register("registration-1", b"payload", "steer", True)
    worker.nnsight_register("registration-2", b"payload")
    worker.nnsight_register("registration-3", b"payload", None, False, True)
    assert calls == [
        (("registration-1", b"payload"), {"name": "steer", "batched": True, "vectorized": False}),
        (("registration-2", b"payload"), {"name": None, "batched": False, "vectorized": False}),
        (("registration-3", b"payload"), {"name": None, "batched": False, "vectorized": True}),
    ]


@torch.no_grad()
def test_a_request_with_a_trace_too_runs_the_edit_in_a_worker_of_its_own(monkeypatch):
    engine = Engine(monkeypatch)
    engine.install("A", "h = model.decoder_blocks[1].output\nh[:] = h + 1\n", True)
    engine.arrive("x", edits=["A"])
    engine.arrive("y", edits=["A"], trace="seen = nnsight.save(model.decoder_blocks[1].output.clone())\n")
    engine.arrive("z", edits=["A"])
    engine.step([("x", 2), ("y", 2), ("z", 2)], torch.zeros(6, D))
    groups = sorted([[r.id for r in g.members] for g in engine.requests.groups])
    assert groups == [["x", "z"], ["y"]]
    # The trace reads what the edit left in its rows.
    seen = engine.requests.requests["y"].saves()["seen"]
    clean = Engine(monkeypatch)
    clean.arrive("y", trace="seen = nnsight.save(model.decoder_blocks[1].output.clone())\n")
    clean.step([("y", 2)], torch.zeros(2, D))
    assert torch.equal(seen, clean.requests.requests["y"].saves()["seen"] + 1)


@torch.no_grad()
def test_an_error_reaches_every_request_of_the_group_and_no_other(monkeypatch):
    engine = Engine(monkeypatch)
    engine.install("bad", "h = model.decoder_blocks[1].output\nraise RuntimeError('probe failed')\n", True)
    engine.install("good", "tracer.batch.save('h', model.decoder_blocks[1].output[tracer.batch.ends])\n", True)
    for rid, edit in (("p", "bad"), ("q", "good"), ("r", "bad")):
        engine.arrive(rid, edits=[edit])
    engine.arrive("s", trace="seen = nnsight.save(model.decoder_blocks[3].output)\n")
    spans = [("p", 2), ("q", 2), ("r", 2), ("s", 2)]
    x = torch.randn(8, D)
    out = engine.step(spans, x)
    done = engine.finish("p", "q", "r")
    for rid in ("p", "r"):
        (taken,) = done[rid].harvested.values()
        assert "probe failed" in str(taken["error"])
    assert registered(done["q"])["h"].shape == (D,)
    clean = Engine(monkeypatch).step(spans, x)
    assert torch.equal(out, clean)
    assert torch.equal(engine.requests.requests["s"].saves()["seen"], clean[6:8])


@torch.no_grad()
def test_a_plain_save_in_a_batched_edit_is_reported(monkeypatch):
    engine = Engine(monkeypatch)
    engine.install("A", "h = nnsight.save(model.decoder_blocks[1].output)\n", True)
    engine.arrive("p", edits=["A"])
    engine.step([("p", 2)], torch.zeros(2, D))
    (taken,) = engine.finish("p")["p"].harvested.values()
    assert "tracer.batch.save" in str(taken["error"])


@torch.no_grad()
def test_export_is_one_write_with_a_handle_per_request(monkeypatch, tmp_path):
    writes = []

    def put(packed, shapes, **tags):
        path = tmp_path / f"{len(writes)}.bin"
        path.write_bytes(packed.contiguous().numpy().tobytes())
        writes.append(packed.clone())
        return [{"file": str(path), "offset": 0, "shape": list(shapes[0]), "dtype": str(packed.dtype), **tags}]

    monkeypatch.setattr(store, "put", put)
    engine = Engine(monkeypatch)
    engine.install("A", "tracer.batch.save('acts', tracer.batch.export(model.decoder_blocks[2]))\n", True)
    for rid in ("p", "q", "r"):
        engine.arrive(rid, edits=["A"])
    engine.step([("p", 3), ("q", 1), ("r", 2)], torch.randn(6, D))
    assert len(writes) == 1
    done = engine.finish("p", "q", "r")
    for rid, (start, length) in zip("pqr", [(0, 3), (3, 1), (4, 2)]):
        assert torch.equal(store.read(registered(done[rid])["acts"]), writes[0][start : start + length])


def _stage(monkeypatch, rank):
    module_map = PPModuleMap(2)
    module_map.set_derived_owners(
        {"decoder_blocks.0": 0, "decoder_blocks.1": 0, "decoder_blocks.2": 1, "decoder_blocks.3": 1, "output_projection": 1}
    )
    link = SimpleNamespace(peers=[1 - rank], world=2, drop=lambda req: None, kept=Kept())
    interleaver = PPInterleaver(module_map, link, rank, torch.device("cpu"))
    return Engine(monkeypatch, interleaver=interleaver, layers=[0, 1] if rank == 0 else [2, 3], pp=True)


@torch.no_grad()
def test_pipeline_stages_send_one_entry_per_group_and_elide_exports(monkeypatch):
    # Stage 0 holds layers 0-1, stage 1 layers 2-3 and the head. The block reads
    # layer 1, unembeds it with the head, and writes into layer 3; and it exports
    # layer 2, which stage 0 does not hold, so stage 0 neither waits nor sends.
    exported = []
    monkeypatch.setattr(store, "put", lambda packed, shapes, **tags: exported.append((packed.clone(), tags)) or [{"key": tags["key"]}])
    per_request = """
h1 = model.decoder_blocks[1].output[-1:]
top = model.output_projection(h1)[:, :D]
h3 = model.decoder_blocks[3].output
h3[:] = h3 + top
"""
    batched = """
batch = tracer.batch
h1 = model.decoder_blocks[1].output[batch.ends]
top = model.output_projection(h1)[:, :D]
handles = batch.export(model.decoder_blocks[2])
h3 = model.decoder_blocks[3].output
h3[:] = h3 + top[batch.token_to_req]
batch.save("h1", h1)
"""
    spans = [("p", 3), ("q", 2), ("r", 4)]
    torch.manual_seed(4)
    x = torch.randn(9, D)
    results = []
    for source, is_batched in ((per_request, False), (batched, True)):
        first, last = _stage(monkeypatch, 0), _stage(monkeypatch, 1)
        for engine in (first, last):
            engine.install("edit", source, is_batched, D=D)
            for rid, _ in spans:
                engine.arrive(rid, edits=["edit"])
        middle = first.step(spans, x)
        entries = first.interleaver.flush_forward()
        last.interleaver.receive(entries, forward=True)
        out = last.step(spans, middle)
        results.append((out, entries, last, len(exported)))
        exported.clear()
    (ref_out, ref_entries, _, _), (out, entries, last, exports) = results
    assert torch.equal(ref_out, out)
    # Per request: one entry per request for layer 1. Batched: one for the group.
    assert len(ref_entries) == 3 and len(entries) == 1
    assert all(entry[4].endswith("decoder_blocks.1.output") for entry in entries)
    # Layer 2 written once, by its owner, and never sent across.
    assert exports == 1
    (group,) = last.requests.groups
    assert [r.id for r in group.members] == ["p", "q", "r"]


@torch.no_grad()
def test_a_group_closed_by_one_finished_request_still_takes_the_later_stage_values(monkeypatch):
    # Stage 0's group reads layer 3, which stage 1 holds, so it waits for
    # stage 1's values to come back. When one of its requests finishes before
    # the next step, the group is closed then; it takes the values that came
    # back first, and the other request's state holds them.
    edit = """
batch = tracer.batch
h3 = model.decoder_blocks[3].output[batch.ends]
for i, rid in enumerate(batch.req_ids):
    batch.state[rid] = h3[i]
"""
    spans = [("p", 2), ("q", 3)]
    first, last = _stage(monkeypatch, 0), _stage(monkeypatch, 1)
    for engine in (first, last):
        engine.install("edit", edit, True)
        for rid, _ in spans:
            engine.arrive(rid, edits=["edit"])
    middle = first.step(spans, torch.randn(5, D))
    last.interleaver.receive(first.interleaver.flush_forward(), forward=True)
    out = last.step(spans, middle)
    (group,) = first.requests.groups
    first.interleaver.receive(last.interleaver.flush_backward([group.name]), forward=False)
    first.finish("p")
    assert first.requests.groups == []
    assert torch.equal(first.requests.state["edit"]["q"], out[4])
    assert torch.equal(first.requests.state["edit"]["q"], last.requests.state["edit"]["q"])


@torch.no_grad()
@pytest.mark.parametrize("pp", [False, True])
def test_export_of_more_than_one_tensor_is_refused_on_one_engine_and_on_the_owning_stage(monkeypatch, pp):
    monkeypatch.setattr(store, "put", lambda packed, shapes, **tags: [{"key": tags.get("key")}])
    engine = _stage(monkeypatch, 1) if pp else Engine(monkeypatch)
    engine.install("A", "tracer.batch.export(model.decoder_blocks[2], select=lambda out: (out, out))\n", True)
    engine.arrive("p", edits=["A"])
    engine.step([("p", 2)], torch.randn(2, D))
    (taken,) = engine.finish("p")["p"].harvested.values()
    assert "batch.export takes one tensor" in str(taken["error"])


def step_once(monkeypatch, edits, members, spans, x, batched):
    """One step over ``spans``; ``members`` maps a request id to the edit it runs."""
    engine = Engine(monkeypatch)
    for name, source in edits.items():
        engine.install(name, source, batched)
    for rid, _ in spans:
        engine.arrive(rid, edits=[members[rid]] if rid in members else [])
    return engine, engine.step(spans, x)


@torch.no_grad()
def test_a_skip_over_gathered_rows_matches_per_request(monkeypatch):
    # A's requests sit on either side of B's, so A's rows are gathered and B's
    # are one range; every request skips layer 1, so the replacements tile the step.
    edits = {
        "A": "model.decoder_blocks[1].skip(model.decoder_blocks[0].output * 2)\n",
        "B": "model.decoder_blocks[1].skip(model.decoder_blocks[0].output * 3)\n",
    }
    members = {"a1": "A", "b2": "B", "a3": "A"}
    spans = [("a1", 3), ("b2", 2), ("a3", 1)]
    torch.manual_seed(6)
    x = torch.randn(6, D)
    _, ref_out = step_once(monkeypatch, edits, members, spans, x, batched=False)
    engine, out = step_once(monkeypatch, edits, members, spans, x, batched=True)
    assert isinstance(engine.requests.groups[0].batch_group, Gathered)
    assert torch.equal(ref_out, out)
    assert not torch.equal(out, Engine(monkeypatch).step(spans, x))


@torch.no_grad()
def test_a_replacement_of_gathered_rows_matches_per_request(monkeypatch):
    edits = {"A": "model.decoder_blocks[1].output = model.decoder_blocks[1].output * 2 + 1\n"}
    members = {"a1": "A", "a3": "A"}
    spans = [("a1", 3), ("u", 2), ("a3", 2)]
    torch.manual_seed(7)
    x = torch.randn(7, D)
    _, ref_out = step_once(monkeypatch, edits, members, spans, x, batched=False)
    engine, out = step_once(monkeypatch, edits, members, spans, x, batched=True)
    assert isinstance(engine.requests.groups[0].batch_group, Gathered)
    assert torch.equal(ref_out, out)
    clean = Engine(monkeypatch).step(spans, x)
    assert torch.equal(out[3:5], clean[3:5]) and not torch.equal(out[5:7], clean[5:7])


@torch.no_grad()
def test_save_spans_sends_each_request_its_own_tokens(monkeypatch):
    edits = {"A": "tracer.batch.save_spans('h', model.decoder_blocks[3].output)\n"}
    spans = [("p", 3), ("u", 2), ("q", 2)]
    engine, out = step_once(monkeypatch, edits, {"p": "A", "q": "A"}, spans, torch.randn(7, D), batched=True)
    done = engine.finish("p", "q")
    assert torch.equal(registered(done["p"])["h"], out[0:3])
    assert torch.equal(registered(done["q"])["h"], out[5:7])


def file_store(monkeypatch, tmp_path):
    """Make ``store.put`` write each packed tensor to a file of its own; return the tensors written."""
    writes = []

    def put(packed, shapes, **tags):
        path = tmp_path / f"{len(writes)}.bin"
        path.write_bytes(packed.contiguous().numpy().tobytes())
        writes.append(packed.clone())
        return [{"file": str(path), "offset": 0, "shape": list(shapes[0]), "dtype": str(packed.dtype), **tags}]

    monkeypatch.setattr(store, "put", put)
    return writes


@torch.no_grad()
def test_export_by_request_writes_one_row_per_request(monkeypatch, tmp_path):
    writes = file_store(monkeypatch, tmp_path)
    source = (
        "select = lambda out, ends=tracer.batch.ends: out[ends]\n"
        "tracer.batch.save('acts', tracer.batch.export(model.decoder_blocks[2], select=select, rows='requests'))\n"
        "tracer.batch.save('last', model.decoder_blocks[2].output[tracer.batch.ends])\n"
    )
    spans = [("p", 3), ("q", 1), ("r", 2)]
    engine, _ = step_once(monkeypatch, {"A": source}, {"p": "A", "q": "A", "r": "A"}, spans, torch.randn(6, D), batched=True)
    assert len(writes) == 1 and writes[0].shape == (3, D)
    done = engine.finish("p", "q", "r")
    for i, rid in enumerate("pqr"):
        saves = registered(done[rid])
        assert torch.equal(store.read(saves["acts"]), writes[0][i : i + 1])
        assert torch.equal(store.read(saves["acts"])[0], saves["last"])


@torch.no_grad()
@pytest.mark.parametrize("pp", [False, True])
@pytest.mark.parametrize("select", ["lambda out: out[:1]", "lambda out: out.sum()"])
def test_export_of_the_wrong_rows_is_refused_before_anything_is_written(monkeypatch, pp, select):
    written = []
    monkeypatch.setattr(store, "put", lambda packed, shapes, **tags: written.append(packed) or [{"key": tags.get("key")}])
    engine = _stage(monkeypatch, 1) if pp else Engine(monkeypatch)
    engine.install("A", f"tracer.batch.export(model.decoder_blocks[2], select={select})\n", True)
    for rid in "pq":
        engine.arrive(rid, edits=["A"])
    engine.step([("p", 2), ("q", 3)], torch.randn(5, D))
    done = engine.finish("p", "q")
    for rid in "pq":
        (taken,) = done[rid].harvested.values()
        assert taken["error"]["type_name"] == "ValueError"
        assert "one row per token" in taken["error"]["message"]
    assert written == []


@torch.no_grad()
def test_state_goes_when_its_request_finishes_or_the_edit_is_cleared(monkeypatch):
    engine = Engine(monkeypatch)
    engine.install("A", """
h = model.decoder_blocks[1].output[tracer.batch.ends]
for i, rid in enumerate(tracer.batch.req_ids):
    tracer.batch.state[rid] = h[i]
tracer.batch.save("h", h)
""", True)
    for rid in "pq":
        engine.arrive(rid, edits=["A"])
    engine.step([("p", 2), ("q", 2)], torch.randn(4, D))
    engine.finish("p")
    assert "p" in engine.requests.requests  # harvested, not yet collected
    assert set(engine.requests.state["A"]) == {"q"}
    engine.requests.unregister("A")
    assert "A" not in engine.requests.state


@torch.no_grad()
def test_a_stop_on_one_step_does_not_hide_an_error_on_a_later_one(monkeypatch):
    engine = Engine(monkeypatch)
    engine.install("A", """
h = model.decoder_blocks[1].output
rid = tracer.batch.req_ids[0]
if rid not in tracer.batch.state:
    tracer.batch.state[rid] = True
    tracer.stop()
raise RuntimeError("probe failed")
""", True)
    engine.arrive("p", edits=["A"])
    engine.step([("p", 2)], torch.randn(2, D))
    engine.step([("p", 1)], torch.randn(1, D))
    (taken,) = engine.finish("p")["p"].harvested.values()
    assert taken["error"]["type_name"] == "RuntimeError"


@torch.no_grad()
def test_tracer_batch_is_refused_outside_a_batched_edit(monkeypatch):
    engine = Engine(monkeypatch)
    engine.install("A", "h = model.decoder_blocks[1].output\nsize = tracer.batch.size\n", False)
    engine.arrive("p", edits=["A"])
    engine.step([("p", 2)], torch.randn(2, D))
    (taken,) = engine.finish("p")["p"].harvested.values()
    assert "model.edit(batched=True)" in taken["error"]["message"]


def test_batched_is_refused_with_serve():
    from nnsight.modeling.vllm import VLLM

    with pytest.raises(NotImplementedError, match="serve="):
        VLLM.edit(SimpleNamespace(), batched=True, serve="http://localhost:1")


@torch.no_grad()
def test_a_batched_edit_on_a_live_engine_matches_per_request(vllm_gpt2_uncached):
    model = vllm_gpt2_uncached
    prompts = ["The Eiffel Tower is in", "Hello world", "A long time ago in a galaxy far away"]
    steps = 4

    def generate():
        outputs = model.generate(prompts, max_tokens=steps, temperature=0.0, ignore_eos=True)
        return outputs, [list(output.outputs[0].token_ids) for output in outputs]

    with model.edit() as (tracer, edit):
        last, samples = nnsight.save([]), nnsight.save([])
        for step in tracer.iter[:steps]:
            h = model.transformer.h[5].output
            h[:] = h * 0.5
            last.append(model.transformer.h[8].output[-1])
            samples.append(model.samples)
    try:
        reference, ref_tokens = generate()
    finally:
        edit.clear()
    with model.edit(batched=True) as (tracer, edit):
        h = model.transformer.h[5].output
        h[:] = h * 0.5
        tracer.batch.append("last", model.transformer.h[8].output[tracer.batch.ends])
        tracer.batch.append("samples", model.samples)
    try:
        outputs, tokens = generate()
    finally:
        edit.clear()

    assert tokens == ref_tokens
    assert tokens != generate()[1]  # the edit changed the generation
    for ref, out, ids in zip(reference, outputs, tokens):
        assert len(out.saves["last"]) == steps
        for a, b in zip(ref.saves["last"], out.saves["last"]):
            assert torch.equal(a, b)
        assert [int(s) for s in out.saves["samples"]] == [int(s) for s in ref.saves["samples"]] == ids

