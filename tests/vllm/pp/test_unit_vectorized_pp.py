"""A looping vectorized edit on two in-memory pipeline stages, over several steps.

Each step's `VectorMediator` lives for one engine step: after its loop body it
parks on nothing the model produces until the step is closed. A worker that
reads a later stage's module is resumed (`PPInterleaver.serve`) before it is
closed.
"""

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("vllm")

import nnsight  # noqa: E402
from nnsight import NNsight  # noqa: E402
from nnsight.intervention.coalesce import Coalescer  # noqa: E402
from nnsight.intervention.interleaver import Mediator  # noqa: E402
from nnsight.modeling.vllm.batching import VLLMBatcher  # noqa: E402
from nnsight.modeling.vllm.model_runners import GPUModelRunner as runner_module  # noqa: E402
from nnsight.modeling.vllm.model_runners.GPUModelRunner import Request, Requests  # noqa: E402
from nnsight.modeling.vllm.pp import PPModuleMap  # noqa: E402
from nnsight.modeling.vllm.pp_interleaver import PPInterleaver  # noqa: E402
from nnsight.modeling.vllm import store  # noqa: E402
from nnsight.modeling.vllm.tracer import VLLMTracer  # noqa: E402
from nnsight.tracing.tracer import _local, inc  # noqa: E402


class SplitModel(torch.nn.Module):
    def __init__(self, owns_early: bool, owns_late: bool):
        super().__init__()
        self.owns_early = owns_early
        self.owns_late = owns_late
        self.early = torch.nn.Identity()
        self.late = torch.nn.Identity()

    def forward(self, x):
        if self.owns_early:
            x = self.early(x)
        if self.owns_late:
            x = self.late(x)
        return x


class Pipeline:
    """Two stages, each with its own `Requests` and `PPInterleaver`, stepped the way the runners step them."""

    def __init__(self, monkeypatch):
        monkeypatch.setattr(runner_module, "loads", lambda payload, persistent_objects: payload)
        if not getattr(_local, "depth", 0):
            inc()  # the runner opens a trace scope on its thread; so does this
        module_map = PPModuleMap(2)
        module_map.set_derived_owners({"early": 0, "late": 1})
        self.stages = []
        for rank in (0, 1):
            link = SimpleNamespace(world=2, peers={1 - rank}, drop=lambda req: None)
            interleaver = PPInterleaver(module_map, link, local_rank=rank, device=torch.device("cpu"))
            raw = SplitModel(owns_early=rank == 0, owns_late=rank == 1)
            model = NNsight(raw, interleaver=interleaver)
            interleaver.batcher = VLLMBatcher(None)
            interleaver.shared = True
            interleaver.defer_exceptions = True
            interleaver.coalescer = Coalescer()
            requests = Requests(enrol=interleaver.enrol, release=interleaver.finished, serve=interleaver.serve)
            self.stages.append((raw, model, interleaver, requests))

    def register(self, registration_id, source):
        for _, model, _, requests in self.stages:
            template = Mediator(
                compile(source, "<edit>", "exec"), {}, {"model": model, "torch": torch, "nnsight": nnsight, "tracer": object.__new__(VLLMTracer)}
            )
            requests.register(registration_id, template, {}, vectorized=True)

    def arrive(self, req_id, registration_id):
        for _, _, _, requests in self.stages:
            request = Request(req_id)
            request.groups.append(registration_id)
            request.shelf[registration_id] = {"saves": {}, "error": None}
            requests.requests[req_id] = request

    def step(self, spans, x):
        scheduled = [rid for rid, _ in spans]
        raw0, model0, first, requests0 = self.stages[0]
        first.serve([m for rid in scheduled for m in requests0.requests[rid].workers()] + list(requests0.groups))
        first.mediators = []
        with first:
            requests0.scope(model0, spans)
            h = raw0.forward(x.clone())
            for rid in scheduled + [group.name for group in requests0.groups]:
                first.rounds[rid] = first.rounds.get(rid, 0) + 1
            forward = first.flush_forward()

        raw1, model1, last, requests1 = self.stages[1]
        last.receive(forward, forward=True)
        last.serve([m for rid in scheduled for m in requests1.requests[rid].workers()] + list(requests1.groups))
        last.mediators = []
        with last:
            requests1.scope(model1, spans)
            out = raw1.forward(h)
            ran = scheduled + [group.name for group in requests1.groups]
        backward = last.flush_backward(ran)
        for rid in ran:
            last.rounds[rid] = last.rounds.get(rid, 0) + 1
        first.receive(backward, forward=False)
        return out

    def finish(self, *req_ids):
        for _, _, _, requests in self.stages:
            requests.harvest(set(req_ids))

    def assert_looped_without_error(self, registration_id, *req_ids):
        for _, _, _, requests in self.stages:
            assert requests.vectorized[registration_id] is True
            for rid in req_ids:
                request = requests.requests.get(rid)
                if request is not None:
                    assert request.harvested.get(registration_id, {}).get("error") is None


def test_a_cross_stage_monitor_steers_each_request_on_every_step(monkeypatch):
    pipe = Pipeline(monkeypatch)
    pipe.register(
        "monitor",
        "for _ in tracer.all():\n"
        "    score = model.early.output[-1:, 0]\n"
        "    late = model.late.output\n"
        "    delta = torch.full_like(late[-1:], 10.0)\n"
        "    late[-1:] += torch.where(score.unsqueeze(-1) > 0.0, delta, torch.zeros_like(delta))\n",
    )
    pipe.arrive("r0", "monitor")
    pipe.arrive("r1", "monitor")

    # Each request's last token is steered when its first feature is positive.
    out = pipe.step([("r0", 2), ("r1", 1)], torch.tensor([[0.0, 0.0], [1.0, 2.0], [-1.0, 3.0]]))
    assert torch.equal(out[1:], torch.tensor([[11.0, 12.0], [-1.0, 3.0]]))
    out = pipe.step([("r0", 1), ("r1", 1)], torch.tensor([[-2.0, 1.0], [3.0, 4.0]]))
    assert torch.equal(out, torch.tensor([[-2.0, 1.0], [13.0, 14.0]]))
    out = pipe.step([("r0", 1), ("r1", 1)], torch.tensor([[0.5, 0.5], [1.5, 1.5]]))
    assert torch.equal(out, torch.tensor([[10.5, 10.5], [11.5, 11.5]]))

    pipe.finish("r0", "r1")
    pipe.assert_looped_without_error("monitor", "r0", "r1")


def test_an_edit_of_the_earlier_stage_alone_runs_on_every_step(monkeypatch):
    pipe = Pipeline(monkeypatch)
    pipe.register("steer", "for _ in tracer.all():\n    model.early.output[:] += 5.0\n")
    pipe.arrive("r0", "steer")

    assert torch.equal(pipe.step([("r0", 2)], torch.tensor([[1.0, 2.0], [3.0, 4.0]])), torch.tensor([[6.0, 7.0], [8.0, 9.0]]))
    assert torch.equal(pipe.step([("r0", 1)], torch.tensor([[10.0, 20.0]])), torch.tensor([[15.0, 25.0]]))

    pipe.finish("r0")
    pipe.assert_looped_without_error("steer", "r0")


def test_a_loop_that_only_exports_the_earlier_stages_module_exports_once_per_step(monkeypatch):
    # The later stage does not hold `early`, so its body parks nowhere before the step closes it.
    written = []
    monkeypatch.setattr(store, "put", lambda packed, shapes, **tags: written.append((packed.clone(), tags["key"])) or [{"key": tags["key"]}])
    pipe = Pipeline(monkeypatch)
    pipe.register("export", "records = nnsight.save(list())\nfor _ in tracer.all():\n    records.append(model.early.export())\n")
    pipe.arrive("r0", "export")
    pipe.arrive("r1", "export")
    xs = [torch.randn(3, 2), torch.randn(2, 2)]
    pipe.step([("r0", 2), ("r1", 1)], xs[0])
    pipe.step([("r0", 1), ("r1", 1)], xs[1])

    # Stage 0 wrote each step's rows once, under keys both stages name alike.
    assert [packed.tolist() for packed, _ in written] == [x.tolist() for x in xs]
    pipe.finish("r0", "r1")
    records = [
        {rid: requests.requests[rid].harvested["export"]["saves"]["records"] for rid in ("r0", "r1")}
        for _, _, _, requests in pipe.stages
    ]
    assert records[0] == records[1]
    assert [[record["rows"] for record in records[0][rid]] for rid in ("r0", "r1")] == [[[0, 2], [0, 1]], [[2, 1], [1, 1]]]
    assert [records[0]["r0"][step]["key"] for step in (0, 1)] == [key for _, key in written]
    pipe.assert_looped_without_error("export", "r0", "r1")
