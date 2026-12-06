"""PPInterleaver with a Coalescer: module calls made after another stage's value
arrives run together across workers, in ``settle`` and in ``serve``."""

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("vllm")

from nnsight import NNsight
from nnsight.intervention.coalesce import Coalescer
from nnsight.intervention.interleaver import EarlyStopException, Mediator
from nnsight.modeling.vllm.pp import PPModuleMap
from nnsight.modeling.vllm.pp_interleaver import PPInterleaver
from nnsight.modeling.vllm.pp_transport import VALUE, Kept


class Probe(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = []

    def forward(self, x):
        self.calls.append(x.shape[0])
        return x[:, 0] > 0.0


class Steer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = []

    def forward(self, x):
        self.calls.append(x.shape[0])
        return x + 10.0


class Stage1Model(torch.nn.Module):
    """``early`` and ``late`` live on stage 0; this stage runs ``tail``."""

    def __init__(self):
        super().__init__()
        self.early = torch.nn.Identity()
        self.late = torch.nn.Identity()
        self.tail = torch.nn.Identity()
        self.probe = Probe()
        self.steer = Steer()

    def forward(self, x):
        return self.tail(x)


def build_stage1(coalesce=True):
    module_map = PPModuleMap(2)
    module_map.set_derived_owners({"early": 0, "late": 0, "tail": 1})
    link = SimpleNamespace(world=2, peers={0}, kept=Kept(), drop=lambda req: None)
    interleaver = PPInterleaver(module_map, link, local_rank=1, device=torch.device("cpu"))
    raw = Stage1Model()
    if coalesce:
        interleaver.coalescer = Coalescer()
        interleaver.coalescer.register(raw.probe, rows="token")
        interleaver.coalescer.register(raw.steer, rows="token")
    model = NNsight(raw, interleaver=interleaver)
    return model, raw, interleaver


def make_worker(model, interleaver, req, block, **names):
    """A worker of request ``req`` running ``block``; ``names`` are its locals, plus ``seen``."""
    scope = {"seen": [], **names}
    worker = Mediator(
        compile(block, "<pp-coalesce-test>", "exec"),
        {"model": model, "Mediator": Mediator, "EarlyStopException": EarlyStopException},
        scope,
    )
    worker.saves = set()
    interleaver.enrol(worker, req, 0)
    return worker, scope["seen"]


def start(interleaver, workers):
    """Start ``workers`` inside a run, as `Requests.scope` does, and settle their calls."""
    interleaver.mediators = []
    with interleaver:
        for worker in workers:
            worker.start(interleaver)
            interleaver.started(worker)
        interleaver.mediators = workers
        interleaver.reindex()
        interleaver.settle(workers)


# The worker reads early.output from stage 0 at each step; when the probe fires
# on it, it reads late.output too and steers it; then it reads the local tail.
BLOCK = """\
for step in steps:
    Mediator.current("step").iteration = step
    h0 = model.early.output
    fired = bool(model.probe(h0)[0])
    if fired:
        h1 = model.late.output
        seen.append(("fired", step, float(model.steer(h1)[0, 0])))
    else:
        seen.append(("skip", step, float(h0[0, 0])))
    seen.append(("tail", step, float(model.tail.output[0, 0])))
"""


def test_settle_chases_a_remote_read_so_the_next_call_runs_with_the_others():
    """Request A's probe fires and it reads late.output from stage 0 before
    steering; request B's does not. The probe runs once on both rows."""
    model, raw, interleaver = build_stage1()
    interleaver.receive(
        [
            (VALUE, 0, "req-a", 0, "model.early.output", torch.tensor([[1.0, 2.0]])),
            (VALUE, 0, "req-a", 0, "model.late.output", torch.tensor([[3.0, 4.0]])),
            (VALUE, 0, "req-b", 0, "model.early.output", torch.tensor([[-1.0, 2.0]])),
        ],
        forward=True,
    )
    fired, fired_seen = make_worker(model, interleaver, "req-a", BLOCK, steps=[0])
    skipped, skipped_seen = make_worker(model, interleaver, "req-b", BLOCK, steps=[0])

    start(interleaver, [fired, skipped])

    assert raw.probe.calls == [2]
    assert raw.steer.calls == [1]
    for worker in (fired, skipped):
        assert worker.pending.provider == "model.tail.output"
    interleaver.mediators = [fired, skipped]
    with interleaver:
        raw(torch.tensor([[7.0, 0.0]]))
    assert fired_seen == [("fired", 0, 13.0), ("tail", 0, 7.0)]
    assert skipped_seen == [("skip", 0, -1.0), ("tail", 0, 7.0)]


def parked_on_step1(block=BLOCK, coalesce=True, **names):
    """Two workers parked on stage 0's step-1 early.output, which has now arrived."""
    model, raw, interleaver = build_stage1(coalesce)
    first, first_seen = make_worker(model, interleaver, "req-a", block, steps=[1], **names.get("a", {}))
    second, second_seen = make_worker(model, interleaver, "req-b", block, steps=[1], **names.get("b", {}))
    workers = [first, second]
    start(interleaver, workers)
    for worker in workers:
        assert worker.pending.provider == "model.early.output"
    interleaver.rounds.update({"req-a": 1, "req-b": 1})
    interleaver.receive(
        [
            (VALUE, 0, "req-a", 0, "model.early.output", torch.tensor([[2.0, 0.0]])),
            (VALUE, 0, "req-a", 0, "model.late.output", torch.tensor([[5.0, 0.0]])),
            (VALUE, 0, "req-b", 0, "model.early.output", torch.tensor([[4.0, 0.0]])),
            (VALUE, 0, "req-b", 0, "model.late.output", torch.tensor([[6.0, 0.0]])),
        ],
        forward=True,
    )
    return raw, interleaver, workers, (first_seen, second_seen)


def test_serve_runs_the_calls_after_remote_reads_together():
    """GPUModelRunner calls serve before the step's run, with interleaving unset."""
    raw, interleaver, workers, (first_seen, second_seen) = parked_on_step1()

    interleaver.serve(workers)

    assert not interleaver.interleaving
    assert raw.probe.calls == [2]
    assert raw.steer.calls == [2]
    for worker in workers:
        assert worker.pending.provider == "model.tail.output"
    interleaver.mediators = workers
    with interleaver:
        raw(torch.tensor([[9.0, 0.0]]))
    assert first_seen == [("fired", 1, 15.0), ("tail", 1, 9.0)]
    assert second_seen == [("fired", 1, 16.0), ("tail", 1, 9.0)]


RECORD_INTERLEAVING = """\
for step in steps:
    Mediator.current("step").iteration = step
    model.early.output
    seen.append(Mediator.current("flag").interleaver.interleaving)
"""


def test_serve_without_a_coalescer_resumes_workers_with_interleaving_unset():
    _, interleaver, workers, (first_seen, second_seen) = parked_on_step1(RECORD_INTERLEAVING, coalesce=False)

    interleaver.serve(workers)

    assert first_seen == second_seen == [False]


STOP_ON_REQUEST = """\
for step in steps:
    Mediator.current("step").iteration = step
    h0 = model.early.output
    if stop:
        raise EarlyStopException()
    seen.append(float(model.steer(h0)[0, 0]))
"""


def test_an_early_stop_in_serve_still_serves_and_settles_the_other_workers():
    """Request A stops on its value; request B, served after it, still gets its
    value and its call runs. serve raises the stop once done, interleaving unset."""
    raw, interleaver, workers, (first_seen, second_seen) = parked_on_step1(
        STOP_ON_REQUEST, a={"stop": True}, b={"stop": False}
    )

    with pytest.raises(EarlyStopException):
        interleaver.serve(workers)

    assert not interleaver.interleaving
    assert first_seen == []
    assert second_seen == [14.0]
    assert raw.steer.calls == [1]
    assert all(worker.pending is None for worker in workers)
