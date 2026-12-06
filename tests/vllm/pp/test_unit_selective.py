"""The backward exchange goes only to the stages that wait on it.

A stage before the last names itself under ``WAITERS`` in a step's forward
dictionary when one of its workers is parked on a later stage's value of a
step it has run; the last stage sends that step's entries over `Link` to
those stages alone. Unit tests on the runner's pieces, a two-stage in-memory
pipeline for the waiting decision, and two gloo ranks for the wire.
"""

import threading
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

pytest.importorskip("vllm")

from vllm.sequence import IntermediateTensors  # noqa: E402

from _support import Stage, run_two_ranks  # noqa: E402
from nnsight.intervention.interleaver import Mediator  # noqa: E402
from nnsight.modeling.vllm.batched import GroupMediator  # noqa: E402
from nnsight.modeling.vllm.model_runners import GPUModelRunner as runner_module  # noqa: E402
from nnsight.modeling.vllm.model_runners.GPUModelRunner import NNsightGPUModelRunner, Request, Requests  # noqa: E402
from nnsight.modeling.vllm.pp import PPModuleMap  # noqa: E402
from nnsight.modeling.vllm.pp_interleaver import ROUND, PPInterleaver  # noqa: E402
from nnsight.modeling.vllm.pp_transport import ERROR, META, VALUE, WAITERS  # noqa: E402
from nnsight.modeling.vllm.vectorized import VectorMediator  # noqa: E402
from test_unit_vectorized_pp import Pipeline  # noqa: E402

MONITOR = (
    "for _ in tracer.all():\n"
    "    score = model.early.output[-1:, 0]\n"
    "    late = model.late.output\n"
    "    late[-1:] += torch.where(score.unsqueeze(-1) > 0.0, torch.ones_like(late[-1:]), torch.zeros_like(late[-1:]))\n"
)


def _runner(monkeypatch, interleaver, requests, rank=0, world=2):
    monkeypatch.setattr(
        runner_module,
        "get_pp_group",
        lambda: SimpleNamespace(is_last_rank=rank == world - 1, rank_in_group=rank, world_size=world),
    )
    runner = object.__new__(NNsightGPUModelRunner)
    runner.nnsight_pp = True
    runner.nnsight_model = SimpleNamespace(interleaver=interleaver)
    runner.nnsight_requests = requests
    runner.device = torch.device("cpu")
    runner._pipeline_scheduled = []
    runner._pipeline_sent = {}
    runner._pipeline_waiting = False
    runner._pipeline_waiters = []
    runner._pipeline_step = 0
    return runner


class _RecordingLink:
    def __init__(self, world, rank=0, received=()):
        self.world = world
        self.peers = [peer for peer in range(world) if peer != rank]
        self.sent = []
        self.received = list(received)

    def send_backward(self, peers, entries, step):
        self.sent.append((list(peers), entries, step))

    def recv_backward(self, peer, device, step):
        return self.received.pop(0)

    def drop(self, req):
        pass


def _interleaver(link, rank, world, owners):
    module_map = PPModuleMap(world)
    module_map.set_derived_owners(owners)
    return PPInterleaver(module_map, link, rank, torch.device("cpu"))


# ---------------------------------------------------------------------------
# The step count a round mark carries
# ---------------------------------------------------------------------------


def test_a_round_mark_after_skipped_exchanges_sets_the_full_step_count():
    owners = {"decoder_blocks.0": 0, "decoder_blocks.1": 1}
    first = _interleaver(_RecordingLink(2), 0, 2, owners)
    last = _interleaver(_RecordingLink(2, rank=1), 1, 2, owners)
    # Four steps ran with no stage waiting, so no mark reached the first stage.
    first.rounds["req-x"] = last.rounds["req-x"] = 4
    last.outbox.append((VALUE, 1, "req-x", 0, "model.decoder_blocks.1.output", torch.full((2,), 7.0)))
    first.receive(last.flush_backward(["req-x"]), forward=False)
    assert first.arrived["req-x"] == 5
    # A mark of an earlier step never moves the count back.
    first.receive([(ROUND, 1, "req-x", 2, None, None)], forward=False)
    assert first.arrived["req-x"] == 5


# ---------------------------------------------------------------------------
# Which workers make a stage wait
# ---------------------------------------------------------------------------


def test_a_batched_worker_is_always_served_and_a_vectorized_one_until_its_looping_is_settled(monkeypatch):
    requests = Requests()
    requests.learned.add("settled")
    runner = _runner(monkeypatch, None, requests)
    stateful = object.__new__(GroupMediator)
    stateful.registration = "settled"
    unsettled = object.__new__(VectorMediator)
    unsettled.registration = "fresh"
    settled = object.__new__(VectorMediator)
    settled.registration = "settled"
    assert runner._group_needs_backward(stateful)
    assert runner._group_needs_backward(unsettled)
    assert not runner._group_needs_backward(settled)


def test_the_last_stage_serves_every_group_worker(monkeypatch):
    requests = Requests()
    requests.learned.add("settled")
    runner = _runner(monkeypatch, None, requests, rank=1)
    settled = object.__new__(VectorMediator)
    settled.registration = "settled"
    assert runner._group_needs_backward(settled)


def test_a_vectorized_edit_reading_a_later_stage_waits_only_on_its_first_run(monkeypatch):
    pipe = Pipeline(monkeypatch)
    pipe.register("monitor", MONITOR)
    pipe.arrive("r0", "monitor")
    _, _, first, requests0 = pipe.stages[0]
    runner = _runner(monkeypatch, first, requests0)

    pipe.step([("r0", 2)], torch.tensor([[0.0, 0.0], [1.0, 2.0]]))
    assert "monitor" not in requests0.learned
    assert runner._stage_needs_backward(["r0"])
    # The next step closes the first run, which settles that the block loops.
    pipe.step([("r0", 1)], torch.tensor([[3.0, 4.0]]))
    assert "monitor" in requests0.learned and requests0.vectorized["monitor"] is True
    assert not runner._stage_needs_backward(["r0"])


def test_a_vectorized_edit_that_raised_before_looping_is_not_settled(monkeypatch):
    pipe = Pipeline(monkeypatch)
    pipe.register("broken", "h = model.early.output\nraise ValueError('broken on its first read')\n")
    pipe.arrive("r0", "broken")
    pipe.step([("r0", 2)], torch.tensor([[0.0, 0.0], [1.0, 2.0]]))
    pipe.finish("r0")
    for _, _, _, requests in pipe.stages:
        assert "broken" not in requests.learned


def test_an_edit_of_the_earlier_stage_alone_never_waits(monkeypatch):
    pipe = Pipeline(monkeypatch)
    pipe.register("steer", "for _ in tracer.all():\n    model.early.output[:] += 5.0\n")
    pipe.arrive("r0", "steer")
    _, _, first, requests0 = pipe.stages[0]
    runner = _runner(monkeypatch, first, requests0)
    pipe.step([("r0", 2)], torch.zeros(2, 2))
    assert not runner._stage_needs_backward(["r0"])


def test_a_trace_reading_a_later_layer_at_step_three_waits_only_on_step_three(monkeypatch):
    owners = {"decoder_blocks.0": 0, "output_projection": 1}
    step_three = [(VALUE, 1, "req-x", 0, "model.output_projection.output", torch.full((2,), 3.0)), (ROUND, 1, "req-x", 4, None, None)]
    first = _interleaver(_RecordingLink(2, received=[step_three]), 0, 2, owners)
    block = "m = Mediator.current('step')\nm.iteration = 3\nseen = Mediator.value('model.output_projection.output')\n"
    mediator = Mediator(compile(block, "<iter-3>", "exec"), {"Mediator": Mediator}, {})
    first.enrol(mediator, "req-x", 0)
    mediator.start(first)
    first.started(mediator)
    first.mediators.append(mediator)
    first.reindex()
    request = Request("req-x")
    request.mediator = mediator
    requests = Requests()
    requests.requests["req-x"] = request
    runner = _runner(monkeypatch, first, requests)

    waited = []
    for _ in range(4):
        first.serve([mediator])
        runner._pipeline_scheduled = ["req-x"]
        runner._close_step()
        waited.append(runner._stage_needs_backward(["req-x"]))
        runner._pipeline_waiting = waited[-1]
        runner._pipeline_exchange_after_sampling()
    assert waited == [False, False, False, True]
    first.serve([mediator])
    assert not mediator.alive and mediator.exception is None
    assert torch.equal(mediator.lcls["seen"], torch.full((2,), 3.0))


# ---------------------------------------------------------------------------
# The forward dictionary and the exchange after sampling
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("incoming", "middle_waits", "sent"),
    [([0], False, [0]), ([0], True, [0, 1]), (None, True, [1])],
)
def test_a_middle_stage_passes_waiters_on_in_a_new_dictionary(monkeypatch, incoming, middle_waits, sent):
    owners = {"decoder_blocks.0": 0, "decoder_blocks.1": 1, "output_projection": 2}
    interleaver = _interleaver(_RecordingLink(3, rank=1), 1, 3, owners)
    interleaver.outbox.append((VALUE, 1, "req-x", 0, "model.decoder_blocks.1.output", torch.ones(2)))
    runner = _runner(monkeypatch, interleaver, Requests(), rank=1, world=3)
    runner._stage_needs_backward = lambda request_ids: middle_waits
    replayed = IntermediateTensors({"hidden_states": torch.zeros(2, 4)})
    monkeypatch.setattr(runner_module.GPUModelRunner, "execute_model", lambda self, *args, **kwargs: replayed)

    tensors = {"hidden_states": torch.zeros(2, 4)}
    if incoming is not None:
        tensors[WAITERS] = incoming
    scheduler_output = SimpleNamespace(finished_req_ids=set(), num_scheduled_tokens={"req-x": 1}, total_num_scheduled_tokens=1)
    out = runner.execute_model(scheduler_output, IntermediateTensors(tensors))

    assert set(replayed.tensors) == {"hidden_states"}
    assert out is not replayed and out.tensors[WAITERS] == sent and META in out.tensors
    assert runner._pipeline_waiting is middle_waits and runner._pipeline_waiters == []


def test_the_last_stage_sends_back_only_to_the_stages_that_wait(monkeypatch):
    owners = {"decoder_blocks.0": 0, "decoder_blocks.1": 1, "output_projection": 2}
    link = _RecordingLink(3, rank=2)
    last = _interleaver(link, 2, 3, owners)
    runner = _runner(monkeypatch, last, Requests(), rank=2, world=3)

    runner._pipeline_scheduled = ["req-x"]
    runner._pipeline_exchange_after_sampling()
    assert link.sent == []

    last.outbox.append((VALUE, 2, "req-x", 0, "model.output_projection.output", torch.ones(2)))
    runner._pipeline_waiters = [0]
    runner._pipeline_step = 3
    runner._pipeline_exchange_after_sampling()
    ((peers, entries, step),) = link.sent
    assert peers == [0] and [kind for kind, *_ in entries] == [VALUE, ROUND] and step == 3
    assert runner._pipeline_waiters == []


def test_an_earlier_stage_receives_only_when_it_waits(monkeypatch):
    owners = {"decoder_blocks.0": 0, "decoder_blocks.1": 1}
    payload = [(VALUE, 1, "req-x", 0, "model.decoder_blocks.1.output", torch.full((2,), 3.0)), (ROUND, 1, "req-x", 1, None, None)]
    link = _RecordingLink(2, received=[payload])
    first = _interleaver(link, 0, 2, owners)
    runner = _runner(monkeypatch, first, Requests())
    sampled = object()
    monkeypatch.setattr(runner_module.GPUModelRunner, "sample_tokens", lambda self, *args, **kwargs: sampled)

    assert runner.sample_tokens(None) is sampled
    assert link.received == [payload] and "req-x" not in first.arrived

    runner._pipeline_waiting = True
    assert runner.sample_tokens(None) is sampled
    assert link.received == [] and first.arrived["req-x"] == 1
    assert torch.equal(first.inbox[("req-x", 0)]["model.decoder_blocks.1.output"][0], torch.full((2,), 3.0))
    assert not runner._pipeline_waiting


def test_a_step_with_no_scheduled_tokens_serves_closes_and_sends_nothing(monkeypatch):
    first = _interleaver(_RecordingLink(2), 0, 2, {"decoder_blocks.0": 0, "decoder_blocks.1": 1})
    entry = (VALUE, 0, "req-x", 0, "model.decoder_blocks.0.output", torch.ones(2))
    first.outbox.append(entry)
    first.rounds["group-0"] = 2
    requests = Requests()
    group = SimpleNamespace(name="group-0", alive=True, exception=None)
    requests.groups.append(group)
    runner = _runner(monkeypatch, first, requests)
    runner._pipeline_step = 5
    runner._pipeline_waiting = True
    runner._pipeline_waiters = [0]
    no_forward = object()
    monkeypatch.setattr(runner_module.GPUModelRunner, "execute_model", lambda self, *args, **kwargs: no_forward)

    scheduler_output = SimpleNamespace(finished_req_ids=set(), num_scheduled_tokens={}, total_num_scheduled_tokens=0)
    assert runner.execute_model(scheduler_output) is no_forward
    assert requests.groups == [group] and first.rounds == {"group-0": 2} and first.outbox == [entry]
    assert runner._pipeline_step == 5 and runner._pipeline_scheduled == []
    assert not runner._pipeline_waiting and runner._pipeline_waiters == []


@pytest.mark.parametrize("failing", ["forward", "sampling"])
def test_a_failed_last_stage_step_still_answers_the_waiting_stage(monkeypatch, failing):
    link = _RecordingLink(2, rank=1)
    last = _interleaver(link, 1, 2, {"decoder_blocks.0": 0, "decoder_blocks.1": 1})
    last.rounds["req-x"] = 2
    runner = _runner(monkeypatch, last, Requests(), rank=1)

    def forward(self, *args, **kwargs):
        if failing == "forward":
            raise RuntimeError("forward failed")

    def sample(self, *args, **kwargs):
        if failing == "sampling":
            raise RuntimeError("sampling failed")
        # vLLM's answer after a step whose forward raised.
        return None

    monkeypatch.setattr(runner_module.GPUModelRunner, "execute_model", forward)
    monkeypatch.setattr(runner_module.GPUModelRunner, "sample_tokens", sample)
    incoming = IntermediateTensors({"hidden_states": torch.zeros(1, 4), WAITERS: [0]})
    scheduler_output = SimpleNamespace(finished_req_ids=set(), num_scheduled_tokens={"req-x": 1}, total_num_scheduled_tokens=1)
    if failing == "forward":
        with pytest.raises(RuntimeError, match="forward failed"):
            runner.execute_model(scheduler_output, incoming)
        assert runner.sample_tokens(None) is None
    else:
        runner.execute_model(scheduler_output, incoming)
        with pytest.raises(RuntimeError, match="sampling failed"):
            runner.sample_tokens(None)

    assert link.sent == [([0], [], 1)]
    assert runner._pipeline_waiters == [] and not runner._pipeline_waiting
    assert last.rounds == {"req-x": 2}


# ---------------------------------------------------------------------------
# The wire
# ---------------------------------------------------------------------------


def _run_backward_wire(rank, world, rdv):
    stage = Stage(rank, world, rdv, resolver=(lambda provider: torch.full((2,), 42.0)) if rank == 1 else None)
    if rank == 0:
        # A parameter reply and backward entries share the wire from the last stage.
        assert torch.equal(stage.link.request(1, "model.output_projection.weight"), torch.full((2,), 42.0))
        entries = stage.link.recv_backward(1, torch.device("cpu"), 2)
        assert [(kind, ordinal) for kind, _, _, ordinal, *_ in entries] == [(VALUE, 0), (ROUND, 2)]
        assert torch.equal(entries[0][5], torch.tensor([1.0, 2.0]))
    else:
        # A step no stage waits on sends nothing; the next step's entries are the first to arrive.
        stage.link.send_backward([], [(ROUND, 1, "req-x", 1, None, None)], 1)
        stage.link.send_backward([0], [(VALUE, 1, "req-x", 0, "model.decoder_blocks.1.output", torch.tensor([1.0, 2.0])), (ROUND, 1, "req-x", 2, None, None)], 2)
    dist.barrier()
    stage.close()


def test_backward_entries_travel_over_the_link_beside_parameter_replies():
    run_two_ranks(_run_backward_wire)


def _run_unsendable_and_mismatched(rank, world, rdv):
    stage = Stage(rank, world, rdv)
    late = "model.decoder_blocks.1.output"
    if rank == 0:
        entries = stage.link.recv_backward(1, torch.device("cpu"), 7)
        (failed, kept, mark) = entries
        assert failed[:5] == (ERROR, 1, "req-y", 0, late) and "could not send" in failed[5] and "lock" in failed[5]
        assert kept[:5] == (VALUE, 1, "req-x", 0, late) and torch.equal(kept[5], torch.tensor([4.0]))
        assert mark == (ROUND, 1, "req-x", 3, None, None)
        with pytest.raises(RuntimeError, match="waited for step 9.* received step 8"):
            stage.link.recv_backward(1, torch.device("cpu"), 9)
    else:
        stage.link.send_backward(
            [0],
            [(VALUE, 1, "req-y", 0, late, threading.Lock()), (VALUE, 1, "req-x", 0, late, torch.tensor([4.0])), (ROUND, 1, "req-x", 3, None, None)],
            7,
        )
        stage.link.send_backward([0], [], 8)
    dist.barrier()
    stage.close()


def test_an_unsendable_entry_fails_only_its_worker_and_another_steps_message_raises():
    run_two_ranks(_run_unsendable_and_mismatched)
