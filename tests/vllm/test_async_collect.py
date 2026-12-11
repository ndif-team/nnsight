"""Async collects: the requests of one engine that finish together share one
``collect_nnsight`` call; no GPU needed."""

from __future__ import annotations

import asyncio
import gc
import pickle
import weakref

import pytest
import torch

pytest.importorskip("vllm")

import nnsight.modeling.vllm.engines.engine as engine_module  # noqa: E402
from nnsight.modeling.vllm.engines.engine import _BATCHERS, acollect  # noqa: E402
from nnsight.modeling.vllm.wire import pack, raw  # noqa: E402

VALUES = {"alpha": 3.0, "beta": -1.5, "gamma": 7.0, "delta": 0.25, "epsilon": 11.0}


class _FakeEngine:
    def __init__(self, hold_first: bool = False, failures: int = 0) -> None:
        self.calls: list[tuple] = []
        self.hold_first = hold_first
        self.failures = failures
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    async def collective_rpc(self, method: str, args: tuple = ()) -> list:
        assert method == "collect_nnsight"
        self.calls.append(args)
        if self.hold_first and len(self.calls) == 1:
            self.started.set()
            await self.release.wait()
        if self.failures:
            self.failures -= 1
            raise RuntimeError("rank unreachable")
        entries = {}
        for request_id in args[0]:
            sequence = {"saves": {"hidden": torch.tensor([VALUES[request_id]])}, "registered": {}}
            entries[request_id] = {"error": None, "sequences": {0: sequence}, **sequence}
        meta, buffers = pack(entries)
        # The second rank of a tensor-parallel group replies None.
        return [{"meta": meta, "buffers": raw(buffers)}, None]


def hidden(entry: dict) -> float:
    return entry["saves"]["hidden"].item()


class TestCollectBatching:
    def test_requests_collected_together_share_one_call(self):
        async def run():
            engine = _FakeEngine()
            results = await asyncio.gather(*(acollect(engine, request_id) for request_id in VALUES))
            assert engine.calls == [(list(VALUES), list(VALUES))]
            assert [hidden(result) for result in results] == list(VALUES.values())

        asyncio.run(run())

    def test_requests_arriving_during_a_call_go_in_the_next(self):
        async def run():
            engine = _FakeEngine(hold_first=True)
            first = asyncio.create_task(acollect(engine, "alpha"))
            await engine.started.wait()
            later = [asyncio.create_task(acollect(engine, request_id)) for request_id in ["gamma", "beta", "epsilon"]]
            await asyncio.sleep(0)
            engine.release.set()
            assert hidden(await first) == 3.0
            assert [hidden(await task) for task in later] == [7.0, -1.5, 11.0]
            assert [call[0] for call in engine.calls] == [["alpha"], ["gamma", "beta", "epsilon"]]

        asyncio.run(run())

    def test_outputs_ride_only_for_requests_that_pass_one(self):
        async def run():
            engine = _FakeEngine()
            await asyncio.gather(acollect(engine, "delta", {"tokens": [4, 2]}), acollect(engine, "beta"))
            ids, finished, outputs = engine.calls[0]
            assert ids == finished == ["delta", "beta"]
            assert pickle.loads(outputs) == {"delta": {"tokens": [4, 2]}}

        asyncio.run(run())

    def test_each_engine_gets_its_own_call(self):
        async def run():
            first, second = _FakeEngine(), _FakeEngine()
            await asyncio.gather(acollect(first, "alpha"), acollect(second, "beta"), acollect(first, "gamma"))
            assert first.calls[0][0] == ["alpha", "gamma"] and second.calls[0][0] == ["beta"]

        asyncio.run(run())

    def test_requests_for_different_devices_take_separate_calls(self, monkeypatch):
        unpacked_onto = []
        real = engine_module.unpack

        def recording(meta, buffers, device=None):
            value = real(meta, buffers, device)
            unpacked_onto.append((device, sorted(value)))
            return value

        monkeypatch.setattr(engine_module, "unpack", recording)

        async def run():
            engine = _FakeEngine()
            results = await asyncio.gather(
                acollect(engine, "alpha"), acollect(engine, "beta", device="cpu"), acollect(engine, "gamma")
            )
            assert [call[0] for call in engine.calls] == [["alpha", "gamma"], ["beta"]]
            assert [hidden(result) for result in results] == [3.0, -1.5, 7.0]

        asyncio.run(run())
        assert unpacked_onto == [(None, ["alpha", "gamma"]), ("cpu", ["beta"])]

    def test_the_batcher_goes_with_its_engine(self):
        # Engines other tests left alive (an async fixture's) keep their batchers.
        others = len(_BATCHERS)
        engine = _FakeEngine()
        asyncio.run(acollect(engine, "alpha"))
        assert engine in _BATCHERS
        watched = weakref.ref(engine)
        del engine
        gc.collect()
        assert watched() is None and len(_BATCHERS) == others


class TestCollectFailures:
    def test_a_failed_call_fails_its_requests_and_the_next_call_works(self):
        async def run():
            engine = _FakeEngine(failures=1)
            results = await asyncio.gather(acollect(engine, "alpha"), acollect(engine, "beta"), return_exceptions=True)
            assert all(isinstance(result, RuntimeError) for result in results)
            assert hidden(await acollect(engine, "gamma")) == 7.0

        asyncio.run(run())

    def test_a_failed_call_leaves_the_requests_queued_behind_it_to_their_own(self):
        async def run():
            engine = _FakeEngine(hold_first=True, failures=1)
            first = asyncio.create_task(acollect(engine, "alpha"))
            await engine.started.wait()
            queued = [asyncio.create_task(acollect(engine, request_id)) for request_id in ["delta", "gamma"]]
            await asyncio.sleep(0)
            assert [request_id for request_id, *_ in _BATCHERS[engine].pending] == ["alpha", "delta", "gamma"]
            engine.release.set()
            with pytest.raises(RuntimeError, match="rank unreachable"):
                await first
            assert [hidden(await task) for task in queued] == [0.25, 7.0]
            assert [call[0] for call in engine.calls] == [["alpha"], ["delta", "gamma"]]

        asyncio.run(run())

    def test_a_bad_reply_fails_its_requests_rather_than_leaving_them_waiting(self):
        class _BrokenReply(_FakeEngine):
            async def collective_rpc(self, method: str, args: tuple = ()) -> list:
                return [{"meta": b"not a pickle", "buffers": []}]

        async def run():
            results = await asyncio.wait_for(
                asyncio.gather(acollect(_BrokenReply(), "alpha"), return_exceptions=True), timeout=5
            )
            assert isinstance(results[0], Exception)

        asyncio.run(run())

    def test_a_waiter_cancelled_mid_call_is_still_collected_and_its_peers_answered(self):
        async def run():
            engine = _FakeEngine(hold_first=True)
            cancelled = asyncio.create_task(acollect(engine, "epsilon"))
            peer = asyncio.create_task(acollect(engine, "delta"))
            await engine.started.wait()
            cancelled.cancel()
            engine.release.set()
            with pytest.raises(asyncio.CancelledError):
                await cancelled
            assert hidden(await peer) == 0.25
            assert engine.calls[0][0] == ["epsilon", "delta"]

        asyncio.run(run())

    def test_a_waiter_cancelled_before_the_call_is_still_collected(self):
        async def run():
            engine = _FakeEngine()
            cancelled = asyncio.create_task(acollect(engine, "gamma"))
            # The waiter queues its request and starts the drain, which then
            # waits its one turn; the cancellation lands inside that turn.
            await asyncio.sleep(0)
            assert engine.calls == []
            cancelled.cancel()
            with pytest.raises(asyncio.CancelledError):
                await cancelled
            await _BATCHERS[engine].task
            assert engine.calls == [(["gamma"], ["gamma"])]
            assert cancelled.cancelled()

        asyncio.run(run())

    def test_loop_shutdown_cancels_waiters_mid_call(self):
        engine = _FakeEngine(hold_first=True)
        waiters = []

        async def run():
            waiters.append(asyncio.ensure_future(acollect(engine, "beta")))
            await engine.started.wait()

        asyncio.run(run())
        assert waiters[0].cancelled()
        assert _BATCHERS[engine].pending == []

    def test_a_drain_left_on_a_closed_loop_does_not_hold_up_the_next_loop(self):
        engine = _FakeEngine(hold_first=True)
        stale = asyncio.new_event_loop()

        async def strand():
            stale.create_task(acollect(engine, "alpha"))
            await engine.started.wait()

        stale.run_until_complete(strand())
        stale.close()

        async def run():
            return await asyncio.wait_for(acollect(engine, "epsilon"), timeout=5)

        assert hidden(asyncio.run(run())) == 11.0
        assert engine.calls[-1][0] == ["epsilon"]
