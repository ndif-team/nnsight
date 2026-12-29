"""Threads tracing one async vLLM engine (``VLLM(mode="async")``).

A trace made from another thread than the engine's loop runs to completion, as
on a synchronous engine, and its requests join whatever the engine is batching.
"""

import ast
import asyncio
import ctypes
import linecache
import threading
import time

import pytest
import torch

pytest.importorskip("vllm")

PROMPTS = [
    "The Eiffel Tower is located in the city of",
    "The capital of Japan is",
    "Madison Square Garden is located in the city of",
    "The author of Hamlet is William",
]


@pytest.fixture(scope="module")
def engine():
    """A dispatched async model whose loop runs on a thread of its own."""
    import os

    import psutil

    from nnsight.modeling.vllm import VLLM

    if torch.cuda.device_count() < 1:
        pytest.skip("vLLM tests need a GPU")
    loop = asyncio.new_event_loop()
    threading.Thread(target=loop.run_forever, daemon=True).start()
    before = {p.pid for p in psutil.Process(os.getpid()).children(recursive=True)}

    async def build():
        return VLLM("gpt2", gpu_memory_utilization=0.1, dispatch=True, mode="async")

    model = asyncio.run_coroutine_threadsafe(build(), loop).result()
    yield model
    loop.call_soon_threadsafe(model.vllm_entrypoint.shutdown)
    time.sleep(1.0)
    for child in psutil.Process(os.getpid()).children(recursive=True):
        if child.pid not in before:
            child.kill()


def last_token(model, prompt):
    with model.trace(prompt, temperature=0.0, max_tokens=1) as tracer:
        hidden = model.transformer.h[5].output[-1].clone().save()
        result = tracer.result.save()
    return hidden, result


def in_threads(target, count):
    out = [None] * count

    def run(index):
        try:
            out[index] = target(index)
        except BaseException as error:  # noqa: BLE001
            out[index] = error

    threads = [threading.Thread(target=run, args=(index,)) for index in range(count)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=120)
    return out


def test_threads_each_get_their_own_request(engine):
    alone = [last_token(engine, prompt) for prompt in PROMPTS]

    together = in_threads(lambda i: last_token(engine, PROMPTS[i % 4]), 16)

    for index, (hidden, result) in enumerate(together):
        reference = alone[index % 4][0].float()
        assert result.prompt == PROMPTS[index % 4]
        # Batched with others, a value differs in its last bits only.
        assert (hidden.float() - reference).abs().max() < 0.05 * reference.abs().max()


def test_an_error_is_raised_in_its_own_thread(engine):
    def trace(index):
        with engine.trace(PROMPTS[index], temperature=0.0, max_tokens=1):
            if index == 1:
                bad = engine.transformer.h[2].output[:, 99999].save()
            logits = engine.logits.save()
        return logits

    out = in_threads(trace, 3)

    assert isinstance(out[1], Exception)
    assert out[0].shape == out[2].shape == (1, 50257)


def test_a_thread_stopped_from_outside_frees_its_request(engine):
    state = {}

    def long():
        state["ident"] = threading.get_ident()
        try:
            with engine.trace(PROMPTS[0], temperature=0.0, max_tokens=900, min_tokens=900):
                logits = engine.logits.save()
        except BaseException as error:  # noqa: BLE001
            state["end"] = type(error)

    thread = threading.Thread(target=long)
    thread.start()
    time.sleep(1.0)
    ctypes.pythonapi.PyThreadState_SetAsyncExc(
        ctypes.c_ulong(state["ident"]), ctypes.py_object(SystemExit)
    )
    thread.join(timeout=30)

    assert state["end"] is SystemExit
    time.sleep(1.0)
    assert engine.vllm_entrypoint.get_num_unfinished_requests() == 0
    counts = asyncio.run_coroutine_threadsafe(
        engine.vllm_entrypoint.collective_rpc("nnsight_request_count"),
        engine.vllm_entrypoint.output_handler.get_loop(),
    ).result(timeout=30)
    assert all(count == 0 for count in counts)


def test_a_received_trace_runs_on_the_receivers_engine(engine):
    """A trace written on a model with no engine, and run where one is."""
    from nnsight.modeling.vllm import VLLM
    from nnsight.schema.request import RequestModel
    from nnsight.tracing.backend import Backend
    from nnsight.tracing.tracer import _saves, dec, inc

    sent = {}

    class Send(Backend):
        def __call__(self, tracer):
            sent["payload"] = RequestModel.serialize(tracer)

    client = VLLM("gpt2")
    with client.trace(PROMPTS[1], temperature=0.0, max_tokens=1, backend=Send()):
        logits = client.logits.save()

    def run(_):
        tracer = RequestModel.deserialize(
            sent["payload"], engine._remoteable_persistent_objects()
        )
        # As a server does: the block goes on to the engine as source.
        tracer.node = ast.parse(
            "".join(linecache.cache[tracer.info.code.co_filename][2])
        )
        inc()
        try:
            tracer.execute(tracer.info.code)
            return {
                name: value
                for name, value in tracer.info.frame.f_locals.items()
                if id(value) in _saves()
            }
        finally:
            dec()

    (saved,) = in_threads(run, 1)
    assert saved["logits"].shape == (1, 50257)


def test_a_checkpoint_is_described_without_building_it(monkeypatch):
    from nnsight.modeling.mixins.remotable import Remotable
    from nnsight.modeling.vllm import VLLM

    monkeypatch.setattr(VLLM, "__init__", None)  # building it would call this

    try:
        described = Remotable.describe_checkpoint(
            "nnsight.modeling.vllm.vllm.VLLM:openai-community/gpt2", "bfloat16"
        )
    except Exception as error:  # noqa: BLE001
        pytest.skip(f"the Hub is not reachable: {error}")
    assert described.n_params > 100_000_000
    assert described.size_bytes == described.n_params * 2
