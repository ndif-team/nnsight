"""Sandboxed interventions in real spawned worker processes, scheduled beside verified programs.

The model is the flat-batch stand-in from ``_nnengine_tiny`` (module names
``decoder_blocks``/``output_projection``). Untrusted interventions are given
as source, so the worker process imports nothing from this test module.
"""

from __future__ import annotations

import multiprocessing
import time

import pytest
import torch
from _nnengine_tiny import Steer, WIDTH, prompts, tiny_model

from nnsight.nnengine import (
    SandboxProgram,
    SandboxReqStatus,
    SandboxSuspensionManager,
    SandboxWorkerClient,
    TraceFallback,
    run_mixed_with_sandbox,
    run_program_on_model,
    trace_program,
)

# Scales layer 0's output, adds a ramp to layer 1's, and saves what it saw; optionally sleeps at every site.
SLOW_SOURCE = """
import time
import torch

def intervene(site, value, save):
    time.sleep(DELAY)
    save(site, value.sum(-1))
    if site == "decoder_blocks.0":
        return value * 0.5
    return value + torch.linspace(-1, 1, value.shape[-1], dtype=value.dtype)
"""
SITES = ("decoder_blocks.0", "decoder_blocks.1")


def _source(delay: float) -> str:
    return SLOW_SOURCE.replace("DELAY", repr(delay))


def _trusted():
    ir = trace_program(Steer(layer=2))
    vec = torch.linspace(-0.3, 0.3, WIDTH, dtype=torch.float64)
    bindings = {req: {"vec": vec, "alpha": 0.5 + i} for i, req in enumerate(("fast0", "fast1"))}
    found = prompts(5, 7, seed=4)
    return ir, {"fast0": found["req0"], "fast1": found["req1"]}, bindings


def _mixed(model, *, budget: float, delay: float, timeout: float = 30.0):
    ir, trusted, bindings = _trusted()
    return run_mixed_with_sandbox(
        model,
        trusted_ir=ir,
        trusted_prompts=trusted,
        trusted_bindings=bindings,
        sandbox_prompts={"slow": prompts(6, seed=9)["req0"]},
        sandbox_fns={"slow": SandboxProgram(sites=SITES, fn=_source(delay))},
        wait_budget_sec=budget,
        max_new_tokens=2,
        timeout_sec=timeout,
    )


def _assert_same_saves(a: dict, b: dict) -> None:
    assert a.keys() == b.keys()
    for name in a:
        assert len(a[name]) == len(b[name])
        for x, y in zip(a[name], b[name]):
            assert torch.equal(x, y)


def test_slow_sandbox_parks_without_blocking_trusted_and_replays_to_parity():
    model = tiny_model()
    parked = _mixed(model, budget=0.005, delay=0.05)
    # Each of the 3 tokens parks once per site: on its first visit the 50 ms sleep misses the 5 ms budget,
    # and its replay reuses layer 0's leftover edit before reaching layer 1.
    assert parked.parks == {"slow": 3 * len(SITES)} and not parked.aborted
    assert parked.finish_order[-1] == "slow" and set(parked.finish_order[:2]) == {"fast0", "fast1"}
    # Synchronous reference: a budget no reply misses, so the request never parks.
    synchronous = _mixed(model, budget=30.0, delay=0.0)
    assert synchronous.parks == {"slow": 0}
    slow, want = parked.outputs["slow"], synchronous.outputs["slow"]
    assert slow.tokens == want.tokens and len(slow.tokens) == 3
    _assert_same_saves(slow.saves, want.saves)
    assert [len(v) for v in slow.saves.values()] == [3, 3]  # one save per site per token: replays resend nothing
    # The trusted requests match the executor run on their own, and the sandbox's edits change its tokens.
    ir, trusted, bindings = _trusted()
    alone = run_program_on_model(model, ir, prompts=trusted, bindings=bindings, max_new_tokens=2)
    for req in trusted:
        assert parked.outputs[req].tokens == alone[req].tokens
        _assert_same_saves(parked.outputs[req].saves, alone[req].saves)
    untouched = run_mixed_with_sandbox(
        model, trusted_ir=ir, trusted_prompts={}, trusted_bindings={}, sandbox_prompts={"slow": prompts(6, seed=9)["req0"]},
        sandbox_fns={"slow": SandboxProgram(sites=SITES, fn="def intervene(site, value, save):\n    return None\n")},
        wait_budget_sec=30.0,
    )
    assert untouched.outputs["slow"].tokens != slow.tokens
    assert multiprocessing.active_children() == []


def test_hung_worker_times_out_and_is_terminated():
    hung = _mixed(tiny_model(), budget=0.005, delay=600.0, timeout=0.5)
    assert set(hung.outputs) == {"fast0", "fast1"} and "timed out" in hung.aborted["slow"]
    assert multiprocessing.active_children() == []


def test_failing_intervention_aborts_only_its_request():
    ir, trusted, bindings = _trusted()
    result = run_mixed_with_sandbox(
        tiny_model(),
        trusted_ir=ir,
        trusted_prompts=trusted,
        trusted_bindings=bindings,
        sandbox_prompts={"bad": prompts(4)["req0"], "wide": prompts(4)["req0"], "complex": prompts(4)["req0"]},
        sandbox_fns={
            "bad": SandboxProgram(sites=SITES, fn="def intervene(site, value, save):\n    raise KeyError('no such feature')\n"),
            "wide": SandboxProgram(sites=SITES[:1], fn="def intervene(site, value, save):\n    return value[:, :1]\n"),
            # A SAVE in a dtype the wire does not carry is refused at the host, not decoded.
            "complex": SandboxProgram(sites=SITES[:1], fn="import torch\ndef intervene(site, value, save):\n    save('spectrum', torch.fft.rfft(value))\n"),
        },
        wait_budget_sec=5.0,
    )
    assert set(result.outputs) == {"fast0", "fast1"}
    assert "KeyError" in result.aborted["bad"] and "must keep shape" in result.aborted["wide"]
    assert "cannot be decoded" in result.aborted["complex"]
    assert multiprocessing.active_children() == []


def test_hostile_worker_messages_abort_only_their_request():
    ir, trusted, bindings = _trusted()
    prompt = prompts(4)["req0"]
    hostile = {
        # One SAVE over the 64 MiB message limit: refused from its length header, never read into memory.
        "oversized": "import torch\ndef intervene(site, value, save):\n    save('big', torch.empty(17 << 20))\n",
        "flood": "def intervene(site, value, save):\n    while True:\n        save('again', value)\n",
        # A zero-size shape with a dimension torch.empty cannot unpack, written straight to the pipe.
        "shape": (
            "import msgspec\ndef intervene(site, value, save):\n"
            "    save.keywords['conn'].send_bytes(msgspec.msgpack.encode("
            "{'type': 'SAVE', 'name': 'x', 'tensor_bytes': b'', 'shape': [0, 2**63], 'dtype': 'float32'}))\n"
        ),
    }
    result = run_mixed_with_sandbox(
        tiny_model(), trusted_ir=ir, trusted_prompts=trusted, trusted_bindings=bindings,
        sandbox_prompts={req: prompt for req in hostile},
        sandbox_fns={req: SandboxProgram(sites=SITES[:1], fn=source) for req, source in hostile.items()},
        wait_budget_sec=5.0,
    )
    assert set(result.outputs) == {"fast0", "fast1"} and set(result.aborted) == set(hostile)
    assert "message limit" in result.aborted["oversized"]
    assert "more than 64 SAVEs" in result.aborted["flood"]
    assert "cannot be decoded" in result.aborted["shape"]
    assert multiprocessing.active_children() == []


def test_save_flood_does_not_hold_the_host_past_its_timeout():
    source = "def intervene(site, value, save):\n    while True:\n        save('again', value)\n"
    client = SandboxWorkerClient(source, sites=("decoder_blocks.0",), steps=1, max_saves_per_step=10**9)
    try:
        assert client.poll_ready(30.0) == "decoder_blocks.0"
        client.send_site("decoder_blocks.0", torch.ones(4))
        start = time.monotonic()
        assert client.poll_reply(0.05) is None
        assert time.monotonic() - start < 1.0 and client.saves["again"]
    finally:
        client.close()


def test_client_pairs_with_the_suspension_manager_over_the_wire():
    source = "import time\ndef intervene(site, value, save):\n    time.sleep(0.2)\n    save('seen', value)\n    return value * 2\n"
    client = SandboxWorkerClient(source, sites=("decoder_blocks.0",), steps=1)
    manager = SandboxSuspensionManager()
    fallback = TraceFallback(reason="sandboxed", rule="sandboxed", source_line=0)
    manager.submit(request_id="r", ir_hash="", fallback=fallback, initial_tokens=0)
    try:
        assert client.poll_ready(30.0) == "decoder_blocks.0"
        with pytest.raises(RuntimeError, match="waits at"):
            client.send_site("decoder_blocks.1", torch.ones(2))
        value = torch.arange(6, dtype=torch.bfloat16).view(2, 3)
        batch = manager.select_batch(max_batch_size=1)
        client.send_site("decoder_blocks.0", value)
        assert client.poll_reply(0.0) is None  # the worker sleeps: the host does not wait
        manager.mark_suspended(request_id="r", site="decoder_blocks.0", now_sec=0.0)
        manager.commit_step(batch_ids=batch)
        assert manager.get_record(request_id="r").status is SandboxReqStatus.WAITING_SANDBOX
        edit = client.poll_reply(30.0)
        assert edit.dtype == torch.bfloat16 and torch.equal(edit, value * 2) and torch.equal(client.saves["seen"][0], value)
        assert manager.deliver_sandbox_result(request_id="r", site="decoder_blocks.0", token_pos=0, edited_tensor=edit)
        assert torch.equal(manager.get_cached_edit(request_id="r", token_pos=0, site="decoder_blocks.0"), value * 2)
        assert client.poll_ready(30.0) is None and client.ended
    finally:
        client.close()
    assert not client.process.is_alive()
