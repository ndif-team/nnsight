"""Traces run on a remote nnsight-serve engine — ``model.trace(..., serve=url)``.

A server subprocess holds the dispatched vLLM engine; the test process is the
client, writing traces against a meta model (no weights) and sending them over
HTTP. Skipped unless a GPU, ``fastapi``, and ``psutil`` are available.
"""

import os
import signal
import socket
import subprocess
import sys
import time

import pytest
import torch

import nnsight

pytest.importorskip("vllm")
pytest.importorskip("fastapi")
psutil = pytest.importorskip("psutil")


def _free_port() -> int:
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


def _kill_tree(pid: int) -> None:
    try:
        parent = psutil.Process(pid)
    except psutil.Error:
        return
    procs = parent.children(recursive=True) + [parent]
    for proc in procs:
        try:
            proc.kill()
        except psutil.Error:
            pass
    psutil.wait_procs(procs, timeout=10)


def _launch(*extra: str):
    """Start an nnsight-serve gpt2 subprocess, yield its URL, and kill it after."""
    if torch.cuda.device_count() < 1:
        pytest.skip("serve needs a GPU")
    import httpx

    port = _free_port()
    env = dict(os.environ)
    env["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"
    src = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "src"))
    env["PYTHONPATH"] = src + os.pathsep + env.get("PYTHONPATH", "")

    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "nnsight.modeling.vllm.serve.cli",
            "gpt2",
            "--port",
            str(port),
            "--gpu-memory-utilization",
            "0.1",
            *extra,
        ],
        env=env,
        # Its own process group: an engine core reparented away from the
        # server is still in it, so the group kill below takes it too.
        start_new_session=True,
    )
    url = f"http://127.0.0.1:{port}"

    ready = False
    for _ in range(120):
        if proc.poll() is not None:
            break
        try:
            if httpx.get(f"{url}/health", timeout=2).status_code == 200:
                ready = True
                break
        except Exception:
            pass
        time.sleep(2)

    def stop() -> None:
        _kill_tree(proc.pid)
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass

    if not ready:
        stop()
        pytest.skip("nnsight-serve did not become ready")

    yield url
    stop()


@pytest.fixture(scope="module")
def export_dir(tmp_path_factory):
    return str(tmp_path_factory.mktemp("serve_export"))


ADMIN = "test-admin-key"
OWNER_TTL = 6.0


LAYOUTS = {
    "one_gpu": (),
    "tp2": ("--tensor-parallel-size", "2"),
    "pp2": ("--pipeline-parallel-size", "2"),
}


@pytest.fixture(scope="module", params=list(LAYOUTS))
def serve_url(request, export_dir):
    if request.param != "one_gpu" and torch.cuda.device_count() < 2:
        pytest.skip(f"{request.param} needs two GPUs")
    yield from _launch(
        "--export-dir", export_dir, "--admin-key", ADMIN, "--owner-ttl", str(OWNER_TTL), *LAYOUTS[request.param]
    )


@pytest.fixture(scope="module")
def tapped_url():
    yield from _launch("--taps", "transformer.h.5.output", "lm_head.output")


@pytest.fixture(scope="module")
def serve_client():
    """A meta client — no weights; the server holds the engine."""
    from nnsight.modeling.vllm import VLLM

    return VLLM("gpt2")


class TestGpulessClient:
    def test_meta_client_builds_without_gpu(self):
        # A serve client is CPU-only: it builds the meta tree and serializes traces,
        # never running a forward. Simulate a GPU-less host and confirm the tree and
        # tokenizer still come up.
        from unittest import mock

        from nnsight.modeling.vllm import VLLM

        # `max_memory_allocated` too (vLLM's loader reports peak memory around the
        # load): on a host that really has no GPU it returns 0, but here CUDA may
        # already be initialized by an earlier test in this process, and it then
        # rejects the device index the mocked count implies.
        with mock.patch("torch.cuda.is_available", return_value=False), mock.patch(
            "torch.cuda.device_count", return_value=0
        ), mock.patch("torch.cuda.max_memory_allocated", return_value=0):
            model = VLLM("gpt2")

        assert model.tokenizer is not None
        assert hasattr(model, "transformer")


class TestServe:
    @torch.no_grad()
    def test_basic_save(self, serve_client, serve_url, ET_prompt):
        with serve_client.trace(ET_prompt, temperature=0.0, top_p=1, serve=serve_url):
            logits = serve_client.logits.save()

        assert serve_client.tokenizer.decode(logits.argmax(dim=-1)) == " Paris"

    @torch.no_grad()
    def test_intervention(self, serve_client, serve_url, ET_prompt):
        with serve_client.trace(ET_prompt, temperature=0.0, top_p=1, serve=serve_url):
            serve_client.transformer.h[-2].mlp.output = torch.zeros_like(
                serve_client.transformer.h[-2].mlp.output
            )
            logits = serve_client.logits.save()

        # Zeroing a late MLP on the server moves the prediction off the clean answer.
        assert serve_client.tokenizer.decode(logits.argmax(dim=-1)) != " Paris"

    @torch.no_grad()
    def test_multi_invoke(self, serve_client, serve_url, ET_prompt, MSG_prompt):
        # Two invokes in one serve trace run concurrently on the server (asyncio.gather);
        # each save comes home to its own name.
        with serve_client.trace(temperature=0.0, top_p=1, serve=serve_url) as tracer:
            with tracer.invoke(ET_prompt):
                a = serve_client.logits.save()
            with tracer.invoke(MSG_prompt):
                b = serve_client.logits.save()

        assert serve_client.tokenizer.decode(a.argmax(dim=-1)) == " Paris"
        assert serve_client.tokenizer.decode(b.argmax(dim=-1)) == " New"

    @torch.no_grad()
    def test_a_later_trace_from_the_same_file_runs_its_own_invokes(
        self, serve_client, serve_url, ET_prompt, MSG_prompt
    ):
        # Two traces in one file, the second with its invokes in the opposite
        # order: each must run its own invokes.
        with serve_client.trace(temperature=0.0, top_p=1, serve=serve_url) as tracer:
            with tracer.invoke(ET_prompt):
                a = serve_client.logits.save()
            with tracer.invoke(MSG_prompt):
                b = serve_client.logits.save()

        with serve_client.trace(temperature=0.0, top_p=1, serve=serve_url) as tracer:
            swapped = True
            with tracer.invoke(MSG_prompt):
                c = serve_client.logits.save()
            with tracer.invoke(ET_prompt):
                d = serve_client.logits.save()

        assert serve_client.tokenizer.decode(c.argmax(dim=-1)) == " New"
        assert serve_client.tokenizer.decode(d.argmax(dim=-1)) == " Paris"

    @torch.no_grad()
    def test_a_name_saved_in_every_invoke_is_a_list(
        self, serve_client, serve_url, ET_prompt, MSG_prompt
    ):
        # As on a local engine: one value per invoke, in invoke order. The server
        # once merged the invokes' saves by name and kept only the last.
        with serve_client.trace(temperature=0.0, top_p=1, serve=serve_url) as tracer:
            with tracer.invoke(ET_prompt):
                token = serve_client.logits.argmax(dim=-1).save()
            with tracer.invoke(MSG_prompt):
                token = serve_client.logits.argmax(dim=-1).save()

        assert [serve_client.tokenizer.decode(t) for t in token] == [" Paris", " New"]

    @torch.no_grad()
    def test_a_name_saved_under_n_is_a_list_per_sequence(
        self, serve_client, serve_url, ET_prompt
    ):
        # As on a local engine: the block runs once per sampled sequence, and each
        # run's result is its own sequence's output. The stop strings end the
        # sequences at different steps; the server once kept only the completions
        # that ended in the last one.
        with serve_client.trace(
            ET_prompt, temperature=1.0, seed=0, n=3, max_tokens=12,
            stop=[".", ",", "\n"], serve=serve_url,
        ) as tracer:
            sample = serve_client.samples.item().save()
            result = tracer.result.save()

        assert len(sample) == 3 and len(result) == 3
        for index, output in enumerate(result):
            assert [completion.index for completion in output.outputs] == [index]
            assert output.outputs[0].token_ids[0] == sample[index]

    @torch.no_grad()
    def test_equal_values_are_still_one_per_run(
        self, serve_client, serve_url, ET_prompt, MSG_prompt
    ):
        with serve_client.trace(temperature=0.0, top_p=1, serve=serve_url) as tracer:
            with tracer.invoke(ET_prompt):
                flag = nnsight.save(True)
            with tracer.invoke(MSG_prompt):
                flag = nnsight.save(True)

        assert flag == [True, True]

    @torch.no_grad()
    def test_error_surfaces(self, serve_client, serve_url, ET_prompt):
        # An intervention error on the server comes back and raises at the client.
        with pytest.raises(RuntimeError, match="ZeroDivisionError"):
            with serve_client.trace(
                ET_prompt, temperature=0.0, top_p=1, serve=serve_url
            ):
                _ = 1 / 0
                serve_client.logits.save()

    @torch.no_grad()
    def test_a_stop_does_not_hide_another_invokes_error(
        self, serve_client, serve_url, ET_prompt, MSG_prompt
    ):
        # The client does not raise a stop, so the server must not send one as the error.
        token = "unbound"
        with pytest.raises(RuntimeError, match="ZeroDivisionError"):
            with serve_client.trace(temperature=0.0, top_p=1, serve=serve_url) as tracer:
                with tracer.invoke(ET_prompt):
                    token = serve_client.logits.argmax(dim=-1).save()
                    tracer.stop()
                with tracer.invoke(MSG_prompt):
                    _ = 1 / 0

        assert token == "unbound"

    @torch.no_grad()
    def test_engine_survives_error(self, serve_client, serve_url, ET_prompt):
        # A failed serve trace leaves the shared server engine healthy for the next one.
        try:
            with serve_client.trace(
                ET_prompt, temperature=0.0, top_p=1, serve=serve_url
            ):
                _ = 1 / 0
                serve_client.logits.save()
        except RuntimeError:
            pass

        with serve_client.trace(ET_prompt, temperature=0.0, top_p=1, serve=serve_url):
            logits = serve_client.logits.save()
        assert serve_client.tokenizer.decode(logits.argmax(dim=-1)) == " Paris"


class TestServeResult:
    @torch.no_grad()
    def test_result_comes_back(self, serve_client, serve_url, ET_prompt):
        # The server hands the finished RequestOutput to the collect, so saving
        # `tracer.result` is how a serve client reads generated tokens.
        with serve_client.trace(
            ET_prompt, temperature=0.0, top_p=1, max_tokens=3, serve=serve_url
        ) as tracer:
            result = tracer.result.save()

        assert type(result).__name__ == "RequestOutput"
        assert len(result.outputs[0].token_ids) == 3


class TestServeEdit:
    """`model.edit(serve=url)` — the block installs over HTTP, on the server's engine."""

    @torch.no_grad()
    def test_edit_runs_for_a_served_trace(self, serve_client, serve_url, ET_prompt):
        with serve_client.edit(serve=serve_url) as (tracer, edit):
            hidden = serve_client.transformer.h[5].output.save()
        try:
            with serve_client.trace(
                ET_prompt, temperature=0.0, top_p=1, max_tokens=1, serve=serve_url
            ) as tracer:
                result = tracer.result.save()

            # The edit's value rides the output of the request it ran on.
            assert "hidden" in result.saves
        finally:
            edit.clear()

    @torch.no_grad()
    def test_clear_stops_it(self, serve_client, serve_url, ET_prompt):
        with serve_client.edit(serve=serve_url) as (tracer, edit):
            hidden = serve_client.transformer.h[5].output.save()
        edit.clear()

        with serve_client.trace(
            ET_prompt, temperature=0.0, top_p=1, max_tokens=1, serve=serve_url
        ) as tracer:
            result = tracer.result.save()

        assert "hidden" not in getattr(result, "saves", {})

    @torch.no_grad()
    def test_the_server_vectorizes_an_edit_in_the_form(self, serve_client, serve_url, ET_prompt):
        with serve_client.edit(serve=serve_url) as (tracer, edit):
            norm = serve_client.transformer.h[5].output[-1].norm().save()
        try:
            assert edit.vectorized
            with serve_client.trace(ET_prompt, temperature=0.0, max_tokens=1, serve=serve_url) as tracer:
                result = tracer.result.save()
            assert result.saves["norm"] > 0
        finally:
            edit.clear()

    @torch.no_grad()
    def test_the_server_runs_an_edit_outside_the_form_once_per_request(self, serve_client, serve_url, ET_prompt):
        with pytest.warns(UserWarning, match="once per request.*A Python value"):
            with serve_client.edit(serve=serve_url) as (tracer, edit):
                hidden = serve_client.transformer.h[5].output
                norm = (hidden[-1].norm() if hidden[-1].norm() > 0 else hidden[0].norm()).save()
        try:
            assert not edit.vectorized
            with serve_client.trace(ET_prompt, temperature=0.0, max_tokens=1, serve=serve_url) as tracer:
                result = tracer.result.save()
            assert result.saves["norm"] > 0
        finally:
            edit.clear()

    @torch.no_grad()
    def test_the_client_stays_gpuless(self, serve_client, serve_url):
        # Installing must not dispatch an engine on the client — it has no weights.
        with serve_client.edit(serve=serve_url) as (tracer, edit):
            hidden = serve_client.transformer.h[5].output.save()
        try:
            assert not serve_client.dispatched
        finally:
            edit.clear()


class TestNamedEditsOverServe:
    def test_named_edit_selected_by_a_served_trace(self, serve_client, serve_url, ET_prompt):
        model = serve_client
        with model.edit(serve=serve_url, name="a") as (tracer, a):
            value_a = model.transformer.h[3].output[-1].norm().save()
        with model.edit(serve=serve_url, name="b") as (tracer, b):
            value_b = model.transformer.h[4].output[-1].norm().save()
        try:
            with model.trace(ET_prompt, serve=serve_url, max_tokens=1, edits=["a"]) as tracer:
                result = tracer.result.save()
            assert "value_a" in result.saves and "value_b" not in result.saves

            # The worker's check: it comes back as the request's deferred error,
            # re-raised here as a RuntimeError carrying the original type.
            with pytest.raises(RuntimeError, match="ValueError: edits=.*no edit is installed under that name"):
                with model.trace(ET_prompt, serve=serve_url, max_tokens=1, edits=["nope"]) as tracer:
                    result = tracer.result.save()
        finally:
            a.clear()
            b.clear()


class TestServerFeatures:
    @torch.no_grad()
    def test_an_attached_module_is_called_on_the_server(self, serve_url, ET_prompt):
        from nnsight.modeling.vllm import VLLM

        model = VLLM("gpt2")
        probe = torch.nn.Linear(768, 3)
        model.attach("served_probe", probe, serve=serve_url)
        with model.trace(ET_prompt, temperature=0.0, max_tokens=1, serve=serve_url):
            hidden = model.transformer.h[7].output[-1:].float().save()
            scores = model.served_probe(hidden).save()
        assert torch.allclose(scores.cpu(), probe(hidden.cpu()), atol=1e-5)

    def test_an_attach_the_server_refuses_raises_on_the_client(self, serve_url):
        from nnsight.modeling.vllm import VLLM

        # Published names are taken as given, so the server holds this one after the first.
        first = VLLM("gpt2")
        first.attach("taken_probe", torch.nn.Linear(768, 1), serve=serve_url, api_key=ADMIN)
        try:
            with pytest.raises(RuntimeError, match="taken_probe"):
                VLLM("gpt2").attach("taken_probe", torch.nn.Linear(768, 1), serve=serve_url, api_key=ADMIN)
        finally:
            first.detach("taken_probe")

    @torch.no_grad()
    def test_an_export_is_readable_after_the_served_flush(self, serve_client, serve_url, export_dir, ET_prompt):
        from nnsight.modeling.vllm.store import read

        with serve_client.trace(ET_prompt, temperature=0.0, max_tokens=1, serve=serve_url):
            where = serve_client.transformer.h[3].export(lambda out: out).save()
            kept = serve_client.transformer.h[3].output.clone().save()
        serve_client.export_flush(serve=serve_url)
        # Under tensor or pipeline parallelism the record names its bytes by key, found in the directory.
        assert torch.equal(read(where, export_dir), kept.cpu())
        assert torch.equal(serve_client.export_read(where, serve_url), kept.cpu())

    @torch.no_grad()
    def test_a_tapped_server_serves_its_taps(self, request, serve_client, serve_url, tapped_url, ET_prompt):
        if request.node.callspec.params["serve_url"] != "one_gpu":
            pytest.skip("the tapped server runs on one GPU; compared with the one-GPU eager server")
        with serve_client.trace(ET_prompt, temperature=0.0, max_tokens=1, serve=serve_url):
            eager = serve_client.transformer.h[5].output.save()
        with serve_client.trace(ET_prompt, temperature=0.0, max_tokens=1, serve=tapped_url):
            tapped = serve_client.transformer.h[5].output.save()
        assert tapped.shape == eager.shape
        assert torch.allclose(tapped.float(), eager.float(), atol=1e-2)


def _norm_edit(model, serve_url):
    with model.edit(serve=serve_url) as (tracer, edit):
        norm = model.transformer.h[5].output[-1].norm().save()
    return edit


def _result_saves(model, serve_url, prompt):
    with model.trace(prompt, temperature=0.0, max_tokens=1, serve=serve_url) as tracer:
        result = tracer.result.save()
    # Set only on an output whose request ran a block that saved.
    return getattr(result, "saves", {})


class TestOwners:
    def test_an_owners_edit_runs_only_on_its_own_requests(self, serve_url, ET_prompt):
        from nnsight.modeling.vllm import VLLM

        mine, theirs = VLLM("gpt2"), VLLM("gpt2")
        edit = _norm_edit(mine, serve_url)
        try:
            assert "norm" in _result_saves(mine, serve_url, ET_prompt)
            assert "norm" not in _result_saves(theirs, serve_url, ET_prompt)
        finally:
            edit.clear()

    def test_a_process_sharing_the_owner_key_runs_the_owners_edits(self, serve_url, ET_prompt):
        from nnsight.modeling.vllm import VLLM

        mine, again = VLLM("gpt2"), VLLM("gpt2")
        again.owner = mine.owner
        edit = _norm_edit(mine, serve_url)
        try:
            assert "norm" in _result_saves(again, serve_url, ET_prompt)
        finally:
            edit.clear()

    def test_another_owner_cannot_select_an_edit_by_name(self, serve_url, ET_prompt):
        from nnsight.modeling.vllm import VLLM

        mine, theirs = VLLM("gpt2"), VLLM("gpt2")
        with mine.edit(serve=serve_url, name="private_harvest") as (tracer, edit):
            norm = mine.transformer.h[5].output[-1].norm().save()
        try:
            with pytest.raises(RuntimeError, match="private_harvest"):
                with theirs.trace(ET_prompt, max_tokens=1, edits=["private_harvest"], serve=serve_url) as tracer:
                    result = tracer.result.save()
        finally:
            edit.clear()

    @torch.no_grad()
    def test_two_owners_attach_under_one_name_without_colliding(self, serve_url, ET_prompt):
        from nnsight.modeling.vllm import VLLM

        clients = [VLLM("gpt2"), VLLM("gpt2")]
        probes = [torch.nn.Linear(768, 2), torch.nn.Linear(768, 2)]
        for client, probe in zip(clients, probes):
            client.attach("probe", probe, serve=serve_url)
        try:
            for client, probe in zip(clients, probes):
                with client.trace(ET_prompt, temperature=0.0, max_tokens=1, serve=serve_url):
                    hidden = client.transformer.h[7].output[-1:].float().save()
                    scores = client.probe(hidden).save()
                assert torch.allclose(scores.cpu(), probe(hidden.cpu()), atol=1e-5)
        finally:
            for client in clients:
                client.detach("probe")

    def test_a_detached_module_is_gone_from_the_server(self, serve_url):
        from nnsight.modeling.vllm import VLLM
        from nnsight.modeling.vllm.serve import http

        model = VLLM("gpt2")
        model.attach("gone_probe", torch.nn.Linear(768, 2), serve=serve_url)
        held = model._attached["gone_probe"][0]
        model.detach("gone_probe")
        assert not hasattr(model, "gone_probe")
        with pytest.raises(ConnectionError, match="404"):
            http.post(serve_url, f"/v1/nnsight/attach/{held}/detach", owner=model.owner)

    def test_an_owner_cannot_remove_another_owners_module(self, serve_url):
        from nnsight.modeling.vllm import VLLM
        from nnsight.modeling.vllm.serve import http

        model, other = VLLM("gpt2"), VLLM("gpt2")
        model.attach("kept_probe", torch.nn.Linear(768, 2), serve=serve_url)
        try:
            held = model._attached["kept_probe"][0]
            with pytest.raises(ConnectionError, match="403"):
                http.post(serve_url, f"/v1/nnsight/attach/{held}/detach", owner=other.owner)
        finally:
            model.detach("kept_probe")

    def test_an_owner_unheard_for_the_ttl_loses_its_edits_and_modules(self, serve_url, ET_prompt, monkeypatch):
        from nnsight.modeling.vllm import VLLM
        from nnsight.modeling.vllm.serve import http

        # No heartbeat: as if the client's process had exited.
        monkeypatch.setattr(http, "keep_alive", lambda *args: None)
        model = VLLM("gpt2")
        model.attach("lapsed_probe", torch.nn.Linear(768, 2), serve=serve_url)
        _norm_edit(model, serve_url)
        held = model._attached["lapsed_probe"][0]
        time.sleep(OWNER_TTL * 1.5)
        assert "norm" not in _result_saves(model, serve_url, ET_prompt)
        with pytest.raises(ConnectionError, match="404"):
            http.post(serve_url, f"/v1/nnsight/attach/{held}/detach", owner=model.owner)

    @torch.no_grad()
    def test_a_published_module_is_shared_and_only_the_operator_removes_it(self, serve_url, ET_prompt):
        from nnsight.modeling.vllm import VLLM

        operator, user = VLLM("gpt2"), VLLM("gpt2")
        probe = torch.nn.Linear(768, 2)
        operator.attach("published_probe", probe, serve=serve_url, api_key=ADMIN)
        try:
            assert "published_probe" in user.published(serve_url)
            with user.trace(ET_prompt, temperature=0.0, max_tokens=1, serve=serve_url):
                hidden = user.transformer.h[7].output[-1:].float().save()
                scores = user.published_probe(hidden).save()
            assert torch.allclose(scores.cpu(), probe(hidden.cpu()), atol=1e-5)
            with pytest.raises(ConnectionError, match="403"):
                user.detach("published_probe")
        finally:
            operator.detach("published_probe")

    def test_a_published_edit_runs_for_every_owner(self, serve_url, ET_prompt):
        from nnsight.modeling.vllm import VLLM

        operator, user = VLLM("gpt2"), VLLM("gpt2")
        with operator.edit(serve=serve_url, api_key=ADMIN) as (tracer, edit):
            norm = operator.transformer.h[5].output[-1].norm().save()
        try:
            assert "norm" in _result_saves(user, serve_url, ET_prompt)
        finally:
            edit.clear()

    @torch.no_grad()
    def test_an_edited_or_borrowed_export_record_is_refused(self, serve_client, serve_url, ET_prompt):
        from nnsight.modeling.vllm import VLLM

        with serve_client.trace(ET_prompt, temperature=0.0, max_tokens=1, serve=serve_url):
            where = serve_client.transformer.h[3].export(lambda out: out).save()
        # A record names its bytes by file and offset, or under parallelism by key.
        moved = {**where, "offset": where["offset"] + 4} if "offset" in where else {**where, "key": [0, 0]}
        with pytest.raises(ConnectionError, match="403"):
            serve_client.export_read(moved, serve_url)
        with pytest.raises(ConnectionError, match="403"):
            VLLM("gpt2").export_read(where, serve_url)

    @torch.no_grad()
    def test_an_owners_edit_calls_the_owners_attached_module(self, serve_url, ET_prompt):
        from nnsight.modeling.vllm import VLLM

        model = VLLM("gpt2")
        probe = torch.nn.Linear(768, 2)
        model.attach("edit_probe", probe, serve=serve_url)
        with model.edit(serve=serve_url) as (tracer, edit):
            hidden = model.transformer.h[7].output[-1:].float().save()
            scores = model.edit_probe(hidden).save()
        try:
            saves = _result_saves(model, serve_url, ET_prompt)
            assert torch.allclose(saves["scores"].cpu(), probe(saves["hidden"].cpu()), atol=1e-5)
        finally:
            edit.clear()
            model.detach("edit_probe")

    @torch.no_grad()
    def test_an_expired_owners_exports_are_freed_and_others_stay(self, serve_url, export_dir, ET_prompt, monkeypatch):
        from nnsight.modeling.vllm import VLLM
        from nnsight.modeling.vllm.serve import http
        from nnsight.modeling.vllm.store import read

        lapsed, kept = VLLM("gpt2"), VLLM("gpt2")
        # Many rows each, so every record spans whole filesystem blocks.
        with lapsed.trace(ET_prompt, temperature=0.0, max_tokens=1, serve=serve_url):
            gone = lapsed.transformer.h[3].export(lambda out: out.repeat(64, 1)).save()
        with kept.trace(ET_prompt, temperature=0.0, max_tokens=1, serve=serve_url):
            stays = kept.transformer.h[3].export(lambda out: out.repeat(64, 1)).save()
        kept.export_flush(serve=serve_url)
        before = read(stays, export_dir).clone()
        assert read(gone, export_dir).abs().sum() > 0
        # `kept` checks in; `lapsed` sends nothing more.
        monkeypatch.setattr(http, "keep_alive", lambda *args: None)
        deadline = time.monotonic() + OWNER_TTL * 2
        while time.monotonic() < deadline:
            http.post(serve_url, "/v1/nnsight/owner/heartbeat", owner=kept.owner)
            time.sleep(1)
        freed = read(gone, export_dir)
        # Only whole blocks are freed; the record's first and last partial blocks may remain.
        assert (freed == 0).float().mean() > 0.9
        assert torch.equal(read(stays, export_dir), before)
