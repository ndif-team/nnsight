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


def _staged(export_dir: str) -> int:
    """Bytes the engine's staging files take on disk."""
    names = [name for name in os.listdir(export_dir) if name.endswith(".bin")]
    return sum(os.stat(os.path.join(export_dir, name)).st_blocks * 512 for name in names)


def _objects(export_dir: str) -> set:
    """Every object in a directory sink under ``export_dir``."""
    top = os.path.join(export_dir, "objects")
    return {os.path.relpath(os.path.join(root, name), top) for root, _, names in os.walk(top) for name in names}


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
EXPORT_GRACE = 2.0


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
        "--export-dir", export_dir, "--admin-key", ADMIN, "--owner-ttl", str(OWNER_TTL),
        "--export-grace", str(EXPORT_GRACE), *LAYOUTS[request.param]
    )


@pytest.fixture(scope="module")
def s3_url(tmp_path_factory):
    """A server packing exports into the bucket ``NNSIGHT_TEST_S3_BUCKET`` (at ``NNSIGHT_TEST_S3_ENDPOINT``)."""
    if not os.environ.get("NNSIGHT_TEST_S3_BUCKET"):
        pytest.skip("no S3 store configured")
    endpoint = os.environ.get("NNSIGHT_TEST_S3_ENDPOINT")
    yield from _launch(
        "--export-dir", str(tmp_path_factory.mktemp("s3_staging")), "--export-bucket",
        os.environ["NNSIGHT_TEST_S3_BUCKET"], *(("--export-endpoint", endpoint) if endpoint else ()),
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
    def test_the_install_checks_of_an_exporting_edit_leave_nothing_behind(self, serve_client, serve_url, export_dir, ET_prompt):
        serve_client.export_flush(serve=serve_url)
        before, objects = _staged(export_dir), _objects(export_dir)
        with serve_client.edit(serve=serve_url) as (tracer, edit):
            where = serve_client.transformer.h[5].export(lambda out: out).save()
        try:
            assert edit.vectorized  # so the server ran its check prompts
            serve_client.export_flush(serve=serve_url)
            assert _staged(export_dir) <= before and _objects(export_dir) == objects
            with serve_client.trace(ET_prompt, temperature=0.0, max_tokens=1, serve=serve_url) as tracer:
                kept = serve_client.transformer.h[5].output.clone().save()
                result = tracer.result.save()
            assert torch.equal(serve_client.export_read(result.saves["where"], serve_url), kept.cpu())
        finally:
            edit.clear()

    @torch.no_grad()
    def test_the_server_runs_an_edit_outside_the_form_once_per_request(self, serve_client, serve_url, ET_prompt):
        with pytest.warns(UserWarning, match="once per request.*A branch on a value that is not fixed"):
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
    def test_an_export_is_read_by_its_handle_from_a_safetensors_object(
        self, serve_client, serve_url, export_dir, ET_prompt
    ):
        from safetensors.torch import load_file

        with serve_client.trace(ET_prompt, temperature=0.0, max_tokens=1, serve=serve_url):
            where = serve_client.transformer.h[3].export(lambda out: out).save()
            kept = serve_client.transformer.h[3].output.clone().save()
        assert torch.equal(serve_client.export_read(where, serve_url), kept.cpu())
        # Each worker that wrote some of the request's exports put a plain
        # safetensors file in the sink, under the handle's object.
        directory = os.path.join(export_dir, "objects", where["object"])
        stored = [load_file(os.path.join(directory, name)) for name in os.listdir(directory)]
        assert [torch.equal(each[where["tensor"]], kept.cpu()) for each in stored if where["tensor"] in each] == [True]

    @torch.no_grad()
    def test_an_uploaded_export_leaves_the_staging_files(self, serve_client, serve_url, export_dir, ET_prompt):
        serve_client.export_flush(serve=serve_url)
        before = _staged(export_dir)
        with serve_client.trace(ET_prompt, temperature=0.0, max_tokens=1, serve=serve_url):
            where = serve_client.transformer.h[3].export(lambda out: out.repeat(256, 1)).save()
        serve_client.export_flush(serve=serve_url)
        size = serve_client.export_read(where, serve_url).nbytes
        assert _staged(export_dir) - before < size / 2

    @torch.no_grad()
    def test_a_failed_traces_exports_are_freed_without_an_upload(self, serve_client, serve_url, export_dir, ET_prompt):
        serve_client.export_flush(serve=serve_url)
        before, objects = _staged(export_dir), _objects(export_dir)
        with pytest.raises(RuntimeError, match="ZeroDivisionError"):
            with serve_client.trace(ET_prompt, temperature=0.0, max_tokens=1, serve=serve_url):
                serve_client.transformer.h[3].export(lambda out: out.repeat(256, 1)).save()
                serve_client.transformer.h[5].output.save()
                1 / 0
        serve_client.export_flush(serve=serve_url)
        assert _staged(export_dir) - before < 768 * 256 * 2
        assert _objects(export_dir) == objects

    @torch.no_grad()
    def test_an_unsaved_export_is_uploaded_and_leaves_the_staging_files(self, serve_client, serve_url, export_dir, ET_prompt):
        serve_client.export_flush(serve=serve_url)
        before, objects = _staged(export_dir), _objects(export_dir)
        with serve_client.trace(ET_prompt, temperature=0.0, max_tokens=1, serve=serve_url):
            serve_client.transformer.h[3].export(lambda out: out.repeat(256, 1))
            logits = serve_client.logits.save()
        serve_client.export_flush(serve=serve_url)
        assert _staged(export_dir) - before < 768 * 256 * 2
        assert len(_objects(export_dir) - objects) >= 1

    @torch.no_grad()
    def test_invokes_exporting_one_layer_each_read_their_own_rows(self, serve_client, serve_url, export_dir):
        from safetensors.torch import load_file

        with serve_client.trace(temperature=0.0, max_tokens=1, serve=serve_url) as tracer:
            with tracer.invoke("The Eiffel Tower is located in the city of"):
                first = serve_client.transformer.h[4].export(lambda out: out).save()
                first_kept = serve_client.transformer.h[4].output.clone().save()
            with tracer.invoke("Madison Square Garden is in"):
                second = serve_client.transformer.h[4].export(lambda out: out).save()
                second_kept = serve_client.transformer.h[4].output.clone().save()
        assert first["object"] != second["object"] and first_kept.shape[0] != second_kept.shape[0]
        for handle, value in [(first, first_kept), (second, second_kept)]:
            assert torch.equal(serve_client.export_read(handle, serve_url), value.cpu())
            # The request's objects hold its own rows only.
            directory = os.path.join(export_dir, "objects", handle["object"])
            for name in os.listdir(directory):
                for tensor in load_file(os.path.join(directory, name)).values():
                    assert tensor.shape[0] == value.shape[0]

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
    def test_another_owners_export_handle_is_refused(self, serve_client, serve_url, ET_prompt):
        from nnsight.modeling.vllm import VLLM

        with serve_client.trace(ET_prompt, temperature=0.0, max_tokens=1, serve=serve_url):
            where = serve_client.transformer.h[3].export(lambda out: out).save()
        serve_client.export_flush(serve=serve_url)
        with pytest.raises(ConnectionError, match="403"):
            VLLM("gpt2").export_read(where, serve_url)
        with pytest.raises(ConnectionError, match="403"):
            serve_client.export_read({**where, "object": "operator/" + where["object"].split("/", 1)[1]}, serve_url)
        with pytest.raises(ConnectionError, match="403"):
            serve_client.export_read({**where, "object": where["object"].split("/")[0] + "/../../x"}, serve_url)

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
    def test_exports_outlive_their_owners_lease(self, serve_url, ET_prompt, monkeypatch):
        from nnsight.modeling.vllm import VLLM
        from nnsight.modeling.vllm.serve import http

        # No heartbeat: as if the harvesting process had exited.
        monkeypatch.setattr(http, "keep_alive", lambda *args: None)
        harvester = VLLM("gpt2")
        with harvester.trace(ET_prompt, temperature=0.0, max_tokens=1, serve=serve_url):
            where = harvester.transformer.h[3].export(lambda out: out).save()
            kept = harvester.transformer.h[3].output.clone().save()
        time.sleep(OWNER_TTL * 1.5)
        # A later process with the same owner key reads them.
        reader = VLLM("gpt2")
        reader.owner = harvester.owner
        assert torch.equal(reader.export_read(where, serve_url), kept.cpu())

    @torch.no_grad()
    def test_an_acknowledged_export_goes_after_the_grace_period_and_others_stay(self, serve_url, ET_prompt):
        from nnsight.modeling.vllm import VLLM

        model = VLLM("gpt2")
        with model.trace(ET_prompt, temperature=0.0, max_tokens=1, serve=serve_url):
            done = model.transformer.h[3].export(lambda out: out).save()
        with model.trace(ET_prompt, temperature=0.0, max_tokens=1, serve=serve_url):
            pending = model.transformer.h[5].export(lambda out: out).save()
            kept = model.transformer.h[5].output.clone().save()
        assert done["object"] != pending["object"]
        model.export_read(done, serve_url)
        assert model.export_ack(done, serve_url) == EXPORT_GRACE
        model.export_read(done, serve_url)  # still there during the grace period
        deadline = time.monotonic() + EXPORT_GRACE * 10
        while time.monotonic() < deadline:
            try:
                model.export_read(done, serve_url)
            except (KeyError, ConnectionError) as error:
                # Gone before the lookup, or between the lookup and the read.
                assert "acknowledged" in str(error) or "410" in str(error)
                break
            time.sleep(0.5)
        else:
            pytest.fail("the acknowledged export was not deleted")
        assert torch.equal(model.export_read(pending, serve_url), kept.cpu())

    def test_a_trace_alone_keeps_its_owner_alive(self, serve_url, ET_prompt):
        from nnsight.modeling.vllm import VLLM
        from nnsight.modeling.vllm.serve import http

        model = VLLM("gpt2")
        with model.trace(ET_prompt, temperature=0.0, max_tokens=1, serve=serve_url):
            hidden = model.transformer.h[0].output.save()
        assert (serve_url.rstrip("/"), model.owner) in http._beating


@torch.no_grad()
def test_an_export_downloads_from_the_bucket_by_presigned_url(s3_url, ET_prompt, monkeypatch):
    from nnsight import sink
    from nnsight.modeling.vllm import VLLM

    fetched = []
    real = sink.fetch_url
    monkeypatch.setattr(sink, "fetch_url", lambda url, *span: fetched.append(url) or real(url, *span))
    model = VLLM("gpt2")
    with model.trace(ET_prompt, temperature=0.0, max_tokens=1, serve=s3_url):
        where = model.transformer.h[3].export(lambda out: out).save()
        kept = model.transformer.h[3].output.clone().save()
    model.export_flush(serve=s3_url)
    assert torch.equal(model.export_read(where, s3_url), kept.cpu())
    # The bytes came from the bucket, not through the server.
    assert fetched and not any(url.startswith(s3_url) for url in fetched)


def test_the_sweep_deletes_expired_and_acknowledged_objects_and_keeps_the_rest(tmp_path, monkeypatch):
    import asyncio

    from nnsight.modeling.vllm.serve import server
    from nnsight.sink import LocalSink, Parts

    sink = LocalSink(str(tmp_path))
    long_ago, acknowledged, fresh = "owner_a/req1/0", "owner_a/req2/0", "owner_b/req3/0"
    for handle in (long_ago, acknowledged, fresh):
        for worker in ("w1", "w2"):
            sink.put(f"{handle}/{worker}.safetensors", Parts([b"bytes"]), 5)
    then = time.time() - 100
    os.utime(tmp_path / long_ago / "w1.safetensors", (then, then))
    monkeypatch.setattr(server, "_sink", sink)
    monkeypatch.setattr(server, "_expiry", 50.0)
    monkeypatch.setattr(server, "_acked", {acknowledged: time.time() - 1, fresh: time.time() + 60})
    asyncio.run(server._sweep(time.time()))
    assert sorted(key for key, _ in sink.listing()) == [f"{long_ago}/w2.safetensors", f"{fresh}/w1.safetensors", f"{fresh}/w2.safetensors"]
    assert server._acked == {fresh: pytest.approx(time.time() + 60, abs=5)}


def test_a_directory_sink_is_refused_when_the_workers_run_on_several_hosts(tmp_path, monkeypatch):
    import asyncio
    import types

    from nnsight.modeling.vllm.serve import server
    from nnsight.sink import LocalSink

    async def collective_rpc(method):
        assert method == "nnsight_export_start"
        return ["node-a", "node-a", "node-b", "node-b"]

    monkeypatch.setattr(server, "_sink", LocalSink(str(tmp_path)))
    monkeypatch.setattr(server, "_model", types.SimpleNamespace(vllm_entrypoint=types.SimpleNamespace(collective_rpc=collective_rpc)))
    with pytest.raises(RuntimeError, match="node-a.*node-b.*--export-bucket"):
        asyncio.run(server._start_background())
