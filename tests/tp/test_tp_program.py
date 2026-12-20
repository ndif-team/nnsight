"""Programs on a tensor-parallel model, on CPU over gloo.

A program reaches a module through the same controller a trace does, which sits
inside transformers' TP wrapper, so a column-parallel output or a row-parallel
input or partial output is this rank's piece there and is assembled before the
program reads it. These tests run every kind of program use on a tiny Llama
with an uneven vocabulary (129 over two ranks) once as a single process and
once over two ranks (``program_worker.py``), and compare every save on both
ranks against the single-process run.
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys

import pytest
import torch

from nnsight.modeling.tp import MINIMUM_TRANSFORMERS

pytest.importorskip("transformers", minversion=MINIMUM_TRANSFORMERS)

WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "program_worker.py")
TP_SIZE = 2
# float32 on a 2-rank CPU mesh: an all-reduce sums in another order than one matmul.
DRIFT = 1e-4


def _nnsight_path() -> str:
    import nnsight

    return os.path.dirname(os.path.dirname(os.path.abspath(nnsight.__file__)))


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("", 0))
        return sock.getsockname()[1]


def _checkpoint(path: str) -> None:
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    config = LlamaConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=129,
        tie_word_embeddings=True,
        pad_token_id=0,
    )
    torch.manual_seed(0)
    LlamaForCausalLM(config).save_pretrained(path)
    vocab = {"<pad>": 0, "<unk>": 1, **{f"w{index}": index for index in range(2, 129)}}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    PreTrainedTokenizerFast(tokenizer_object=tokenizer, pad_token="<pad>", unk_token="<unk>", padding_side="left").save_pretrained(path)


def _run(tp: int, repo: str, out: str) -> None:
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(filter(None, [_nnsight_path(), os.environ.get("PYTHONPATH")])),
        "CUDA_VISIBLE_DEVICES": "",  # transformers picks the CPU mesh only with no CUDA device visible
        "OMP_NUM_THREADS": "1",
        "HF_HUB_OFFLINE": "1",
    }
    command = [sys.executable]
    if tp > 1:
        command += ["-m", "torch.distributed.run", f"--nproc_per_node={tp}", f"--master_port={_free_port()}"]
    command += [WORKER, "--tp", str(tp), "--repo", repo, "--out", out]
    completed = subprocess.run(command, env=env, capture_output=True, text=True, timeout=600)
    if completed.returncode != 0:
        pytest.fail(f"tp={tp} worker failed ({completed.returncode})\n{completed.stdout[-4000:]}\n{completed.stderr[-6000:]}")


@pytest.fixture(scope="module")
def runs(tmp_path_factory) -> tuple[dict, list[dict]]:
    repo = str(tmp_path_factory.mktemp("llama_uneven_vocab"))
    _checkpoint(repo)
    single, sharded = str(tmp_path_factory.mktemp("tp1")), str(tmp_path_factory.mktemp("tp2"))
    _run(1, repo, single)
    _run(TP_SIZE, repo, sharded)
    load = lambda directory, rank: torch.load(os.path.join(directory, f"rank{rank}.pt"), weights_only=False)  # noqa: E731
    return load(single, 0), [load(sharded, rank) for rank in range(TP_SIZE)]


def _matches(runs, prefix: str) -> None:
    reference, ranks = runs
    names = [name for name in reference if name.startswith(f"{prefix}.")]
    assert names, f"the single-process run recorded nothing under {prefix}"
    for rank, result in enumerate(ranks):
        for name in names:
            expected, actual = reference[name], result[name]
            assert actual.shape == expected.shape, f"rank {rank} {name}: {tuple(actual.shape)} vs {tuple(expected.shape)}"
            if not expected.is_floating_point():
                assert torch.equal(actual, expected), f"rank {rank} {name}: {actual} vs {expected}"
                continue
            scale = expected.abs().max().item() or 1.0
            drift = (actual - expected).abs().max().item() / scale
            assert drift < DRIFT, f"rank {rank} {name}: relative error {drift:.2e} against the single-process run"


def test_the_schema_is_the_same_on_meta_one_rank_and_two(runs) -> None:
    reference, ranks = runs
    assert reference["schema"].site_shapes["model.layers.0.mlp.gate_proj.output"] == (64,)
    assert reference["schema"].site_shapes["logits"] == (129,)
    for result in ranks:
        assert result["schema"] == reference["schema"] == reference["meta_schema"] == result["meta_schema"]


@pytest.mark.parametrize("prefix", ["reads", "edits", "skips"])
def test_sharded_sites_read_edit_and_skip_as_one_device(runs, prefix: str) -> None:
    _matches(runs, prefix)


def test_a_rowwise_skip_is_not_multiplied_by_the_rank_count(runs) -> None:
    reference, ranks = runs
    for request in range(2):
        name = f"skips.{request}.down_skipped"
        for result in ranks:
            torch.testing.assert_close(result[name], reference[name], atol=1e-5, rtol=1e-5)


def test_host_module_calls_and_an_uploaded_module_take_whole_tensors(runs) -> None:
    _matches(runs, "hosts")


def test_batched_decode_with_state_and_stop_if(runs) -> None:
    _matches(runs, "decode")
    reference, _ = runs
    assert reference["decode.0.stopped"] and len(reference["decode.0.tokens"]) == 2
    assert reference["decode.1.stopped"] and len(reference["decode.1.tokens"]) == 3


def test_every_rank_decodes_rank_zeros_samples(runs) -> None:
    _matches(runs, "consensus")


@pytest.mark.parametrize("mode", ["standard_dx", "batched_vjp", "linearized_dx"])
def test_backward_through_sharded_and_replicated_sites(runs, mode: str) -> None:
    _matches(runs, mode)
