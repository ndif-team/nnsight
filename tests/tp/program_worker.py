"""One rank of the tensor-parallel program test, run under ``torch.distributed.run``.

Not a test module: ``test_tp_program.py`` launches this once as a single
process (``--tp 1``) and once across two CPU ranks over gloo, then compares
what each rank wrote. Every rank runs the identical programs; the one branch on
rank makes ranks other than 0 sample differently, to check they decode rank 0's tokens.

    python -m torch.distributed.run --nproc_per_node=2 program_worker.py --tp 2 --repo DIR --out DIR
"""

from __future__ import annotations

import argparse
import os

import torch

from nnsight.program.dsl import (
    ModuleHandle,
    Scalar,
    State,
    Tensor,
    backward,
    backward_root,
    keep_for_backward,
    prefill,
    program,
    save,
    step,
    step_program,
    stop_if,
)

PROMPTS = ["w2 w3", "w2 w3 w4 w5 w6"]
HIDDEN, INTERMEDIATE, VOCAB = 32, 64, 129


class LocalSAE(torch.nn.Module):
    """Uploaded as a ModuleIR: the server never imports this class."""

    def __init__(self) -> None:
        super().__init__()
        generator = torch.Generator().manual_seed(1)
        self.encoder = torch.nn.Parameter(torch.randn(HIDDEN, 16, generator=generator) / HIDDEN**0.5)
        self.decoder = torch.nn.Parameter(torch.randn(16, HIDDEN, generator=generator) / 4)

    def forward(self, x):
        return torch.relu(x @ self.encoder) @ self.decoder


@step_program
def reads(model):
    mlp = model.model.layers[0].mlp
    save("embed", model.model.embed_tokens.output)
    save("gate", mlp.gate_proj.output)
    save("down_in", mlp.down_proj.input)
    save("down_out", mlp.down_proj.output)
    save("head", model.lm_head.output)
    save("logits", model.logits)


@step_program
def edits(
    model,
    shift: Tensor[("d_model",), "float32"],
    wide: Tensor[(INTERMEDIATE,), "float32"],
    vocab: Tensor[("vocab_size",), "float32"],
):
    # Each scale zeroes a span that straddles the rank boundary of its side.
    mlp = model.model.layers[0].mlp
    model.model.embed_tokens.output = model.model.embed_tokens.output + shift
    mlp.gate_proj.output = mlp.gate_proj.output * wide
    mlp.down_proj.input = mlp.down_proj.input * wide
    edited = mlp.down_proj.output * 2.0 + shift
    mlp.down_proj.output = edited
    save("down_out", edited)
    model.lm_head.output = model.lm_head.output * vocab
    save("logits", model.logits)


@step_program
def skips(model, wide: Tensor[(INTERMEDIATE,), "float32"]):
    first, second = model.model.layers[0].mlp, model.model.layers[1].mlp
    first.down_proj.skip(first.input * 0.5)
    save("down_skipped", first.down_proj.output)
    second.gate_proj.skip(second.input[:, :1] * wide)
    save("gate_skipped", second.gate_proj.output)
    save("logits", model.logits)


@program
class Hosts:
    sae: ModuleHandle["tokenwise"]

    @prefill
    def body(self, model):
        layer = model.model.layers[0]
        save("adhoc_gate", layer.mlp.gate_proj(layer.mlp.input))
        down_in = layer.mlp.down_proj.input
        save("adhoc_down", layer.mlp.down_proj(down_in))
        h = model.model.layers[1].output
        save("lens", model.lm_head(model.model.norm(h)))
        save("sae", self.sae(h))
        save("logits", model.logits)


@program
class Decode:
    shift: Tensor[("d_model",), "float32"]
    limit: Scalar["int64"]
    count = State(shape=(), dtype="int64", init=0)

    @step
    def body(self, model, state):
        save("gate_last", model.model.layers[0].mlp.gate_proj.output[-1])
        mlp = model.model.layers[1].mlp
        mlp.down_proj.skip(mlp.input * 0.25)
        h = model.model.layers[1].output
        model.model.layers[1].output = h + self.shift
        save("logits", model.logits)
        state["count"] = state["count"] + 1
        stop_if(state["count"] >= self.limit)


def _gradients(mode: str):
    @program
    class Gradients:
        @prefill
        def forward(self, model):
            # Every kind of side: a vocab-parallel partial, a column-parallel shard, a
            # row-parallel shard and partial, a replicated output; and a skip under autograd.
            mlp = model.model.layers[0].mlp
            keep_for_backward("embed", model.model.embed_tokens.output)
            keep_for_backward("gate", mlp.gate_proj.output)
            keep_for_backward("down_in", mlp.down_proj.input)
            keep_for_backward("down_out", mlp.down_proj.output)
            keep_for_backward("h0", model.model.layers[0].output)
            second = model.model.layers[1].mlp
            second.down_proj.skip(second.input * 0.5)
            backward_root("root", model.logits[:2] if mode == "batched_vjp" else model.logits[3])

        @backward(mode=mode)
        def grad(self, grads):
            save("h0", grads["h0"])
            if mode == "standard_dx":
                grads["h0"] = grads["h0"] * 0.5
            for name in ("down_out", "down_in", "gate", "embed"):
                save(name, grads[name])

    return Gradients


def build(repo: str, tp: int):
    from nnsight.modeling.transformers import TransformersModel

    if tp == 1:
        return TransformersModel(repo, task="text-generation", dispatch=True, device_map={"": "cpu"})
    from transformers.distributed import DistributedConfig

    model = TransformersModel(repo, task="text-generation", dispatch=True, distributed_config=DistributedConfig(tp_size=tp))
    assert model.interleaver.fragments.enabled, "sharded model did not enable the TP path"
    return model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    from nnsight.modeling.transformers import TransformersModel

    model = build(args.repo, args.tp)
    results: dict = {
        "schema": model.schema(),
        "meta_schema": TransformersModel(args.repo, task="text-generation").schema(),
    }

    def record(name: str, outputs) -> None:
        outputs = outputs if isinstance(outputs, list) else [outputs]
        for index, output in enumerate(outputs):
            for key, entries in output.saves.items():
                results[f"{name}.{index}.{key}"] = torch.stack([torch.as_tensor(entry).detach().float() for entry in entries])
            results[f"{name}.{index}.tokens"] = torch.tensor(output.tokens)
            results[f"{name}.{index}.stopped"] = torch.tensor(output.stopped)

    # Zero spans crossing each side's rank boundary (32 of 64, 64 of 129).
    wide = torch.ones(INTERMEDIATE)
    wide[INTERMEDIATE // 2 - 3 : INTERMEDIATE // 2 + 5] = 0
    vocab = torch.linspace(0.5, 1.5, VOCAB)
    vocab[VOCAB // 2 - 3 : VOCAB // 2 + 5] = 0
    shift = torch.linspace(-1.0, 1.0, HIDDEN)

    record("reads", model.run_program(reads, PROMPTS))
    record("edits", model.run_program(edits, PROMPTS, shift=shift, wide=wide, vocab=vocab))
    record("skips", model.run_program(skips, PROMPTS, wide=wide))
    record("hosts", model.run_program(Hosts, PROMPTS, sae=LocalSAE()))
    # The first request stops a step before the second, so the last decode step skips
    # `down_proj` for one active row of two.
    per_request = [{"shift": shift, "limit": 2}, {"shift": shift, "limit": 3}]
    record("decode", model.run_program(Decode, PROMPTS, bindings=per_request, max_new_tokens=3))
    # A rank whose argmax lands elsewhere (a one-ULP tie in its logits) still decodes rank 0's
    # token: here every rank but 0 picks the next id over, and must match the one-rank run.
    from nnsight.program.hf_executor import _Run

    root = _Run._root
    if int(os.environ.get("RANK", 0)) != 0:
        _Run._root = lambda self, *args, **kwargs: (root(self, *args, **kwargs) + 1) % VOCAB
    record("consensus", model.run_program(Decode, PROMPTS, bindings=per_request, max_new_tokens=3))
    _Run._root = root
    # Left-padded: the short prompt's padding query rows have every key masked, and the
    # linearized attention gives them zero weights, so no NaN reaches a real row's gradient.
    for mode in ("standard_dx", "batched_vjp", "linearized_dx"):
        record(mode, model.run_program(_gradients(mode), PROMPTS))

    torch.save(results, os.path.join(args.out, f"rank{int(os.environ.get('RANK', 0))}.pt"))


if __name__ == "__main__":
    main()
