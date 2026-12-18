"""A tiny causal transformer over flat token rows, for the nnengine executor tests.

``forward(input_ids, layout, kv)`` takes every request's rows of the step back
to back (``layout.spans``) at absolute positions from ``layout.chunk_starts``,
attends causally to the request's cached keys and values in ``kv``, and
appends its own. Attention probabilities pass through ``mixer.probs`` as
``[T, heads, max_context]`` (zero past each row's context), the kernel site.
Module names are deliberately not ``layers``/``lm_head``.
"""

from __future__ import annotations

import torch
from torch import nn

from nnsight.nnengine import (
    BatchLayout,
    ModelSchema,
    ModuleHandle,
    Scalar,
    State,
    Tensor,
    backward,
    backward_root,
    decode,
    is_linearized_backward,
    keep_for_backward,
    prefill,
    program,
    save,
    step,
)

VOCAB, WIDTH, HEADS, DEPTH = 61, 24, 4, 3


class Mixer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.qkv = nn.Linear(WIDTH, 3 * WIDTH)
        self.out = nn.Linear(WIDTH, WIDTH)
        self.probs = nn.Identity()

    def forward(self, x: torch.Tensor, layout, kv: dict, index: int) -> torch.Tensor:
        q, k, v = self.qkv(x).view(len(x), 3, HEADS, WIDTH // HEADS).unbind(1)
        contexts, scores = [], []
        for g, (start, end) in enumerate(layout.spans):
            key = (layout.req_ids[g], index)
            past_k, past_v = kv.get(key, (k[:0], v[:0]))
            keys, values = torch.cat([past_k, k[start:end]]), torch.cat([past_v, v[start:end]])
            kv[key] = (keys.detach(), values.detach())
            logits = torch.einsum("nhd,lhd->nhl", q[start:end], keys) / (WIDTH // HEADS) ** 0.5
            first = layout.chunk_starts[g]
            allowed = torch.arange(len(keys))[None, :] <= (first + torch.arange(end - start))[:, None]
            scores.append(logits.masked_fill(~allowed[:, None, :], float("-inf")).softmax(-1))
            contexts.append((values, len(keys)))
        width = max(length for _, length in contexts)
        padded = torch.cat([nn.functional.pad(s, (0, width - s.shape[-1])) for s in scores])
        probs = self.probs(padded.detach() if is_linearized_backward() else padded)
        rows = []
        for (start, end), (values, length) in zip(layout.spans, contexts):
            rows.append(torch.einsum("nhl,lhd->nhd", probs[start:end, :, :length], values).reshape(end - start, WIDTH))
        return self.out(torch.cat(rows))


class Norm(nn.LayerNorm):
    """LayerNorm whose 1/std scale is a constant under a linearized_dx forward."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not is_linearized_backward():
            return super().forward(x)
        centered = x - x.mean(-1, keepdim=True)
        scale = torch.rsqrt(centered.square().mean(-1, keepdim=True) + self.eps)
        return centered * scale.detach() * self.weight + self.bias


class Block(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.norm = Norm(WIDTH)
        self.mixer = Mixer()
        self.ffn = nn.Sequential(nn.Linear(WIDTH, 2 * WIDTH), nn.GELU(), nn.Linear(2 * WIDTH, WIDTH))

    def forward(self, x: torch.Tensor, layout, kv: dict, index: int) -> torch.Tensor:
        x = x + self.mixer(self.norm(x), layout, kv, index)
        return x + self.ffn(x)


class TinyFlatLM(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.Embedding(VOCAB, WIDTH)
        self.position = nn.Embedding(64, WIDTH)
        self.decoder_blocks = nn.ModuleList(Block() for _ in range(DEPTH))
        self.final_norm = Norm(WIDTH)
        self.output_projection = nn.Linear(WIDTH, VOCAB)

    def forward(self, input_ids: torch.Tensor, layout, kv: dict) -> torch.Tensor:
        positions = torch.cat([torch.arange(c, c + e - s) for c, (s, e) in zip(layout.chunk_starts, layout.spans)])
        x = self.embed(input_ids) + self.position(positions)
        for index, block in enumerate(self.decoder_blocks):
            x = block(x, layout, kv, index)
        return self.output_projection(self.final_norm(x))


def tiny_model(seed: int = 0) -> TinyFlatLM:
    torch.manual_seed(seed)
    return TinyFlatLM().double().eval()


SCHEMA = ModelSchema(
    layer_order=tuple(f"decoder_blocks.{i}" for i in range(DEPTH)) + ("final_norm", "output_projection"),
    tokenwise_modules=frozenset({"final_norm", "output_projection"}),
    kernel_sites={f"decoder_blocks.{i}.mixer": ("probs",) for i in range(DEPTH)},
)


def prompts(*lengths: int, seed: int = 1) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    return {f"req{i}": torch.randint(0, VOCAB, (n,), generator=generator) for i, n in enumerate(lengths)}


def single_layout(length: int, *, start: int = 0, prompt: int | None = None, decode: bool = False) -> BatchLayout:
    return BatchLayout(
        req_ids=("ref",), spans=((0, length),), prompt_lengths=(prompt or length,), chunk_starts=(start,), is_decode=decode
    )


# The five design examples.


@program
class Steer:
    """Uniform steering at every token, prompt and generated."""

    vec: Tensor[("d",), "float64"]
    alpha: Scalar["float64"]

    @step
    def body(self, model):
        h = model.decoder_blocks[self.layer].output
        model.decoder_blocks[self.layer].output = h + self.alpha * self.vec


@program
class LogitLens:
    """The last prompt token's hidden state read through the final norm and unembedding."""

    @prefill
    def body(self, model):
        h = model.decoder_blocks[self.layer].output
        save("lens", model.output_projection(model.final_norm(h[-1])).log_softmax(-1))


@program
class PooledReadout:
    """Streaming whole-prompt statistics, a pooled logit lens, and a write gated to the last prompt token."""

    @prefill
    def body(self, model, ctx):
        h = model.decoder_blocks[self.layer].output
        pooled = h.mean(0)
        save("mean", pooled)
        save("var", h.var(0))
        save("std", h.std(dim=0, correction=0))
        save("sum", h.sum(0))
        save("amax", h.amax(0))
        save("min_all", h.min())
        values, where = h.max(0)
        save("max_values", values)
        save("max_where", where)
        save("pooled_logits", model.output_projection(model.final_norm(pooled)))
        model.decoder_blocks[self.layer].output = torch.where(ctx.is_last_prompt, h + pooled, h)


@program
class Monitor:
    """An SAE feature monitor: prefill records the peak, decode counts firings and damps the layer once it fired twice."""

    sae: ModuleHandle["tokenwise"]
    threshold: Scalar["float64"]
    fired = State(shape=(), dtype="float64")
    peak = State(shape=(), dtype="float64")

    @prefill
    def warm(self, model, state):
        state["peak"] = self.sae(model.decoder_blocks[self.layer].output).amax()

    @decode
    def watch(self, model, state):
        h = model.decoder_blocks[self.layer].output
        features = self.sae(h)
        hit = (features.amax(-1) > self.threshold).double()
        state["fired"] = state["fired"] + hit.sum()
        state[self.peak] = torch.maximum(state["peak"], features.amax())
        model.decoder_blocks[self.layer].output = h * torch.where(state["fired"] > 1, 0.5, 1.0)
        save("fired", state["fired"])
        save("peak", state["peak"])


def attribution(mode: str):
    """Gradients of the target log-probability at two consecutive layers, under backward ``mode``."""

    @program
    class Attribution:
        target: Tensor[("vocab",), "float64"]

        @prefill
        def forward(self, model):
            keep_for_backward("h", model.decoder_blocks[self.layer].output)
            keep_for_backward("h_next", model.decoder_blocks[self.layer + 1].output)
            logp = model.logits.log_softmax(-1)
            loss = logp.topk(2)[0] if mode == "batched_vjp" else (logp * self.target).sum(-1)
            backward_root("loss", loss)
            save("loss", loss)

        @backward(mode=mode)
        def grads_of(self, grads):
            save("g_next", grads["h_next"])
            if self.cut:
                grads["h_next"] = grads["h_next"] * 0
            save("g", grads["h"])

    return Attribution


class TinySAE(nn.Module):
    def __init__(self, seed: int = 3) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.encode = nn.Linear(WIDTH, 2 * WIDTH, dtype=torch.float64)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.encode(x))
