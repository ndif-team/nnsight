---
title: vLLM parallelism and architectures
one_liner: Tensor parallelism is transparent to a block; mixture-of-experts and hybrid trunks on vLLM.
tags: [models, vllm, tensor-parallel, moe]
related: [docs/models/vllm.md, docs/models/tensor-parallel.md, docs/models/index.md]
sources: [src/nnsight/modeling/vllm/fragments.py, src/nnsight/modeling/vllm/store.py, src/nnsight/modeling/vllm/batching.py, tests/vllm/test_tensor_parallel.py, tests/vllm/test_moe_batching.py]
---

# Parallelism and architectures

## Tensor parallelism is transparent

```python
model = VLLM("meta-llama/Llama-3.1-8B", tensor_parallel_size=4, dispatch=True)

with model.trace("Hello", temperature=0.0):
    out = model.model.layers[16].output             # (hidden, residual), both full width
    hidden = (out[0] + out[1]).clone().save()
```

`VLLMFragments` (`fragments.py`) gathers a `ColumnParallelLinear`/`RowParallelLinear` shard into the full tensor before your intervention reads it and re-splits on write, so every rank runs the same code on the same complete tensor: `qkv_proj.output`, `gate_up_proj.output`, `o_proj.input` and `down_proj.input` read at their full width; layer outputs and `norm.output` are whole on every rank already. Parameters are not: `layer.weight` is this rank's slice. A fused projection reads in the single-rank layout, `[q | k | v]` or `[gate | up]`, so a slice by head or `gate, up = x.chunk(2, -1)` means what it does at `tensor_parallel_size=1`; a subclass of either (MiniMax-M3's `qkv_proj`, Kimi's `in_proj_qkvgfab`) reads as the ranks' bare concatenation, `[q₀ k₀ v₀ | q₁ k₁ v₁]`. Verified in `tests/vllm/test_tensor_parallel.py`.

Rules for block code under TP: every rank runs the block, so keep control flow rank-independent; a tensor referenced from outside travels with the block to every rank; an in-block `torch.randn` agrees across ranks (vLLM seeds every worker alike). The client-side `print(model)` shows `tp_size=1` whatever you asked for — check `layer._module.weight.shape` inside the block for the real slice.

An export on an engine built with `export_dir` (`module.export()`, `store.export(tensor)`) is written by one rank, the ranks taking turns, and `read` resolves the handle the trace returns whichever rank wrote it. `module.export()` writes the module's `.output`, which is gathered as above, so a sharded linear or `FusedMoE` output is written at its full width whichever rank writes it. A tensor that is not gathered, such as a weight slice or a value computed from one, is written as the rank whose turn it is holds it; every record and handle names that rank (`"rank"`), and `read` raises `ValueError` when the record found under a handle's key has another shape or dtype than the handle. Each worker writes `NNSIGHT_VLLM_EXPORT_SHARDS` files in parallel (default `8 // tensor_parallel_size`, at least 1) out of a pinned host buffer of `NNSIGHT_VLLM_EXPORT_BUFFER` bytes on its GPU's NUMA node (default 4 GiB divided across the ranks, rounded down to a power of two, at least 1 GiB), and holds at most `NNSIGHT_VLLM_EXPORT_STAGING` bytes of device copies waiting for their transfer (default 2 GiB divided across the ranks, at least 1 GiB). With `NNSIGHT_VLLM_EXPORT_WB_THRESHOLD` set to a fraction in `[0, 1)` (default 0, each copy written as it lands), a worker's writers hold the copied exports until they fill that fraction of the buffer, then write until none are left while later exports fill the rest; an export that finds no room in the buffer, and `export_flush()`, have them write whatever is held, so call `export_flush()` before reading.

A logit lens goes through the model's own logits path, which gathers the vocab shards; calling `model.lm_head(h)` directly raises `LMHead's weights should be used in the sampler`:

```python
out = model.model.layers[20].output
h = (out[0] + out[1])[-1:]
logits = model.logits_processor(model.lm_head, model.model.norm(h))   # [1, vocab]
top1 = logits.argmax(-1).item()
```

## Pipeline parallelism

`pipeline_parallel_size > 1` splits the trunk by layers: each stage holds a contiguous run of layers, the first stage the embeddings, the last stage the final norm, the head and the sampler. The block is written against the whole tree and every stage runs all of it. What a stage does with a module it does not hold:

| use of a module on another stage | what happens |
|---|---|
| read `.output`, `.input`, `.inputs` | the block waits for the value; the owning stage sends it as its own copy of the block reads it |
| write `.output`, `.input`, `.skip()` | absorbed here, applied on the owning stage |
| `module.param("weight")` | the head's parameters are on every stage from load, under whatever names the checkpoint gives them; any other parameter is fetched from the owning stage when a request first reads it and dropped when that request finishes |
| `module.weight` (the attribute) | raises, naming the owning stage; use `param("weight")` |
| call the module, `model.model.norm(h)` | the module's state is fetched from the owning stage for the request and the call runs here on it; a module that computes from a buffer outside its state dict has to be called on its owner; under tensor parallelism only a module that is not sharded (a norm) or the head can be called this way, and a sharded layer of an earlier stage fails with a shape error |
| pass the module to a call, `model.logits_processor(model.lm_head, h)` | the call is given a copy of the module carrying the owning stage's state: the head's is on every stage from load, any other module's is fetched for the request |
| `module.export()` | returns a handle at once and waits for nothing; the owning stage writes the output to its export file |
| `.source` of the module | fails to resolve any operation |

A value a trace only keeps should be exported, not read and saved: a read is sent to every other stage, an export is not. The engine is built with `export_dir`, each stage writes the outputs of the modules it holds to a file there, and the trace returns handles that `read` resolves after `model.export_flush()` (`await model.aexport_flush()` on an engine built with `mode="async"`):

```python
from nnsight.modeling.vllm.store import read

model = VLLM("Qwen/Qwen2.5-14B-Instruct", pipeline_parallel_size=2, export_dir="/data/acts")
with model.trace(prompt):
    handles = nnsight.save([layer.export(lambda out: out[0]) for layer in model.model.layers])
model.export_flush()
first = read(handles[0])                                    # layer 0's hidden state, [tokens, hidden]
```

The function passed to `export` picks what is written out of the module's output and runs on the stage that holds the module; without one the whole output is written, and `read` returns the tensors of a tuple as a list. `export()` and `.output` of the same module can both be used at one site. A module more than one stage holds cannot be exported.

A module vLLM builds on more than one stage and calls on one (the token embedding of a model with tied embeddings, built on the first and the last stage) reads the same from every stage: the stage whose forward calls it sends its value. `tracer.result` is each stage's own.

Saved values are collected from the last stage, whose copy of the block is served every value and runs to the end; a cache observes the modules of the stage it runs on, and the stages' caches are unioned. A read of another stage's module is a copy taken as the block read it, carried with the step's activations to the stages after the owner and, from the last stage, back to the earlier ones after sampling; a value the owner did not serve in a step raises on the reader at once. A value saved on the stage that holds its module is the copy that stage served, as on one GPU (see [vllm.md](vllm.md#a-read-is-a-copy-written-back)). `tracer.iter` steps every stage together. A `tracer.iter[:]` loop whose body only writes a later stage's module does not end on the earlier stage: bound the loop (`tracer.iter[:n]`) or read something in it each step.

The ordering rule is the one a single GPU has: a read parks the block until the model reaches the location, so a location the forward passes meanwhile is out of order afterwards. On a later stage this means a read of a later stage's value parks the block until that stage runs, and the local layers passed in the meantime cannot be read after it. Read the local values first.

```python
model = VLLM("Qwen/Qwen2.5-14B-Instruct", pipeline_parallel_size=2)
with model.trace(prompt):
    early = model.model.layers[3].output[0]                 # stage 0's layer, local there
    normed = model.model.norm.output[0]                     # stage 1's, sent where needed
    logits = normed[-1] @ model.lm_head.param("weight").T   # the head, fetched to stage 0
    top1 = logits.argmax(-1).save()
```

## Mixture-of-experts models and expert parallelism

MoE models (Qwen-MoE, DeepSeek, Mixtral, ...) work with the same transparency, in both expert layouts vLLM offers on the same ranks:

- **default** (`enable_expert_parallel=False`): every rank holds a slice of every expert's matrices (the dense-MLP TP sharding, fused across experts);
- **expert parallel** (`enable_expert_parallel=True`): each rank holds `num_experts / world_size` whole experts.

The router (`mlp.gate`, a `ReplicatedLinear`) is full and identical on every rank, so reading or swapping router logits needs no gathering. The fused-experts module (`mlp.experts`, a `FusedMoE`) reads whole too: a layer that returns per-rank partial sums is all-reduced on access, and a write-back is divided by the group size so the model's own all-reduce reconstructs it exactly once (`tests/vllm/test_moe_batching.py`). The exception: a sequence-parallel MoE layer is split by rows rather than summed, which nnsight does not correct, so it reads as one rank's rows.

Individual experts are **not** addressable as submodules: vLLM stacks all local experts into fused weight tensors consumed by one grouped kernel, so there is no `experts[3]` at any parallelism level. The top-k selection and routing weights are computed inside that kernel too — recompute them from the logits. `mlp.gate.output` is `(logits, bias)`, `[tokens, num_experts]`; to ablate an expert, mask its router logit: `mlp.gate.output[0][:, e] = -inf`.

```python
with model.trace(prompt, temperature=0.0, max_tokens=6) as tracer:
    tops = list().save()
    for _ in tracer.iter[:6]:
        logits, _bias = model.model.layers[5].mlp.gate.output
        tops.append(logits[-1].topk(2).indices.clone())
```

On `TransformersModel` the same router-logit mask is a silent no-op; see
[ablating an MoE expert](../patterns/ablation.md#ablating-an-moe-expert).

## Hybrid (linear-attention) trunks

Qwen3-Next / Qwen3.5-style models interleave gated-delta-net layers with full-attention layers. Both are ordinary decoder-layer envoys; tell them apart by the child they carry, `layers[i].linear_attn` or `layers[i].self_attn`. The recurrent state lives in vLLM's state cache, not in any module output. `taps=` works on these models, and tapped generation matches eager exactly. Checkpoints with a vision tower (`Qwen3_5ForConditionalGeneration`) load and trace on text; their decoder layers are at `model.language_model.model.layers`.

## vLLM versions

The tested version and the pin: [vllm.md](vllm.md#vllm-versions). Scripts need an `if __name__ == "__main__":` guard on one card as much as under tensor parallelism; see [vllm.md](vllm.md#gotchas).
