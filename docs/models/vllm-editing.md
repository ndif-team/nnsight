---
title: Editing a vLLM engine
one_liner: model.edit() installs a block on the engine itself, so it runs for every request the engine serves — including requests from clients that never heard of nnsight.
tags: [models, vllm, editing, serving]
related: [docs/models/vllm.md, docs/models/vllm-serving.md, docs/models/index.md]
sources: [src/nnsight/modeling/vllm/vllm.py, src/nnsight/modeling/vllm/registration.py, src/nnsight/modeling/vllm/batched.py, src/nnsight/modeling/vllm/vectorized.py, src/nnsight/modeling/vllm/collect.py, tests/vllm/]
---

# Editing the engine

A trace carries its block on the request it rides. That is the right shape for
"run this one experiment", but it means a sweep serializes the same block once
per prompt, and it can only touch requests that *are* nnsight traces.

`model.edit()` sends the block over once and leaves it there. Every request
the engine runs afterwards gets its own copy — including requests submitted by
something that never heard of nnsight, e.g. another client of the same
`nnsight-serve` engine. Each copy has its own scope, so what it saves is that request's, and it
comes back on that request's output — the same place a trace's values arrive.

```python
model = VLLM("meta-llama/Llama-3.1-8B", dispatch=True)

with model.edit() as (tracer, edit):
    out = model.model.layers[16].output
    hidden = (out[0] + out[1]).clone().save()

# Not traces — plain vLLM requests. The block still runs for them.
outputs = model.generate(["The Eiffel Tower is in", "The capital of Japan is"],
                         max_tokens=5)

outputs[1].saves["hidden"]        # prompt 1's activations
edit.clear()
```

There is no id to join on: the value is on the output of the request that
produced it. For a *traced* request, reach it through `tracer.result.saves`.

The block is written exactly like a trace body — same envoy tree, same `.save()`.
It belongs to no particular request, so there is **no `tracer.invoke(...)`**. The
tracer is bound alongside the handle (as `Envoy.edit()` binds `(tracer, edited)`)
because `tracer.iter` / `tracer.all()` is what lets an installed block follow a
request across its generated tokens rather than seeing only the prefill:

```python
with model.edit() as (tracer, edit):
    readout = nnsight.save([])
    for step in tracer.all():
        readout.append(model.model.layers[16].output[0][-1].clone())
```

After `edit.clear()` a request's output has no `.saves` attribute at all — read it
with `getattr(output, "saves", {})` if the edit may be gone.

| Member | Description |
|---|---|
| `edit.clear()` | Stop running the block. `await edit.aclear()` on an async engine. |
| `edit.name` | The name it was installed under, or `None`. |
| `model.clear_edits()` | Clear every edit still installed. `await model.aclear_edits()` on an async engine. |

`edit(inplace=False)` — a copy of the model carrying the edit, which is what it means on
`TransformersModel` — is refused here: the block lands on the engine every caller shares, and
there is no copy to put it on instead. Trace the requests you want changed, or install the edit
and choose it per request with `edits=` (below).

## Named edits, and choosing them per request

`model.edit(name="probe")` tags the block. A request then picks which installed
edits run with `edits=[...]` — on `trace(...)`, on an `invoke(...)` (which wins
over the trace's), on a with-less `generate(...)`, on an async engine and on a
served one alike; it rides the request beside the block:

```python
with model.edit(name="probe") as (tracer, probe):
    score = model.model.layers[16].output[1][-1].norm().save()
with model.edit(name="steer") as (tracer, steer):
    model.model.layers[8].output[0][:] += v
with model.edit() as (tracer, always):                      # unnamed
    stamp = nnsight.save(True)

model.generate(prompts, max_tokens=5)                       # all three run
model.generate(prompts, max_tokens=5, edits=["probe"])      # probe + always; no steer
model.generate(prompts, max_tokens=5, edits=[])             # always only

with model.trace(max_tokens=5, edits=["steer"]) as tracer:
    with tracer.invoke(prompt_a):                           # steer + always
        ...
    with tracer.invoke(prompt_b, edits=[]):                 # always only
        ...
```

The rule: no `edits=` runs every edit; `edits=[...]` runs the named ones it lists
**plus every unnamed edit**. A name is a tag, not a key — two edits installed
under one name both run when it is asked for. Naming an edit nothing is
installed under raises (`ValueError`) at the call on a local engine, and comes
back as the request's error from a served one. `edits="probe"` (a string) is
refused; write the list.

An error raised inside an installed block is re-raised where its values would have arrived.

**When an edit and a trace save the same name**, `tracer.result.saves` holds the edit's value (the
trace's comes back as your variable), while a `model.generate(...)` output's `.saves` holds both
with the trace's winning and `.nnsight_saves` holds the trace's alone. Different names avoid it.

## Vectorized edits: one run per step for all requests

A block written for one request runs once per engine step for every request
running it, whatever step of its own generation each request is at, when it is
in the form below. Installing the edit decides it, in two parts. First the
block's source is read: Python whose path could differ between requests or
steps (a branch on a request's value, a loop over it, a name kept from one
step to the next, a call of a helper function) puts it outside the form. Then
the `with` exit runs the block alone (no other installed edit runs) on three
short prompts of different lengths, two tokens each, where each tensor call
is checked against the list below. A block in the form is installed
vectorized (`edit.vectorized` is `True`); any other block is installed to run
once per request, which accepts any Python, with a `UserWarning` naming the
line outside the form. Saves come back per request either way, and any other
error of the check run is raised at the `with` exit, with the edit taken off
the engine. The same holds with `serve=`: the server runs the check on its
engine.

```python
with model.edit() as (tracer, edit):
    seen = nnsight.save([])
    for step in tracer.all():
        hidden = model.model.layers[8].output[0]
        score = hidden[-1:] @ probe                  # this request's last token
        hidden[-1:] += torch.where(score.unsqueeze(-1) > 0, v, 0 * v)
        seen.append(score)
```

The block must be straight-line code over the request's values. In the block:

- A value of a request's tokens takes calls that treat each token alone
  (pointwise ops, dtype conversions, `zeros_like`/`ones_like`/`full_like`/`empty_like`,
  `x @ constant`, and along a constant non-token dim: reductions (`sum`,
  `mean`, `max`, `norm`, `logsumexp`, `argmax`, ...), `softmax`, `topk`,
  `sort`, `argsort`, `median`, `F.normalize`, `F.cosine_similarity`,
  `torch.cat`, `torch.stack`, `flatten`, `unflatten`, `split`, `chunk`),
  views whose constant dims leave the token axis first (`unsqueeze(-1)`,
  `squeeze(1)`, `transpose(1, 2)`, `permute(0, 2, 1)`, `narrow`, `select`,
  `movedim`; not `squeeze()`, `unsqueeze(0)` or `view(dtype)`), `torch.einsum` whose
  token letter comes first in every per-token operand and in the output
  (`"td,dk->tk"`, `"td,d->t"`), a reshape or view whose first entry is
  `x.shape[0]` or `-1` and whose rest holds one token's elements
  (`x.reshape(x.shape[0], H, D_h)`, `x.view(-1, H, D_h)`), `x[0]`, `x[-1]`,
  `x[:1]`, `x[-1:]`, `sum`/`mean`/`amax`/`amin`/`max`/`min`/`std`/`var`/`median`
  over the tokens (`dim=0` or no dim, with `keepdim` wherever PyTorch takes
  it, so `h - h.mean(dim=0, keepdim=True)` works; `sum`/`mean`/`max`/`min`
  take it only with a dim), elementwise `torch.max(a, b)`/`torch.min(a, b)`,
  and calls of token-wise modules
  (linear layers, norms, embeddings, a module attached with `rows="token"`).
- On `x[-1]` and the other selections of one token, `view`, `unsqueeze`,
  indexing with ints and slices, and a conversion to the same dtype and device
  give a view that sees later writes to the model's value, as for one request;
  `reshape`, `flatten`, `contiguous`, `split` and `chunk` are refused (for one
  request they are a view or a copy depending on the layout: `.clone()` first).
- A choice per request is `torch.where(condition, a, b)`, not `if`; `float(x)`,
  `.item()` branches, `len(x)` and other token positions are refused.
- Nothing carries from one step to the next except a list saved above the
  loop, which each request collects; a value saved inside the loop, a list
  included, is the last step's. A name the loop body reads before binding it
  (a counter, a running total) is refused. Reading `step` is refused: it
  is an `int` when the block runs once per request.
- `tracer.all()` is the only step loop; without it the block runs a request's
  first step only. Other `tracer` members (`cache`, `batch`, `stop`, ...) are refused.
- `Envoy.export` writes once for the group and gives each request its record;
  under pipeline parallelism it takes one per-token tensor.

To measure the forms apart, `model.edit(_form=...)` forces one: `"request"`
(once per request, no check), `"vectorized"` (a block outside the form raises a
`RuntimeError` naming `NotVectorizable` at the `with` exit), or `"batched"` (a
block written over the whole step's group through `tracer.batch`; see
`nnsight.modeling.vllm.batched`).

## On an async engine

Installing the block is a `collective_rpc`, which on `mode="async"` can only be
awaited from inside the running loop — so use `async with`, and `aclear`:

```python
async with model.edit() as (tracer, edit):
    hidden = model.model.layers[16].output[0].save()

outputs = await model.generate(prompts, max_tokens=5)
outputs[1].saves["hidden"]

await edit.aclear()
```

A plain `with` on an async engine raises rather than silently not installing it,
and so does `clear_edits()` — a coroutine nobody awaits never runs, so a
sync-looking call would leave every edit in place and say nothing.

## When to edit instead of trace

- Sweeping many prompts — an edit pays the serialization once instead of per request, close to
  bare-vLLM speed. A traced sweep is much slower when the block reads `model.logits`,
  `model.samples` or `tracer.result`, since a reference to the model inside the block ships the
  model with every invoke; in a sweep, take the text from the edit's outputs.
- Instrumenting traffic you don't control (a served endpoint, another client).
- Keep tracing for one-off experiments, and whenever you want the values pushed
  back into your own variables.

> **Prefix caching is off by default — leave it off for an edit.** A
> prefix-cached token is served from the KV cache without a forward pass, so no
> hook fires and an installed block sees a short activation with no error. A
> trace asks for its own request to be recomputed and so needs nothing; an edit
> rides requests it did not create and cannot ask. nnsight builds engines with
> `enable_prefix_caching=False`; editing one built with it on warns.
