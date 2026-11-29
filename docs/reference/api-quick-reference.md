---
title: API Quick Reference
one_liner: Tables of every public model class, tracer method, envoy property, and top-level function.
tags: [reference, api]
---

# API Quick Reference

`model` is an `NNsight` / `TransformersModel` / `DiffusionModel` / `VLLM` instance; `tracer` is the value bound by `as tracer:`.

## Model classes

| Class | Import | One-liner |
|-------|--------|-----------|
| `NNsight` | `from nnsight import NNsight` | Wrap any `torch.nn.Module`. Recursively mirrors the module tree as envoys. |
| `TransformersModel` | `from nnsight import TransformersModel` | **Primary** HuggingFace class, backed by a `transformers.pipeline`. Any task via `task=...` (inferred if unset). |
| `DiffusionModel` | `from nnsight import DiffusionModel` | Wraps any `diffusers.DiffusionPipeline`; components (`unet`, `vae`, ...) are envoys. |
| `VLLM` | `from nnsight.modeling.vllm import VLLM` | vLLM-backed model; interventions run inside the engine's worker. `mode="sync"` (default) or `mode="async"`. |
| `LanguageModel` / `VisionLanguageModel` | `from nnsight import ...` | **Deprecated** — use `TransformersModel(repo_id, task="text-generation" / "image-text-to-text")`. |

Common constructor kwargs (via `HuggingFaceModel` / `Meta`): `dispatch=False` (load real weights now vs lazily on first run), `device=` (the one device to load onto: `"cpu"`, `"cuda:1"`, `0`; default the first accelerator), `device_map=` (spread across devices: `"auto"`, a dict; `device_map="cpu"` still lands on the GPU, see [Choosing a device](../models/transformers-model.md#choosing-a-device)), `revision=`, `rename=`. `TransformersModel` also takes `task=`, `tokenizer=`, `processor=`, `image_processor=`, `feature_extractor=`, `peft=<adapter repo id or path>`, `autocast_adapter_dtype=` (local only); after construction, `model.load_adapter(id)` swaps or removes the adapter and `model.disable_adapters()` / `enable_adapters()` switch it off and on (see [PEFT adapters](../models/transformers-model.md#peft-adapters)).

## Run methods

Each returns a tracer usable as `with model.<method>(...) as tracer:`. Give a run method input directly and the whole block is one implicit invoke; give it no input and define the batch with `tracer.invoke(...)` blocks.

`generate` and `pipe` called without a `with` run and return their result. **`trace` and `scan` without a `with` run nothing** — they return the tracer, and the `with` statement is what captures a body and starts the model. For a plain forward with no intervention, pass `trace=False` (only edits apply).

| Method | On | Runs | Returns (`tracer.result`) |
|--------|-----|------|--------------------------|
| `model.trace(*inputs, **kw)` | all | One forward pass. | The forward's return value (e.g. a `CausalLMOutput`). |
| `model.generate(*inputs, max_new_tokens=N, **kw)` | `TransformersModel`, `DiffusionModel` | Generation through the **model**, decoding with the checkpoint's own `generation_config` (which may sample — pass `do_sample=False` for greedy). | **Token ids** `[batch, seq]` (Transformers); pipeline output (Diffusers). |
| `model.pipe(*inputs, **kw)` | `TransformersModel` | The whole task **pipeline** (preprocess + forward + postprocess). | Its **records** — decoded text, labels, etc. |
| `model.scan(*inputs, **kw)` | all | One forward under fake tensors — shapes/dtypes only, no weights, no dispatch. | (Read shapes inside the block; fake tensors are invalid after it.) |
| `model.edit(*, inplace=False)` | all | Captures interventions as **defaults** replayed on every future trace. | `as (tracer, edited)` when `inplace=False`; `as tracer` when `inplace=True`. |
| `model.session(*, remote=False)` | all | A scope enclosing several traces that share values without `.save()`. | (Only `nnsight.save`d values survive the session.) |
| `with tensor.backward(...):` | any captured tensor | A backward pass; read `.grad` on tensors captured earlier in the forward. | — |

Notes:
- **Kwargs the tracer does not consume go to the underlying call** (the forward, `generate`, or the pipeline), and its return value is `tracer.result` —
  e.g. `generate(..., return_dict_in_generate=True, output_scores=True)` puts HF's full generation output there.
- `VLLM` sampling params (`temperature`, `max_tokens`, `top_p`, ...) go to `trace`/`invoke`, not the constructor.

## Tracer methods and attributes

`tracer` is bound by `with model.trace() as tracer:` (or `.generate()` / `.pipe()` / `.scan()`).

| Item | Signature | One-liner |
|------|-----------|-----------|
| `tracer.invoke` | `tracer.invoke(*args, **kwargs)` | Add one batched input group; its body's interventions see only its rows. Empty `tracer.invoke()` sees the whole batch. |
| `tracer.result` | `tracer.result` | The traced call's return value. |
| `tracer.iter` | `tracer.iter[slice\|int\|list]` | Target occurrences of a location across a repeated run (e.g. generation steps). Loop: `for step in tracer.iter[:3]:`. |
| `tracer.all` | `tracer.all()` | Shorthand for `tracer.iter[:]` — every occurrence. |
| `tracer.cache` | `tracer.cache(modules=None, device=cpu, dtype=None, detach=True, include_output=True, include_inputs=False, non_blocking=False)` | Record many modules' activations at once; returns a `CacheView` that fills as the run proceeds. |
| `tracer.barrier` | `tracer.barrier(n: int) -> Barrier` | A meeting point for `n` of this trace's blocks; the last to call it releases them all. |
| `tracer.stop` | `tracer.stop()` | Halt the model's forward pass early (raises `EarlyStopException`). |


## Envoy properties

Available on `model` and every wrapped submodule (`model.transformer.h[0].mlp`, ...). Read/written **inside a trace**; reading parks the worker until the model produces the value. Assigning replaces it in place.

| Item | Returns / accepts | One-liner |
|------|-------------------|-----------|
| `.output` | module's forward return | Read or overwrite the module's output. |
| `.input` | first positional arg (or first kwarg) | Read or overwrite the first input. |
| `.inputs` | `(args, kwargs)` | All inputs to the module's forward. |
| `.source` | `Source` | Operation-level access to the module's forward internals (see below). |
| `.kernel` | `Kernel` | Intermediate sites inside the fused kernel called by the module's forward (see below). |
| `.device` / `.devices` | `torch.device` / `set` | Device(s) of the module's parameters. |
| `._module` | `torch.nn.Module` | The wrapped module itself (not a copy) — for `config`, your own PyTorch hooks, `named_parameters()`, `requires_grad_(False)`. |

## Envoy / module methods

| Item | Signature | One-liner |
|------|-----------|-----------|
| `envoy.skip` | `envoy.skip(replacement)` | Bypass this module's forward, using `replacement` as its output. |
| `envoy(...)` | `envoy(*args, hook=False, **kwargs)` | Ad-hoc apply the module to a value (e.g. logit lens); the trace is stood down for the call, so it spends no occurrences. `hook=True` lets the trace watch it — for adapters/SAEs/LoRA attached to the tree. |
| `envoy.get` | `envoy.get("transformer.h.0.mlp")` | Fetch a descendant envoy by dotted path. |
| `envoy.modules` | `envoy.modules(include_fn=None, names=False)` | List all descendant envoys (optionally filtered / with paths). |
| `envoy.named_modules` | `envoy.named_modules(include_fn=None)` | `modules(names=True)` — `(path, envoy)` pairs. Paths carry the root's name (`model.transformer.h.0`); `get()` and `VLLM(taps=...)` take them without it. |
| `envoy.to` / `.cpu` / `.cuda` | `envoy.to(device)` | Move the underlying module; returns the envoy. |
| `envoy.clear_edits` | `envoy.clear_edits()` | Drop all edits accumulated by `edit(inplace=True)`. |
| `envoy[i]` / `for c in envoy` / `len(envoy)` | — | Index / iterate direct children (e.g. a `ModuleList`'s blocks). |
| `envoy.source.<op>_<n>` | e.g. `.source.relu_0`, `.source.h_0` | A `SourceEnvoy` for the n-th call of `<op>` (or assignment to `<name>`, whose `.output` is the assigned value); same `.input`/`.output`/`.skip`/`.source` interface. `print(envoy.source)` lists them; naming in [source.md](../usage/source.md#operation-naming). |
| `envoy.kernel.<site>(...)` | `.kernel.probs(heads=, query=, key=)`, `.kernel.scores(...)`, `.kernel.lse(heads=, query=)` | Read attention probabilities, fp32 scores, or per-row logsumexp from the SDPA kernel that ran, returned as a tensor with `.provenance`. Single `int` indices drop their axis; slices and lists keep it. Read-only, requested in forward order. [kernel.md](../usage/kernel.md). |
| `envoy.kernel.chunk_states(...)` / `.states(...)` | `.kernel.chunk_states(chunks=, heads=)`, `.kernel.states(tokens=, heads=)` | On a gated delta rule, Kimi delta attention, Mamba2, or Mamba mixer: read the recurrent state entering each chunk (`exact export`) or the state after each requested token (`exact export` at chunk ends and on Mamba, `derived` inside a chunk with boundary drift reported in `.provenance.note`). Returned in fp32 at prefill and at each decode step. [kernel.md](../usage/kernel.md#recurrent-states-of-a-chunked-kernel). |
| `envoy.kernel.expert_output(...)` / `.expert_activation(...)` / `.expert_input(...)` | `.kernel.expert_output(tokens=, slot=)`, `.kernel.expert_output(expert=e)` | On a `grouped_mm` or `batched_mm` experts module: read each `(token, slot)` pair's input, intermediate activation, or unweighted down projection (`[batch, seq, top_k, dim]`), or pass `expert=e` for a single expert's rows per token (`0` where not routed). Served as `exact export` in token order and in the forward's dtype. [kernel.md](../usage/kernel.md#per-expert-rows-of-a-grouped-mixture-of-experts-kernel). |

`model.iter` / `model.all()` are deprecated for `tracer.iter` / `tracer.all()`; every deprecated and removed name is in [migrating-to-0.8.md](./migrating-to-0.8.md).

## Model-specific handles

| Item | On | One-liner |
|------|-----|-----------|
| `model.tokenizer` / `.processor` / `.image_processor` / `.feature_extractor` | `TransformersModel` | The preprocessors the task loaded (any may be `None`). |
| `model.pipeline` | `TransformersModel`, `DiffusionModel` | The underlying `transformers.pipeline` / `DiffusionPipeline`. |
| `model.generator.output` | `TransformersModel` | The same tensor `tracer.result` carries (prompt ids then generated ids) — **deprecated**; use `tracer.result`. |
| `model.generator.streamer.output` | `TransformersModel` | Per-step generated tokens during decoding. |
| `model.logits` | `VLLM` | This request's pre-sampling logits for the step. |
| `model.samples` | `VLLM` | The token ids the sampler drew for the step, `[1, 1]` for one sequence. |
| `model.logits_processor(model.lm_head, h)` | `VLLM` | The unembed on vLLM (a logit lens); `model.lm_head(h)` raises. |
| `model.edit` | `VLLM` | `with model.edit(name=None) as (tracer, edit):` — install a block on the engine, run for *every* request it handles; values arrive on `output.saves`. `edit.clear()` / `model.clear_edits()` stop it. Needs prefix caching off (nnsight's default). |
| `model.attach` | `VLLM` | `model.attach(name, module, rows=None)`: add a module of your own to the engine's model as `model.<name>`, once, on every worker. `rows="token"` or `"span"` lets the requests of an engine step share its calls; a span module is called as `module(rows, sizes=[...])` and returns one item per request. `await model.aattach(...)` on an async engine. See [vllm.md](../models/vllm.md#attaching-a-module-of-your-own). |
| `edits=[...]` | `VLLM` | On `trace`/`invoke`/plain `generate`: run only the edits installed under these names, plus every unnamed edit. Omitted = all. |

## Top-level functions

Imported from the top-level `nnsight` package.

| Item | Signature | One-liner |
|------|-----------|-----------|
| `nnsight.save` | `nnsight.save(obj) -> obj` | Mark `obj` to survive past the outermost trace. Same as `obj.save()`. **Raises if called outside a trace.** |
| `nnsight.register` | `nnsight.register(module \| "name")` | Ship a local module's source with remote requests (cloudpickle by value). |
| `nnsight.status` | `nnsight.status(raw=False)` | Query NDIF; `print()` shows deployed models and state. |
| `nnsight.ndif_status` | `nnsight.ndif_status(raw=False)` | **Deprecated** alias for `status()`. |
| `nnsight.is_model_running` | `nnsight.is_model_running(repo_id, revision="main", task=None, trust_remote_code=None) -> bool` | Whether a model is currently RUNNING on NDIF. |
| `nnsight.compare` | `nnsight.compare(host=None) -> EnvComparison` | Diff local vs an NDIF server's Python/package versions (default: the configured host); `print()` for the table. |
| `nnsight.CONFIG` | `Config` | The config singleton (see [config.md](./config.md)). |
| `nnsight.Object` | type | Tensor-like static type for values read inside a trace (typing hints). |
| `nnsight.NNsightDeprecationWarning` | `FutureWarning` subclass | The category every nnsight deprecation is raised under ([migrating-to-0.8.md](./migrating-to-0.8.md#deprecated--warn-under-nnsightdeprecationwarning)). |

(`get_local_env` / `get_remote_env` live on `nnsight.ndif`. Removed top-level names: [migrating-to-0.8.md](./migrating-to-0.8.md).)

## Remote execution

Pass `remote=` to `model.trace(...)` / `model.generate(...)` / `model.session(...)`.

| `remote=` value | Backend | Behavior |
|-----------------|---------|----------|
| `True` | `RemoteBackend` | Ship to the configured NDIF host (`CONFIG.API.HOST`). `blocking=True` (default) holds one websocket until COMPLETED; `blocking=False` submits and returns a job to `poll()`. |
| `"local"` | `LocalSimulationBackend` | Serialize/deserialize and run in-process — an offline dry run of the remote path. |
| `"<host url>"` | `RemoteBackend` | Like `True`, overriding the host for this call. |

`RemoteBackend` extra kwargs: `blocking`, `job_id`, `verbose`. `AsyncRemoteBackend` (built by `VLLM` async traces and available directly) supports `await backend` → the saves dict, and `async for update in backend` → status updates then the saves dict last.

Model identity for remote: `model.to_model_key()` → `"import.path.Class:model_key"`, reversed by `Class.from_model_key(key)`. A `TransformersModel` key carries repo id, revision, resolved task and `trust_remote_code` (only when set), so each task of a checkpoint is a distinct remote model.
