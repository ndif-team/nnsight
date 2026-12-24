---
title: vLLM Integration Internals
one_liner: How NNsight injects interventions into vLLM's worker processes via SamplingParams.extra_args, serves forward/logits/sampling values to them, and streams sync/async/served results.
tags: [internals, dev]
related: [docs/developing/serialization.md, docs/developing/batching-internals.md, docs/developing/adding-a-new-runtime.md]
sources: [src/nnsight/modeling/vllm/vllm.py, src/nnsight/modeling/vllm/batching.py, src/nnsight/modeling/vllm/async_backend.py, src/nnsight/modeling/vllm/tracer.py, src/nnsight/modeling/vllm/engines/engine.py, src/nnsight/modeling/vllm/model_runners/GPUModelRunner.py, src/nnsight/modeling/vllm/workers/GPUWorker.py, src/nnsight/modeling/vllm/serve/]
---

# vLLM Integration Internals

## What this covers

vLLM is the most invasive runtime NNsight wraps. vLLM owns the model, runs
forward/logits/sampling in worker subprocesses, uses a flat `[total_tokens, hidden]`
activation layout, and continuously batches requests across steps. The core idea:
**the intervention travels to the model.** Each invoke's intervention greenlet is
serialized into its request's `SamplingParams.extra_args` and rides vLLM's own
request pipeline into the worker, where the nnsight model runner deserializes it,
runs it against the real module, and ships saved values back.

## Two-process layout

`VLLM(Remotable)` (`vllm.py`) exists in two processes:

- **Client process.** `VLLM("gpt2")` builds a **meta** model (via vLLM's
  `DummyModelLoader` with `load_weights` patched to a no-op, `vllm.py`) plus the
  tokenizer. Its Envoy tree is read only for structure — a client never runs a
  forward. Used for writing traces and serializing them.
- **Worker process(es).** vLLM spawns these with `worker_cls =
  "nnsight.modeling.vllm.workers.GPUWorker.NNsightGPUWorker"` (`vllm.py`). The
  worker builds a *second* `VLLM` Envoy over the actually-loaded module
  (`GPUModelRunner.load_model`), which owns the `Interleaver`, its `VLLMFragments` and the `VLLMBatcher`, and
  is where interventions run.

Model-parallel init happens in the client process before the meta build (vLLM builds
real rank tensors and calls `.tolist()` on them, which a meta tensor can't serve),
then is torn down before the real engine starts (`_init_distributed`/
`_cleanup_distributed` in `vllm.py`). The engine runs `enforce_eager=True` —
a captured CUDA graph replays kernels without calling the module controllers —
unless the client declared `taps`. Then graphs are on and the worker's interleaver is a
`VLLMInterleaver` (`interleaver.py`): at each tap it registers its own `handle`
with vLLM's breakable graph capture (`add_eager`), so the handoff is replayed
with the graph. Only piecewise graphs are breakable, so `_load` defaults a tapped
engine to `cudagraph_mode="FULL_AND_PIECEWISE"` and the runner chooses per step
(`_choose_graph`, before vLLM's dispatch): a full graph only when no scheduled
request runs nnsight, the breakable graph otherwise, and no graph when a request
carries `extra_args["nnsight_eager"]`; then `VLLMInterleaver.untapped` names the
workers served off the taps. The tap set reaches the worker in
`vllm_config.additional_config["nnsight_taps"]`; an edit at a tap is copied back
into the recording's tensor, since the callable's return is discarded.

### `mode="sync"` vs `mode="async"`

The only switch is the constructor kwarg: `VLLM(..., mode="sync")` (default) or
`mode="async"` (`vllm.py`, sets `self._async_engine`). Sync builds an `LLM` whose
engine class is rebound to `NNsightLLMEngine` (`vllm.py`); async builds an
`AsyncLLM` (`vllm.py`) with no engine subclass — collection happens in the
streaming backend instead.

## The transport: `extra_args["nnsight_mediator"]`

The intervention is compiled in the client but must run in the worker. NNsight uses
vLLM's built-in `SamplingParams.extra_args` — a dict field that survives both Ray
(pickle) and multiprocessing (msgpack) — so no `SamplingParams` subclass is needed.

`VLLM._attach_mediators(params, lora_requests, **kwargs)` (`vllm.py`) is the serialization
boundary; for each mediator with a non-`None` `batch_group`:

```python
param.extra_args = {"nnsight_mediator": dumps(mediator, tree=self)}
```

`dumps` is the source-based pickler (see [serialization.md](./serialization.md)), so
the mediator's block recompiles against the worker's Python; its `__globals__`
(including referenced user variables) travel with it. The block names `model`, and
`tree=self` makes every envoy of the model's tree travel as `Envoy:<path>`: the worker
wraps the same model at the same paths and resolves each to a copy made for the
request, so a request's payload is a few hundred bytes. An envoy holding state the
worker lacks (an alias, a wrapper subclass's class) goes by value. Trace-level
sampling kwargs fill in any `SamplingParams` field still at its default.

On the worker, `Requests.add` (`GPUModelRunner.py`) deserializes each new
request's mediator with `loads(..., persistent_objects=model._remoteable_persistent_objects())`
(the tokenizer and every envoy resolve by persistent ID). The worker's tree is
built once at load and marked `interleaver.shared = True`: a block that mounts a
module on it (`model.sae = module`) gets an `AttributeError`, since the module would
reach every later request. Requests with no nnsight payload, from other tenants
sharing the engine, are skipped.

## The interleaver entry points

`NNsightGPUModelRunner(GPUModelRunner)` (`GPUModelRunner.py`) subclasses vLLM's GPU
model runner (`vllm/v1/worker/gpu/model_runner.py`). `NNsightGPUWorker` builds it in
`_make_model_runner`, the method vLLM's worker leaves for a subclass to override
(`GPUWorker.py`) — vLLM's own startup is not patched — and refuses an engine on
which vLLM has fallen back to its older runner. The runner enters the
interleaver at two points:

1. **Forward** — `execute_model` (`GPUModelRunner.py`): runs
   `super().execute_model(...)` inside `with interleaver:`, so the module
   controllers serve parked workers. vLLM lays the step's batch out inside that call,
   in `prepare_inputs`, which is where `Requests` takes on new requests and scopes
   every worker to its tokens.
2. **Logits and sampling** — `sample`, which vLLM's `sample_tokens` calls with the
   step's hidden states. It calls `Requests.unflatten`, switching each worker's batch
   group from per-token to per-row, then re-enters the interleaver around vLLM's own
   `sample`: `compute_logits` runs the model's `logits_processor` on one row per
   request, and the logits (after a structured-output request's grammar mask) go to
   the sampler. That is `NNsightSampler`, swapped onto vLLM's sampler at load, which
   offers them via `type(model).logits.provide(model, logits)` and samples from what
   comes back. `sample` then offers
   `sampler_output.sampled_token_ids = type(model).samples.provide(model, ...)`.

`logits`/`samples` are `eproperty` descriptors on `VLLM`, and these `.provide` calls
are their produce side — the worked example in
[extending-envoy.md](./extending-envoy.md#serving-a-value-that-isnt-a-module-output-vllm-logitssamples).

Re-entering the interleaver after the forward restarts nothing:
`Interleaver.__enter__` skips any worker that already has a greenlet, and a finished
one is parked nowhere, so only blocks still waiting are served. Errors are deferred
per request (`interleaver.defer_exceptions = True`) and surfaced to the client via
`raise_deferred`; a `tracer.stop()` is silent control flow. `_finish_erred`
retires an erred/stopped request by forcing its next token to EOS.

## Continuous batching & the `Requests` helper

vLLM concatenates all in-flight tokens into one `[total_tokens, hidden]` slab.
`Requests` (`GPUModelRunner.py`) maps each mediator onto its own token span,
recomputed every step:

- `add(new_requests, persistent_objects)` deserializes new mediators from `extra_args`.
  A request vLLM preempted and resumed comes back through the same call and is
  skipped: its workers continue, because the engine replays the tokens they already
  saw inside one recompute step, and a fresh block would be short by exactly those
  steps. `scope` notes the interleaver's occurrence counts when a worker's request
  is out of the batch (`Requests.out`), and `exclude_missed_steps`, at the top of
  the next `execute_model`, moves the worker's `counts_at_start` past the visits it
  sat out, so its next `tracer.iter` step is the recompute step. It runs before
  any parked worker is resumed (pipeline parallelism resumes workers at the start
  of a step, and a resumed worker's next request is tagged with its count).
- `scope(model)` sets each scheduled worker's `batch_group = [start,
  tokens]`, `mediator.start(interleaver)` on first schedule, and keeps finished
  workers scheduled only if they still hold caches. It orders by the step's
  `InputBatch.req_ids` — **batch order, not scheduler order**.
- `scope(model)` ends with `interleaver.settle(scheduled)`, and `serve_result`
  with `settle([mediator])`: a worker the runner started or resumed itself may
  be parked on a module call (see
  [interleaver-internals.md](interleaver-internals.md#interleaversettle--module-calls-made-by-workers)).
  The worker's interleaver holds a `Coalescer` built with the predicate
  `tokenwise()` of `modeling/vllm/coalesce.py` unless `NNSIGHT_VLLM_COALESCE`
  is falsy. The predicate names the token-wise classes the way
  `parallel_envoys` names the parallel ones: the torch and vLLM linear, norm and
  embedding classes and `LogitsProcessor`, with vLLM's `RMSNorm` and
  `GemmaRMSNorm` only when called without a residual. Under tensor
  parallelism every rank runs every block and must make the same module
  calls, since a shared call of a parallel layer runs a collective. Every rank
  holds the same classes and sees the same arguments, so every rank shares the
  same calls with no message between them.
  A result of `None` (the logits processor returns nothing off rank 0) is each
  caller's `None`. A shared call that raises on one rank only
  leaves that rank making per-request calls while the others made one, and the
  ranks' collectives stop matching; a per-request call that raises on one rank
  only does the same without coalescing.
- `VLLM.attach(name, module, rows)` serializes a module once and calls
  `nnsight_attach` on every worker (`collective_rpc`, as `nnsight_register`
  does for an edit). The runner moves the module to its device, sets it on its
  model's tree, adds the new `Module:<path>` ids to
  `nnsight_persistent_objects` (the table is otherwise built once, at load), and
  registers the module with the coalescer when `rows` is given. The client sets
  the same attribute on its own tree after the workers have, so a block's
  `Module:model.<name>` id resolves. Every rank runs the handler, so every rank
  holds the module and shares the same calls of it; an attached module is
  replicated and runs no collective.
- `unflatten(model)` re-points each scheduled worker to `[row, 1]` for the
  per-request logits/samples tensors.
- `match(request_ids)` reconciles engine ids with worker ids — vLLM appends
  a content hash, so engine `"0"` maps to worker `"0-<hash>"`.
- Each worker marks its `.save()`s in a set of its own (`Mediator.saves`, given it
  in `scope` as it starts), not the thread's: the engine never closes the trace
  scope a local run clears that set on, so the thread's would be shared by every
  request. `saves()` / `deferred()` read a worker's saved values and error at
  collect, on the workers' thread.
- `finish_dangling(worker_id)` throws a still-parked worker at request end
  into a `ValueError` (barrier) or `OutOfOrderError` (the run already ran past its
  location); an over-iterated `tracer.iter` only warns.

## Tensor parallelism: `VLLMFragments`

When `tensor_parallel_size > 1`, parallel linears shard tensors across GPUs;
intervention code must see the whole tensor. `VLLMFragments(Fragments)`
(`fragments.py`) says which locations are a rank's piece and how to reassemble
them; the `Interleaver` brackets the gather (see the module docstring of
`src/nnsight/intervention/fragments.py`).

- `instrument` records `location -> (module, side)` as the Envoy tree is built,
  for the layers that really shard: `ColumnParallelLinear` output unless it
  gathers its own, `RowParallelLinear` input when `input_is_parallel`, its output
  unless `reduce_results`, and a `FusedMoE` output that defers its combine.
- `whole` all-gathers or all-reduces per layer kind; `fragment` is the inverse,
  dividing an MoE write-back by `tp_size * ep_size` so the block's own reduce sums
  it exactly once. With TP=1 nothing is recorded and `enabled` stays `False`.
- `VLLMBatcher` keeps only the row math: its `batching` property is always `True`,
  because a request's tokens sit alongside others in the slab, so even a lone
  invoke must be narrowed to its own span. `_token_dim` picks the axis to narrow
  on — dim 0 for a model vLLM has its own definition for, dim 1 for one served
  through vLLM's Transformers backend, whose decoder layers carry the wrapped
  HuggingFace module's leading singleton batch dim (`[1, total_tokens, hidden]`).
  The base's dim-0-only rule reads `shape[0] == 1 != total` on those and calls the
  activation unbatched, so a block sees every request's tokens and its writes are
  dropped. The graph-replay path is not covered: `VLLMInterleaver.replay`
  (`interleaver.py`) trims a padded tap tensor with `t[:total]`, which is still
  dim-0-only.
- `VLLMInterleaver.handle` serves a visit some worker or cache reads from one
  clone of the value, and unless a worker swapped it, `_copy_into` writes the
  clone back over the live value so in-place edits land. Taps go through the
  same `handle` and are covered.
  A fragment is not cloned: `whole` already returns a fresh tensor (vLLM's
  collectives are out-of-place), and `split` returns a new one, which `handle`
  passes on like a swap. The user-facing trade is in
  [models/vllm.md](../models/vllm.md#a-read-is-a-copy-written-back).

The gather lives on the interleaver, not the batcher, because `Batcher.narrow` runs
once per *parked worker*: a gather there would run one collective per reader, and
since which workers read a value is a property of the block rather than of the
model, the ranks would run different numbers of collectives and deadlock.
`Interleaver.handle` sees each visit exactly once, so one visit is one collective,
however many workers read it. See [batching-internals.md](./batching-internals.md).

## Sync result collection

`NNsightLLMEngine(LLMEngine)` (`engines/engine.py`) overrides `add_request()`, to
note which requests carried a block or named edits, and `step()`: after
`super().step()`, for those finished requests — or for **every** finished request
while an edit is installed, since a registered block runs on all of them — it calls
`collective_rpc("collect_nnsight", args=(finished, finished, by_id))` — the third
argument is the finished `RequestOutput`s, which the worker cannot build and needs
in order to serve `tracer.result` — unpickles the one reply that carries values, and
`attach`es the result to each output. `VLLM._collect` then `mark`s each saved value
and writes it into the mediator's locals, and `raise_deferred`s any error.

Every rank is called, but only the first tensor-parallel rank replies with values;
the others reply `None`. Pipeline parallelism is refused, so every rank runs every
layer, and its reads (a trace's and a registered block's alike) are gathered across
the group: the first rank already holds everything, on the device a traced value
lands on.

`attach` sets `output.saves` (trace and registered values together) and
`output.nnsight_saves` (the trace's own), plus `nnsight_error`. The separation is
load-bearing: `_collect` feeds only the trace's own saves to `merge_shared_saves`, which
reads a name saved across several requests as one shared container and would
otherwise fold a sweep's per-request values into one.

`collect_nnsight(request_ids, finished_request_ids, outputs=None)` runs on the
worker and returns
`{engine_id: {"error", "sequences": {index: {"saves", "registered"}}}}` in the wire form of `wire.pack`: the structure pickled with a slot where each tensor was, and each tensor as a byte string. In one
loop over one `Request` record per in-flight request (its traced worker, its
registered copies, what they left behind, any deserialization error) it harvests
what finished, takes the registered values, serves `tracer.result`, throws
`finish_dangling` into whatever is still parked, collects the saves, and pops
finished requests.

`sequences` is keyed by sampled-sequence index: `n > 1` fans a request into a child
per sequence (`"{index}_{parent}"`, vLLM's `ParentRequest`), each running its own
copy of the block. `Request.key` resolves a vLLM id to `(engine_id, index)` once, on
arrival, taking the child reading only when the parent it names is one the engine
asked about — so an id that merely starts with digits and an underscore is not
mistaken for a second sequence. The flat `saves`/`registered` are the primary
sequence's; `attach` puts each sequence's on `output.outputs[i].saves` and the trace's own on
`output.nnsight_sequences`. `VLLM._collect` and the serve handler pass every run's saves, in
order, to `collect.merge_run_saves`. `tracer.result` is served as a copy per sequence holding
that sequence's completion; so that the output has every sequence's, the serve handler submits
with `output_kind=FINAL_ONLY` and the async backend keeps each sequence's latest from the stream.

**Every rank winds up its own workers; only one reports.** Each rank ran the block,
so each holds a worker, a greenlet, and whatever that greenlet captured — all of it
has to be released. Only the first tensor-parallel rank replies with values, since the reads are gathered
and every rank holds the same ones. Only the *reply* is gated on rank; an early
return on the other ranks would leave their workers in place for the life of the
engine. `nnsight_request_count()` is the leak gauge — it returns to 0 **on every
rank**, which is what `tests/vllm/test_tensor_parallel.py::TestEveryRankWindsUp` pins.

`VLLM.generate` used without a `with` block (detected by `WithBlockNotFoundError`
from `capture()`, as `traceable` does) returns vLLM's `RequestOutput`s — an awaitable
on `mode="async"` — and `_generate_async` does its own collect, because the
streaming backend only runs for traces nnsight submitted.

## Async streaming

`VLLMTracer(InterleavingTracer)` (`tracer.py`) splits the base tracer's
`execute` in two: `prepare(code)` builds the invoke workers and assembles the
call input **without running the model**, returning `(mediators, args, kwargs)`.

`AsyncVLLMBackend(Backend)` (`async_backend.py`), injected by `VLLM.trace` when
`mode="async"`:

- `__call__(tracer)` runs on `__exit__` while the frame is live: dispatches,
  `tracer.prepare(...)`, `_attach_mediators`, then starts
  `model.vllm_entrypoint.generate(prompt, param, request_id)` and stores the async
  generator. One prompt only (`NotImplementedError` otherwise).
- `__aiter__` — `async for output in tracer.backend:` yields each step's
  `RequestOutput`; on `output.finished` it collects saves via `acollect`, attaches
  `output.saves`, and `raise_deferred`s. If the consumer stops early,
  `_free_worker` frees the aborted request's worker.
- `__await__` — `await tracer.backend` drains the stream and returns the last
  output.

Sync collects inside `NNsightLLMEngine.step()`; async has no `step()` and collects
per request in the stream. `acollect` queues each request on the engine's
`_CollectBatcher`, which waits one event-loop turn and sends the queued requests
of one `device` in one `collect_nnsight` call; requests that finish while a call is
in flight go in the next one. Sharing is best effort: vLLM's output handler hands a
step's outputs to their streams in chunks with an event-loop turn between chunks, so
one step's requests can take several calls. The worker's `torch.cuda.synchronize()`
before copying saves out runs only when the reply holds a tensor on a device or in
pinned host memory (`wire.has_device_tensor`).

## Registered blocks — the `registration.py` module

`model.edit()` is the persistent counterpart of the per-request transport
above: instead of a mediator per request in `extra_args`, one block is sent to
every rank via `collective_rpc("nnsight_register", ...)` and kept there.

- `RegisteringTracer` (`registration.py`) captures the block like `EditingTracer`
  but `execute` ships it rather than storing it on the envoy — an edit is
  replayed by the envoy that holds it, which on vLLM leaves it in the client
  where there are no weights.
- `Requests.register` deserializes **once** and keeps `(code, glbls, lcls,
  presaved)`; `Requests.add` builds a fresh `Mediator` per arriving request from
  those pieces, so the source is compiled once rather than per request — the
  performance argument for registering.
- Registered copies are scoped, started and unflattened alongside traced ones (`Requests.scope` runs them *first*, so a trace on the
  same request sees what they left).
- `Requests.harvest` moves a finished request's saves into `harvested`, driven by
  `scheduler_output.finished_req_ids` in `execute_model` — **not** by
  `collect_nnsight`, because a request nobody traced never triggers a collect.
- Values are taken at collect, not held: `collect_nnsight` pops them from
  `harvested` into the entry that rides home on the output. It also harvests on
  demand, because the scheduler's own pass happens at the top of the *next* step,
  which on the async path may come later or (for the last request in flight)
  never.
- The registered portion is answered from **every** rank, the traced portion only
  from rank 0 — a registered block runs wherever its layers live, so under PP its
  values are not on rank 0.
- Installing is synchronous on `LLM` and a coroutine on `AsyncLLM`; the latter can
  only be awaited from inside the engine's own loop (a foreign loop on another
  thread times out, and none is exposed), hence `__aenter__`/`__aexit__` and
  `aclear`. `__aenter__` spells out `__enter__`'s body rather than calling it,
  because `capture` reads the caller's frame at a fixed depth.
- `Registration.install`/`uninstall` (and their awaited forms) are the transport
  seam. `ServeRegistration` overrides those four to POST instead, for
  `model.edit(serve=url)` from a client with no engine to `collective_rpc` into;
  the idempotence guard and the `_installed_edits` bookkeeping stay on the base's
  `clear`/`aclear`, so a third transport cannot forget them.
- `VLLM._installed_edits` holds the live handles so `clear_edits()` can reach
  them; `Registration._forget` drops one as it clears.

Worker RPCs are exposed on `NNsightGPUWorker`, not the runner —
`collective_rpc` resolves method names on the worker.

**Prefix caching.** A cached token runs no forward, so no controller sees it. A
trace sets `skip_reading_prefix_cache` on its own request (`_attach_mediators`).
A trace's prompt also carries a random `cache_salt` (`VLLM._salted`), so the
blocks it fills serve no other request. `_load` defaults
`enable_prefix_caching=False`. With it on, `registration.bind_edits` resolves
which installed edits a request runs, sends their ids in
`extra_args["nnsight_registrations"]` (`Requests.add` runs exactly those), and
sets `cache_salt` to a hash of the ids and of the caller's own salt, so only
requests running the same edits share blocks. It runs in
`NNsightLLMEngine.add_request` (every request on the synchronous engine) and in
`VLLM._generate_async`; a request handed directly to an async engine, and a
pooling request, are not salted. An edit installed with `cache=False` gives its
requests a unique salt and `skip_reading_prefix_cache`. The conditions under
which sharing is sound are in the `registration` module docstring;
`_warn_if_prefix_caching` points at them when an edit is installed to share the
cache on an engine built with caching on.

**Logits and saves.** vLLM's sampler copies its logits before it scales them, so
a saved `model.logits` stays what the block read. A block's reads are rows narrowed out of the step's
buffers, so `collect_nnsight` ships each saved tensor as a byte string of its own elements
(`wire.pack`: a view is cloned, a device tensor is copied to pinned host memory once), which
msgpack carries natively and vLLM's multiprocess executor can pickle. A tensor inside a container
`pack` does not walk (a dataclass, an output object) stays in the pickled structure, written as a
copy of itself (`collect.dumps_compact`). The client rebuilds each tensor on the device it was saved on.

## Serving over HTTP — the `serve/` package

`serve/` exposes `model.trace(..., serve=url)`: a GPU-less client holds only
the meta model, and a server holds one dispatched async `VLLM`.

- `serve/cli.py` — `nnsight-serve <model> [--host] [--port] [--api-key] [vLLM args]`
  (registered in `pyproject.toml` as `nnsight-serve`). Builds `VLLM(model,
  mode="async", dispatch=True, ...)`, optionally guards requests with an
  `ndif-api-key` header, and `uvicorn.run`s the app. Default host is loopback; it
  warns on `0.0.0.0` since it runs client-sent code.
- `serve/server.py`: a FastAPI app. `POST /v1/nnsight/generate` unpickles
  `(prompts, params, lora_requests)` (one entry per invoke), submits each invoke to
  `model.vllm_entrypoint.generate`, collects saves via `acollect` (`collect_nnsight`),
  and returns `{"saves": all_saves, "error": first_error}` as a `wire.frame` (saved values
  only; an unpickling, generation, or worker intervention error is returned in `error`
  with its original type name and traceback). Each invoke's serialized `Mediator` arrives
  in `SamplingParams.extra_args["nnsight_mediator"]` and passes through the server to
  the workers as opaque bytes. `POST /v1/nnsight/register/{id}` and `.../clear` install
  and remove a persistent block on the server's engine via `collective_rpc`, the HTTP
  counterpart of an in-process `model.edit()`. `GET /health` reports readiness, and
  every endpoint calls `_ready()` first.
- `serve/http.py`: the headers, timeouts, and non-200 handling both client halves
  share: `LocalServeBackend` sending a trace and `ServeRegistration` sending a block.
- `serve/backend.py`: `LocalServeBackend(Backend)`, the client side of `serve=url`.
  Calls `tracer.prepare` and `model._attach_mediators` on the client's meta model to
  build `(prompts, params, lora_requests)` with each invoke's `Mediator` serialized into
  `SamplingParams.extra_args["nnsight_mediator"]` (errors in `prepare` or
  `_attach_mediators` raise here before anything is sent), cancels the client's
  interleaver, clears `shared_locals`, pickles and POSTs the request tuple,
  `unframe`s the response into CPU tensors, calls `raise_deferred` on `error`, marks the saved values
  with `mark`, and writes them into the caller's frame with `push`.

## Lifecycle (sync, end-to-end)

1. `with model.trace("Hello", max_tokens=3): logits = model.logits.save()`.
2. On `__exit__`, `VLLM._call` → `_attach_mediators` writes each mediator into its
   `SamplingParams.extra_args["nnsight_mediator"]`, then
   `vllm_entrypoint.generate(prompts, sampling_params=params, ...)`.
3. The scheduler forwards to the worker; `execute_model` → `prepare_inputs` →
   `Requests.add` (deserialize mediators) + `scope` (token spans).
4. The forward runs under the interleaver (the controllers serve parked workers).
5. `sample` switches to per-row spans (`unflatten`) and serves `logits`, then `samples`.
6. `NNsightLLMEngine.step` detects finished requests, `collect_nnsight` pulls saves,
   attaches `RequestOutput.saves`.
7. `VLLM._collect` marks the saves and re-raises deferred errors; `VLLMTracer.execute` pushes them into the user's variables only if nothing raised.

Async replaces steps 2 and 6-7 with `AsyncVLLMBackend` streaming.

## Developer gotchas & invariants

Preserve these when changing the integration; each has a test guarding it:

- **A saved value returns by name; bind it.** Collect maps a `.save()`d value
  back to a variable by scanning the block's locals, so a bare `model.logits.save()`
  with no assignment produces no named save and `output.saves["logits"]` is empty.
  Write `logits = model.logits.save()`.
- **One prompt per invoke.** Each `tracer.invoke(...)` becomes exactly one vLLM
  request — batch several prompts with several invokes, never a list in one invoke
  (that raises). An empty `tracer.invoke()` has no request to ride: a do-nothing body
  is a dropped no-op, but a body with interventions raises (they'd vanish silently).
- **`trace`/`invoke` keyword arguments are sampling params, not data.** They flow into
  `SamplingParams`; an unknown one (a typo) raises rather than being silently ignored.
- **The save-scope must open on the forward thread.** `execute_model` calls `inc()` so
  a block's `.save()` passes its depth guard; this must be the thread the greenlet runs
  on, which is *not* `load_model`'s under Ray. Don't move it back to `load_model`.
- **Cross-invoke shared mutable state does not survive.** Each invoke's mediator is
  serialized separately, so a list declared outside the invokes and appended inside
  each does not merge back (unlike the in-process local path). Each invoke saves its
  own values.
- **`defer_exceptions` must drop a worker on all TP ranks or none**, and the lazy
  gather in `VLLMFragments` assumes every rank runs identical mediators in lockstep — a
  rank-divergent error or a rank-local read hangs the collective.
- **`tracer.result` is served from `collect_nnsight`, not `interleave`.** The block
  runs in the worker and the `RequestOutput` is assembled by the engine, so the
  collect is the first moment both exist — the engine passes `{request_id: output}`
  alongside the ids and `Requests.serve_result` hands it to a worker parked on
  `"result"`, before `finish_dangling` would throw into it. Saves are read after
  that, so a name the block binds past its `tracer.result` read comes home too.

## Testing

Single-GPU tests always run; TP/Ray/async-Ray tests skip below 2 GPUs but should be
verified on a multi-GPU box before shipping runner/batcher changes. Run commands and
the `VLLM_ALLOW_INSECURE_SERIALIZATION` note are in [testing.md](./testing.md).

## Related

- [models/vllm.md](../models/vllm.md) — the user-facing behavior.
- `tests/vllm/` — the reference test suite (needs GPU + `vllm`).
