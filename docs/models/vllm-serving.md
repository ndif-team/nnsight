---
title: vLLM async mode and serving
one_liner: mode="async" streams RequestOutputs from a trace; nnsight-serve holds one engine behind HTTP for GPU-less clients.
tags: [models, vllm, async, serving]
related: [docs/models/vllm.md, docs/models/vllm-editing.md, docs/remote/index.md]
sources: [src/nnsight/modeling/vllm/async_backend.py, src/nnsight/modeling/vllm/serve/, tests/vllm/]
---

# Async mode and serving

Construct with `mode="async"`; a trace then streams `RequestOutput`s. Iterate `tracer.backend` (an attribute, not a call):

```python
import asyncio
from nnsight.modeling.vllm import VLLM

async def main():
    model = VLLM("gpt2", gpu_memory_utilization=0.1, dispatch=True, mode="async")

    with model.trace("The Eiffel Tower is located in the city of",
                     temperature=0.0, max_tokens=5) as tracer:
        logits = model.logits.save()

    async for output in tracer.backend:
        print(output.finished, output.outputs[0].text)
        if output.finished:
            print("saves:", list(output.saves.keys()))

if __name__ == "__main__":
    asyncio.run(main())
```

Both halves of that shape are required. `AsyncLLM` binds to the loop that built it, where it keeps its output handler and its per-request futures, so build the model **inside** the coroutine you will await it from: an engine built at import and then used from two `asyncio.run()` calls never answers the second, and does not error either. The `__main__` guard is what makes the file runnable at all — see [the engine page](vllm.md).

Saves are attached **only to the finished output** (`output.finished == True`); intermediate yields
carry none, so accumulate per-step values inside `tracer.iter[:]`. The async path does not push
saved names back into your frame: read them off the output, keyed by the name you saved under.
Awaiting the backend drains the stream and returns the last output:

```python
last = await tracer.backend
print(last.saves["logits"].shape)       # `logits` itself is still unbound
```

## Async notes

- Async tracing takes a **single prompt** (one invoke or a direct input) — several invokes raise `NotImplementedError` (`async_backend.py`).
- The stream is consumed once. A second `await tracer.backend` returns `None` rather than raising, and the `AttributeError` lands wherever you use it; fire a new trace per generation.
- Under `n > 1` a block's `tracer.result` is its sequence's full completion, unless you stream with `output_kind=DELTA`, where it is that sequence's last delta.
- A stream closed before it finishes aborts the request and frees its worker (`async_backend.py`).
- Errors in the block surface when you iterate the stream (a `1/0` raises `RuntimeError: ...ZeroDivisionError`).
- `model.generate(...)` on an async engine returns a coroutine; `await` it.
## Remote / serve

- `trace(..., remote=True)` runs on NDIF. The model key is the repo id (`vllm.py`).
- `trace(..., serve=url, api_key=...)` runs the trace on a standalone **nnsight-serve** engine: the trace is written against a **GPU-less** meta model, prepared on the client as one engine request per invoke with its serialized intervention block in `SamplingParams.extra_args`, and sent to the server. Saved values are pushed back into your frame after the `with` block exits, just as in a local trace.

Start a server (holds one dispatched async engine):

```bash
nnsight-serve gpt2 --port 8000 [--api-key SECRET] [--gpu-memory-utilization 0.1]
```

`--help` lists only the server's own options (`--host`, `--port`, `--api-key`, `--admin-key`,
`--owner-ttl`, `--taps`, `--export-bucket`, `--export-endpoint`, `--export-grace`,
`--export-expiry`, `--identify`); every other
`--flag value` is forwarded to vLLM's `EngineArgs` as `flag=value` (`--max-model-len 4096`,
`--tensor-parallel-size 2`). Three limits of that forwarding, all quiet:

- **Booleans take a literal.** `--enable-prefix-caching False`, not vLLM's
  `--no-enable-prefix-caching`, which arrives as `no_enable_prefix_caching=True` and stops the
  server with `TypeError: EngineArgs.__init__() got an unexpected keyword argument`.
- **Only long flags are read.** `-tp 2` prints `Ignoring unknown argument: -tp` to stderr and the
  server comes up at `tensor_parallel_size=1`. Spell it `--tensor-parallel-size 2`.
- **A value is always a scalar.** A list-valued keyword has no spelling here; `--taps` is the
  one list the server parses itself: `--taps "model.layers.*.output" "lm_head.output"` builds a
  CUDA-graph engine serving those locations, as `VLLM(..., taps=[...])` does.

Leave prefix caching off if you will `edit(serve=...)`; see [vllm-editing.md](vllm-editing.md#when-to-edit-instead-of-trace). Poll `GET /health` for `{"status": "ok"}`
before sending traces; the engine takes a minute or two to build. The server exposes only the
nnsight routes (`/health`, `/v1/nnsight/generate`, `/v1/nnsight/register/{id}`, `.../clear`,
`/v1/nnsight/attach/{name}`, `.../detach`, `/v1/nnsight/published`, `/v1/nnsight/export/flush`,
`/v1/nnsight/export/locate`, `/v1/nnsight/export/range`, `/v1/nnsight/export/ack`,
`/v1/nnsight/owner/heartbeat`) —
it is **not** an OpenAI-compatible server, and a "plain" request is a trace whose body saves only
`tracer.result`. `serve=` is accepted by `trace`, `edit`, `attach` and `export_flush`; a with-less `model.generate(serve=...)`
is not routed and would dispatch a local engine. The engine core is a child process: if the server
is killed rather than interrupted, kill the `EngineCore` pid from its log too.

### Exports

A server started with `--export-dir DIR` writes `module.export()` tensors to files under `DIR` on
each worker's host, as a local engine does. A served trace returns a **handle** in place of each
record: `{"object": name, "tensor": name, ...tags}`. The server sends every invoke with a target
of its own (`extra_args["nnsight_export"]`), and each write notes which requests' rows it holds.
When a request ends, every worker that wrote some of its exports packs its rows into one object of
the **sink**, uploads it, and frees the bytes from its local files once no request in the write
is left. The handle's `object` names the request (and sampled sequence); the objects under it are
one per worker that wrote. `model.export_flush(serve=url)` returns once the exports of every
finished request are uploaded.

- **What is kept.** A request that ends cleanly has all its exports uploaded, whether or not the
  trace saved the records; nothing returns a handle to an unsaved one, so it stays until its
  expiry. A request whose trace raised has its exports freed without an upload, as do the
  server's own check prompts when it installs a vectorized edit. An edit published by the operator
  that exports puts its tensors in the objects of the request it ran on, so they belong to the
  owner who sent it.
- **Sink.** By default objects are files under `DIR/objects`, and the client reads them through
  the server (`/v1/nnsight/export/range`); every worker must then run on the server's host, and
  the server refuses to start otherwise. With `--export-bucket NAME` (and `--export-endpoint URL`
  for MinIO or Ceph; `pip install nnsight[s3]`, credentials from boto3's usual sources on every
  host) they go to an S3-compatible bucket, and the client downloads them with presigned GET URLs,
  so the download does not pass through the server. `DIR` is then only staging, and may be a disk
  local to each node.
- **Format.** An object is a safetensors file: a JSON header giving each tensor's dtype, shape and
  byte range, with each tensor's CRC32 in `__metadata__`, then the raw bytes. Any safetensors
  reader opens it.
- **Reading.** `model.export_read(handle_or_list, serve=url)` asks the server for the objects under
  each handle (`/v1/nnsight/export/locate`), reads their headers and then one byte range per
  tensor, and checks every tensor against its CRC32 (`ValueError` on a mismatch). A tensor not
  found is looked for again after an `export_flush`; an exported sequence reads as a list.
- **Access.** A handle starts with a hash of its owner key; the server locates or reads only the
  caller's own objects (403 otherwise).
- **Lifetime.** Exports do not depend on the owner's lease: a harvest script can exit and a later
  process with the same `model.owner` reads its exports. `model.export_ack(handles, serve=url)`
  marks their objects downloaded; they are deleted `--export-grace` seconds later (default 600).
  Every object is deleted `--export-expiry` seconds after it was written (default 86400) whether
  acknowledged or not; on S3, a bucket lifecycle rule is the deployer's fallback for a server that
  is down. A read of a deleted object fails with `KeyError`.
- **Restart.** A worker lists a request's tensors in `DIR/commits/` before it uploads them. A
  restarted server has every worker upload what the previous run on its host listed, then delete
  that run's files: a request still running when it stopped never returned a handle.
  Acknowledgements are kept in memory: after a restart an acknowledged object stays until its
  expiry.

### Owners and published objects

Every client sends an owner key, `model.owner` (random per `VLLM` object; assign the same string
in several processes to share their objects). An edit or a module a client installs belongs to
its key:

- Only requests with that key run the edit or reach the module. Another owner's requests do not
  run it, and `edits=["name"]` naming it raises as for an unknown name.
- The server holds an owner's attached module under `name` plus a random suffix, so two owners can
  both attach `probe`; each owner's blocks reach its own as `model.probe`.
- Only that key may clear or detach it (403 otherwise).
- Any served call (a trace, an edit, an attach, an export read) starts a daemon thread that checks
  in for the key. Once the server has heard nothing from a key for `--owner-ttl` seconds
  (default 300) and none of its requests is running, it clears that key's edits and detaches its
  modules, so a closed notebook leaves nothing running. Its exports stay (see Exports). A clear or
  detach that fails is tried again on the next pass.
- A deployment with its own accounts passes `--identify MODULE:FUNCTION`: a function of the
  request that returns its owner (`None` for the operator), used in place of the header.

A client whose `api_key` is the server's `--admin-key` is the operator. What it installs is
published: an unnamed edit runs for every owner's requests, a named one can be selected by any
owner, and a module is held under exactly `name`. Published objects never expire and only the
operator removes them. Another client calls a published module after
`model.published(serve=url)`, which adds its envoy (structure only, the weights stay on the
server).

These checks keep clients from interfering by accident. A block is Python run by the server, so
a client that can send traces can still reach any object in the server's process.

Then a client with **no GPU** submits traces to it:

```python
from nnsight.modeling.vllm import VLLM

model = VLLM("gpt2")                       # meta tree only, never dispatched
with model.trace("The Eiffel Tower is in", serve="http://127.0.0.1:8000", api_key="SECRET"):
    logits = model.logits.save()
print(model.tokenizer.decode(logits.argmax(dim=-1)))
```

The server returns saved values only: save `tracer.result` to get the finished `RequestOutput` back with them. An error while preparing the requests on the client (such as an invoke without a prompt or an unknown sampling argument) raises before anything is sent; an error inside an intervention block on the server comes back and is re-raised as a `RuntimeError` carrying its original exception type name and traceback. See `src/nnsight/modeling/vllm/serve/`.

`model.edit(serve=url, api_key=...)` installs a block on the server's engine the same way, over `POST /v1/nnsight/register/{id}`:

```python
with model.edit(serve="http://127.0.0.1:8000") as (tracer, edit):
    hidden = model.transformer.h[5].output.save()

with model.trace("The Eiffel Tower is in", serve="http://127.0.0.1:8000") as tracer:
    result = tracer.result.save()
result.saves["hidden"]        # the edit's value, on the request it ran on

edit.clear()
```
