# Pipeline parallelism: in-band forward, selective backward

How a block written against the whole model runs on a vLLM engine whose
layers are split across pipeline stages. It keeps the two facts
`pp-push-design.md` rests on, every rank runs the whole block and a
request's rounds are visible on every stage, while sequencing all cross-stage
traffic with the engine's steps: forward values ride the tensor dictionary
vLLM already sends every step, and backward values travel point to point over
`Link` only to stages that wait on them.

## Why

The push branch moved values between stages over an unsequenced gloo channel
of its own: a sender and a receive thread per peer, an outbound queue, an
inbox, a round marker per step so a waiting stage could tell a late value from
one that would never come, a timeout behind that, and a retirement protocol
still owed. Two reviews of that branch found their bugs in the lifetimes of
that channel: a value arriving after its request was retired and being filed
again, threads holding their last message, replies to a timed-out waiter kept
forever, one live view pinning a whole batched message. The channel had those
problems because it knew nothing about the engine's steps or requests, so
every lifetime had to be rebuilt by hand.

The engine already moves data between stages in step order. Forward,
`GPUWorker.execute_model` sends the tensor dictionary a stage returns to the
next stage (`isend_tensor_dict`: pickled metadata on the CPU group, each
tensor GPU to GPU), under both the multiprocess and the Ray executor.
Backward, vLLM calls `sample_tokens` on every stage after every step that ran
a forward. Sending backward entries point to point over `Link` at that exact
step boundary keeps the step-scoped lifetime (one message per waiting step,
sent only to the stages that advertised themselves in that step's forward
`WAITERS` list, with a step serial checked on receipt) while avoiding any
backward transfer or barrier on steps where no earlier stage is waiting.

## The carriers

A stage keeps, per step, a list of **entries**
`(kind, stage, request, worker ordinal, provider, payload)`: a `VALUE` the
stage served one of its workers, an `ERROR` for a worker that failed, and,
from the last stage, a `ROUND` mark per request the step ran.

**Forward.** `PPInterleaver.serving` is called by `Mediator.handle` right
before a worker is resumed with a value of a module this stage holds, and
appends a clone of it to the outbox. This is the one copy tied to the
forward: the block may change the value in place before it parks again
(vLLM's fused norm writes into its inputs), and a device-to-device clone of
272 MB took 0.4 ms. When the stage's forward ends, the runner puts the
outbox, plus what arrived from earlier stages this step, into the
`IntermediateTensors` it returns (`pp_transport.pack`: every tensor a key of
its own, the structure under one metadata key), and the next stage takes
them out again (`unpack`) before vLLM copies the dictionary into its
buffers, which would fail on a key it does not expect. A value from stage 0
reaches stage 2 by being re-sent from stage 1 with stage 1's own.

**Backward.** After the last stage samples, its outbox holds what it served
this step. vLLM calls `sample_tokens` on every stage for every step that ran
a forward, in step order, under both schedulers and both executors, so the
last stage sends the outbox and the `ROUND` marks at the end of its
`sample_tokens`, and an earlier stage that waits for them receives them at the
end of its own. The payload carries the entries of the stages between as
well, which the stages before them lack, but not the first stage's, which
every later stage already got forward. A stage relays a copy taken when the
entry arrived, since its own copy of the block may change the value it was
handed in place.

Only a stage that needs the payload waits for it. When a stage before the
last ends its forward of a step, it checks whether any of its workers is
parked on a later stage's value of a step it has run
(`_stage_needs_backward`): a per-request trace that read a later layer, a
`batched=True` edit, or a `vectorized=True` edit whose first clean run has
not yet settled whether the block loops (`Requests.learned`). If one is, it
adds its rank to a `WAITERS` list in the forward dictionary, which each stage
passes on. The last stage sends the payload point to point over `Link`'s
gloo threads (`send_backward`, `recv_backward`) to the stages on that list
and to no others. A `vectorized=True` edit's worker runs one step of a block
written for one request, and the last stage reports its saves, so once its
looping is settled an earlier stage unwinds its parked copy without the
later stages' values. Each `ROUND` mark carries the request's step count
after the step, so a stage that skipped the exchange on earlier steps sets
`arrived` to the right count.

On vLLM 0.33's V2 runner this exchange is what orders a step that a stage
waits on. The engine keeps `pp_size + 1` steps in flight under async
scheduling, and vLLM's own sampled-token broadcast runs on a side stream and
is read `pp_size` steps later, so by itself an earlier stage could start a
later step before the last stage has sampled this one. The waiting stage
blocks in the exchange until the last stage has sampled, so it holds a
step's values before its next forward. A step no stage waits on exchanges
nothing, and its steps in flight overlap as they do without nnsight (see
"Costs and limits").

Up to vLLM 0.27 the branch also carried the backward entries through the
scheduler (`pp_scheduler.py`), for an executor whose earlier stages never ran
`sample_tokens`. vLLM 0.33 has no such executor, and that route is removed.

**Filing.** Each stage files a forward payload's entries from stages before
it and a backward payload's entries from stages after it, so a value is filed
once whichever way it came, and re-sends forward what it filed forward.

## A module several stages hold

vLLM builds some modules on more than one stage and calls them on one: the
token embedding of a model with tied embeddings is built on the first and the
last stage, for the head's weight, and called on the first. The exchange of
held modules at load cannot say which stage calls such a module, so it has no
owner. `pp.shared_modules` names them: real on several stages, with nothing
under them that one stage owns alone (a module with an owned module under it
is a container around the split, which every stage runs for its own part).
The stage whose forward calls a shared module serves it and sends the value
like one of its own; a stage that holds the module without calling it hands
its worker the value that was filed (`PPInterleaver._take_shared`).

`tracer.result`, and the outputs of the containers around the split, are each
stage's own and are not sent.

## What a waiting worker does

A worker's read of an earlier stage's module is answered in place, because
that stage's step, and its payload, came before this one. A read of a later
stage's module parks until that stage's payload for the step has arrived,
which is before this stage's next step: the parked worker is what makes its
stage name itself under `WAITERS` and wait for the step's backward message
(see "Backward"). `arrived[request]` is the highest step count a `ROUND` mark
for the request has carried. In either case, once the payload is in, a value
absent from it was not served in that step, and the worker is told so at once
(`PPInterleaver._take`): either with the owner's `ERROR` for that worker, or
with a message naming the provider and the step.

The one wait is the waiting stage's `recv_backward`, and the last stage always
answers it. A step whose forward or sampling raised on the last stage sends
the waiting stages a message with no entries; a backward entry whose payload
cannot be copied to the host or pickled goes as an `ERROR` for its worker. Each
backward message carries the step count both ends keep, and a receiver handed
another step's message raises.

## What this removed

- The streaming half of `pp_transport.Link`: `publish`, `take`, the inbox,
  the round table, batching, and `drop`'s bookkeeping. `Link` carries two
  things: the request-and-reply traffic for parameters and module states,
  which a block asks for in the middle of a forward and cannot get from a
  step's payload, and the backward messages to the stages that wait on a
  step (see "Backward"). It keeps the ids someone is still waiting for and
  drops any other reply, and handles one message per method call so a
  thread waiting for the next message holds none.
- `pp_saved.py` and everything built on it: the source analysis for a read
  the block only saves, the marker bound in its place, the per-stage report
  of saves, `pp_fills`, and the merge that filled markers at collect. The
  analysis existed because sending a saved value over the gloo channel cost
  about 1.5 ms each at 0.5B; sent GPU to GPU inside a transfer that happens
  anyway it costs nothing worth analysing for. Collection reads the last
  stage, whose copy of the block is served every value and runs to the end.
  The one thing that stays where it was made is a cache, which observes the
  modules of the stage it runs on, so a stage reports its saves when a cache
  of the block observed something there and the engine unions cache entries
  by module path (`engines/engine.py`, `merge_saves`).

## What it was checked against

Measured before the port to vLLM 0.33, on vLLM 0.19 and 0.27; not rerun since.

A probe runner (`scratchpad/inband/`) added a tensor of a shape that changed
every step and a small dictionary to the forward transfer and broadcast a
step-stamped payload after sampling, on Qwen2.5-0.5B at PP=2:

- Multiprocess executor, async scheduling: 13 forward payloads arrived on
  stage 1 with their step, shape and metadata intact, through one trace, a
  4-prompt generation of 8 tokens and a per-step trace. 13 backward payloads
  arrived on stage 0, each before any request of its step was executed
  again, with the same four requests scheduled on consecutive steps. That is
  the ordering vLLM's own token broadcast has, since the two sit side by side.
- Ray executor (vLLM 0.19's compiled-graph one, which nnsight now refuses):
  async scheduling reported off on both ranks; 9 forward payloads arrived
  through the compiled graph's edge, as `IntermediateTensors`, shapes varying
  per step.

After the change: the pipeline CPU tiers (transport codec, the two-rank
harness over the reply wire with entries exchanged by the same rules, the
request table), and the PP=2 engine behavior suite, 26 of 26, on the
multiprocess executor.

## Measured against push at 7B

Measured before the port to vLLM 0.33, on vLLM 0.19 and 0.27; not rerun since.

Measured at `ee4cd475`, where every in-band PP engine ran vLLM's sync
`Scheduler` in place of `AsyncScheduler` (the default scheduler was replaced
through `scheduler_cls`; fixed since, see "The carriers"), while push ran
`AsyncScheduler`. The single-step rows involve one scheduling decision; the
decode row compares the two schedulers as much as the two transports.

Qwen2.5-7B-Instruct, bfloat16, PP=2 on the same two A100s for both branches,
`gpu_memory_utilization=0.3`, one PP=1 engine of the same build as the
reference. "long" is a 512-token prompt. Median of 5 calls after 2 warmups, ms.

| block | pp-push, PP=2 | pp-inband, PP=2 | PP=1 |
|---|---|---|---|
| empty body, 6-token prompt | 24.6 | 24.9 | 20.8 |
| empty body, long | 48.8 | 50.0 | 48.2 |
| one read on each stage, cloned and saved, long | 102.3 | 82.3 | 86.7 |
| a last-stage read used (`float(...sum())`), long | 64.8 | 57.9 | 57.0 |
| 16 invokes, each saving a read on each stage, long | 1,546.6 | 1,532.0 | 1,270.4 |
| 8 decode steps each using the last stage's logits, 6-token prompt | 221.7 | 228.9 | 162.3 |

Six values saved at PP=2 equal the PP=1 run's bit for bit on both branches
(`torch.equal`, max absolute difference 0): a first-stage layer output, a
last-stage one, the logits, a first-stage output read and then changed in
place by the next layer's fused norm called through the block, that norm's
output, and the sum of the last stage's logits at each of four decode steps.

The two rows that cross stages once per trace are where the channel's cost
was: 20 ms and 7 ms per trace on push, within the PP=1 spread on in-band.
The decode row compares different schedulers (see above); for the per-step
cost of the transport itself, see "Costs and limits".

## Costs and limits

- A step on which a stage before the last waits for the backward payload
  (see "Backward") is not overlapped with the steps after it: the waiting
  stage's CPU stops in `recv_backward` until the last stage has sampled,
  instead of preparing its next step. A step with no waiting stage (unhooked
  traffic, an edit whose reads stay on one stage, a `vectorized=True` edit
  after its first clean run) exchanges nothing backward. Per decode step on
  Qwen2.5-0.5B at PP=2 (vLLM 0.33, two H100s, multiprocess executor, 64
  greedy tokens, median of 5 calls after a warmup, two engine boots each):
  plain generation of 4 prompts 10.0 ms, of 1 prompt 9.5 to 9.8 ms; a
  `vectorized=True` edit that reads layer 2 and writes layer 20, after its
  first run, over 4 prompts 27.3 to 28.6 ms; a per-request trace that reads
  layer 20 every step, which makes stage 0 wait on every step, 23.0 to
  23.6 ms.

- Under tensor parallelism vLLM splits any sent tensor whose element count
  divides by the TP size across the TP ranks and gathers it on the other
  side. Each TP rank's copy of a block is served the same whole value, so the
  gather reconstructs it.
- A payload lives for one step on the sending side (outbox) and until taken
  or the request ends on the receiving side (inbox). Nothing arrives outside
  a step, so nothing outlives its request.
- Values are the block's own reads, a step's worth at a time; a byte budget
  on them is still a choice to make, as before.

## Known problems, not fixed

Each was reproduced on Qwen2.5-0.5B with vLLM 0.27.1, and the first two
again with vLLM 0.33; the other three were not rechecked there. None occurs
in the benchmark's workloads (nnbench), whose generation loops read the
step's logits every step and whose module calls are to the final norm, the
head and the logits processor, all on the last stage.

- **A `tracer.iter[:]` loop that only writes a later stage's module never
  ends on the earlier stage.** With `layers[20].mlp.output = v` as the whole
  loop body, the trace finished at PP=1 and hung at PP=2 until the 300 s
  timeout. `chase` absorbs a write to another stage's module at once, without
  waiting for the step it belongs to, so the earlier stage's copy runs
  through the unbounded loop without ever parking. A bounded loop
  (`tracer.iter[:n]`) ends, and so does a loop that reads anything each
  step. The fix has to give an absorbed write a step, as `_produced` gives a
  read one, which changes when every absorbed write returns.
- **Calling a tensor-parallel layer that an earlier stage holds fails or
  returns one rank's width.** At TP=2 PP=2, calling layer 2's `down_proj`
  from the block raised `mat1 and mat2 shapes cannot be multiplied (11x4864
  and 2432x896)` on the last stage, and layer 2's `qkv_proj` returned width
  576 where TP=2 PP=1 returns 1152. The state fetched from the owning stage
  is the column peer's shard, and the call on it runs as a plain module with
  no gather. Calls to modules that are not sharded (a norm) and to the head
  are correct at TP=2 PP=2 (`test_tp_pp_remote_calls_match_tp_reference`).
- **A block that fails while it is served the logits or samples is not
  announced to the earlier stages until the next step.** The client still
  gets the real error: the engine's merge prefers the last stage's real
  error, and the earlier stages' copies are ended quietly at collect.
- **Each step waits for the previous stage's activations at the top of
  `execute_model`,** because the stage's values are taken out of
  `intermediate_tensors.tensors` there, before vLLM itself would first touch
  them. The cost was not measured.
- **A stage before the last that saw a cache observation sends home all of
  its saves,** not only the cache. The engine keeps the last stage's value
  for every name both have, so the extra copies cost transfer only.

## A value that is only exported

A value a block reads and saves crosses the stages. `PPInterleaver.serving`
clones whatever a stage serves its own copy of the block and sends it, with no
knowledge of how the block uses it:

- a first-stage layer that is only saved is cloned there, sent forward to
  every later stage, saved by the last stage's copy and returned in its
  collect reply;
- a last-stage layer that is only saved is also sent back to the earlier
  stages, whose copies drop it.

The cost of these transfers was not measured. `tracer.cache()` already avoids
them: an observation stays on the stage that holds the module, and the
stages' caches are unioned at collect.

`Envoy.export` is the call for a value a trace only keeps. It states the
intent at the site, before the value is read, since by the time `.save()`
runs the block already holds a tensor and the other stages have already
waited for its bytes:

```python
handle = layer.export()      # the owner writes to its store; every stage gets the handle
value = layer.output         # the owner serves it; the other stages receive the bytes
```

- The owning stage waits at the site as `.output` does and writes the value
  to its export store (`store.py`, an engine built with `export_dir`). It
  marks the read on the worker's record (`Worker.exporting`), and `serving`
  leaves a marked read out of the outbox.
- Every other stage returns the handle at once and asks for nothing.
- The handle needs no communication: every stage runs the same block for the
  same request, so each names the export the same way, `{"key": [owning
  stage, request, worker, export count]}`. The owner writes that key into its
  index beside the record, and `store.read(handle)` finds the record by key
  once `export_flush()` has returned.
- `select=` picks what is written out of the output (`layer.export(lambda
  out: out[0])`). It runs on the owner, the only stage that has the tensor.
  Without it the whole output is written, one record per tensor of a tuple.
- On one stage the call returns the store's own record, which `read` takes
  too.
- A module more than one stage holds (a container, a module built on two
  stages) has no one owner, and `export` of it raises.

An export and a read at the same site are served in one visit on the owner,
in either order: one block making a read, a read, a write and a read at one
module and then moving to a later module was served all of them (CPU check on
this code). Returning to an earlier site afterwards raises `OutOfOrderError`
as it does today. On a PP=2 engine an export and a read of the same layer, on
each stage and at each of three decode steps, gave a file equal to the read
(`test_an_exported_layer_of_each_stage_reads_back_as_saved`). The same block
on a PP=2 engine built with `mode="async"`, flushed with `await
model.aexport_flush()`, gave six equal tensors of six (a one-off run, not a
test in the suite; the awaited flush itself is tested on one GPU in
`tests/vllm/test_async.py`).

Not done:

- `tracer.cache()` returning handles, which would reuse a path that is
  already tied to modules and local to each stage.
- The transfer an export saves was not measured.
