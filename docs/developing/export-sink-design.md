# Export sink: design

Status: implemented on nnsight-serve (2026-12-12); NDIF has not adopted the sink. User-facing
behavior is in [vllm-serving.md](../models/vllm-serving.md#exports); the code is `nnsight/sink.py`
and `modeling/vllm/serve/server.py`. Where the implementation settles a point this design left open:

- The worker that wrote an export uploads it, at the end of its request; the server never reads
  the workers' files. The server sends each invoke with a target, `<owner prefix>/<uuid>`
  (`extra_args["nnsight_export"]`), and every write notes which requests' rows it holds: a
  coalesced write names each caller, and a batched or vectorized edit's write gives each request's
  row span. When a request is retired, each worker packs its rows of the request into
  `<target>/<sequence>/<worker>.safetensors` and frees a write's region once every request in it
  is settled. A request that ends with an error the client raises, and a check prompt (sent with
  `nnsight_export=None`), are freed without an upload; one that ends cleanly is uploaded whole,
  saved records or not, and what no handle names goes at expiry.
- A request's tensors are spread over the workers that wrote them (tensor-parallel ranks take
  turns, pipeline stages each write their own), so a handle names the request, `<target>/<sequence>`,
  and the tensor by its engine key; the client looks the tensor up in each object under it. Each
  worker uploads alone, so the workers need not share a disk; a directory sink is refused when
  they run on several hosts.
- An acknowledgement covers a handle's objects, and is kept in memory.
- Each tensor's CRC32 sits in the safetensors header's `__metadata__`, so the bucket holds every
  object's index and nothing else does.
- A user `key=` tag on `export` is refused. Records are found by key, and the pipeline stages
  pass engine-made keys through the same tag, so refusing it at the user's entry point keeps
  every key unique.
- `saves_object`/`read_saves` import `wire` from `nnsight.modeling.vllm`, whose package import
  pulls in vLLM; NDIF can use them only once `wire.py` and `collect.dumps_compact` move out of
  that package.

## Problem

An nnsight-serve server keeps the state of exported data in its own memory: which owner holds which
records (`_exports`), HMAC signatures on records, and an expiry sweep that punches an owner's byte
ranges out of shared shard files when its lease lapses. Every open problem with exports sits in that
state:

- A restart loses the record index and the signing secret: old records cannot be read and their
  space is never freed.
- Exports are freed when the owner's lease lapses, so data written by a harvest script is zeroed
  about `--owner-ttl` after the script exits, and a later read returns zeros without an error.
- Under tensor parallelism a user `key=` tag can match another owner's records, so one owner's
  release punches another owner's bytes.
- The tables change across `await` points with no transaction, so expiry races route handlers.
- Shard files grow in logical size forever.

These are the problems a durable store with access control already solves. The tensor bytes are a
separate matter: the local write path (pinned ring, `O_DIRECT`, several shard files) stays as it is.

## Deployments

nnsight-serve is deployed by its users, so nnsight supplies the mechanism and the deployer supplies
storage, accounts and network.

| Deployment | Readers | What the deployer has |
|---|---|---|
| Personal | One person | A local disk |
| Lab | Trusted colleagues | A shared filesystem, often an S3-compatible bucket |
| Public service (NDIF) | Strangers | Its own auth, database and object store |

## What nnsight provides

1. **An export handle and lifecycle.** The client receives an opaque handle. It reads through the
   handle, acknowledges after the checksum matches (the data is deleted after a grace period), and a
   hard expiry deletes the data whether or not it was read.
2. **A sink interface**, where finished exports go: `put(owner, batch) -> handles`,
   `locate(handle, owner)` (a download URL, or a refusal), `delete(handles)`.
3. **Two sinks:**
   - *local*: today's files and the server's read route; the default, with no new dependency.
   - *S3*: any S3-compatible endpoint (`--export-bucket`, credentials; `boto3` as an optional extra).
     The client downloads with a presigned GET URL that opens only the object it was issued for, so
     the download costs the server nothing and the record signatures go away. The bucket is the
     index: objects live under an `owner/` prefix, each with its manifest; expiry lists the prefix by
     age; an ack deletes the object; a restart loses nothing.
4. **An identity hook.** The owner comes from the `nnsight-owner` header by default; a deployer can
   pass a function that maps a request to an owner from its own accounts.
5. **The client routine**: download, verify the checksum, acknowledge.

Edits and attached modules live on the GPU workers, so they keep the lease model: a heartbeat from
every serve call, requests in flight holding the lease, transactional table changes, and idempotent
detach.

The deployer provides the object store and its replication, accounts and quotas, a bucket lifecycle
rule as a fallback for expiry (S3 lifecycle rules count whole days), and TLS.

## Upload

Workers write to local shard files as today. A background uploader reads finished byte ranges and
packs them into one object per owner and batch (multipart, parts of at least 5 MiB), so the write
path never splits by owner and many small records become one object. After an upload is confirmed
its local ranges are freed; local disk holds only data waiting for upload. Each staging file carries
its own manifest so the uploader resumes after a restart. When uploads fall behind and staging passes
a size limit, export writes pause.

As built, the uploader runs in each worker and packs one object per request and worker (see the
status note at the top). Staging has no size limit: a sink that is down leaves the rows in the
files, listed for the next start.

## Object formats

- **Bulk exports: safetensors.** A JSON header (name, dtype, shape and byte range per tensor, string
  metadata for tags) followed by raw bytes. No pickle; one record is one HTTP range request; any
  safetensors reader opens it. Export accepts only tensors and flat lists of tensors
  (`store.export_value`), which this format covers.
- **Saves: the `wire.frame` layout.** The structure is pickled with each tensor replaced by a slot,
  followed by 64-byte-aligned raw tensor buffers. Pickle cost scales with the non-tensor content.
  A tensor inside a custom object's attributes (rather than a dict, list, tuple or namedtuple) is
  pickled with it.

The manifest names which of the two an object holds.

## Overlap with NDIF

NDIF (`ndif` `dev`, `src/ndif/services/ray/deployments/modeling/base.py`) `torch.save`s the whole
saves dict into memory, optionally zstd-compresses it, uploads it with one `upload_fileobj`, and only
then responds with a presigned URL valid for 2 hours. Nothing in that checkout deletes a result.

| Layer | Shared |
|---|---|
| Identity, auth, queueing | No |
| Producing the bytes | Optional: the export store is in nnsight |
| Upload with manifest and checksums | Yes |
| Handle and presigned URL | Yes |
| Ack with grace period, hard expiry | Yes |
| Client download, checksum, ack | Yes |

The sink therefore lives in nnsight, independent of both. NDIF can call it from `post` in place of
`BackendResultModel.save`, writing saves as a `wire.frame` object; nnsight-serve calls the same sink.

## Order of work

1. Lease fixes for edits and modules: heartbeat from every serve call, in-flight requests hold the
   lease, a lock with a recheck around table changes, a guarded expiry loop, idempotent detach,
   engine-unique keys in handles.
2. The sink interface and the local sink: handles, ack, expiry, per-batch staging files with
   manifests; exports no longer freed on lease expiry; the HMAC signatures and `_exports` removed.
3. The S3 sink: uploader, safetensors objects, presigned URLs, ack and grace deletion, expiry sweep,
   tested against a MinIO container.
4. The shared client routine, and the `wire.frame` saves object for NDIF to adopt.
