"""``nnsight-serve`` — start a local HTTP server backed by a vLLM engine.

    nnsight-serve <model> [--host HOST] [--port PORT] [--api-key KEY]
                  [--admin-key KEY] [--owner-ttl SECONDS]
                  [--taps PATTERN [PATTERN ...]]
                  [--export-bucket NAME [--export-endpoint URL]]
                  [--export-grace SECONDS] [--export-expiry SECONDS]
                  [--identify MODULE:FUNCTION] [vLLM args...]

Examples::

    nnsight-serve gpt2
    nnsight-serve Qwen/Qwen2.5-0.5B --port 6677 --tensor-parallel-size 2
    nnsight-serve gpt2 --taps "transformer.h.*.output" "lm_head.output"

``--taps`` builds a CUDA-graph engine that serves only those locations (the
``taps=`` of [`VLLM`][nnsight.modeling.vllm.vllm.VLLM]); without it the engine
runs eagerly and serves every location.

Edits and modules a client installs are private to its owner key and removed
once the server has not heard from that key for ``--owner-ttl`` seconds. A
client sending ``--admin-key`` as its API key is the operator: what it
installs is published to every client and stays until it removes it.

With ``--export-dir``, exports are written there and, when their request ends,
packed by the worker that wrote them into objects under ``DIR/objects``, or with
``--export-bucket`` into an S3-compatible bucket (credentials from boto3's usual
sources, on every host the workers run on; a directory sink needs every worker
on the server's host). A client reads them by handle and
acknowledges them; an object is deleted ``--export-grace`` seconds after its
acknowledgement, and ``--export-expiry`` seconds after it was written in any case.

The host defaults to ``127.0.0.1`` — the server runs serialized client code, so it
is loopback-only unless ``--host 0.0.0.0`` is passed deliberately.

Everything the parser does not recognize is forwarded to
[`VLLM`][nnsight.modeling.vllm.vllm.VLLM] as an engine keyword, ``--flag value``
becoming ``flag=value`` with the value coerced to int, float or bool where it can be.
Three shapes that forwarding cannot express, each quiet at the point of use:

* A **boolean takes a value** — ``--enable-prefix-caching False``. vLLM's own
  ``--no-enable-prefix-caching`` spelling arrives as ``no_enable_prefix_caching=True``
  and ``EngineArgs`` rejects the keyword.
* A **short flag is dropped**, with ``Ignoring unknown argument`` on stderr and the
  engine built without it: ``-tp 2`` yields a one-rank server.
* A **value is always a scalar**: a list-valued keyword has no spelling here,
  ``--taps`` being the one the parser takes itself.
"""

from __future__ import annotations

import argparse
import json
import os
import sys


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="nnsight-serve",
        description="Start a local nnsight server backed by vLLM.",
    )
    parser.add_argument("model", help="HuggingFace model name or path")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address")
    parser.add_argument("--port", type=int, default=6677, help="Port")
    parser.add_argument("--api-key", default=None, help="Require this API key")
    parser.add_argument("--admin-key", default=None, help="The operator's API key; what it installs is shared")
    parser.add_argument(
        "--owner-ttl", type=float, default=300.0,
        help="Seconds an owner may go unheard before its edits and modules are removed",
    )
    parser.add_argument(
        "--taps", nargs="+", default=(), metavar="PATTERN",
        help="Locations a CUDA-graph engine serves; without it the engine runs eagerly",
    )
    parser.add_argument(
        "--export-bucket", default=None,
        help="S3-compatible bucket exports are packed into (needs boto3 and --export-dir for staging)",
    )
    parser.add_argument("--export-endpoint", default=None, help="Endpoint URL of a non-AWS S3 store (MinIO, Ceph)")
    parser.add_argument(
        "--export-grace", type=float, default=600.0,
        help="Seconds an export object stays after its owner acknowledges it",
    )
    parser.add_argument(
        "--export-expiry", type=float, default=86400.0,
        help="Seconds an export object stays after it is written, acknowledged or not",
    )
    parser.add_argument(
        "--identify", default=None, metavar="MODULE:FUNCTION",
        help="A function of the request that returns its owner (None for the operator), "
        "in place of the nnsight-owner header",
    )
    args, vllm_args = parser.parse_known_args()

    vllm_kwargs = _parse_vllm_args(vllm_args)

    print(f"Starting nnsight-serve: {args.model} on {args.host}:{args.port}")
    if args.host != "127.0.0.1":
        print("  WARNING: server is network-accessible; it runs client-sent code.")

    from ..vllm import VLLM
    from .server import app, configure, set_model

    if args.export_bucket and not vllm_kwargs.get("export_dir"):
        parser.error("--export-bucket needs --export-dir: exports are written there before they are packed")
    identify = None
    if args.identify:
        import importlib

        module, _, function = args.identify.partition(":")
        identify = getattr(importlib.import_module(module), function)

    # Built before the engine: its workers open the same sink from the spec they
    # inherit, and each uploads the exports it wrote.
    sink = None
    if args.export_bucket:
        from ....sink import S3Sink

        sink = S3Sink(args.export_bucket, endpoint_url=args.export_endpoint)
    elif vllm_kwargs.get("export_dir"):
        from ....sink import LocalSink

        sink = LocalSink(os.path.join(os.path.abspath(vllm_kwargs["export_dir"]), "objects"))
    if sink is not None:
        from ..store import EXPORT_SINK

        os.environ[EXPORT_SINK] = json.dumps(sink.spec)

    model = VLLM(args.model, mode="async", dispatch=True, taps=args.taps, **vllm_kwargs)
    set_model(model)
    configure(
        admin_key=args.admin_key,
        owner_ttl=args.owner_ttl,
        sink=sink,
        grace=args.export_grace,
        expiry=args.export_expiry,
        identify=identify,
    )

    if args.api_key:
        _add_api_key_middleware(app, {args.api_key, args.admin_key} - {None})

    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


def _parse_vllm_args(raw_args: list[str]) -> dict:
    """Turn leftover ``--flag value`` CLI args into ``VLLM(**kwargs)`` keywords."""
    kwargs: dict = {}
    index = 0
    while index < len(raw_args):
        arg = raw_args[index]
        if not arg.startswith("--"):
            print(f"Ignoring unknown argument: {arg}", file=sys.stderr)
            index += 1
            continue
        key = arg[2:].replace("-", "_")
        if index + 1 < len(raw_args) and not raw_args[index + 1].startswith("--"):
            kwargs[key] = _coerce(raw_args[index + 1])
            index += 2
        else:
            kwargs[key] = True
            index += 1
    return kwargs


def _coerce(value: str) -> object:
    for cast in (int, float):
        try:
            return cast(value)
        except ValueError:
            pass
    if value.lower() in ("true", "false"):
        return value.lower() == "true"
    return value


def _add_api_key_middleware(app, expected_keys: set) -> None:
    from starlette.responses import JSONResponse

    @app.middleware("http")
    async def check_api_key(request, call_next):
        # /health stays open, so a liveness probe needs no secret.
        if request.url.path != "/health" and (
            request.headers.get("ndif-api-key", "") not in expected_keys
        ):
            return JSONResponse(status_code=401, content={"detail": "Invalid API key"})
        return await call_next(request)


if __name__ == "__main__":
    main()
