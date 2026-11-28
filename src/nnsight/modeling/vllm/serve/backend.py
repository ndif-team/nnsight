"""Run a trace on a remote nnsight-serve engine.

The backend for ``model.trace(..., serve=url)``. The trace is written against a
meta model — no GPU, no weights — serialized in the same form the remote (NDIF)
path uses, and sent to a running nnsight-serve instance. The server runs it and
returns the saved values, which are pushed back into the caller's frame exactly as
a local run would, so reading a ``.save()``d value after the block just works::

    model = VLLM("gpt2")                                       # no GPU needed
    with model.trace("Hello", serve="http://host:8000", api_key="..."):
        logits = model.logits.save()
    logits                                                     # pushed back here

``api_key`` (optional) is sent as the ``ndif-api-key`` header. The server's response
is a ``wire.frame`` of ``{"saves": {name: value}, "error": <deferred or None>}`` —
saved values only, so read generated tokens by saving ``tracer.result``. A build or
runtime error comes back as ``error`` and is re-raised at the client with its real type and traceback; a
transport/service failure (e.g. the engine not ready) surfaces as ``ConnectionError``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional

from ....tracing.backend import Backend

if TYPE_CHECKING:
    from ....intervention.tracer import Tracer


class LocalServeBackend(Backend):
    """Send a trace to an nnsight-serve instance and bring its saves home."""

    def __init__(self, model: Any, host: str, api_key: Optional[str] = None) -> None:
        self.model = model
        self.host = host.rstrip("/")
        self.api_key = api_key

    def __call__(self, tracer: "Tracer") -> None:
        from ....schema.request import RequestModel

        blob = RequestModel.serialize(tracer, compress=False)
        saves = self._send(blob)
        self._push(saves, tracer)

    def _send(self, blob: bytes) -> dict:
        import httpx

        from ....intervention.errors import raise_deferred
        from ..wire import unframe
        from . import http

        with httpx.Client(timeout=http.timeout()) as client:
            response = client.post(
                f"{self.host}/v1/nnsight/generate",
                content=blob,
                headers=http.headers(self.api_key),
            )
        http.check(response)

        # A bytearray, so the tensors cut from it are writable views; on CPU, as
        # a served value has no device of the caller's.
        result = unframe(bytearray(response.content), device="cpu")
        # Raised before the push, so a trace that errors binds nothing (a
        # tracer.stop() is control flow and stays silent).
        raise_deferred(result.get("error"))
        return result.get("saves", {})

    def _push(self, saves: dict, tracer: "Tracer") -> None:
        from ....tracing.tracer import mark
        from ....tracing.util import push

        # Mark each value saved so the trace's own push_result keeps it, then write
        # the names into the caller's frame — the same path a local run takes. mark,
        # not save: results are pushed back after the trace has exited.
        for value in saves.values():
            mark(value)
        if tracer.info.frame is not None:
            push(tracer.info.frame, saves)
