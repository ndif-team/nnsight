"""What both halves of the serve client put on the wire.

A trace and an installed block reach a server the same way — the same headers,
the same timeouts, the same reading of a non-200 — but from two unrelated places:
[`LocalServeBackend`][nnsight.modeling.vllm.serve.backend.LocalServeBackend] sends
the trace, and
[`ServeRegistration`][nnsight.modeling.vllm.registration.ServeRegistration] sends
the block. Keeping the wire details here is what stops the two from drifting; the
error message in particular is one a user reads, and two copies of it would
diverge on the first edit.
"""

from __future__ import annotations

import threading
import time
from typing import Any, Optional

CONNECT_TIMEOUT: float = 10.0
# Generous: the request is queued behind whatever else the engine is running.
READ_TIMEOUT: float = 600.0


def timeout() -> Any:
    import httpx

    return httpx.Timeout(CONNECT_TIMEOUT, read=READ_TIMEOUT)


def headers(api_key: Optional[str] = None, owner: Optional[str] = None) -> dict:
    """The headers every nnsight-serve request carries.

    ``owner`` is the client's owner key (`VLLM.owner`): the server runs a
    request only with the edits and attached modules installed under the same
    key, or published with the admin key.
    """
    sending = {"Content-Type": "application/octet-stream"}
    if api_key:
        sending["ndif-api-key"] = api_key
    if owner:
        sending["nnsight-owner"] = owner
    return sending


def check(response: Any) -> None:
    """Raise the server's own explanation of a non-200, as a `ConnectionError`.

    A transport or service failure, as distinct from an error *inside* the trace —
    that one comes back in the body as a deferred error and is re-raised at the
    client with its real type.
    """
    if response.status_code == 200:
        return
    try:
        detail = response.json().get("detail", response.reason_phrase)
    except Exception:
        detail = response.reason_phrase
    raise ConnectionError(f"nnsight-serve returned {response.status_code}: {detail}")


def post(
    host: str, path: str, content: bytes = b"", api_key: Optional[str] = None, owner: Optional[str] = None
) -> Any:
    """POST to an nnsight-serve route and return its JSON reply."""
    return post_bytes(host, path, content, api_key, owner).json()


def post_bytes(
    host: str, path: str, content: bytes = b"", api_key: Optional[str] = None, owner: Optional[str] = None
) -> Any:
    """`post`, returning the response itself. A call with ``owner`` keeps that owner alive (`keep_alive`)."""
    import httpx

    if owner:
        keep_alive(host, owner, api_key)
    with httpx.Client(timeout=timeout()) as client:
        response = client.post(f"{host.rstrip('/')}{path}", content=content, headers=headers(api_key, owner))
    check(response)
    return response


async def apost(
    host: str, path: str, content: bytes = b"", api_key: Optional[str] = None, owner: Optional[str] = None
) -> Any:
    """`post`, awaited."""
    import httpx

    if owner:
        keep_alive(host, owner, api_key)
    async with httpx.AsyncClient(timeout=timeout()) as client:
        response = await client.post(f"{host.rstrip('/')}{path}", content=content, headers=headers(api_key, owner))
    check(response)
    return response.json()


# (host, owner) pairs a heartbeat thread is already running for.
_beating: set = set()


def keep_alive(host: str, owner: str, api_key: Optional[str] = None) -> None:
    """Keep ``owner``'s edits and modules on the server while this process runs.

    The server removes an owner's objects once it has heard nothing from that
    owner for its ``--owner-ttl``. A daemon thread checks in at a third of that
    interval, so the objects go when this process exits.
    """
    if (host, owner) in _beating:
        return
    _beating.add((host, owner))

    def beat() -> None:
        while True:
            try:
                ttl = post(host, "/v1/nnsight/owner/heartbeat", api_key=api_key, owner=owner)["ttl"]
            except Exception:
                ttl = 30.0  # the server is unreachable; try again soon
            time.sleep(ttl / 3)

    threading.Thread(target=beat, name=f"nnsight-serve-heartbeat-{owner[:8]}", daemon=True).start()
