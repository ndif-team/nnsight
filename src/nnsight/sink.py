"""Where finished exports and saves go, and how a client reads them back by handle.

An engine's workers write exported tensors to local files fast
(``modeling/vllm/store.py``), then each worker packs a finished request's
tensors into one object of a sink, so a client downloads its data from the
sink without going through the server's disk or memory, and the data
outlives the server process. Two sinks:

* `LocalSink`: a directory on the server's host; a client reads through the
  server (``/v1/nnsight/export/range`` on nnsight-serve).
* `S3Sink`: any S3-compatible bucket (``boto3``); a client reads with a
  presigned GET URL that opens only the object it was issued for.

Bulk exports are safetensors objects (`tensors_object`): a JSON header that
gives each tensor's dtype, shape and byte range, then the raw bytes, with each
tensor's CRC32 in the header's ``__metadata__``. One tensor is one range
request, and any safetensors reader opens the object. Saves of any structure
are a `wire.frame` (the structure pickled with each tensor replaced by a slot,
then the raw tensor buffers) behind a CRC32 (`saves_object`, `read_saves`).

A deployment with another store implements the four methods of `LocalSink`.
"""

from __future__ import annotations

import io
import json
import os
import struct
import tempfile
import zlib
from typing import Any, Callable, Iterable, Optional, Union

import torch

# A part of an object: bytes, or ``(file, offset, length)`` of a local file.
Part = Union[bytes, bytearray, memoryview, tuple]

_CHUNK = 8 << 20

#: safetensors dtype codes, keyed by ``str(torch dtype)`` as export records spell it.
DTYPES = {
    "torch.float64": "F64",
    "torch.float32": "F32",
    "torch.float16": "F16",
    "torch.bfloat16": "BF16",
    "torch.int64": "I64",
    "torch.int32": "I32",
    "torch.int16": "I16",
    "torch.int8": "I8",
    "torch.uint8": "U8",
    "torch.bool": "BOOL",
    "torch.float8_e4m3fn": "F8_E4M3",
    "torch.float8_e5m2": "F8_E5M2",
}
_TORCH = {code: getattr(torch, name.removeprefix("torch.")) for name, code in DTYPES.items()}


def _size(part: Part) -> int:
    return part[2] if isinstance(part, tuple) else len(part)


class Parts(io.RawIOBase):
    """A readable stream over byte strings and local file ranges, in order."""

    def __init__(self, parts: Iterable[Part]) -> None:
        self.parts = list(parts)
        self.index = 0
        self.done = 0
        self.file: Optional[io.BufferedReader] = None

    def readable(self) -> bool:
        return True

    def readinto(self, buffer: Any) -> int:
        view = memoryview(buffer).cast("B")
        while self.index < len(self.parts):
            part = self.parts[self.index]
            left = _size(part) - self.done
            if left == 0:
                self.index, self.done = self.index + 1, 0
                if self.file is not None:
                    self.file.close()
                    self.file = None
                continue
            want = min(len(view), left)
            if isinstance(part, tuple):
                path, offset, _ = part
                if self.file is None:
                    self.file = open(path, "rb")
                self.file.seek(offset + self.done)
                count = self.file.readinto(view[:want])
                if not count:
                    raise EOFError(f"{path} ends before byte {offset + _size(part)}")
            else:
                view[:want] = memoryview(part).cast("B")[self.done : self.done + want]
                count = want
            self.done += count
            return count
        return 0

    def close(self) -> None:
        if self.file is not None:
            self.file.close()
        super().close()


def _crc(part: Part) -> int:
    if not isinstance(part, tuple):
        return zlib.crc32(part)
    path, offset, length = part
    crc = 0
    with open(path, "rb") as file:
        file.seek(offset)
        while length:
            data = file.read(min(length, _CHUNK))
            if not data:
                raise EOFError(f"{path} ends before byte {offset + part[2]}")
            crc = zlib.crc32(data, crc)
            length -= len(data)
    return crc


def tensors_object(tensors: list[tuple[str, Part, list[int], str]]) -> tuple[Parts, int]:
    """A safetensors object of ``(name, bytes, shape, dtype)`` tensors, as a stream and its size."""
    header: dict = {}
    checks: dict = {}
    offset = 0
    for name, part, shape, dtype in tensors:
        length = _size(part)
        header[name] = {"dtype": DTYPES[dtype], "shape": list(shape), "data_offsets": [offset, offset + length]}
        checks[name] = _crc(part)
        offset += length
    header["__metadata__"] = {"nnsight": json.dumps({"crc32": checks})}
    raw = json.dumps(header).encode()
    raw += b" " * (-len(raw) % 8)
    parts = [struct.pack("<Q", len(raw)), raw, *(part for _, part, _, _ in tensors)]
    return Parts(parts), 8 + len(raw) + offset


def read_tensors(fetch: Callable[[int, int], bytes], names: list[str], missing_ok: bool = False) -> dict[str, Any]:
    """Read tensors of one safetensors object by name, checking each against its CRC32.

    ``fetch(start, length)`` returns that byte range of the object. A name that
    the object holds as ``name.0``, ``name.1``, ... (the tensors of an exported
    sequence) reads as the list of them. A name the object does not hold
    raises `KeyError`, or is left out of the result with ``missing_ok``.
    """
    size = struct.unpack("<Q", fetch(0, 8))[0]
    header = json.loads(fetch(8, size))
    checks = json.loads(header.pop("__metadata__", {}).get("nnsight", "{}")).get("crc32", {})
    base = 8 + size

    def one(name: str) -> torch.Tensor:
        entry = header[name]
        start, end = entry["data_offsets"]
        data = bytearray(fetch(base + start, end - start)) if end > start else bytearray()
        if name in checks and zlib.crc32(data) != checks[name]:
            raise ValueError(f"tensor {name!r} does not match its checksum; the download is corrupt")
        dtype = _TORCH[entry["dtype"]]
        if not data:
            return torch.empty(entry["shape"], dtype=dtype)
        return torch.frombuffer(data, dtype=dtype).view(entry["shape"])

    values: dict[str, Any] = {}
    for name in names:
        if name in header:
            values[name] = one(name)
            continue
        leaves = sorted(
            (key for key in header if key.startswith(name + ".") and key[len(name) + 1 :].isdigit()),
            key=lambda key: int(key[len(name) + 1 :]),
        )
        if not leaves:
            if missing_ok:
                continue
            raise KeyError(f"the export object holds no tensor {name!r}")
        values[name] = [one(key) for key in leaves]
    return values


def saves_object(saves: Any) -> bytes:
    """Saved values of any structure as one object: a CRC32, then a `wire.frame`."""
    from .modeling.vllm.wire import frame, pack

    body = frame(*pack(saves))
    return struct.pack("<I", zlib.crc32(body)) + body


def read_saves(data: Union[bytes, bytearray]) -> Any:
    """Undo `saves_object`, checking the CRC32."""
    from .modeling.vllm.wire import unframe

    data = bytearray(data)
    if struct.unpack("<I", data[:4])[0] != zlib.crc32(memoryview(data)[4:]):
        raise ValueError("the saves object does not match its checksum; the download is corrupt")
    return unframe(memoryview(data)[4:], device="cpu")


def fetch_url(url: str, start: int, length: int) -> bytes:
    """A byte range of the object behind a presigned GET URL."""
    import httpx

    if not length:
        return b""
    response = httpx.get(url, headers={"Range": f"bytes={start}-{start + length - 1}"}, timeout=600.0)
    if response.status_code == 404:
        raise KeyError("the export object is gone: it expired or was acknowledged and deleted")
    response.raise_for_status()
    # A server that ignores Range sends the whole object.
    return response.content if response.status_code == 206 else response.content[start : start + length]


class LocalSink:
    """Objects as files under ``directory`` on the server's host."""

    def __init__(self, directory: str) -> None:
        self.directory = os.path.abspath(directory)
        self.spec = {"kind": "local", "directory": self.directory}
        os.makedirs(self.directory, exist_ok=True)

    def _path(self, key: str) -> str:
        path = os.path.abspath(os.path.join(self.directory, key))
        if not path.startswith(self.directory + os.sep):
            raise KeyError(key)
        return path

    def put(self, key: str, stream: io.RawIOBase, size: int) -> None:
        path = self._path(key)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        # Written aside and renamed, so a reader never sees half an object.
        handle, temporary = tempfile.mkstemp(dir=os.path.dirname(path), suffix=".part")
        try:
            with os.fdopen(handle, "wb") as file:
                while chunk := stream.read(_CHUNK):
                    file.write(chunk)
            os.replace(temporary, path)
        except BaseException:
            os.unlink(temporary)
            raise

    def url(self, key: str) -> Optional[str]:
        """``None``: the client reads through the server (`read`)."""
        return None

    def read(self, key: str, start: int, length: int) -> bytes:
        try:
            with open(self._path(key), "rb") as file:
                file.seek(start)
                return file.read(length)
        except FileNotFoundError:
            raise KeyError(key) from None

    def delete(self, key: str) -> None:
        try:
            os.unlink(self._path(key))
        except FileNotFoundError:
            pass

    def listing(self, prefix: str = "") -> list[tuple[str, float]]:
        """``(key, time written)`` of every object whose key starts with ``prefix`` (a directory: ends with ``/``)."""
        found = []
        top = self._path(prefix) if prefix else self.directory
        for root, _, files in os.walk(top):
            for name in files:
                if name.endswith(".part"):
                    continue
                path = os.path.join(root, name)
                found.append((os.path.relpath(path, self.directory), os.stat(path).st_mtime))
        return found


class S3Sink:
    """Objects in an S3-compatible bucket; a client downloads with presigned GET URLs.

    ``client`` keywords go to ``boto3.client("s3", ...)`` (``endpoint_url``
    for a MinIO or Ceph store); credentials come from boto3's usual sources.
    ``url_ttl`` is how long a presigned URL opens its object.
    """

    def __init__(self, bucket: str, prefix: str = "", url_ttl: int = 3600, **client: Any) -> None:
        import boto3

        self.bucket, self.prefix, self.url_ttl = bucket, prefix, url_ttl
        self.spec = {"kind": "s3", "bucket": bucket, "prefix": prefix, "url_ttl": url_ttl, **client}
        self.client = boto3.client("s3", **client)

    def put(self, key: str, stream: io.RawIOBase, size: int) -> None:
        self.client.upload_fileobj(io.BufferedReader(stream, _CHUNK), self.bucket, self.prefix + key)

    def url(self, key: str) -> Optional[str]:
        return self.client.generate_presigned_url(
            "get_object", Params={"Bucket": self.bucket, "Key": self.prefix + key}, ExpiresIn=self.url_ttl
        )

    def read(self, key: str, start: int, length: int) -> bytes:
        try:
            body = self.client.get_object(
                Bucket=self.bucket, Key=self.prefix + key, Range=f"bytes={start}-{start + length - 1}"
            )["Body"]
        except self.client.exceptions.NoSuchKey:
            raise KeyError(key) from None
        return body.read()

    def delete(self, key: str) -> None:
        self.client.delete_object(Bucket=self.bucket, Key=self.prefix + key)

    def listing(self, prefix: str = "") -> list[tuple[str, float]]:
        found = []
        pages = self.client.get_paginator("list_objects_v2").paginate(Bucket=self.bucket, Prefix=self.prefix + prefix)
        for page in pages:
            for item in page.get("Contents", ()):
                found.append((item["Key"][len(self.prefix) :], item["LastModified"].timestamp()))
        return found


def open_sink(spec: dict) -> Union[LocalSink, S3Sink]:
    """The sink a ``spec`` (a sink's ``.spec``) describes, as another process opens it."""
    spec = dict(spec)
    kind = spec.pop("kind")
    if kind == "local":
        return LocalSink(spec["directory"])
    if kind == "s3":
        return S3Sink(spec.pop("bucket"), **spec)
    raise ValueError(f"unknown sink kind {kind!r}")
