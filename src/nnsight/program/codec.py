"""The wire format of a program request and its result, with no pickle anywhere.

A ``model.trace`` block travels to NDIF pickled, which means the server
unpickles bytes a client chose. A program does not need that: its IR is plain
data, its uploaded modules are IR plus raw weight bytes, and its result is a
table of tensors. This module encodes both directions with
``msgspec.msgpack`` into typed structs, so decoding can only ever produce the
declared types: strings, ints, bytes, and the structs below.

A tensor travels as a [`WireTensor`][nnsight.program.codec.WireTensor]: its
dtype name, its shape, and its contiguous little-endian bytes. ``bfloat16``,
which numpy cannot hold, goes through a ``uint8`` view of the same storage.

.. code-block:: python

    blob = encode_payload(ir=ir, inputs=["Hi", "Hello"], bindings=..., max_new_tokens=4)
    payload = decode_payload(blob)  # on the server
    frame = encode_result_frame(outputs, single=False)
    outputs = decode_result_frame(frame)  # on the client

Every frame opens with a magic prefix (``PROGRAM_PAYLOAD_MAGIC``,
``PROGRAM_RESULT_MAGIC``), so a receiver tells a program frame from a pickled
one before decoding anything. Decoding enforces frame caps before any tensor
is built: at most ``MAX_PAYLOAD_BYTES`` bytes and ``MAX_TENSORS`` tensors,
and each tensor's byte length must equal ``prod(shape) * itemsize`` exactly.
``decompress`` inflates a zstd-compressed frame under the same byte cap.
"""

from __future__ import annotations

import math
import sys
from typing import Any

import msgspec
import torch

from .dsl import ProgramOutput
from .interpret import DTYPES
from .ir import ModuleIR, ProgramIR, decode_ir, decode_module_ir, encode_ir, encode_module_ir

PROGRAM_PAYLOAD_MAGIC = b"NNSPROG\x01"
PROGRAM_RESULT_MAGIC = b"NNSRES\x01"
MAX_PAYLOAD_BYTES = 512 * 1024 * 1024
MAX_TENSORS = 1024
_INPUT_KEYS = frozenset({"input_ids", "attention_mask"})
_ID_DTYPES = (torch.int32, torch.int64)  # an embedding lookup takes these; uint8 or bool would index as a mask


class WireTensor(msgspec.Struct, frozen=True):
    """A tensor as raw little-endian bytes with its dtype name and shape."""

    dtype: str
    shape: tuple[int, ...]
    data: bytes


class WireBinding(msgspec.Struct, frozen=True):
    """One binding value: a ``"tensor"``, a ``"host_module"`` by ``site_path``, or an ``"uploaded_module"``."""

    kind: str
    tensor: WireTensor | None = None
    site_path: str = ""
    module_ir_bytes: bytes = b""
    weights: dict[str, WireTensor] = msgspec.field(default_factory=dict)


class WireInputs(msgspec.Struct, frozen=True):
    """The prompt(s): ``"text"`` (``texts``), ``"ids"`` (``ids``, one row per request) or ``"tensors"`` (an encoding)."""

    kind: str
    texts: list[str] = msgspec.field(default_factory=list)
    ids: list[list[int]] = msgspec.field(default_factory=list)
    tensors: dict[str, WireTensor] = msgspec.field(default_factory=dict)


class ProgramPayload(msgspec.Struct, frozen=True):
    """A whole program request: the IR, the inputs, and each request's bindings.

    ``bindings`` holds one dict per request, or a single dict every request
    shares (``shared_bindings``). ``single_input`` records whether the caller
    passed one prompt, so the result comes back unwrapped.
    """

    ir_bytes: bytes
    inputs: WireInputs
    bindings: list[dict[str, WireBinding]]
    shared_bindings: bool = True
    static_params: dict[str, Any] = msgspec.field(default_factory=dict)
    max_new_tokens: int = 0
    single_input: bool = False


class WireOutput(msgspec.Struct, frozen=True):
    """One request's [`ProgramOutput`][nnsight.program.dsl.ProgramOutput] on the wire."""

    saves: dict[str, list[WireTensor]]
    exports: dict[str, list[WireTensor]]
    tokens: list[int] = msgspec.field(default_factory=list)
    stopped: bool = False


class ProgramResultFrame(msgspec.Struct, frozen=True):
    """Every request's output, and whether the caller passed one prompt."""

    outputs: list[WireOutput]
    single: bool = False


class DecodedPayload(msgspec.Struct, frozen=True):
    """A payload with its IR, tensors and modules rebuilt, ready for the executor.

    ``bindings`` maps a name to a tensor or, for a host module, its canonical
    path; ``uploaded`` maps a module binding to its ``(ModuleIR, tensors)``.
    The IR's hash is checked; the uploaded modules' are checked by
    [`verify_module_ir`][nnsight.program.verify.verify_module_ir].
    """

    ir: ProgramIR
    inputs: Any
    bindings: Any  # dict[str, Any] or one dict per request
    uploaded: dict[str, tuple[ModuleIR, dict[str, torch.Tensor]]]
    max_new_tokens: int
    single_input: bool


# ---------------------------------------------------------------------------
# Tensors
# ---------------------------------------------------------------------------


def encode_tensor(tensor: torch.Tensor) -> WireTensor:
    """Copy ``tensor`` to the CPU as contiguous little-endian bytes."""
    if sys.byteorder != "little":
        raise RuntimeError("The program wire format is little-endian")
    tensor = tensor.detach().to("cpu").contiguous()
    name = str(tensor.dtype).removeprefix("torch.")
    if name not in DTYPES:
        raise ValueError(f"Cannot send a {tensor.dtype} tensor")
    # A uint8 view of the flat storage: numpy has no bfloat16, but bytes are bytes.
    data = tensor.reshape(-1).view(torch.uint8).numpy().tobytes()
    return WireTensor(dtype=name, shape=tuple(tensor.shape), data=data)


def decode_tensor(wire: WireTensor) -> torch.Tensor:
    """Rebuild a tensor, checking its dtype and that its bytes match its shape exactly."""
    if wire.dtype not in DTYPES:
        raise ValueError(f"Unknown tensor dtype {wire.dtype!r}")
    dtype = DTYPES[wire.dtype]
    if any(dim < 0 for dim in wire.shape):
        raise ValueError(f"Negative tensor shape {wire.shape}")
    expected = math.prod(wire.shape) * dtype.itemsize
    if len(wire.data) != expected:
        raise ValueError(f"A {wire.dtype} tensor of shape {wire.shape} needs {expected} bytes, got {len(wire.data)}")
    if expected == 0:  # torch.frombuffer refuses an empty buffer
        return torch.empty(wire.shape, dtype=dtype)
    return torch.frombuffer(bytearray(wire.data), dtype=torch.uint8).view(dtype).reshape(wire.shape)


def decompress(blob: bytes) -> bytes:
    """Inflate a zstd frame, refusing output past ``MAX_PAYLOAD_BYTES``.

    A stream with a cap: a frame header can claim any size, and a small frame
    of zeros inflates to gigabytes, so the bytes are counted as they arrive.
    """
    import zstandard  # lazy: only compressed frames need it

    chunks, total = [], 0
    with zstandard.ZstdDecompressor().stream_reader(blob) as reader:
        while chunk := reader.read(1 << 20):
            total += len(chunk)
            if total > MAX_PAYLOAD_BYTES:
                raise ValueError(f"A decompressed program frame is over the limit of {MAX_PAYLOAD_BYTES} bytes")
            chunks.append(chunk)
    return b"".join(chunks)


def _count_tensors(value: Any) -> int:
    if isinstance(value, WireTensor):
        return 1
    if isinstance(value, msgspec.Struct):
        return sum(_count_tensors(getattr(value, field)) for field in value.__struct_fields__)
    if isinstance(value, dict):
        return sum(_count_tensors(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return sum(_count_tensors(item) for item in value)
    return 0


def _decode_frame(blob: bytes, *, magic: bytes, kind: type) -> Any:
    if not blob.startswith(magic):
        raise ValueError("Not a program frame: bad magic prefix")
    if len(blob) > MAX_PAYLOAD_BYTES:
        raise ValueError(f"A program frame of {len(blob)} bytes is over the limit of {MAX_PAYLOAD_BYTES}")
    frame = msgspec.msgpack.decode(memoryview(blob)[len(magic) :], type=kind)
    count = _count_tensors(frame)
    if count > MAX_TENSORS:
        raise ValueError(f"A program frame holds {count} tensors, over the limit of {MAX_TENSORS}")
    return frame


# ---------------------------------------------------------------------------
# Requests
# ---------------------------------------------------------------------------


def _encode_inputs(inputs: Any) -> tuple[WireInputs, bool]:
    if isinstance(inputs, str):
        return WireInputs(kind="text", texts=[inputs]), True
    if isinstance(inputs, (list, tuple)) and inputs and all(isinstance(item, str) for item in inputs):
        return WireInputs(kind="text", texts=list(inputs)), False
    if isinstance(inputs, (list, tuple)) and inputs and all(type(item) is int for item in inputs):
        return WireInputs(kind="ids", ids=[list(inputs)]), True
    if isinstance(inputs, (list, tuple)) and inputs and all(isinstance(item, (list, tuple)) for item in inputs):
        return WireInputs(kind="ids", ids=[[int(token) for token in row] for row in inputs]), False
    if isinstance(inputs, torch.Tensor):
        inputs = {"input_ids": inputs}
    if isinstance(inputs, dict):
        tensors = {key: encode_tensor(torch.as_tensor(value)) for key, value in inputs.items()}
        rows = tensors["input_ids"].shape
        return WireInputs(kind="tensors", tensors=tensors), len(rows) == 1
    raise TypeError(f"Cannot send program inputs of type {type(inputs).__name__}")


def _decode_inputs(wire: WireInputs, single: bool) -> Any:
    if wire.kind == "text":
        if not wire.texts:
            raise ValueError("A program request holds at least one prompt")
        return wire.texts[0] if single else list(wire.texts)
    if wire.kind == "ids":
        if not wire.ids or not all(wire.ids):
            raise ValueError("A program request holds at least one prompt, each of at least one token id")
        return wire.ids[0] if single else [list(row) for row in wire.ids]
    if wire.kind == "tensors":
        # Only ids and their mask: any other key would reach the model's forward as a kwarg.
        extra = set(wire.tensors) - _INPUT_KEYS
        if extra or "input_ids" not in wire.tensors:
            raise ValueError(f"A tensor input holds input_ids and an optional attention_mask, got {sorted(wire.tensors)}")
        encoding = {key: decode_tensor(value) for key, value in wire.tensors.items()}
        if encoding["input_ids"].dtype not in _ID_DTYPES:
            raise ValueError(f"input_ids are int32 or int64, got {encoding['input_ids'].dtype}")
        if any(tensor.dtype.is_floating_point for tensor in encoding.values()):
            raise ValueError("input_ids and attention_mask are integer tensors")
        return encoding
    raise ValueError(f"Unknown inputs kind {wire.kind!r}")


def _encode_binding(value: Any) -> WireBinding:
    if isinstance(value, str):
        return WireBinding(kind="host_module", site_path=value)
    if isinstance(value, tuple) and len(value) == 2 and isinstance(value[0], ModuleIR):
        mir, tensors = value
        weights = {name: encode_tensor(tensor) for name, tensor in tensors.items()}
        return WireBinding(kind="uploaded_module", module_ir_bytes=encode_module_ir(mir), weights=weights)
    return WireBinding(kind="tensor", tensor=encode_tensor(torch.as_tensor(value)))


def encode_payload(
    *,
    ir: ProgramIR,
    inputs: Any,
    bindings: dict[str, Any] | list[dict[str, Any]] | None = None,
    static_params: dict[str, Any] | None = None,
    max_new_tokens: int = 0,
) -> bytes:
    """Encode a program request.

    ``inputs`` is a prompt, a list of prompts, a token-id list (or a list of
    them), or a tensor encoding (``input_ids`` / ``attention_mask``).
    ``bindings`` maps a name to a tensor or number, to a host module's
    canonical path (a ``str``), or to an uploaded module's
    ``(ModuleIR, tensors)``; a list gives one dict per request.
    """
    wire_inputs, single = _encode_inputs(inputs)
    shared = not isinstance(bindings, list)
    per_request = [bindings or {}] if shared else bindings
    wire_bindings = [{name: _encode_binding(value) for name, value in request.items()} for request in per_request]
    payload = ProgramPayload(
        ir_bytes=encode_ir(ir),
        inputs=wire_inputs,
        bindings=wire_bindings,
        shared_bindings=shared,
        static_params=static_params or {},
        max_new_tokens=max_new_tokens,
        single_input=single,
    )
    return PROGRAM_PAYLOAD_MAGIC + msgspec.msgpack.encode(payload)


def _decode_bindings(wire: dict[str, WireBinding], uploaded: dict, seen: dict[str, WireBinding]) -> dict[str, Any]:
    # `uploaded` is one table for the whole batch, so every request that binds a name to an
    # upload must send the same module and weights, and no request may bind that name to a
    # tensor or host path instead; `seen` holds the first request's binding of each name.
    out: dict[str, Any] = {}
    for name, binding in wire.items():
        first = seen.setdefault(name, binding)
        if (first.kind == "uploaded_module") != (binding.kind == "uploaded_module"):
            raise ValueError(f"Requests batched together bind `{name}` both to an uploaded module and to a {first.kind!r}")
        if binding.kind == "tensor" and binding.tensor is not None:
            out[name] = decode_tensor(binding.tensor)
        elif binding.kind == "host_module":
            out[name] = binding.site_path
        elif binding.kind == "uploaded_module":
            if first.module_ir_bytes != binding.module_ir_bytes or first.weights != binding.weights:
                raise ValueError(f"Requests batched together upload different modules to `{name}`")
            if name not in uploaded:
                mir = decode_module_ir(binding.module_ir_bytes)
                uploaded[name] = (mir, {key: decode_tensor(value) for key, value in binding.weights.items()})
        else:
            raise ValueError(f"Binding `{name}` has unknown kind {binding.kind!r}")
    return out


def decode_payload(blob: bytes) -> DecodedPayload:
    """Decode and check a program request (see the module docstring for the caps)."""
    payload = _decode_frame(blob, magic=PROGRAM_PAYLOAD_MAGIC, kind=ProgramPayload)
    if payload.max_new_tokens < 0:
        raise ValueError(f"max_new_tokens must be >= 0, got {payload.max_new_tokens}")
    uploaded: dict[str, tuple[ModuleIR, dict[str, torch.Tensor]]] = {}
    seen: dict[str, WireBinding] = {}
    per_request = [_decode_bindings(request, uploaded, seen) for request in payload.bindings]
    if not per_request:
        raise ValueError("A program request must carry at least one binding dict")
    if payload.shared_bindings and len(per_request) != 1:
        raise ValueError("Shared bindings come as exactly one dict")
    return DecodedPayload(
        ir=decode_ir(payload.ir_bytes),
        inputs=_decode_inputs(payload.inputs, payload.single_input),
        bindings=per_request[0] if payload.shared_bindings else per_request,
        uploaded=uploaded,
        max_new_tokens=payload.max_new_tokens,
        single_input=payload.single_input,
    )


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------


def _wire_values(values: dict[str, list[Any]]) -> dict[str, list[WireTensor]]:
    return {name: [encode_tensor(torch.as_tensor(entry)) for entry in entries] for name, entries in values.items()}


def encode_result_frame(outputs: ProgramOutput | list[ProgramOutput]) -> bytes:
    """Encode the executor's result; a single ``ProgramOutput`` decodes back unwrapped."""
    single = isinstance(outputs, ProgramOutput)
    wire = [
        WireOutput(saves=_wire_values(out.saves), exports=_wire_values(out.exports), tokens=list(out.tokens), stopped=out.stopped)
        for out in ([outputs] if single else outputs)
    ]
    return PROGRAM_RESULT_MAGIC + msgspec.msgpack.encode(ProgramResultFrame(outputs=wire, single=single))


def decode_result_frame(blob: bytes) -> ProgramOutput | list[ProgramOutput]:
    """Decode a result frame into ``ProgramOutput`` (one prompt) or a list of them."""
    frame = _decode_frame(blob, magic=PROGRAM_RESULT_MAGIC, kind=ProgramResultFrame)
    outputs = [
        ProgramOutput(
            saves={name: [decode_tensor(entry) for entry in entries] for name, entries in out.saves.items()},
            exports={name: [decode_tensor(entry) for entry in entries] for name, entries in out.exports.items()},
            tokens=list(out.tokens),
            stopped=out.stopped,
        )
        for out in frame.outputs
    ]
    if frame.single and len(outputs) != 1:
        raise ValueError("A single-input result frame holds exactly one output")
    return outputs[0] if frame.single else outputs
