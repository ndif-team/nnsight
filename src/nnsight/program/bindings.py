"""Checking one request's bindings before it joins a batch.

A verified [`ProgramIR`][nnsight.program.ir.ProgramIR] declares the values each
request supplies (its *bindings*), and the verifier (``program/verify.py``) has
checked those declarations. The values themselves come from the client, per
request, so they are checked here, on the CPU, before any of them reaches the
device or meets another request's values in a batch:

.. code-block:: python

    validate_request_bindings(ir, {"vec": v, "limit": 4}, schema=schema, uploaded_modules=uploaded)

A tensor or scalar must cast safely to its declared dtype and have its declared
shape; a named dim takes the schema's size or, without one, the same size
everywhere it appears. A scalar is finite and inside its bounds, and a bound
that names a dim the schema does not size is refused rather than ignored. A
module binding is a host submodule's canonical path or an upload whose weights
match its IR's tensor table; a name is never both.
"""

from __future__ import annotations

from typing import Any

import torch

from .dsl import ModelSchema
from .interpret import DTYPES
from .ir import BindingSpec, ModuleIR, ProgramIR, ValueKind


def _check_dims(name: str, *, want: tuple, got: tuple, sizes: dict[str, int]) -> None:
    if len(want) != len(got):
        raise ValueError(f"Binding `{name}` needs shape {want}, got {got}")
    for dim, size in zip(want, got):
        if size != (dim if type(dim) is int else sizes.setdefault(dim, size)):
            raise ValueError(f"Binding `{name}` needs shape {want} (with {sizes}), got {got}")


def _check_scalar(spec: BindingSpec, tensor: torch.Tensor, *, sizes: dict[str, int]) -> None:
    _check_dims(spec.name, want=(), got=tuple(tensor.shape), sizes=sizes)
    if not bool(torch.isfinite(tensor).all()):
        raise ValueError(f"Binding `{spec.name}` = {tensor.item()} is not finite")
    if spec.bounds is None:
        return
    unknown = [bound for bound in spec.bounds if isinstance(bound, str) and bound not in sizes]
    if unknown:
        raise ValueError(f"Binding `{spec.name}` is bounded by {unknown}, which the model's schema does not size")
    low, high = [sizes[bound] if isinstance(bound, str) else bound for bound in spec.bounds]
    if tensor < low or tensor >= high:
        raise ValueError(f"Binding `{spec.name}` = {tensor.item()} is outside [{low}, {high})")


def _check_tensor(spec: BindingSpec, value: Any, *, sizes: dict[str, int], prompt_len: int | None) -> None:
    if not isinstance(value, (torch.Tensor, int, float, bool)):
        raise ValueError(f"Binding `{spec.name}` takes a tensor or number, got {type(value).__name__}")
    tensor = torch.as_tensor(value)
    if spec.dtype is not None and not torch.can_cast(tensor.dtype, DTYPES[spec.dtype]):
        raise ValueError(f"Binding `{spec.name}` is {spec.dtype}; a {tensor.dtype} value does not cast to it safely")
    if spec.kind == "scalar":
        _check_scalar(spec, tensor, sizes=sizes)
    elif spec.kind == "token_tensor":
        if tensor.dim() == 0 or (prompt_len is not None and tensor.shape[0] != prompt_len):
            raise ValueError(f"TokenTensor `{spec.name}` needs one row per prompt token ({prompt_len}), got shape {tuple(tensor.shape)}")
        if spec.shape:
            _check_dims(spec.name, want=spec.shape, got=tuple(tensor.shape[1:]), sizes=sizes)
    elif spec.shape:  # an unannotated Tensor declares no shape
        _check_dims(spec.name, want=spec.shape, got=tuple(tensor.shape), sizes=sizes)


def _check_uploaded(spec: BindingSpec, upload: tuple[ModuleIR, dict[str, torch.Tensor]], *, max_bytes: int) -> int:
    mir, tensors = upload
    if mir.mode != spec.module_mode:
        raise ValueError(f"Module binding `{spec.name}` is {spec.module_mode}; the uploaded module is {mir.mode}")
    if spec.module_mode == "span" and mir.nodes[mir.output_id].kind is not ValueKind.TOKENS:
        raise ValueError(f"Module binding `{spec.name}` must keep one row per token")
    declared = {tensor.name: tensor for tensor in mir.tensors}
    if set(tensors) != set(declared):
        raise ValueError(f"Module `{spec.name}` uploads tensors {sorted(tensors)}; its IR declares {sorted(declared)}")
    total = 0
    for name, tensor in tensors.items():
        want = declared[name]
        if not isinstance(tensor, torch.Tensor) or DTYPES[want.dtype] != tensor.dtype or tuple(tensor.shape) != want.shape:
            raise ValueError(f"Module `{spec.name}` tensor `{name}` is not {want.dtype} of shape {want.shape}")
        total += tensor.numel() * tensor.element_size()
    if total > max_bytes:
        raise ValueError(f"Module `{spec.name}` uploads {total} bytes, over the limit of {max_bytes}")
    return total


def validate_request_bindings(
    ir: ProgramIR,
    bindings: dict[str, Any],
    *,
    schema: ModelSchema,
    uploaded_modules: dict[str, tuple[ModuleIR, dict[str, torch.Tensor]]] | None = None,
    prompt_len: int | None = None,
    max_bytes: int = 512 * 1024 * 1024,
) -> None:
    """Check one request's bindings on the CPU before it joins a batch; raise ``ValueError`` on the first bad one.

    Every declared binding must be given, once: a name given both in
    ``bindings`` and in ``uploaded_modules`` is refused. Values are checked as
    the module docstring says; all uploads together stay within ``max_bytes``.
    """
    uploaded_modules = uploaded_modules or {}
    missing = sorted(s.name for s in ir.bindings if s.name not in bindings and s.name not in uploaded_modules)
    if missing:
        raise ValueError(f"{ir.name} needs bindings {missing}")
    sizes = dict(schema.dims)
    total = 0
    for spec in ir.bindings:
        if spec.name in bindings and spec.name in uploaded_modules:
            raise ValueError(f"Binding `{spec.name}` is given both as a value and as an uploaded module")
        if spec.kind != "module":
            _check_tensor(spec, bindings[spec.name], sizes=sizes, prompt_len=prompt_len)
        elif spec.name in uploaded_modules:
            total += _check_uploaded(spec, uploaded_modules[spec.name], max_bytes=max_bytes)
        elif not isinstance(bindings[spec.name], str) or bindings[spec.name] not in schema.tokenwise_modules:
            raise ValueError(f"Module binding `{spec.name}` names {bindings[spec.name]!r}, not a token-wise module of the model")
    if total > max_bytes:
        raise ValueError(f"Uploaded modules hold {total} bytes, over the limit of {max_bytes}")
