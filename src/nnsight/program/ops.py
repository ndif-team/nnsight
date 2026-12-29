"""The closed set of PyTorch ops a program or an uploaded module may run.

A program's IR names every op it calls (``"torch.add"``,
``"torch.nn.functional.layer_norm"``, ``"Tensor.__getitem__"``), and the
interpreter (``program/interpret.py``) resolves the name through these tables
and nothing else, so an IR cannot reach a function outside them. The tracer
uses the same tables to name what it records, and the verifier to refuse what
is not in them.

An op on a per-token value either treats each row alone (pointwise ops, dtype
conversions, a call along a dimension other than the token one), reduces each
request's rows (``SEGMENT``), or mixes rows of different requests and is
refused. ``DIM_ARG`` and ``mixes_token_axis`` say which dimension a call
works along.

Integer indexing is where an untrusted program can crash a server: a CUDA
gather on an out-of-range index raises a device-side assert that poisons the
process's CUDA context for every later request. So every indexing op resolves
to a guarded version here:

.. code-block:: python

    safe_getitem(x, (slice(None), index))  # index clamped on the device
    safe_gather(x, 1, index)  # likewise for gather, scatter and index_select

A Python int sequence index (a constant of the program) is checked on the
host and raises ``IndexError``; an integer tensor index is clamped into
``[0, n - 1]`` on the device without a host sync; a dimension of size zero
raises ``IndexError`` before any kernel runs. The interpreter checks a
``const`` node used as a gather/scatter/index_select index on the host as well
(``check_const_index``), so a constant out-of-range index is an error rather
than a silent clamp.
"""

from __future__ import annotations

from typing import Any, Callable

import torch
import torch.nn.functional as F

#: Every torch function a program may call, by the name the IR records.
TORCH_FNS: dict[str, Callable] = {
    **{
        f"torch.{name}": getattr(torch, name)
        for name in (
            "add", "sub", "mul", "div", "true_divide", "floor_divide", "remainder", "pow", "neg", "abs",
            "rsub", "where", "zeros_like", "ones_like", "full_like", "cat", "concat", "stack", "einsum",
            "matmul", "topk", "sort", "argsort", "softmax", "log_softmax", "exp", "log", "sqrt", "rsqrt",
            "square", "tanh", "sigmoid", "relu", "clamp", "maximum", "minimum", "sum", "mean", "var",
            "std", "max", "min", "amax", "amin", "median", "norm", "cumsum", "eq", "ne", "lt", "le",
            "gt", "ge", "logical_and", "logical_or", "logical_not", "bitwise_and", "bitwise_or",
            "bitwise_xor", "bitwise_not", "argmax", "argmin", "sign", "cos", "sin", "logsumexp",
            "cosine_similarity", "outer", "reciprocal", "gather", "scatter", "index_select",
            "transpose", "reshape", "flatten", "unsqueeze", "squeeze",
        )
    },
    **{
        f"torch.nn.functional.{name}": getattr(F, name)
        for name in (
            "linear", "layer_norm", "rms_norm", "softmax", "log_softmax", "cosine_similarity", "normalize",
            "gelu", "silu", "relu", "elu", "leaky_relu", "dropout",
        )
    },
}

#: Tensor methods a program may call, by name (recorded as ``Tensor.<name>``).
TENSOR_METHODS: frozenset[str] = frozenset(
    {
        "float", "half", "bfloat16", "double", "int", "long", "bool", "to", "clone", "detach", "contiguous",
        "transpose", "reshape", "view", "unsqueeze", "squeeze", "flatten", "unflatten", "permute", "norm",
        "sum", "mean", "var", "std", "max", "min", "amax", "amin", "median", "softmax", "log_softmax", "topk",
        "sort", "argsort", "argmax", "argmin", "clamp", "abs", "sqrt", "square", "exp", "log", "relu",
        "sigmoid", "tanh", "cumsum", "logsumexp", "gather", "scatter", "index_select", "__getitem__",
    }
)

#: Attributes read as properties rather than called.
TENSOR_PROPERTIES: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {
    "T": lambda tensor: tensor.T,
    "mT": lambda tensor: tensor.mT,
}

#: The ops whose third argument (after the input and the dim) is an integer index.
INDEX_OPS = frozenset({"gather", "scatter", "index_select"})

#: Positional index of an ``inplace`` flag, for the functional ops that take one.
INPLACE_ARG: dict[str, int] = {"relu": 1, "silu": 1, "elu": 2, "leaky_relu": 2, "dropout": 3}

_MASKS = (torch.bool, torch.uint8)  # PyTorch indexes with a uint8 tensor as a mask


# ---------------------------------------------------------------------------
# Indexing that never hands a device kernel an out-of-range index
# ---------------------------------------------------------------------------


def _bounded(index: torch.Tensor, size: int, dim: int) -> torch.Tensor:
    if size == 0:
        raise IndexError(f"Index into dimension {dim} of size 0")
    # clamp then remainder: -size..size-1 becomes 0..size-1 with no host sync.
    return index.clamp(-size, size - 1).remainder(size)


def _consumes(item: Any) -> int | None:
    # Input dims an index component consumes; None for the Ellipsis.
    if item is Ellipsis:
        return None
    if item is None or isinstance(item, bool):
        return 0
    if isinstance(item, torch.Tensor) and item.dtype in _MASKS:
        return item.dim()
    return 1


def _dim_of(x: torch.Tensor, key: list, pos: int) -> int:
    used = [_consumes(item) for item in key]
    if None in used[:pos]:  # after an Ellipsis: count from the end
        return x.dim() - sum(count for count in used[pos:] if count is not None)
    return sum(used[:pos])


def _ints(item: Any) -> list:
    return [value for part in item for value in _ints(part)] if isinstance(item, (list, tuple)) else [item]


def safe_getitem(x: torch.Tensor, key: Any) -> torch.Tensor:
    """Index ``x[key]`` without ever handing an out-of-range index to a device kernel.

    Per index component: a Python int or slice gets PyTorch's own host-side
    check; a Python int sequence (a program constant) is checked on the host,
    ``IndexError`` when any entry is outside ``[-n, n)``; an integer tensor is
    clamped on the device into range, so an out-of-range entry reads the edge
    row, and a 0-d one indexes like an int. A bool or uint8 tensor is a mask,
    whose shape PyTorch checks on the host.
    """
    key = list(key) if isinstance(key, tuple) else [key]
    # Right to left: removing a dim leaves the dims of earlier components in place.
    for pos in reversed(range(len(key))):
        item = key[pos]
        is_seq = isinstance(item, (list, tuple))
        is_index = isinstance(item, torch.Tensor) and not (
            item.dtype in _MASKS or item.is_floating_point() or item.is_complex()
        )
        if not (is_seq or is_index) or (is_index and item.numel() == 0):
            continue
        dim = _dim_of(x, key, pos)
        size = x.shape[dim]
        if is_seq:
            values = _ints(item)
            if any(isinstance(value, torch.Tensor) for value in values):
                raise IndexError("An index list holds only Python ints; index with one tensor instead")
            if any(type(value) is int and not -size <= value < size for value in values):
                raise IndexError(f"Index {list(item)} is out of bounds for dimension {dim} with size {size}")
            continue
        index = _bounded(item, size, dim)
        if index.dim() == 0:  # int-like: index_select keeps this vmap-safe, where x[t] would call .item()
            x = x.index_select(dim, index.reshape(1)).squeeze(dim)
            del key[pos]
        else:
            key[pos] = index
    return x[tuple(key)]


def safe_gather(input: torch.Tensor, dim: int, index: torch.Tensor, **kwargs: Any) -> torch.Tensor:
    """Run ``torch.gather`` with ``index`` clamped into ``input``'s ``dim`` on the device."""
    return torch.gather(input, dim, _bounded(index, input.shape[dim], dim), **kwargs)


def safe_scatter(input: torch.Tensor, dim: int, index: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
    """Run out-of-place ``torch.scatter`` with ``index`` clamped into ``input``'s ``dim`` on the device."""
    return torch.scatter(input, dim, _bounded(index, input.shape[dim], dim), *args, **kwargs)


def safe_index_select(input: torch.Tensor, dim: int, index: torch.Tensor) -> torch.Tensor:
    """Run ``torch.index_select`` with ``index`` clamped into ``input``'s ``dim`` on the device."""
    return torch.index_select(input, dim, _bounded(index, input.shape[dim], dim))


def check_const_index(input: torch.Tensor, dim: int, values: Any) -> None:
    """Raise ``IndexError`` when a constant index (a nested list of ints) leaves ``input``'s ``dim``."""
    size = input.shape[dim]
    flat = _ints(values)
    if size == 0 and flat:
        raise IndexError(f"Index into dimension {dim} of size 0")
    if any(not -size <= value < size for value in flat):
        raise IndexError(f"Constant index out of bounds for dimension {dim} with size {size}")


def _dropout(input: torch.Tensor, p: float = 0.5, training: bool = True, inplace: bool = False) -> torch.Tensor:
    # Programs are deterministic: dropout is the identity, and only in eval form.
    if training or inplace:
        raise ValueError("dropout runs only with training=False and inplace=False")
    return input


_GUARDED: dict[str, Callable] = {
    "gather": safe_gather,
    "scatter": safe_scatter,
    "index_select": safe_index_select,
    "dropout": _dropout,
}

# Methods resolved once, so the interpreter dispatches through a dict; indexing goes through the guards.
_METHOD_FNS: dict[str, Callable] = {
    **{name: getattr(torch.Tensor, name) for name in TENSOR_METHODS},
    "__getitem__": safe_getitem,
    "gather": safe_gather,
    "scatter": safe_scatter,
    "index_select": safe_index_select,
}


# ---------------------------------------------------------------------------
# What an op does to the token axis
# ---------------------------------------------------------------------------

#: Reductions over a request's tokens that have a per-request (segment) form.
SEGMENT = frozenset({"sum", "mean", "var", "std", "max", "min", "amax", "amin", "median"})

#: Calls over one dimension: the keyword, its position after the input, and its default.
DIM_ARG: dict[str, tuple[str, int, Any]] = {
    "softmax": ("dim", 1, None), "log_softmax": ("dim", 1, None), "topk": ("dim", 2, -1),
    "sort": ("dim", 1, -1), "argsort": ("dim", 1, -1), "normalize": ("dim", 2, 1),
    "cosine_similarity": ("dim", 2, 1), "cumsum": ("dim", 1, None), "flatten": ("start_dim", 1, 0),
    "unflatten": ("dim", 1, None), "sum": ("dim", 1, None), "mean": ("dim", 1, None),
    "var": ("dim", 1, None), "std": ("dim", 1, None), "max": ("dim", 1, None), "min": ("dim", 1, None),
    "amax": ("dim", 1, None), "amin": ("dim", 1, None), "median": ("dim", 1, None),
    "argmax": ("dim", 1, None), "argmin": ("dim", 1, None), "logsumexp": ("dim", 1, None),
    "norm": ("dim", 2, None), "squeeze": ("dim", 1, None), "unsqueeze": ("dim", 1, None),
    "gather": ("dim", 1, None), "scatter": ("dim", 1, None), "index_select": ("dim", 1, None),
}

#: Elementwise ops whose operands broadcast against each other. On token rows a
#: lower-rank operand is aligned on the token axis first (a ``[T]`` flag
#: broadcasts over each row's own dims).
BROADCAST = frozenset(
    {
        "add", "sub", "rsub", "mul", "div", "true_divide", "floor_divide", "remainder", "pow", "where", "maximum",
        "minimum", "eq", "ne", "lt", "le", "gt", "ge", "logical_and", "logical_or", "bitwise_and", "bitwise_or",
        "bitwise_xor", "clamp",
    }
)

#: Ops whose result is a (values, indices) pair.
TUPLE_OUT = frozenset({"topk", "sort"})
#: Ops that return a pair only when given a dim (and no second tensor).
TUPLE_WITH_DIM = frozenset({"max", "min", "median"})


def base_name(fn: str) -> str:
    """Strip an op name to its last component: ``torch.nn.functional.softmax`` becomes ``softmax``."""
    return fn.rsplit(".", 1)[1]


def resolve(fn: str) -> Callable:
    """Look up the callable for a recorded op name; ``KeyError`` for a name outside the allowlist."""
    name = base_name(fn)
    if fn.startswith("Tensor."):
        return TENSOR_PROPERTIES[name] if name in TENSOR_PROPERTIES else _METHOD_FNS[name]
    if fn not in TORCH_FNS:
        raise KeyError(fn)
    return _GUARDED.get(name, TORCH_FNS[fn])


def allowed(fn: str) -> bool:
    """Whether ``fn`` names an op in the allowlist."""
    if fn.startswith("Tensor."):
        name = base_name(fn)
        return name in TENSOR_METHODS or name in TENSOR_PROPERTIES
    return fn in TORCH_FNS


def dim_of(name: str, args: tuple, kwargs: dict) -> Any:
    """Read the dim argument a ``DIM_ARG`` call was given (``args`` exclude the input)."""
    keyword, position, default = DIM_ARG[name]
    if keyword in kwargs:
        return kwargs[keyword]
    return args[position - 1] if len(args) >= position else default


def names_axis0(dim: Any, rank: int | None) -> bool:
    """Whether ``dim`` (an int, a sequence of ints, or ``None`` for every dim) names dim 0 of a ``rank``-dim tensor.

    With ``rank`` unknown (the static rules track no shapes) only a literal 0
    does; the interpreter calls this again with the real rank, so a negative
    dim that lands on the token axis is refused when the program runs.
    """
    if dim is None:
        return True
    if isinstance(dim, (list, tuple)):
        return any(names_axis0(item, rank) for item in dim)
    if type(dim) is not int:
        return True  # a dim that is not a literal int is not provably off the token axis
    return dim == 0 if rank is None else rank == 0 or dim % rank == 0


def mixes_token_axis(name: str, rest: tuple, kwargs: dict, rank: int | None) -> bool:
    """Whether the dim arguments of a call on a per-token input name its token axis.

    ``rest`` holds the positional arguments after the input (after the tensor
    list for ``cat``/``stack``); ``rank`` is the per-token input's rank.
    """
    if name in ("cat", "concat", "stack"):
        dim = kwargs["dim"] if "dim" in kwargs else rest[0] if rest else 0
        return names_axis0(dim, None if rank is None else rank + (name == "stack"))
    if name in ("transpose", "swapaxes"):
        dims = [*rest[:2], *(kwargs[key] for key in ("dim0", "dim1") if key in kwargs)]
        return any(names_axis0(dim, rank) for dim in dims)
    if name == "unsqueeze":
        return names_axis0(dim_of(name, rest, kwargs), None if rank is None else rank + 1)
    if name in DIM_ARG:
        return names_axis0(dim_of(name, rest, kwargs), rank)
    return False
