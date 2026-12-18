"""Op tables shared by the tracer, the verifier and the executor.

The names follow ``nnsight.modeling.vllm.vectorized``: an op on `Tokens`
either treats each row alone (pointwise, a conversion, a call along a
dimension other than the tokens'), reduces each request's rows (``SEGMENT``),
or mixes rows and is refused.
"""

from __future__ import annotations

from typing import Any, Callable

import torch
import torch.nn.functional as F

# Every torch function a program may call, by the name the IR records.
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
            "cosine_similarity", "outer", "reciprocal",
        )
    },
    **{
        f"torch.nn.functional.{name}": getattr(F, name)
        for name in ("linear", "softmax", "log_softmax", "cosine_similarity", "normalize", "gelu", "silu", "relu")
    },
}

# Tensor methods a program may call, by name (recorded as ``Tensor.<name>``).
TENSOR_METHODS: frozenset[str] = frozenset(
    {
        "float", "half", "bfloat16", "double", "int", "long", "bool", "to", "clone", "detach", "contiguous",
        "transpose", "reshape", "view", "unsqueeze", "squeeze", "flatten", "unflatten", "permute", "norm",
        "sum", "mean", "var", "std", "max", "min", "amax", "amin", "median", "softmax", "log_softmax", "topk",
        "sort", "argsort", "argmax", "argmin", "clamp", "abs", "sqrt", "square", "exp", "log", "relu",
        "sigmoid", "tanh", "cumsum", "logsumexp", "__getitem__",
    }
)

# Attributes read as properties rather than called.
TENSOR_PROPERTIES: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {
    "T": lambda tensor: tensor.T,
    "mT": lambda tensor: tensor.mT,
}

_MASKS = (torch.bool, torch.uint8)  # PyTorch indexes with a uint8 tensor as a mask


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
        return x.dim() - sum(n for n in used[pos:] if n is not None)
    return sum(used[:pos])


def _ints(item: Any) -> list:
    return [v for part in item for v in _ints(part)] if isinstance(item, (list, tuple)) else [item]


def safe_getitem(x: torch.Tensor, key: Any) -> torch.Tensor:
    """``x[key]`` that never hands an out-of-range index to a device kernel.

    The contract, per index component:

    - a Python int or slice: PyTorch's own host-side check (``IndexError``);
    - a Python int sequence (a constant in the program): checked on the host,
      ``IndexError`` when any entry is outside ``[-n, n)``;
    - an integer tensor (a binding or a computed value): clamped on the device
      into ``[-n, n - 1]`` without a host sync, so an out-of-range entry reads
      the edge row; a 0-d one indexes like an int. A bool or uint8 tensor is a
      mask, as in PyTorch, and its shape is checked on the host.

    A CUDA gather on an out-of-range index raises a device-side assert that
    poisons the worker's CUDA context for every request on it; this function
    is the only way an index tensor reaches such a kernel.
    """
    key = list(key) if isinstance(key, tuple) else [key]
    for pos in reversed(range(len(key))):  # right to left: removing a dim leaves earlier components' dims
        item = key[pos]
        is_seq = isinstance(item, (list, tuple))
        is_index = isinstance(item, torch.Tensor) and not (item.dtype in _MASKS or item.is_floating_point() or item.is_complex())
        if not (is_seq or is_index) or (is_index and item.numel() == 0):
            continue
        dim = _dim_of(x, key, pos)
        n = x.shape[dim]
        if is_seq:
            values = _ints(item)
            if any(isinstance(v, torch.Tensor) for v in values):
                raise IndexError("An index list holds only Python ints; index with one tensor instead")
            if any(type(v) is int and not -n <= v < n for v in values):
                raise IndexError(f"Index {list(item)} is out of bounds for dimension {dim} with size {n}")
            continue
        if n == 0:
            raise IndexError(f"Index into dimension {dim} of size 0")
        index = item.clamp(-n, n - 1).remainder(n)
        if index.dim() == 0:  # int-like: index_select keeps this vmap-safe, where x[t] would call .item()
            x = x.index_select(dim, index.reshape(1)).squeeze(dim)
            del key[pos]
        else:
            key[pos] = index
    return x[tuple(key)]


# Methods resolved once, so the executor dispatches through a dict; indexing goes through the bounds guard.
METHOD_FNS: dict[str, Callable] = {name: getattr(torch.Tensor, name) for name in TENSOR_METHODS} | {"__getitem__": safe_getitem}

# Reductions over a request's tokens that have a segment form.
SEGMENT = frozenset({"sum", "mean", "var", "std", "max", "min", "amax", "amin", "median"})
# The ones a chunked prefill can accumulate chunk by chunk.
STREAMABLE = SEGMENT - {"median"}

# Calls over one dimension: the keyword, its position after the input, and its default.
DIM_ARG: dict[str, tuple[str, int, Any]] = {
    "softmax": ("dim", 1, None), "log_softmax": ("dim", 1, None), "topk": ("dim", 2, -1),
    "sort": ("dim", 1, -1), "argsort": ("dim", 1, -1), "normalize": ("dim", 2, 1),
    "cosine_similarity": ("dim", 2, 1), "cumsum": ("dim", 1, None), "flatten": ("start_dim", 1, 0),
    "unflatten": ("dim", 1, None), "sum": ("dim", 1, None), "mean": ("dim", 1, None),
    "var": ("dim", 1, None), "std": ("dim", 1, None), "max": ("dim", 1, None), "min": ("dim", 1, None),
    "amax": ("dim", 1, None), "amin": ("dim", 1, None), "median": ("dim", 1, None),
    "argmax": ("dim", 1, None), "argmin": ("dim", 1, None), "logsumexp": ("dim", 1, None),
    "norm": ("dim", 2, None), "squeeze": ("dim", 1, None), "unsqueeze": ("dim", 1, None),
}

# Elementwise ops whose operands broadcast against each other. On token rows a
# lower-rank operand is aligned on the token axis first (a ``[T]`` flag
# broadcasts over each row's own dims).
BROADCAST = frozenset(
    {
        "add", "sub", "rsub", "mul", "div", "true_divide", "floor_divide", "remainder", "pow", "where", "maximum",
        "minimum", "eq", "ne", "lt", "le", "gt", "ge", "logical_and", "logical_or", "bitwise_and", "bitwise_or",
        "bitwise_xor", "clamp",
    }
)

# Ops whose result is a (values, indices) pair.
TUPLE_OUT = frozenset({"topk", "sort"})
# Ops that return a pair only when given a dim (and no second tensor).
TUPLE_WITH_DIM = frozenset({"max", "min", "median"})


def base_name(fn: str) -> str:
    """The op's short name: ``torch.nn.functional.softmax`` -> ``softmax``."""
    return fn.rsplit(".", 1)[1]


def resolve(fn: str) -> Callable:
    """The callable for a recorded op name; raises KeyError for a name outside the allowlist."""
    if fn.startswith("Tensor."):
        name = base_name(fn)
        return TENSOR_PROPERTIES[name] if name in TENSOR_PROPERTIES else METHOD_FNS[name]
    return TORCH_FNS[fn]


def allowed(fn: str) -> bool:
    """Whether ``fn`` names an op in the allowlist."""
    if fn.startswith("Tensor."):
        name = base_name(fn)
        return name in TENSOR_METHODS or name in TENSOR_PROPERTIES
    return fn in TORCH_FNS


def dim_of(name: str, args: tuple, kwargs: dict) -> Any:
    """The dim argument a ``DIM_ARG`` call was given (positional args exclude the input)."""
    keyword, position, default = DIM_ARG[name]
    if keyword in kwargs:
        return kwargs[keyword]
    return args[position - 1] if len(args) >= position else default


def names_axis0(dim: Any, rank: int | None) -> bool:
    """Whether ``dim`` (an int, a sequence of ints, or None for every dim) names dim 0 of a ``rank``-dim tensor.

    With ``rank`` unknown (the verifier tracks no shapes) only a literal 0
    does; the executor calls this again with the real rank, so a negative
    dim that lands on the token axis is refused when the program runs.
    """
    if dim is None:
        return True
    if isinstance(dim, (list, tuple)):
        return any(names_axis0(item, rank) for item in dim)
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
