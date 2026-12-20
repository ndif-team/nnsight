"""A block written for one request, in a fixed form that runs once per step for every request.

``model.edit()`` runs a block in this form, which reads as an ordinary
single-request edit, as a batched one (see ``batched``): one worker per engine
step over every request running the edit, whatever step of its own generation
each is at. A block outside the form is refused (`NotVectorizable`) the first
time it runs, when the edit is installed, and is installed again to run once
per request, which accepts any Python.

What the block holds stands for one request's value and is one tensor for all:

* `Tokens`: every request's rows of the step back to back, ``[T, ...]``,
  where one request has ``[n_i, ...]``. Requests have different ``n_i``;
  nothing is padded or grouped by length.
* `Requests`: one entry per request, ``[G, ...]``, where one request has
  ``[...]``.

The calls a block may make, and how each runs once for the group:

* On `Requests` alone, any call ``torch.vmap`` has a rule for.
* On `Tokens`, a call that treats each row alone, run on the flat rows as it
  is: one PyTorch tags ``pointwise``, and ``max``/``min`` of two tensors; a
  dtype or device conversion; a reduction over dimensions other than the
  tokens'; ``x @ constant``;
  ``softmax``, ``topk``, ``sort``, ``argsort``, ``median``, ``normalize``
  and ``cosine_similarity`` along another dimension; ``zeros_like`` and its
  kin; ``torch.cat`` and ``torch.stack`` along another dimension; a
  ``torch.einsum`` whose token letter leads every per-token operand and the
  output; a view that keeps each row in place (``unsqueeze(-1)``,
  ``flatten(1)``, ``unflatten(-1, (H, D))``).
* ``x.reshape(x.shape[0], H, D)`` or ``x.view(-1, H, D)``: a first entry of
  the request's own token count (``x.shape[0]``, marked as one until changed
  in place) or ``-1`` keeps the token axis when the rest holds exactly one
  row's elements.
* ``x[0]``, ``x[-1]``, ``x[:1]``, ``x[-1:]`` on `Tokens`: the first or last
  token of each request, a `Requests`. Every request has one, so the result
  has the same shape for all. No other position is accepted.
* ``sum``/``mean``/``amax``/``amin``/``max``/``min``/``std``/``var``/``median``
  over the tokens (dim 0, or every dim): one segment reduction, a
  `Requests` (``max``/``min``/``median`` along dim 0 give values and
  within-request indices).
* A call of a module declared token-wise (see ``coalesce.tokenwise``).

What the form leaves out, because it has no one answer for the group:

* A Python branch on a request's value (``if x:``, ``float(x)``, ``.item()``).
  A choice per request is written ``torch.where(condition, a, b)``.
* Python state kept from one step to the next. The block runs afresh each
  step: only a saved list, which each request collects, lives across steps.
  The step number is a value per request, usable in arithmetic and
  ``torch.where``.

A block of these calls is straight-line code, so one run visits every call
any run makes, and each value in it is computed from its own request's values
alone. ``Registration.check`` relies on the first: when the edit is installed
it runs the block on the engine for three short prompts of different lengths,
and a block outside the form is refused there, before any request of the
user's.

A value leaves the block at three places, each of which turns it back into
tensors or per-request parts: what the block parks on (`VectorMediator._lower`),
the export store (`exported`), and the saves a step delivers (`split`). A
module value that is not one row per token is refused where it is read
(`VectorMediator._lift`), and ``tracer.cache`` is refused.
"""

from __future__ import annotations

import functools
import math
import operator
import types
from typing import Any, Callable, Iterator

import torch
from greenlet import getcurrent
from torch import vmap

from ...intervention.envoy import Envoy
from ...intervention.interleaver import Call, Event, Interleaver, Mediator, Pending
from ...intervention.iterator import Iterations
from ...tracing.tracer import Tracer
from ...tracing.tracer import save as mark_saved
from ...tracing.util import Scope
from .batched import GroupMediator


class NotVectorizable(TypeError):
    """The block is outside the fixed form of a vectorized edit (see the module docstring)."""


def _refused(what: str) -> NotVectorizable:
    """The refusal of ``what``, naming the way out: the same block run once per request."""
    return NotVectorizable(f"{what}; a vectorized edit does not accept it")


# Operator methods under the names PyTorch tags.
_OPERATORS = {
    "__add__": "add", "__radd__": "add", "__iadd__": "add_",
    "__sub__": "sub", "__rsub__": "sub", "__isub__": "sub_",
    "__mul__": "mul", "__rmul__": "mul", "__imul__": "mul_",
    "__truediv__": "div", "__rtruediv__": "div", "__itruediv__": "div_",
    "__floordiv__": "floor_divide", "__rfloordiv__": "floor_divide",
    "__mod__": "remainder", "__rmod__": "remainder",
    "__pow__": "pow", "__rpow__": "pow", "__neg__": "neg", "__abs__": "abs",
    "__gt__": "gt", "__lt__": "lt", "__ge__": "ge", "__le__": "le", "__eq__": "eq", "__ne__": "ne",
    "__and__": "bitwise_and", "__or__": "bitwise_or", "__invert__": "bitwise_not",
    "__matmul__": "matmul",
}
# Calls that change how each element is stored and nothing else.
_CONVERSIONS = {"to", "type", "float", "double", "half", "bfloat16", "int", "long", "bool", "cpu", "cuda", "clone", "detach", "contiguous"}
# Reductions over the token axis that have a segment form, with their positional
# arguments after the input, and the keyword-only arguments each also takes.
_SEGMENT = {
    "sum": (("dim", "keepdim"), {"dtype"}),
    "mean": (("dim", "keepdim"), {"dtype"}),
    "amax": (("dim", "keepdim"), set()),
    "amin": (("dim", "keepdim"), set()),
    "max": (("dim", "keepdim"), set()),
    "min": (("dim", "keepdim"), set()),
    "median": (("dim", "keepdim"), set()),
    "std": (("dim", "unbiased", "keepdim"), {"correction"}),
    "var": (("dim", "unbiased", "keepdim"), {"correction"}),
}
# Calls over one dimension that treat each row alone when that dimension is not
# the tokens': the dimension's keyword, its position, and its default.
_ALONG = {
    "softmax": ("dim", 1, None),
    "log_softmax": ("dim", 1, None),
    "median": ("dim", 1, None),
    "topk": ("dim", 2, -1),
    "sort": ("dim", 1, -1),
    "argsort": ("dim", 1, -1),
    "normalize": ("dim", 2, 1),
    "cosine_similarity": ("dim", 2, 1),
    "flatten": ("start_dim", 1, 0),
    "unflatten": ("dim", 1, None),
}
# New tensors in the shape of their input, which each row has alone.
_LIKE = {"zeros_like", "ones_like", "full_like", "empty_like"}


@functools.cache  # one entry: the predicate is the same for every call
def _tokenwise() -> Callable[[Call], bool]:
    from .coalesce import tokenwise  # lazy: coalesce.tokenwise imports vllm

    return tokenwise()


def _sampled(worker: VectorMediator, provider: str | None) -> bool:
    """Whether ``provider``'s value has one row per request: the sampler's logits or sampled ids.

    The worker's batch group says so once `Requests.unflatten` has run. The
    provider says so where it has not: a write to ``model.logits`` or
    ``model.samples`` before sampling, and a pipeline stage before the last,
    which receives or replaces them.
    """
    if worker.batch_group is worker.rows:
        return True
    if provider is None:
        return False
    root = worker.interleaver.root().path
    return provider in (f"{root}.logits", f"{root}.samples")


@functools.cache  # bounded by the tags PyTorch defines
def _tagged(tag: torch.Tag) -> frozenset:
    """The operator names PyTorch tags with ``tag`` on any overload."""
    aten = torch.ops.aten
    return frozenset(
        name
        for name in dir(aten)
        if hasattr(packet := getattr(aten, name), "overloads") and any(tag in getattr(packet, overload).tags for overload in packet.overloads())
    )


@functools.cache  # bounded by the attribute names a tensor has
def _attribute(name: str) -> Callable:
    """Reading a tensor's attribute ``name`` (``.T``), as one function per name."""
    read = lambda tensor: getattr(tensor, name)
    read.__name__ = name
    return read


def _operation(name: str) -> Callable:
    """The operator ``name`` (``__radd__``) as a function of its operands."""
    stem = name.strip("_")
    if stem.startswith("r"):  # reflected (none of the forward names here starts with r): the operands the other way round
        function = getattr(operator, f"__{stem[1:]}__")
        run = lambda value, other: function(other, value)
    else:
        function = getattr(operator, f"__{stem}__")
        run = lambda *operands: function(*operands)
    run.__name__ = name
    return run


def _map(value: Any, fn: Callable[[Value], Any]) -> Any:
    """``value`` with every `Value` in it replaced by ``fn`` of it."""
    if isinstance(value, Value):
        return fn(value)
    if isinstance(value, _StepItems):
        raise _refused("Reading a saved list back inside the block (it holds only this step's items; each request collects its own)")
    if isinstance(value, tuple) and hasattr(value, "_fields"):
        return type(value)(*(_map(item, fn) for item in value))
    if isinstance(value, (list, tuple)):
        return type(value)(_map(item, fn) for item in value)
    if isinstance(value, dict):
        return {key: _map(item, fn) for key, item in value.items()}
    return value


def _tensors(value: Any) -> list:
    """Every tensor in a nest of lists, tuples and dicts."""
    if isinstance(value, torch.Tensor):
        return [value]
    if isinstance(value, (list, tuple)):
        return [tensor for item in value for tensor in _tensors(item)]
    if isinstance(value, dict):
        return [tensor for item in value.values() for tensor in _tensors(item)]
    return []


def _values(value: Any) -> list:
    found: list = []
    _map(value, found.append)
    return found


def _over(mask: torch.Tensor, tensor: torch.Tensor) -> torch.Tensor:
    """A tensor along ``tensor``'s first dimension, shaped to broadcast over the rest."""
    return mask.view(-1, *[1] * (tensor.dim() - 1))


class Value:
    """A value every request of the group has, held as one tensor (see the module docstring).

    Attributes:
        physical: The tensor holding every request's value.
        batch: The step's `BatchContext`.
    """

    def __init__(self, physical: torch.Tensor | None, batch: Any) -> None:
        self._held = physical
        self.batch = batch
        # A `Requests` that is a selection of the model's rows (``x[-1:]``) is
        # a view for one request and a gather here: it is read again on each
        # use (``_read``) and an in-place call on it is written back
        # (``_write``). One with ``_read`` alone is a view of a selection.
        self._read: Callable[[], torch.Tensor] | None = None
        self._write: Callable[[torch.Tensor], None] | None = None
        self.origin: tuple | None = None  # ``(rows, index)`` of a selection, for `Tokens.__setitem__`
        # Set on each request's number of tokens (``x.shape[0]``), which a reshape
        # keeps as the token axis: the tensor's ``_version`` when made, so a count
        # changed in place since (``n += 1``, or through a view of it) is not one.
        self._counts_version: int | None = None

    def __repr__(self) -> str:
        return f"{type(self).__name__}(requests={self.batch.size})"

    @property
    def physical(self) -> torch.Tensor:
        return self._held if self._read is None else self._read()

    dtype = property(lambda self: self.physical.dtype)
    device = property(lambda self: self.physical.device)

    @classmethod
    def __torch_function__(cls, func: Callable, types: Any, args: tuple = (), kwargs: dict | None = None) -> Any:
        return apply(func, args, kwargs or {})

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)  # Python's own protocols (copying, pickling) are not tensor calls
        member = getattr(torch.Tensor, name)  # AttributeError for a name a tensor does not have
        if callable(member):
            return lambda *args, **kwargs: apply(member, (self, *args), kwargs)
        return apply(_attribute(name), (self,), {})

    def save(self) -> Value:
        """Send each request its own part of this value (see `split`)."""
        return mark_saved(self)

    def _refuse(self, *args: Any) -> Any:
        raise _refused("A Python value of a request's data (`if x:`, `float(x)`, a loop over it); write a choice per request as torch.where(condition, a, b)")

    __bool__ = __int__ = __float__ = __index__ = __iter__ = _refuse


for _name in (*_OPERATORS, "__rmatmul__"):
    def _operator(self: Value, *args: Any, _run: Callable = _operation(_name)) -> Any:
        return apply(_run, (self, *args), {})
    setattr(Value, _name, _operator)


class Requests(Value):
    """One entry per request: ``physical`` is ``[G, *shape]`` and one request has ``shape``."""

    shape = property(lambda self: self.physical.shape[1:])
    ndim = property(lambda self: self.physical.dim() - 1)

    def __len__(self) -> int:
        return self.shape[0]

    def size(self, dim: int | None = None) -> Any:
        return self.shape if dim is None else self.shape[dim]

    def dim(self) -> int:
        return self.ndim

    def __getitem__(self, index: Any) -> Requests:
        return _each(lambda tensor: tensor[index], "getitem", (self,), {})

    def __setitem__(self, index: Any, value: Any) -> None:
        def assign(tensor: torch.Tensor, value: Any) -> torch.Tensor:
            tensor[index] = value
            return tensor

        _each(assign, "setitem_", (self, value), {})

    def item(self) -> Requests:
        """The one element each request has, still one per request: it compares, and has no Python value."""
        if math.prod(self.shape) != 1:
            raise RuntimeError(f"a Tensor with {math.prod(self.shape)} elements cannot be converted to Scalar")
        return Requests(self.physical.reshape(len(self.physical)), self.batch)


class Tokens(Value):
    """Every request's rows of the step back to back: ``physical`` is ``[T, *shape]`` and one request has ``[n_i, *shape]``."""

    ndim = property(lambda self: self.physical.dim())

    def dim(self) -> int:
        return self.ndim

    @property
    def shape(self) -> tuple:
        """One request's shape. Its first entry, the request's number of tokens, is a value per request."""
        # A normal tensor even under the engine's inference mode: an inference tensor has no version counter.
        with torch.inference_mode(False):
            counts = torch.tensor([length for _, length in self.batch.spans], device=self.physical.device)
        lengths = Requests(counts, self.batch)
        lengths._counts_version = lengths.physical._version
        return (lengths, *self.physical.shape[1:])

    def size(self, dim: int | None = None) -> Any:
        return self.shape if dim is None else self.shape[dim]

    def __len__(self) -> int:
        raise _refused("len() of a request's tokens (requests have different numbers; `.shape[0]` is a value per request)")

    def _positions(self, first: Any) -> torch.Tensor:
        """Where each request's first or last token is in the group's rows: ``[G]`` for ``0``/``-1``, ``[G, 1]`` for ``[:1]``/``[-1:]``."""
        if first in (0, -1) and not isinstance(first, bool):
            last, keep = first == -1, False
        elif isinstance(first, slice) and (first.start, first.stop, first.step) in ((-1, None, None), (None, 1, None), (0, 1, None)):
            last, keep = first.start == -1, True
        else:
            raise _refused(
                "A position among a request's tokens other than the first or the last (`x[0]`, `x[-1]`, `x[:1]`, `x[-1:]`): "
                "requests have different numbers of tokens, so any other is a different number of rows, or none, for some"
            )
        ends = self.batch.ends.to(self.physical.device)
        rows = ends if last else ends - torch.tensor([length - 1 for _, length in self.batch.spans], device=ends.device)
        return rows[:, None] if keep else rows

    def __getitem__(self, index: Any) -> Value:
        if _values(index):
            raise _refused("Indexing a request's tokens with a value computed from them")
        index = _leading(index, self.physical.dim())
        first, rest = index[0], index[1:]
        if _all_tokens(first):
            return Tokens(self.physical[index], self.batch)
        rows, where = self.physical, (self._positions(first), *rest)
        selected = Requests(None, self.batch)
        selected._read, selected._write = (lambda: rows[where]), (lambda new: rows.__setitem__(where, new))
        selected.origin = (rows, repr(index))
        return selected

    def __setitem__(self, index: Any, value: Any) -> None:
        if _values(index):
            raise _refused("Indexing a request's tokens with a value computed from them")
        index = _leading(index, self.physical.dim())
        if isinstance(value, Requests) and value.origin is not None and value.origin[0] is self.physical and value.origin[1] == repr(index):
            return  # ``x[-1:] += y`` stores back the selection it already wrote through
        first, rest = index[0], index[1:]
        if _all_tokens(first):
            target = self.physical[index]
            if isinstance(value, Tokens) and value.physical.data_ptr() == target.data_ptr() and value.physical.shape == target.shape:
                return  # ``x[:] += y`` stores back what it wrote in place
            self.physical[index] = _rows(value, target.dim(), self.batch)
            return
        if isinstance(value, Tokens):
            raise _refused("Storing a value per token into one token of each request")
        where = (self._positions(first), *rest)
        each = self.physical[where].dim() - 1  # the rank of one request's selection
        if isinstance(value, Requests):
            # One request's value lines up with its selection from the last
            # dimension; the group's entries line up along the first.
            own = value.physical.shape[1:]
            value = value.physical.view(len(value.physical), *[1] * (each - len(own)), *own) if len(own) < each else value.physical
        elif isinstance(value, torch.Tensor) and value.dim() > each:
            raise _refused(
                f"Storing a constant of shape {tuple(value.shape)} into one token of each request, "
                f"which has {each} dimensions (the constant's extra ones would line up with the requests)"
            )
        self.physical[where] = value


def _leading(index: Any, rank: int) -> tuple:
    """``index`` as a tuple whose first entry indexes the token axis.

    A leading ``...`` that spans no dimension (``x[..., 0, 0]`` on ``[T, D]``)
    is dropped, so the entry after it is read as the token position it is.
    """
    index = index if isinstance(index, tuple) else (index,)
    if index and index[0] is Ellipsis and sum(item is not None and item is not Ellipsis for item in index) >= rank:
        index = index[1:]
    return index or (Ellipsis,)


def _all_tokens(first: Any) -> bool:
    """Whether an index's first entry, after `_leading`, leaves the token axis whole."""
    return first is Ellipsis or (isinstance(first, slice) and first == slice(None))


def _rows(value: Any, rank: int, batch: Any) -> Any:
    """``value`` as an operand of a call on the flat rows of a `Tokens` of ``rank`` dimensions.

    One request lines operands up from the last dimension and the flat rows
    from the first, which agree only in these cases: a `Tokens` of the same
    rank; a `Requests`, repeated to each request's rows, when it has no
    dimension to meet the tokens' or a single entry along it; a constant
    under the same condition.
    """
    if isinstance(value, Tokens):
        if value.physical.dim() != rank:
            raise _refused("Combining per-token values of different numbers of dimensions (one request would line them up from the last dimension)")
        return value.physical
    if isinstance(value, Requests):
        own = value.physical.dim() - 1
        if own > rank or (own == rank and value.physical.shape[1] != 1):
            raise _refused(f"Combining a request's tokens with a per-request value of shape {tuple(value.shape)}, which has a token axis of its own")
        rows = value.physical.index_select(0, batch.token_to_req.to(value.physical.device))
        if own == rank:
            return rows.squeeze(1)
        return rows.view(len(rows), *[1] * (rank - 1 - own), *rows.shape[1:])
    if isinstance(value, torch.Tensor) and (value.dim() > rank or (value.dim() == rank and value.shape[0] != 1)):
        raise _refused(f"Combining a request's tokens with a constant of shape {tuple(value.shape)}, which has a token axis of its own")
    return value


def _aligned(value: Any, rows: int) -> bool:
    """Whether every tensor in ``value`` has ``rows`` entries along dim 0."""
    if isinstance(value, torch.Tensor):
        return value.dim() > 0 and value.shape[0] == rows
    if isinstance(value, (list, tuple)):
        return all(_aligned(item, rows) for item in value)
    return False


def _wrap(value: Any, batch: Any, rows: int, kind: type) -> Any:
    """``value`` with the tensors that have ``rows`` entries along dim 0 made ``kind``."""
    if isinstance(value, torch.Tensor):
        return kind(value, batch) if value.dim() and value.shape[0] == rows else value
    if isinstance(value, (list, tuple)):
        made = [_wrap(item, batch, rows, kind) for item in value]
        return type(value)(*made) if hasattr(value, "_fields") else type(value)(made)
    if isinstance(value, dict):
        return {key: _wrap(item, batch, rows, kind) for key, item in value.items()}
    return value


def apply(func: Callable, args: tuple, kwargs: dict) -> Any:
    """``func(*args, **kwargs)`` once, for every request, by the rule for that call (see the module docstring)."""
    name = getattr(func, "__name__", "")
    name = _OPERATORS.get(name, name)
    if kwargs.get("out") is not None:  # a tensor of the block's own that would hold every request's result
        raise _refused(f"`{name}` with out=")
    found = _values((args, kwargs))
    batch = found[0].batch
    if not any(isinstance(value, Tokens) for value in found):
        return _each(func, name, args, kwargs)
    alone = bool(args) and isinstance(args[0], Tokens) and len(found) == 1
    rank = args[0].physical.dim() if alone else None
    # A name with a reducing overload too (``max``) is taken as the reduction.
    pointwise = name in _tagged(torch.Tag.pointwise) and name not in _tagged(torch.Tag.reduction)
    pointwise = pointwise or name == "floor_divide"  # elementwise, but aten does not tag it pointwise
    # ``max``/``min`` of two tensors is elementwise (``torch.maximum``).
    pointwise = pointwise or (name in ("max", "min") and ((len(args) > 1 and isinstance(args[1], (Value, torch.Tensor))) or "other" in kwargs))
    if (
        pointwise
        or name in _CONVERSIONS
        or (name in _LIKE and alone)
        # A product with a vector or matrix constant on the right contracts each row's last dimension.
        or (name in ("matmul", "linear") and alone and rank > 1 and len(args) > 1 and isinstance(args[1], torch.Tensor) and args[1].dim() <= 2)
        or (name in _ALONG and _along(name, args, kwargs, found))
        # A reduction that gives one entry for each row did not reduce over the rows.
        or (name in _tagged(torch.Tag.reduction) and alone and _keeps_tokens(func, args, kwargs))
    ):
        return _flat(func, name, args, kwargs, batch, check=pointwise or name in _ALONG)
    if name in _SEGMENT and alone:
        reduced = _segment(func, name, args, kwargs, batch)
        if reduced is not None:
            return reduced
    if name == "einsum" and args:
        product = _einsum(args, batch)
        if product is not None:
            return product
    if name in ("reshape", "view") and len(args) > 1 and isinstance(args[0], Tokens) and not kwargs:
        shape = _token_shape(args[1] if len(args) == 2 and isinstance(args[1], (tuple, list)) else args[1:], args[0].physical, found, batch)
        if shape is not None:
            return Tokens(func(args[0].physical, shape), batch)
    if (
        name in ("cat", "concat", "concatenate", "stack")
        and args
        and isinstance(args[0], (list, tuple))
        and args[0]
        and all(isinstance(value, Tokens) for value in args[0])
        and len(found) == len(args[0])
    ):
        dim = kwargs.get("dim", args[1] if len(args) > 1 else 0)
        ranks = {value.physical.dim() for value in found}
        # Side by side along another dimension; a stack's result has one more
        # dimension, so its dims are counted against that.
        if len(ranks) == 1 and _off_tokens(dim, ranks.pop() + (name == "stack")):
            return Tokens(func([value.physical for value in args[0]], dim=dim), batch)
    if alone and not _inplace(name) and _keeps_tokens(func, args, kwargs):
        # Maybe a view of the rows that leaves the token axis alone
        # (``unsqueeze(-1)``). Whether it is one is read off the result.
        rows = args[0].physical
        out = func(rows, *args[1:], **kwargs)
        if _row_view(out, rows):
            return Tokens(out, batch)
    raise _refused(f"`{name}` on a request's tokens with these arguments")


def _off_tokens(dim: Any, rank: int) -> bool:
    """Whether ``dim`` is an int that does not name the token axis (dim 0) of a ``rank``-dimensional value.

    An int out of range names no axis: the call then raises PyTorch's own
    `IndexError`, the same as on one request's rows, which have the same rank.
    """
    return type(dim) is int and not (-rank <= dim < rank and dim % rank == 0)


def _along(name: str, args: tuple, kwargs: dict, found: list) -> bool:
    """Whether a call of `_ALONG` works along a dimension other than the tokens', with Python values for its other arguments.

    ``cosine_similarity`` takes two operands, each a `Value` or a constant;
    `_flat` lines them up (`_rows`), so the rank both broadcast to is the
    largest `Tokens` rank.
    """
    keyword, position, default = _ALONG[name]
    operands = 2 if name == "cosine_similarity" else 1
    if len(found) != sum(isinstance(value, Value) for value in args[:operands]) or not _plain(args[operands:]) or not _plain(list(kwargs.values())):
        return False
    rank = max(value.physical.dim() for value in found if isinstance(value, Tokens))
    return _off_tokens(kwargs.get(keyword, args[position] if len(args) > position else default), rank)


def _token_shape(shape: Any, rows: torch.Tensor, found: list, batch: Any) -> tuple | None:
    """The flat rows' shape for a reshape or view of one request's tokens to ``shape``, or ``None`` when it does not keep each token a row.

    ``shape`` keeps the token axis when its first entry is the request's own
    number of tokens (``x.shape[0]``) or ``-1``, and the rest hold each row's
    elements exactly. A ``-1`` first with another ``-1``, or with a rest that
    holds more or fewer elements than a row, would fold tokens into rows or
    rows into tokens (``x.reshape(-1, 2 * D)``), so it is not one. A count
    is this step's, unchanged since `Tokens.shape` made it.
    """
    first, rest = shape[0] if shape else None, tuple(shape[1:])
    counted = (
        isinstance(first, Requests)
        and first._counts_version is not None
        and first.batch is batch
        and first.physical._version == first._counts_version
    )
    if not (counted or (type(first) is int and first == -1)) or len(found) != 1 + counted:
        return None
    if not all(type(size) is int and size >= -1 for size in rest) or rest.count(-1) > counted:
        return None
    row, known = math.prod(rows.shape[1:]), math.prod(size for size in rest if size != -1)
    # A row of no elements leaves a ``-1`` with any value, which PyTorch refuses
    # for one request and would take for the flat rows.
    if row == 0 or not (known > 0 and row % known == 0 if -1 in rest else row == known):
        return None
    return (len(rows), *rest)


def _einsum(args: tuple, batch: Any) -> Tokens | None:
    """``torch.einsum`` of a request's tokens as one call on the flat rows, or ``None`` when it is not one row's alone.

    It is when one letter is first in every `Tokens` operand's subscripts and
    in the output's, once each, and no other operand has it: every output row
    is then computed from the same row of each `Tokens`. A `Requests` operand
    is repeated to each request's rows and takes the letter in front. An
    output without ``->`` is PyTorch's: the letters that appear once, sorted.
    """
    equation, operands = args[0], args[1:]
    if not isinstance(equation, str) or "." in equation:
        return None
    inputs, arrow, output = "".join(equation.split()).partition("->")
    inputs = inputs.split(",")
    if not arrow:
        output = "".join(sorted(letter for letter in set("".join(inputs)) if "".join(inputs).count(letter) == 1))
    letters = {subscripts[:1] for subscripts, operand in zip(inputs, operands) if isinstance(operand, Tokens)}
    if len(inputs) != len(operands) or len(letters) != 1:
        return None
    token = letters.pop()
    if not token or output[:1] != token or output.count(token) != 1:
        return None
    lowered = []
    for index, (subscripts, operand) in enumerate(zip(inputs, operands)):
        if isinstance(operand, Tokens) and subscripts.count(token) == 1 and len(subscripts) == operand.physical.dim():
            lowered.append(operand.physical)
        elif isinstance(operand, Requests) and token not in subscripts and len(subscripts) == operand.ndim:
            inputs[index] = token + subscripts
            lowered.append(operand.physical.index_select(0, batch.token_to_req.to(operand.physical.device)))
        elif isinstance(operand, torch.Tensor) and token not in subscripts:
            lowered.append(operand)
        else:
            return None
    return Tokens(torch.einsum(f"{','.join(inputs)}->{output}", *lowered), batch)


def _row_view(out: Any, rows: torch.Tensor) -> bool:
    """Whether ``out`` is a view of ``rows`` whose entry ``i`` lies inside row ``i``, for every ``i``.

    A view computes nothing, so this is a statement about memory: the same
    storage, the same step from one row to the next, and every element of an
    entry within that step of the entry's start.
    """
    if not isinstance(out, torch.Tensor) or out.dim() == 0 or rows.dim() == 0 or out.shape[0] != rows.shape[0]:
        return False
    if out.untyped_storage().data_ptr() != rows.untyped_storage().data_ptr() or not rows.is_contiguous():
        return False
    step = rows.stride(0)
    start = out.storage_offset() - rows.storage_offset()
    reach = sum((size - 1) * stride for size, stride in zip(out.shape[1:], out.stride()[1:]) if size)
    return out.stride(0) == step and min(out.stride()[1:], default=0) >= 0 and 0 <= start and start + reach < step


def _inplace(name: str) -> bool:
    return name.endswith("_") and not name.endswith("__")


def _unsqueeze0(value: Any) -> Any:
    """Add a leading size-1 request axis to every tensor in ``value``."""
    if isinstance(value, torch.Tensor):
        return value.unsqueeze(0)
    if isinstance(value, tuple) and hasattr(value, "_fields"):
        return type(value)(*(_unsqueeze0(item) for item in value))
    if isinstance(value, (list, tuple)):
        return type(value)(_unsqueeze0(item) for item in value)
    if isinstance(value, dict):
        return {key: _unsqueeze0(item) for key, item in value.items()}
    return value


def _each(func: Callable, name: str, args: tuple, kwargs: dict) -> Any:
    """A call on `Requests` values: direct on a singleton group, ``torch.vmap`` over multiple requests."""
    found = _values((args, kwargs))
    batch, target = found[0].batch, found[0]
    slots = iter(range(len(found)))
    args, kwargs = _map((args, kwargs), lambda value: _Slot(next(slots)))

    def run(tensors: list) -> Any:
        # A singleton group needs no functorch tracing; calling `func` on the
        # single request directly avoids per-op `vmap` overhead under high
        # program heterogeneity (G ~ B).
        if len(tensors[0]) == 1:
            single = [tensor[0] for tensor in tensors]
            out = func(*_fill(args, single), **_fill(kwargs, single))
            return None if _inplace(name) else _unsqueeze0(out)
        try:
            return vmap(lambda *given: func(*_fill(args, given), **_fill(kwargs, given)))(*tensors)
        except Exception as error:
            raise _refused(f"`{name}` on per-request values has no batched form ({type(error).__name__}: {str(error)[:120]})") from error

    tensors = [value.physical for value in found]
    if _inplace(name):
        if not isinstance(target, Value) or (target._read is not None and target._write is None):
            raise _refused("An in-place write to a view of a selection of tokens (write the selection itself: `x[-1][:3] += y` as `x[-1, :3] += y`)")
        run(tensors)
        if target._write is not None:
            target._write(tensors[0])
        return target
    out = run(tensors)
    if isinstance(out, torch.Tensor) and any(
        value._read is not None and out.untyped_storage().data_ptr() == tensor.untyped_storage().data_ptr()
        for value, tensor in zip(found, tensors)
    ):  # a view of a selection: read again on each use, as the selection is
        again = Requests(None, batch)
        again._read = lambda: run([value.physical for value in found])
        return again
    return _wrap(out, batch, len(tensors[0]), Requests)


class _Slot:
    """Where the ``index``-th value of a call's arguments goes inside ``torch.vmap``."""

    def __init__(self, index: int) -> None:
        self.index = index

    def __repr__(self) -> str:
        return f"_Slot({self.index})"


def _fill(value: Any, given: tuple) -> Any:
    if isinstance(value, _Slot):
        return given[value.index]
    if isinstance(value, (list, tuple)):
        return type(value)(_fill(item, given) for item in value)
    if isinstance(value, dict):
        return {key: _fill(item, given) for key, item in value.items()}
    return value


def _flat(func: Callable, name: str, args: tuple, kwargs: dict, batch: Any, check: bool) -> Any:
    """A call that treats each row alone, run on the flat rows as it is."""
    found = _values((args, kwargs))
    rank = max(value.physical.dim() for value in found if isinstance(value, Tokens))
    total = len(batch.token_to_req)

    def lower(value: Any) -> Any:
        if isinstance(value, (list, tuple)):
            return type(value)(lower(item) for item in value)
        if isinstance(value, Value) or (check and isinstance(value, torch.Tensor)):
            return _rows(value, rank, batch)
        return value

    lowered = [lower(arg) for arg in args]
    kwargs = {key: lower(value) for key, value in kwargs.items()}
    if _inplace(name):
        if not isinstance(args[0], Tokens):
            raise _refused("Writing a value per token in place into a per-request value")
        func(*lowered, **kwargs)
        return args[0]
    out = func(*lowered, **kwargs)
    if not _aligned(out, total):
        raise _refused(f"`{name}` with these arguments does not give a row for each token")
    return _wrap(out, batch, total, Tokens)


#: `_keeps_tokens`'s answers, by call. Never evicted: keyed by a call of an
#: installed block with its plain arguments and row shape, which a block's
#: straight-line source makes a fixed, small set.
_KEEPS: dict = {}


def _plain(value: Any) -> bool:
    """Whether an argument is a small Python value, one a cache key can hold."""
    if isinstance(value, (tuple, list)):
        return all(_plain(item) for item in value)
    return value is None or isinstance(value, (bool, int, float, str, torch.dtype, torch.device))


def _keeps_tokens(func: Callable, args: tuple, kwargs: dict) -> bool:
    """Whether this call, of these arguments, gives one entry for each row it is given.

    Tried on zeros with one, two and three rows. This says nothing about how
    an entry is computed: the caller pairs it with a reason the call cannot
    compute across rows. For a reduction, that the first dimension survived,
    so it was not reduced over. For a view, `_row_view` on the result. Once
    per distinct call; a call with a tensor among its other arguments is not
    tried.
    """
    rows = args[0].physical
    if not _plain(args[1:]) or not _plain(list(kwargs.values())):
        return False
    key = (func, repr(args[1:]), repr(sorted(kwargs.items())), rows.shape[1:], rows.dtype)
    if key not in _KEEPS:
        def leading(count: int) -> Any:
            try:
                out = func(rows.new_zeros((count, *rows.shape[1:])), *args[1:], **kwargs)
            except Exception:  # the call does not take a tensor of this size: not one entry for each row
                return None
            return (count,) if _aligned(out, count) else None  # a tensor, or a tuple of them (``max`` along a dimension)

        _KEEPS[key] = all(leading(count) == (count,) for count in (1, 2, 3))
    return _KEEPS[key]


def _segment(func: Callable, name: str, args: tuple, kwargs: dict, batch: Any) -> Any:
    """A reduction of `_SEGMENT` over each request's tokens (dim 0, or all dims) as one reduction, or ``None`` when this call is not one.

    ``sum``, ``mean``, ``var`` and ``std`` accumulate each request's rows with
    ``index_add_``; ``var`` subtracts the request's mean before squaring, so
    it does not lose the digits a large mean shares with every row.
    ``amax``/``amin`` and ``max``/``min`` take ``index_reduce_``, which keeps
    a NaN as PyTorch's do; ``max``/``min`` along dim 0 then take each
    request's first position holding that value (or a NaN), PyTorch's
    choice. ``median`` runs on each request's rows in turn, as it would
    alone: its choice among ties is PyTorch's own.
    """
    rows = args[0].physical
    positional, keywords = _SEGMENT[name]
    given = dict(zip(positional, args[1:]))
    if len(args) - 1 > len(positional) or set(given) & set(kwargs) or set(kwargs) - set(positional) - keywords:
        return None
    given.update(kwargs)
    if torch.complex32 in (rows.dtype, given.get("dtype")):  # no float32 form keeps its imaginary part
        return None
    dim, keepdim = given.get("dim"), given.get("keepdim", False)
    if not (dim is None or (type(dim) is int and dim in (0, -rows.dim()))) or type(keepdim) is not bool:
        return None
    lengths = [length for _, length in batch.spans]
    if name == "median":
        parts = [func(part, *args[1:], **kwargs) for part in rows.split(lengths)]
        if isinstance(parts[0], torch.Tensor):
            return Requests(torch.stack(parts), batch)
        return type(parts[0])(Requests(torch.stack(field), batch) for field in zip(*parts))
    # PyTorch takes these ``keepdim`` only with a dim, and ``max``/``min`` an int dim only.
    if name in ("sum", "mean", "max", "min") and "keepdim" in given and "dim" not in given:
        return None
    if name in ("max", "min") and (("dim" in given and dim is None) or rows.dtype is torch.bool):
        return None
    if name in ("max", "min", "amax", "amin"):
        if rows.is_complex():  # PyTorch has no order on complex numbers
            return None
        if dim is None and rows.numel() == 0:
            func(rows, *args[1:], **kwargs)  # raises PyTorch's own error: no element to take
            return None
    if name in ("std", "var"):
        if "unbiased" in given and ("correction" in given or type(given["unbiased"]) is not bool):
            return None
        correction = given.get("correction")
        correction = (1 if given.get("unbiased", True) else 0) if correction is None else correction
        # A bool counts as 0 or 1. A NaN or infinite correction is refused
        # (PyTorch gives inf for a NaN one).
        if type(correction) not in (bool, int, float) or not math.isfinite(correction):
            return None
        correction = float(correction)
    if given.get("dtype") is not None:
        rows = rows.to(given["dtype"])
    dtype = rows.dtype
    if not (dtype.is_floating_point or dtype.is_complex):
        if name in ("mean", "std", "var"):
            func(args[0].physical[:0], *args[1:], **kwargs)  # raises PyTorch's own error for integers or booleans
            return None
        if name == "sum" and given.get("dtype") is None:  # a sum of integers or booleans is an int64, as PyTorch's is
            rows, dtype = rows.long(), torch.int64
    if name in ("std", "var"):
        dtype = rows.real.dtype
    # A half-precision reduction is accumulated in float32 and rounded once.
    if dtype in (torch.float16, torch.bfloat16):
        rows = rows.float()
    each = rows[:1].numel() if dim is None else 1  # elements of one row a request's statistic is over
    counts = torch.tensor(lengths, device=rows.device) * each
    owner = batch.token_to_req.to(rows.device)
    if dim is None:  # over all of a request's elements: each row's own first, then the rows
        rows = rows.reshape(len(rows), -1)
    indices = None
    if name in ("sum", "mean", "std", "var"):
        out = _segment_sum(rows.sum(1) if dim is None else rows, owner, batch.size)
        if name != "sum":
            out = out / _over(counts, out)
        if name in ("std", "var"):
            centered = rows - (out[owner, None] if dim is None else out[owner])
            squares = centered.abs().square()
            out = _segment_sum(squares.sum(1) if dim is None else squares, owner, batch.size)
            # Fewer elements than ``correction`` divide by zero: NaN or inf, as PyTorch gives.
            # The divisor in the statistic's own precision: a fractional correction keeps its float64 digits.
            out = out / _over((counts.to(out.dtype) - correction).clamp(min=0), out)
            if name == "std":
                out = out.sqrt()
    else:
        reduce = name if name in ("amax", "amin") else f"a{name}"
        if rows.dtype is torch.bool:  # ``index_reduce_`` has no bool form; the result is cast back below
            rows = rows.to(torch.uint8)
        if dim is None:
            rows = getattr(rows, reduce)(1)
        out = rows.new_zeros((batch.size, *rows.shape[1:])).index_reduce_(0, owner, rows, reduce, include_self=False)
        if name in ("max", "min") and dim is not None:
            held = out[owner]
            hit = (rows == held) | (rows.isnan() & held.isnan())
            starts = torch.tensor([start for start, _ in batch.spans], device=rows.device)
            position = torch.arange(len(rows), device=rows.device) - starts[owner]
            indices = torch.zeros_like(out, dtype=torch.int64)
            indices.index_reduce_(0, owner, torch.where(hit, _over(position, rows), len(rows)), "amin", include_self=False)
    out = out.to(dtype)
    if keepdim:
        shape = (batch.size, *[1] * args[0].physical.dim()) if dim is None else (batch.size, 1, *out.shape[1:])
        out = out.reshape(shape)
        indices = None if indices is None else indices.reshape(shape)
    if indices is not None:
        return getattr(torch.return_types, name)((Requests(out, batch), Requests(indices, batch)))
    return Requests(out, batch)


def _segment_sum(rows: torch.Tensor, owner: torch.Tensor, size: int) -> torch.Tensor:
    """Each request's sum of its rows: ``[size, *rows.shape[1:]]``."""
    return rows.new_zeros((size, *rows.shape[1:])).index_add_(0, owner, rows)


def split(value: Any, batch: Any) -> list:
    """``value`` as one value per request.

    A `Requests` gives each request its entry, a `Tokens` its rows, a
    `Handles` its record; a list, tuple or dict gives each request the same
    container of its items' parts. Anything else is the same for all.
    """
    if isinstance(value, Handles):
        return value.records()
    if isinstance(value, Requests):
        return list(value.physical.unbind(0))
    if isinstance(value, Tokens):
        return list(value.physical.split([length for _, length in batch.spans]))
    if isinstance(value, (list, tuple)):
        items = [split(item, batch) for item in list.__iter__(value)] if isinstance(value, list) else [split(item, batch) for item in value]
        if hasattr(value, "_fields"):  # a named tuple takes its fields as arguments
            return [type(value)(*(parts[index] for parts in items)) for index in range(batch.size)]
        return [type(value)(parts[index] for parts in items) if isinstance(value, tuple) else [parts[index] for parts in items] for index in range(batch.size)]
    if isinstance(value, dict):
        items = {key: split(item, batch) for key, item in value.items()}
        return [{key: parts[index] for key, parts in items.items()} for index in range(batch.size)]
    return [value] * batch.size


class Handles(Value):
    """Where each request's rows of one export are (see ``store``): one write for the group, one record per request."""

    def __init__(self, handle: dict | None, starts: list, lengths: list, batch: Any) -> None:
        super().__init__(None, batch)
        self.handle, self.starts, self.lengths = handle, starts, lengths

    def records(self) -> list:
        """Each request's record of its own rows of the write, in the group's order."""
        handle = self.handle
        if handle is None:  # a tensor-parallel rank that does not write
            return [None] * len(self.starts)
        if "file" not in handle:  # a pipeline stage's handle names the write by key
            return [{**handle, "rows": [start, length]} for start, length in zip(self.starts, self.lengths)]
        shape = handle["shape"]
        row = math.prod(shape[1:]) * torch.empty(0, dtype=getattr(torch, handle["dtype"].removeprefix("torch."))).element_size()
        return [
            {**handle, "offset": handle["offset"] + start * row, "shape": [length, *shape[1:]]}
            for start, length in zip(self.starts, self.lengths)
        ]


class EverySteps(Iterations):
    """``tracer.iter`` in a vectorized edit: ``tracer.all()`` only.

    A worker runs one step for requests at different steps of their own, so
    the loop gives the step number as a value per request, lets the body run
    once, and parks until the step closes the worker: neither the body nor
    the code after the loop runs again. Before it parks it checks that the
    body kept nothing for the next step (see `_stateless`).
    """

    def __getitem__(self, key: Any) -> Iterations:
        if not (isinstance(key, slice) and key == slice(None)):
            raise _refused("A range of steps (`tracer.iter[a:b]`; the step number is a value per request: use it in torch.where)")
        return self

    def __iter__(self) -> Iterator[Any]:
        mediator = getcurrent().mediator()
        if mediator.reads:
            raise _refused("Reading a module's value above the step loop (it would be read again every step, where one request reads it once)")
        scope = mediator.lcls
        for name, value in list(scope.items()):
            if type(value) is list and id(value) in mediator.saves:
                scope[name] = items = _StepItems(value)
                mediator.saves.add(id(items))
        before = {name: (value, _snapshot(value), _version(value)) for name, value in scope.items()}
        mediator.iteration = 0  # this worker's first visit of each location is this step's
        scope.bound, scope.read_first = set(), set()
        yield Requests(torch.tensor(mediator.steps, device=mediator.batch.token_to_req.device), mediator.batch)
        bound = scope.bound
        carried, scope.bound = scope.read_first & bound, None
        mediator.looped = True
        _stateless(mediator, before, carried, bound)
        mediator.flush()  # an edit made by the body's last statement still goes back
        getcurrent().parent.switch(_STEP_OVER)

    def __enter__(self) -> Any:
        raise _refused("The `with tracer.all():` form of the step loop (write `for step in tracer.all():`)")


class BlockTracer:
    """The tracer a vectorized block holds: the step loop, and nothing else.

    A tracer's other methods (``cache``, ``batch``, ``stop``, ``barrier``,
    ``invoke``, ``result``, and any added later) act on the worker, which here
    is every request's at once. They are refused by not being here.
    """

    iter = property(lambda self: EverySteps())

    def __repr__(self) -> str:
        return "BlockTracer()"

    def all(self) -> EverySteps:
        return EverySteps()

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__"):
            raise AttributeError(name)
        raise _refused(f"`tracer.{name}` (a vectorized edit's tracer gives the step loop only: `for step in tracer.all():`)")


class _StepItems(list):
    """A saved list in a looping vectorized edit: each request collects its items step by step, and the block holds this step's only, to append to."""

    def _refuse(self, *args: Any, **kwargs: Any) -> Any:
        raise _refused("Reading a saved list back inside the block (it holds only this step's items; each request collects its own)")

    __iter__ = __getitem__ = __len__ = __contains__ = __reversed__ = pop = index = count = sort = reverse = _refuse
    # Each of these would hand the block, or another list, this step's items.
    __setitem__ = __delitem__ = clear = insert = remove = copy = __add__ = __mul__ = __rmul__ = __imul__ = _refuse


def _snapshot(value: Any) -> Any:
    """Identity snapshot of a container or user object's contents; ``None`` for anything else."""
    if type(value) is list:
        return tuple(id(item) for item in value)
    if isinstance(value, dict):
        return tuple((key, id(item)) for key, item in value.items())
    if isinstance(value, set):
        return frozenset(id(item) for item in value)
    if (
        hasattr(value, "__dict__")
        and not isinstance(
            value,
            (
                type,
                types.ModuleType,
                torch.nn.Module,
                torch.Tensor,
                BlockTracer,
                _StepItems,
                Value,
                Envoy,
                Interleaver,
                Mediator,
            ),
        )
        and not callable(value)
    ):
        return tuple((key, id(item)) for key, item in vars(value).items())
    return None


def _version(value: Any) -> int | None:
    """A plain tensor's count of in-place writes; ``None`` for anything else, and for a tensor that keeps none."""
    try:
        return value._version if isinstance(value, torch.Tensor) else None
    except RuntimeError:
        return None


def _stateless(mediator: Any, before: dict, carried: set, bound: set) -> None:
    """Refuse a loop body that left Python state for the next step, which the next step's worker starts without.

    That is a name ``carried``: the body read it before binding it, then
    bound it (a counter, a running total, a tensor moved to the device once),
    so a request's next step would read this step's value. A name the body
    binds before reading it (the loop variable, a caller's local the body
    rebinds) carries nothing. Also a ``global`` write from a nested function
    (which bypasses ``_Scope.__setitem__``), a container or user object made
    outside the loop and mutated in it, and a tensor made outside the block
    and written in place. A saved list is none of these: each request collects
    its own.
    """
    for name in sorted(carried):
        if not isinstance(mediator.lcls.get(name), _StepItems):
            raise _refused(f"Keeping `{name}` from one step to the next (the block runs afresh each step; compute it in the loop body, or collect it in a saved list)")
    for name, (old, snapshot, version) in before.items():
        new = mediator.lcls.get(name)
        if isinstance(new, _StepItems):  # collected per request
            continue
        if new is not old:
            if name not in bound:
                raise _refused(f"Keeping `{name}` from one step to the next (the block runs afresh each step; compute it in the loop body, or collect it in a saved list)")
            continue
        if snapshot is not None and snapshot != _snapshot(new):
            raise _refused(f"Keeping `{name}` from one step to the next (the block runs afresh each step; compute it in the loop body, or collect it in a saved list)")
        if version is not None and _version(new) != version:
            raise _refused(f"Writing in place to `{name}`, a tensor made outside the block")
    for name in sorted(set(mediator.lcls) - set(before) - bound):
        if not isinstance(mediator.lcls.get(name), _StepItems):
            raise _refused(f"Keeping `{name}` from one step to the next (the block runs afresh each step; compute it in the loop body, or collect it in a saved list)")


class _Scope(Scope):
    """A vectorized block's scope, which notes inside the step loop's body which names the body reads before binding them.

    Every name the block reads or binds passes through here (``exec`` takes a
    scope as the block's locals and globals), so `_stateless` gets the names
    a step carries to the next one from what the body did, wherever the name
    was first bound: above the loop, or in the caller's frame.

    Attributes:
        bound: The names the body has bound so far, or ``None`` outside the body.
        read_first: The names the body read while not in ``bound``.
    """

    def __init__(self, own: dict, shared: dict, glbls: dict) -> None:
        super().__init__(own, shared, glbls)
        self.bound: set[str] | None = None
        self.read_first: set[str] = set()

    def __getitem__(self, key: str) -> Any:
        if self.bound is not None and key not in self.bound:
            self.read_first.add(key)
        return super().__getitem__(key)

    def __setitem__(self, key: str, value: Any) -> None:
        super().__setitem__(key, value)
        if self.bound is not None:
            self.bound.add(key)


#: What a looping worker parks on once its body has run for the step: nothing
#: the model produces, so it waits until the step closes it (`Requests.close`).
_STEP_OVER = Pending(Event.BARRIER, None)


#: What a vectorized block may ask of the model: read a module's value, replace
#: it, skip the module, call a module. Anything else is refused (`VectorMediator._lower`).
_REQUESTS = frozenset({Event.VALUE, Event.SWAP, Event.SKIP, Event.CALL})


class VectorMediator(GroupMediator):
    """The one worker of a vectorized edit for one step (see the module docstring).

    It hands the block `Tokens` and `Requests` where a batched edit's block
    gets the group's tensors, and takes them back out of what the block sends
    the model: a replacement, and the inputs of a module call.

    Attributes:
        steps: The step of its own generation each request is at.
        looped: Whether the block looped over the steps (``tracer.all()``).
            One that did runs every step of a request; one that did not runs
            its first only, as the same block does on one request.
        reads: How many values the model has served it.
    """

    intercepts_calls: bool = True

    def __init__(self, *args: Any, steps: list, **kwargs: Any) -> None:
        self.looped = False
        self.steps = steps
        self.reads = 0
        self._returning: Callable | None = None
        super().__init__(*args, **kwargs)
        self.lcls = _Scope(self.lcls, self.lcls.shared, self.lcls.glbls)
        # The block's tracer acts on its worker, which here is every request's
        # at once: it is handed one that has the step loop only.
        for name, value in self.lcls.items():
            if isinstance(value, Tracer):
                self.lcls[name] = BlockTracer()

    @property
    def iteration(self) -> int | None:
        return self._iteration

    @iteration.setter
    def iteration(self, value: int | None) -> None:
        # The base worker and `EverySteps` set "this step's first visit" (0)
        # and "any visit" (None). A later step is what an ordinary step loop
        # sets (`model.all()`, `with tracer.iter[...]:`), which would run the
        # body for steps this worker does not live to see.
        if value not in (0, None):
            raise _refused("A step loop other than `for step in tracer.all():`")
        self._iteration = value

    def switch(self, *args: Any) -> Any:
        if args and self._returning is not None:  # a module call's result
            args, self._returning = (self._returning(args[0]),), None
        elif args and self.pending is not None and self.pending.event is Event.VALUE:
            self.reads += 1
            try:
                args = (self._lift(args[0]),)
            except NotVectorizable as error:
                return self.throw(error)
        return self._lower(super().switch(*args))

    def throw(self, error: BaseException) -> Any:
        self._returning = None
        return self._lower(super().throw(error))

    def _lift(self, value: Any) -> Any:
        """A value the model served this worker, as the block holds it.

        Every tensor in it has a row for each of the group's tokens (or, of
        the step's sampled rows, one for each request). One that does not
        (a tensor with a batch dimension in front, a module's scalar) has no
        per-request form the block could hold, and handing it over whole would
        let the block compute across requests.
        """
        sampled = _sampled(self, None if self.pending is None else self.pending.provider)
        rows = self.batch.size if sampled else len(self.batch.token_to_req)
        for tensor in _tensors(value):
            if tensor.dim() == 0 or tensor.shape[0] != rows:
                what = "request" if sampled else "token"
                raise _refused(f"Reading a module value of shape {tuple(tensor.shape)}, which does not have one row per {what}")
        if sampled:
            # A request's own worker gets its sampled row as ``[1, ...]`` (its
            # batch group is ``[row, 1]``), so each request's entry keeps that
            # leading 1, as a view: ``logits[-1:]`` and in-place writes then
            # behave as they do there.
            return _map(
                _wrap(value, self.batch, rows, Requests),
                lambda item: Requests(item.physical.unsqueeze(1), self.batch),
            )
        return _wrap(value, self.batch, rows, Tokens)

    def _lower(self, pending: Any) -> Any:
        """What the block parked on, with the values in it as the model takes them.

        The one place a block's request reaches the model. A request of a kind
        not listed in `_REQUESTS` is refused, whatever asked for it.
        """
        if not isinstance(pending, Pending) or pending is _STEP_OVER:
            return pending
        if pending.event not in _REQUESTS:
            return self.throw(_refused(f"A {pending.event.value.lower()} request"))
        if self.caches:
            return self.throw(_refused("tracer.cache() (it keeps whole module values, which here are every request's as one)"))
        if not _values(pending.value):
            return pending
        try:
            if pending.event is Event.CALL:
                return pending._replace(value=self._call(pending.value))
            sampled = _sampled(self, pending.provider)
            return pending._replace(value=_map(pending.value, lambda item: self._whole(item, sampled=sampled)))
        except Exception as error:
            return self.throw(error)

    @staticmethod
    def _whole(value: Value, *, sampled: bool = False) -> torch.Tensor:
        """``value`` as the tensor a replacement of a module's value hands the model."""
        if sampled:
            if not isinstance(value, Requests) or value.ndim == 0 or value.shape[0] != 1:
                raise _refused("Replacing a sampled value with anything but one row per request (shape `[1, ...]`)")
            return value.physical.squeeze(1)
        if not isinstance(value, Tokens):
            raise _refused("Replacing a module's value with a value that has one entry per request (it takes one per token)")
        return value.physical

    def _call(self, call: Call) -> Call:
        """A module call on the block's values as one call on tensors; `switch` lifts what it returns.

        Token-wise modules only: each output row is computed from the matching
        input row, so every request's rows go in one call. A `Requests` of
        several rows per request is flattened to rows for it.
        """
        found, batch = _values((call.args, call.kwargs)), self.batch
        coalescer = self.interleaver.coalescer
        if coalescer is not None:
            allowed = coalescer.shares(call) and not coalescer.spans(call)
        else:
            allowed = call.envoy._module in self.interleaver.tokenwise or _tokenwise()(call)
        if not allowed:
            raise _refused(f"A call of {call.envoy.path}, which is not declared token-wise")
        if all(isinstance(value, Tokens) for value in found):
            self._returning = lambda out: _wrap(out, batch, len(batch.token_to_req), Tokens)
            return Call(call.envoy, *_map((call.args, call.kwargs), lambda value: value.physical))
        if any(isinstance(value, Tokens) for value in found) or len({value.physical.shape[1:2] for value in found}) != 1:
            raise _refused("A module call whose inputs are not all per token, or all per request with the same number of rows")
        if found[0].ndim < 2:  # one row per request already
            self._returning = lambda out: _wrap(out, batch, batch.size, Requests)
            return Call(call.envoy, *_map((call.args, call.kwargs), lambda value: value.physical))
        each = found[0].physical.shape[1]
        self._returning = lambda out: _map(
            _wrap(out, batch, batch.size * each, Requests),
            lambda value: Requests(value.physical.unflatten(0, (batch.size, each)), batch),
        )
        return Call(call.envoy, *_map((call.args, call.kwargs), lambda value: value.physical.flatten(0, 1)))


def exported(value: Value, write: Callable[..., dict | None], tags: dict) -> Handles:
    """The store's ``export``/``write`` of a vectorized edit's value: one write of every request's rows, a record for each.

    The one place a value leaves a block for the store, whichever way the
    store writes (with the engine's coalescer or on its own).
    """
    batch = value.batch
    if isinstance(value, Tokens):
        starts, lengths, rows = [start for start, _ in batch.spans], [length for _, length in batch.spans], value.physical
    elif isinstance(value, Requests) and value.ndim:
        each = value.shape[0]
        starts, lengths, rows = [member * each for member in range(batch.size)], [each] * batch.size, value.physical.flatten(0, 1)
    else:
        raise _refused("Exporting a value with no rows (export a tensor of at least one dimension per request)")
    # Whose rows are whose, for the store to settle each request's own (`store.put`).
    mediator = Mediator.current("export")
    mediator.export_rows = (starts, lengths)
    try:
        return Handles(write(rows, **tags), starts, lengths, batch)
    finally:
        mediator.export_rows = None
