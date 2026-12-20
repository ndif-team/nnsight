"""Which edit blocks run vectorized: decided from the block's source, before it runs.

A block is accepted only when every statement and expression in it is one of a
fixed list, so that one run of it on any input makes the same calls in the same
order. Anything else runs once per request.

The accepted block:

* At most one step loop, written ``for <name> in <tracer>.all():`` at the top
  of the block, with nothing after it, no module read before it, and its loop
  name never read (a request's step number differs across a group).
* Statements: ``name = expr``, ``a, b = expr``, a write into a module's value
  (``out[...] = expr``, ``out[...] op= expr``, ``envoy.output = expr``), a call
  on its own line, ``del name``, ``pass``, and ``if``/``for`` as below.
* ``if`` and conditional expressions whose test is fixed for the whole edit:
  either it reads only names from outside the block (its branch is chosen here,
  and only that branch is checked), or it is ``x is None``/``x is not None``, or
  it reads only loop names of fixed loops and lengths of local lists.
* ``for`` over a fixed iterable (outside names, ``range``, ``enumerate``,
  ``zip``, ``len`` of a local list), not over a module's value.
* Inside the step loop, a name bound above it is read only as
  ``saved.append(...)`` on a list made with ``nnsight.save([])``.
* Calls: a method of ``torch.Tensor`` (an in-place one only on a module's
  value), a ``torch`` function, a module of the model or one attached to it,
  ``nnsight.save``, ``.save()``, ``.append`` on a local list, ``.export`` with
  a ``lambda``, and ``range``/``len``/``enumerate``/``zip``/``list()``.
* Operators of `vectorized._OPERATORS`, comparisons other than ``in``.

Whether each torch call accepts its arguments (which dims a reduction takes, a
reshape's form) depends on shapes and is decided by the vectorized values
themselves during the install check. The rules above fix the block's path, so
that run makes every call any later run makes.
"""

from __future__ import annotations

import ast
import builtins
import linecache
import types
from typing import Any

import torch

from ...intervention.envoy import Envoy
from .vectorized import _OPERATORS

#: Attributes of an envoy that read a module's value.
_READS = frozenset({"output", "input", "inputs", "logits", "samples"})

#: `ast` operator class name -> the dunder stem `_OPERATORS` uses.
_BINARY = {
    "Add": "add", "Sub": "sub", "Mult": "mul", "Div": "truediv", "FloorDiv": "floordiv",
    "Mod": "mod", "Pow": "pow", "MatMult": "matmul", "BitAnd": "and", "BitOr": "or",
    "BitXor": "xor", "LShift": "lshift", "RShift": "rshift",
}
_UNARY = {"USub": "neg", "UAdd": "pos", "Invert": "invert"}
_COMPARE = {"Gt": "gt", "Lt": "lt", "GtE": "ge", "LtE": "le", "Eq": "eq", "NotEq": "ne"}

#: Tensor methods whose result shares the storage it is called on, so a write into it is a write into that value.
_VIEWS = frozenset({"view", "reshape", "unflatten", "flatten", "transpose", "permute", "unsqueeze", "squeeze", "narrow"})

#: Builtins a block may call, all on values fixed for the edit.
_BUILTINS = frozenset({"range", "len", "enumerate", "zip", "list"})


class Outside(Exception):
    """The first construct of a block outside the accepted form, with its line."""

    def __init__(self, node: ast.AST, reason: str) -> None:
        super().__init__(reason)
        self.lineno = getattr(node, "lineno", None)
        self.reason = reason


def outside_form(node: ast.With | ast.AsyncWith, frame: types.FrameType) -> dict | None:
    """``None`` for a block in the form, else the refusal, shaped as a worker error (``message``, ``traceback``)."""
    try:
        _Check(node, frame).block(node.body)
    except Outside as refusal:
        filename = frame.f_code.co_filename
        line = linecache.getline(filename, refusal.lineno).strip() if refusal.lineno else ""
        return {
            "type_name": "NotVectorizable",
            "message": f"{refusal.reason}; a vectorized edit does not accept it",
            "traceback": f'  File "{filename}", line {refusal.lineno}\n    {line}\n',
        }
    return None


class _Check:
    def __init__(self, node: ast.With | ast.AsyncWith, frame: types.FrameType) -> None:
        names = node.items[0].optional_vars
        self.tracer = names.elts[0].id if isinstance(names, ast.Tuple) and isinstance(names.elts[0], ast.Name) else None
        assigned = {
            target.id
            for sub in ast.walk(node)
            for target in ast.walk(sub)
            if isinstance(target, ast.Name) and isinstance(target.ctx, (ast.Store, ast.Del))
        }
        self.outer = {**vars(builtins), **frame.f_globals, **frame.f_locals}
        for name in assigned:
            self.outer.pop(name, None)
        self.outer.pop(self.tracer, None)
        self.kinds: dict[str, str] = {}  # local name -> "module" | "list" | "saved" | "fixed" | "value"
        self.above: set[str] = set()     # names bound above the step loop, inside it
        self.step: str | None = None     # the step loop's name, inside it
        self.looped = False

    # -- statements ---------------------------------------------------------------------------
    def block(self, body: list[ast.stmt], top: bool = True) -> None:
        for index, statement in enumerate(body):
            if top and self._is_step_loop(statement):
                if self.looped:
                    raise Outside(statement, "A second step loop")
                if index != len(body) - 1:
                    raise Outside(body[index + 1], "Code after the step loop")
                for earlier in body[:index]:
                    if any(isinstance(n, ast.Attribute) and n.attr in _READS for n in ast.walk(earlier)):
                        raise Outside(earlier, "Reading a module's value above the step loop")
                self.looped = True
                self.above, self.step = set(self.kinds), statement.target.id
                self.block(statement.body, top=False)
                continue
            self.statement(statement)

    def _is_step_loop(self, s: ast.stmt) -> bool:
        if not isinstance(s, ast.For):
            return False
        it = s.iter
        if not (
            isinstance(it, ast.Call) and not it.args and not it.keywords
            and isinstance(it.func, ast.Attribute) and it.func.attr == "all"
            and isinstance(it.func.value, ast.Name) and it.func.value.id == self.tracer
        ):
            return False
        if not isinstance(s.target, ast.Name) or s.orelse:
            raise Outside(s, "A step loop other than `for step in tracer.all():`")
        return True

    def statement(self, s: ast.stmt) -> None:
        if isinstance(s, ast.Assign):
            self.expr(s.value)
            for target in s.targets:
                self.bind(target, s.value)
        elif isinstance(s, ast.AugAssign):
            stem = _BINARY.get(type(s.op).__name__)
            if isinstance(s.target, ast.Name):
                # Python runs `x op= y` in place only when the in-place operator exists; else it rebinds `x`.
                if not (self.kinds.get(s.target.id) == "module" and f"__i{stem}__" in _OPERATORS):
                    raise Outside(s, "An augmented assignment to a name that is not run in place on a module's value (write `x[...] op= ...`)")
                self.name(s.target)
            elif isinstance(s.target, ast.Subscript):
                self._operator(s, stem)
                self.write(s.target)
            else:
                raise Outside(s, "An augmented assignment to an attribute")
            self.expr(s.value)
        elif isinstance(s, ast.Expr):
            if isinstance(s.value, ast.Constant):
                return
            if not isinstance(s.value, ast.Call):
                raise Outside(s, "An expression statement that is not a call")
            self.expr(s.value)
        elif isinstance(s, ast.If):
            chosen = self.decided(s.test)
            if chosen is None:
                self.block(s.body, top=False)
                self.block(s.orelse, top=False)
            else:
                self.block(s.body if chosen else s.orelse, top=False)
        elif isinstance(s, ast.For):
            if s.orelse:
                raise Outside(s, "A `for ... else`")
            if isinstance(s.iter, ast.Call) and isinstance(s.iter.func, ast.Attribute) and isinstance(s.iter.func.value, ast.Name) and s.iter.func.value.id == self.tracer:
                raise Outside(s, "A step loop inside another statement")
            self.fixed(s.iter, "A `for` over a value that is not fixed for the edit")
            for name in ast.walk(s.target):
                if isinstance(name, ast.Name):
                    self.kinds[name.id] = "fixed"
                elif not isinstance(name, (ast.Tuple, ast.List, ast.Store)):
                    raise Outside(s, "A `for` target other than names")
            self.block(s.body, top=False)
        elif isinstance(s, ast.Delete):
            for target in s.targets:
                if not isinstance(target, ast.Name):
                    raise Outside(s, "`del` of something other than a name")
        elif isinstance(s, ast.Pass):
            pass
        else:
            raise Outside(s, f"A `{type(s).__name__}` statement")

    def bind(self, target: ast.expr, value: ast.expr) -> None:
        if isinstance(target, ast.Name):
            self.kinds[target.id] = self.kind(value)
            self.above.discard(target.id)
        elif isinstance(target, (ast.Tuple, ast.List)):
            for element in target.elts:
                if not isinstance(element, ast.Name):
                    raise Outside(target, "Unpacking into something other than names")
                self.kinds[element.id] = "value"
                self.above.discard(element.id)
        elif isinstance(target, ast.Subscript):
            self.write(target)
        elif isinstance(target, ast.Attribute):
            if target.attr not in ("output", "input"):
                raise Outside(target, f"Setting the attribute `{target.attr}`")
            self.expr(target.value)
        else:
            raise Outside(target, "An assignment target other than a name, a module's value or part of it")

    def write(self, target: ast.Subscript) -> None:
        """A write into part of a value: allowed into a module's value only."""
        if not self.of_module(target):
            raise Outside(target, "Writing into a value that is not a module's (a tensor or object made outside the block, or a local one)")
        self.expr(target)

    def kind(self, value: ast.expr) -> str:
        if self.of_module(value):
            return "module"
        if isinstance(value, ast.List) and not value.elts or self._call_named(value, "list") and not value.args:
            return "list"
        if isinstance(value, ast.Call) and self._resolve(value.func) is _nnsight_save() and value.args and self.kind(value.args[0]) == "list":
            return "saved"
        if isinstance(value, ast.Constant):
            return "fixed"
        return "value"

    def of_module(self, e: ast.expr) -> bool:
        """Whether ``e`` is a module's value or part or view of one (``out``, ``out[0][-1:]``, ``model.x.output[0]``, ``h.view(...)``)."""
        while True:
            if isinstance(e, ast.Subscript):
                e = e.value
            elif isinstance(e, ast.Call) and isinstance(e.func, ast.Attribute) and e.func.attr in _VIEWS:
                e = e.func.value
            else:
                break
        if isinstance(e, ast.Attribute) and e.attr in _READS:
            return True
        return isinstance(e, ast.Name) and self.kinds.get(e.id) == "module"

    # -- tests and fixed values ------------------------------------------------------------------
    def decided(self, test: ast.expr) -> bool | None:
        """The branch a test picks when it reads only outside names, else ``None`` after checking it is fixed."""
        names = {n.id for n in ast.walk(test) if isinstance(n, ast.Name)}
        calls = [n for n in ast.walk(test) if isinstance(n, ast.Call)]
        if names <= set(self.outer) and not calls:
            try:
                return bool(eval(compile(ast.Expression(test), "<test>", "eval"), {"__builtins__": {}}, self.outer))
            except Exception:
                pass
        self.fixed(test, "A branch on a value that is not fixed for the edit (a request's value: write torch.where(condition, a, b))")
        return None

    def fixed(self, e: ast.expr, reason: str) -> None:
        """Refuse ``e`` unless its value is the same for every request and step."""
        if isinstance(e, ast.Constant):
            return
        if isinstance(e, ast.Name):
            self._not_carried(e)
            if e.id in self.outer or self.kinds.get(e.id) == "fixed":
                return
            raise Outside(e, reason)
        if isinstance(e, ast.Compare) and len(e.ops) == 1 and isinstance(e.ops[0], (ast.Is, ast.IsNot)) and isinstance(e.comparators[0], ast.Constant) and e.comparators[0].value is None:
            if isinstance(e.left, ast.Name):
                self._not_carried(e.left)
                return
        if isinstance(e, ast.Call) and isinstance(e.func, ast.Name) and e.func.id == "len" and len(e.args) == 1 and isinstance(e.args[0], ast.Name) and self.kinds.get(e.args[0].id) == "list":
            return
        if isinstance(e, ast.Call) and isinstance(e.func, ast.Name) and e.func.id in _BUILTINS and e.func.id in self.outer and not e.keywords:
            for arg in e.args:
                self.fixed(arg, reason)
            return
        if isinstance(e, (ast.BoolOp, ast.UnaryOp, ast.BinOp, ast.Compare, ast.Attribute, ast.Subscript, ast.Tuple, ast.List)):
            for child in ast.iter_child_nodes(e):
                if isinstance(child, ast.expr):
                    self.fixed(child, reason)
            return
        if isinstance(e, (ast.boolop, ast.unaryop, ast.operator, ast.cmpop, ast.expr_context)):
            return
        raise Outside(e, reason)

    # -- expressions ---------------------------------------------------------------------------
    def expr(self, e: ast.expr) -> None:
        if isinstance(e, ast.Constant):
            return
        if isinstance(e, ast.Name):
            self.name(e)
        elif isinstance(e, ast.Attribute):
            self.expr(e.value)
        elif isinstance(e, ast.Subscript):
            self.expr(e.value)
            self.expr(e.slice)
        elif isinstance(e, ast.Slice):
            for part in (e.lower, e.upper, e.step):
                if part is not None:
                    self.expr(part)
        elif isinstance(e, (ast.Tuple, ast.List)):
            for element in e.elts:
                if isinstance(element, ast.Starred):
                    raise Outside(e, "Unpacking with `*`")
                self.expr(element)
        elif isinstance(e, ast.BinOp):
            self._operator(e, _BINARY.get(type(e.op).__name__))
            self.expr(e.left)
            self.expr(e.right)
        elif isinstance(e, ast.UnaryOp):
            if isinstance(e.op, ast.Not):
                self.fixed(e.operand, "`not` on a value that is not fixed for the edit")
                return
            self._operator(e, _UNARY.get(type(e.op).__name__))
            self.expr(e.operand)
        elif isinstance(e, ast.Compare):
            if len(e.ops) != 1:
                raise Outside(e, "A chained comparison")
            op = e.ops[0]
            if isinstance(op, (ast.Is, ast.IsNot)):
                self.fixed(e, "`is` on a value that is not fixed for the edit")
                return
            self._operator(e, _COMPARE.get(type(op).__name__))
            self.expr(e.left)
            self.expr(e.comparators[0])
        elif isinstance(e, ast.IfExp):
            chosen = self.decided(e.test)
            if chosen is None:
                self.expr(e.body)
                self.expr(e.orelse)
            else:
                self.expr(e.body if chosen else e.orelse)
        elif isinstance(e, ast.BoolOp):
            self.fixed(e, "`and`/`or` on a value that is not fixed for the edit")
        elif isinstance(e, ast.Call):
            self.call(e)
        elif isinstance(e, ast.Dict):
            for key, value in zip(e.keys, e.values):
                if not isinstance(key, ast.Constant):
                    raise Outside(e, "A dict with a key that is not a constant")
                self.expr(value)
        elif isinstance(e, ast.ListComp):
            saved = dict(self.kinds)
            try:
                for generator in e.generators:  # a `for` over a fixed iterable, as a statement is
                    if generator.is_async:
                        raise Outside(e, "An async comprehension")
                    self.fixed(generator.iter, "A comprehension over a value that is not fixed for the edit")
                    for name in ast.walk(generator.target):
                        if isinstance(name, ast.Name):
                            self.kinds[name.id] = "fixed"
                    for test in generator.ifs:
                        self.fixed(test, "A comprehension filter on a value that is not fixed for the edit")
                self.expr(e.elt)
            finally:
                self.kinds = saved
        else:
            raise Outside(e, f"A `{type(e).__name__}` expression")

    def _operator(self, e: ast.AST, stem: str | None) -> None:
        if stem is None or f"__{stem}__" not in _OPERATORS:
            raise Outside(e, "An operator the vectorized values do not take")

    def name(self, e: ast.Name) -> None:
        if e.id == self.tracer:
            raise Outside(e, "Using the tracer other than as `for step in tracer.all():`")
        if e.id == self.step:
            raise Outside(e, "Reading the step number (it differs across the requests of one step)")
        self._not_carried(e)
        if e.id in self.kinds or e.id in self.outer:
            return
        raise Outside(e, f"Reading `{e.id}` before binding it")

    def _not_carried(self, e: ast.Name) -> None:
        """Refuse a name bound above the step loop and not yet rebound in it: each step starts from the top."""
        if self.step is not None and e.id in self.above:
            raise Outside(e, f"Using `{e.id}`, bound above the step loop, inside it (only `saved.append(...)` on a list made with nnsight.save([]) is)")

    def call(self, e: ast.Call) -> None:
        for keyword in e.keywords:
            if keyword.arg is None:
                raise Outside(e, "Unpacking keyword arguments with `**`")
        args = list(e.args) + [keyword.value for keyword in e.keywords]
        if any(isinstance(arg, ast.Starred) for arg in args):
            raise Outside(e, "Unpacking arguments with `*`")
        func = e.func
        resolved = self._resolve(func)
        if resolved is not None:
            self._callable(e, resolved)
        elif isinstance(func, ast.Attribute):
            method, receiver = func.attr, func.value
            if method == "append":
                if not (isinstance(receiver, ast.Name) and self.kinds.get(receiver.id) in ("list", "saved")):
                    raise Outside(e, "`.append` on something other than a local list")
                if receiver.id in self.above and self.kinds[receiver.id] != "saved":
                    self.name(receiver)  # refused: a plain list kept from one step to the next
                for arg in args:
                    self.expr(arg)
                return
            if method == "export":
                self.expr(receiver)
                for arg in args:
                    if isinstance(arg, ast.Lambda):
                        self._lambda(arg)
                    else:
                        self.expr(arg)
                return
            if method != "save" and not hasattr(torch.Tensor, method):
                raise Outside(e, f"Calling `.{method}`, which is not a tensor method")
            owner = self._resolve(receiver)
            if owner is not None and not isinstance(owner, torch.Tensor):
                raise Outside(e, f"Calling `.{method}` of `{ast.unparse(receiver)}`, which is not a tensor")
            if method.endswith("_") and not method.endswith("__") and not self.of_module(receiver):
                raise Outside(e, f"The in-place `.{method}` on a value that is not a module's")
            self.expr(receiver)
        else:
            raise Outside(e, "A call of something other than a name or a method")
        for arg in args:
            self.expr(arg)

    def _callable(self, e: ast.Call, value: Any) -> None:
        if value is _nnsight_save():
            return
        if isinstance(value, (Envoy, torch.nn.Module)):
            return
        if isinstance(value, types.BuiltinFunctionType) and getattr(value, "__name__", None) in _BUILTINS and getattr(builtins, value.__name__, None) is value:
            return
        if value is list:
            return
        module = getattr(value, "__module__", None) or ""
        if callable(value) and (module == "torch" or module.startswith(("torch.", "torch._C"))) and not isinstance(value, type):
            return
        raise Outside(e, f"Calling `{ast.unparse(e.func)}`, which is not a torch function or a module")

    def _lambda(self, e: ast.Lambda) -> None:
        saved = dict(self.kinds)
        for arg in e.args.args:
            self.kinds[arg.arg] = "module"
        try:
            self.expr(e.body)
        finally:
            self.kinds = saved

    def _resolve(self, func: ast.expr) -> Any:
        """The object a path of outside names refers to (``torch.cat``, ``norm``, ``model.layers[3].mlp``), or ``None``.

        A path step is an attribute of a module or envoy, or an index into an outside
        container or envoy list by a constant or an outside name.
        """
        parts = []
        while isinstance(func, (ast.Attribute, ast.Subscript)):
            parts.append(func)
            func = func.value
        if not isinstance(func, ast.Name) or func.id not in self.outer:
            return None
        value = self.outer[func.id]
        for part in reversed(parts):
            if isinstance(part, ast.Subscript):
                index = part.slice
                if isinstance(index, ast.Constant):
                    key = index.value
                elif isinstance(index, ast.Name) and index.id in self.outer:
                    key = self.outer[index.id]
                else:
                    return None
                if not isinstance(value, (list, tuple, Envoy)):
                    return None
                try:
                    value = value[key]
                except Exception:
                    return None
                continue
            if part.attr in _READS:
                return None  # a module's value, which exists only while the block runs
            if not isinstance(value, types.ModuleType) and not isinstance(value, Envoy):
                return None  # a method of an outside value: checked as a method
            try:
                value = getattr(value, part.attr)
            except AttributeError:
                return None
        if parts and isinstance(self.outer[func.id], (Envoy, list, tuple)) and not isinstance(value, (Envoy, torch.nn.Module)):
            return None  # an envoy's method or value (`.export`, `.output`): checked as a method
        return value

    def _call_named(self, e: ast.expr, name: str) -> bool:
        return isinstance(e, ast.Call) and isinstance(e.func, ast.Name) and e.func.id == name


def _nnsight_save() -> Any:
    import nnsight

    return nnsight.save
