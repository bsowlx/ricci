"""Lowering: a checked tensor function, with concrete dimensions, to Tensor IR.

The checker has already accepted the program, so lowering trusts its types. What it does:

- specialise: `loss` with `B = 64` becomes `loss[B=64]`, every dimension a number;
- flatten structs: a `Params` parameter `p` becomes `p.w1`, `p.b1`, ...;
- inline calls: `loss` calling `forward` gets `forward`'s steps;
- decompose built-ins into core ops: `relu(x)` is `maximum x, 0.0`, `softmax` five steps.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

from ricci import ast
from ricci.span import Span
from ricci.tensor.ir import BinaryOp, Builder, Function, ReduceOp, TensorType, Value

BINARY: dict[str, BinaryOp] = {
    "+": "add",
    "-": "sub",
    "*": "mul",
    "/": "div",
    "%": "rem",
    "==": "eq",
    "!=": "ne",
    "<": "lt",
    "<=": "le",
    ">": "gt",
    ">=": "ge",
    "&&": "and",
    "||": "or",
}
HOST_ONLY = frozenset({"randn", "load_mnist_images", "load_mnist_labels", "print"})

Number = float | int | bool
# `c0 + c1*x1 + ...` as (c0, {x1: c1, ...}): how slice bounds are compared.
Form = tuple[int, dict[str, int]]


class LowerError(Exception):
    """Something lowering cannot do, reported at `span`."""

    def __init__(self, message: str, span: Span) -> None:
        super().__init__(message)
        self.span = span


@dataclass(frozen=True, slots=True)
class StructValue:
    """A struct during lowering. It never reaches the IR: only its fields do."""

    name: str
    fields: dict[str, Bound]


Bound = Value | StructValue


@dataclass(frozen=True, slots=True)
class _Frame:
    """The function being lowered right now, and the calls that led to it."""

    name: str
    dims: dict[str, int]
    env: dict[str, Bound]
    stack: tuple[str, ...]


def specialisation_name(fn: ast.Fn, dims: Mapping[str, int]) -> str:
    if not fn.dims:
        return fn.name
    return f"{fn.name}[{', '.join(f'{d}={dims[d]}' for d in fn.dims)}]"


class Lowerer:
    """Lowers the tensor functions of one program, one copy per set of dimensions."""

    def __init__(self, program: ast.Program) -> None:
        self.program = program
        self.consts = {i.name: i for i in program.items if isinstance(i, ast.Const)}
        self.structs = {i.name: i for i in program.items if isinstance(i, ast.Struct)}
        self.functions = {i.name: i for i in program.items if isinstance(i, ast.Fn)}
        self.externs = {i.name for i in program.items if isinstance(i, ast.Extern)}
        self._cache: dict[tuple[str, tuple[tuple[str, int], ...]], Function] = {}

    def lower(self, name: str, dims: Mapping[str, int] | None = None) -> Function:
        """`name` with its dimension parameters set to `dims`, such as `{"B": 64}`."""
        fn = self.functions.get(name)
        if fn is None:
            raise LowerError(f"no function `{name}`", self.program.span)
        dims = dict(dims or {})
        if sorted(dims) != sorted(fn.dims):
            want = ", ".join(fn.dims) or "none"
            raise LowerError(f"`{name}` takes dimensions {want}, got {sorted(dims)}", fn.span)
        key = (name, tuple(sorted(dims.items())))
        if key not in self._cache:
            b = Builder(specialisation_name(fn, dims))
            env = {p.name: self._param(b, p.name, p.type, dims, p.span) for p in fn.params}
            result = self._body(b, fn, _Frame(fn.name, dims, env, (fn.name,)))
            self._cache[key] = b.build(*self.leaves(result))
        return self._cache[key]

    def leaves(self, value: Bound) -> list[Value]:
        """The tensors in `value`, in field order: what a struct flattens to."""
        if isinstance(value, Value):
            return [value]
        struct = self.structs[value.name]
        return [leaf for f in struct.fields for leaf in self.leaves(value.fields[f.name])]

    # -- functions ------------------------------------------------------------------

    def _param(self, b: Builder, name: str, t: ast.Type, dims: dict[str, int], span: Span) -> Bound:
        match t:
            case ast.ScalarType(elem):
                return b.param(name, elem)
            case ast.TensorType(elem, ds):
                return b.param(name, elem, tuple(self._dim(d, dims) for d in ds))
            case ast.NamedType(struct):
                fields = self._struct(struct, span).fields
                return StructValue(
                    struct,
                    {
                        f.name: self._param(b, f"{name}.{f.name}", f.type, dims, f.span)
                        for f in fields
                    },
                )

    def _body(self, b: Builder, fn: ast.Fn, frame: _Frame) -> Bound:
        for stmt in fn.body.stmts:
            if not isinstance(stmt, ast.Let) or stmt.mutable:
                raise LowerError(
                    f"`{fn.name}` is a host function, so it does not lower to Tensor IR", stmt.span
                )
            frame.env[stmt.name] = self._expr(b, stmt.value, frame)
        if fn.body.tail is None:
            raise LowerError(f"`{fn.name}` returns nothing", fn.body.span)
        return self._expr(b, fn.body.tail, frame)

    def _inline(
        self, b: Builder, fn: ast.Fn, args: list[Bound], span: Span, frame: _Frame
    ) -> Bound:
        if fn.name in frame.stack:
            raise LowerError(f"`{fn.name}` calls itself, so it can never finish", span)
        if len(args) != len(fn.params):
            raise LowerError(f"`{fn.name}` takes {len(fn.params)} arguments", span)
        dims: dict[str, int] = {}
        for p, a in zip(fn.params, args, strict=True):
            self._solve(p.type, a, set(fn.dims), dims)
        for d in fn.dims:
            if d not in dims:
                raise LowerError(f"cannot work out `{d}` for `{fn.name}`", span)
        for p, a in zip(fn.params, args, strict=True):
            self._expect(p.type, a, dims, span)
        env = {p.name: a for p, a in zip(fn.params, args, strict=True)}
        return self._body(b, fn, _Frame(fn.name, dims, env, (*frame.stack, fn.name)))

    def _solve(self, t: ast.Type, arg: Bound, unknown: set[str], dims: dict[str, int]) -> None:
        """Read a dimension parameter off each axis where the type names it alone."""
        match t, arg:
            case ast.TensorType(_, ds), Value():
                for d, size in zip(ds, arg.type.shape, strict=False):
                    if isinstance(d, ast.DimName) and d.name in unknown:
                        dims.setdefault(d.name, size)
            case ast.NamedType(name), StructValue():
                for f in self.structs[name].fields:
                    self._solve(f.type, arg.fields[f.name], unknown, dims)
            case _:
                pass

    def _expect(self, t: ast.Type, arg: Bound, dims: dict[str, int], span: Span) -> None:
        match t, arg:
            case ast.NamedType(name), StructValue() if name == arg.name:
                for f in self.structs[name].fields:
                    self._expect(f.type, arg.fields[f.name], dims, span)
            case ((ast.ScalarType() | ast.TensorType()), Value()):
                want = self._tensor_type(t, dims)
                if arg.type != want:
                    raise LowerError(f"expected {want}, got {arg.type}", span)
            case _:
                raise LowerError(f"argument does not match `{ast.sexpr(t)}`", span)

    # -- expressions ----------------------------------------------------------------

    def _expr(self, b: Builder, e: ast.Expr, frame: _Frame) -> Bound:
        match e:
            case ast.IntLit(v) | ast.FloatLit(v) | ast.BoolLit(v):
                return b.const(v)
            case ast.Name(name):
                return self._name(b, name, e.span, frame)
            case ast.Unary("-", ast.IntLit(v) | ast.FloatLit(v)):
                return b.const(-v)
            case ast.Unary("-", operand):
                return b.unary("neg", self._tensor(b, operand, frame))
            case ast.Unary("!", operand):
                return b.unary("not", self._tensor(b, operand, frame))
            case ast.Binary("@", left, right):
                return b.matmul(self._tensor(b, left, frame), self._tensor(b, right, frame))
            case ast.Binary(op, left, right) if op in BINARY:
                a, c = self._tensor(b, left, frame), self._tensor(b, right, frame)
                return b.binary(BINARY[op], a, c)
            case ast.Call(ast.Name(name), args):
                return self._call(b, name, args, e.span, frame)
            case ast.Field(target, name):
                value = self._expr(b, target, frame)
                if isinstance(value, Value) and name == "T":
                    return b.transpose(value)
                if isinstance(value, Value) or name not in value.fields:
                    raise LowerError(f"no field `{name}`", e.span)
                return value.fields[name]
            case ast.Cast(value, to):
                a = self._tensor(b, value, frame)
                return a if a.type.elem == to else b.cast(a, to)
            case ast.Index(target, (ast.Slice(start, stop),)) if stop is not None:
                return self._slice(b, target, start, stop, e.span, frame)
            case ast.StructLit(name, fields):
                self._struct(name, e.span)
                return StructValue(name, {f.name: self._expr(b, f.value, frame) for f in fields})
            case _:
                raise LowerError(f"`{ast.sexpr(e)}` is not supported in a tensor function", e.span)

    def _tensor(self, b: Builder, e: ast.Expr, frame: _Frame) -> Value:
        value = self._expr(b, e, frame)
        if not isinstance(value, Value):
            raise LowerError(f"expected a tensor, found struct `{value.name}`", e.span)
        return value

    def _name(self, b: Builder, name: str, span: Span, frame: _Frame) -> Bound:
        if name in frame.env:
            return frame.env[name]
        if name in self.consts:
            return b.const(self._const(name))
        raise LowerError(f"`{name}` is not a value here", span)

    def _slice(
        self,
        b: Builder,
        target: ast.Expr,
        start: ast.Expr,
        stop: ast.Expr,
        span: Span,
        frame: _Frame,
    ) -> Value:
        """`x[a .. b]`: `b - a` must come to a number, such as `(i + 64) - i`."""
        size = _difference(self._linear(stop, frame), self._linear(start, frame))
        if size is None:
            raise LowerError("the length of a slice must be a constant", span)
        x, i = self._tensor(b, target, frame), self._tensor(b, start, frame)
        return b.slice(x, i, size)

    # -- calls ----------------------------------------------------------------------

    def _call(
        self, b: Builder, name: str, args: tuple[ast.Arg, ...], span: Span, frame: _Frame
    ) -> Bound:
        if name in self.functions:
            values = [self._expr(b, a.value, frame) for a in args]
            return self._inline(b, self.functions[name], values, span, frame)
        if name in HOST_ONLY:
            raise LowerError(f"`{name}` can only be called from a host function", span)
        if name in self.externs:
            raise LowerError(f"extern `{name}` cannot be called from a tensor function", span)
        positional = [a.value for a in args if a.name is None]
        named = {a.name: a.value for a in args if a.name is not None}

        def tensor(i: int = 0) -> Value:
            if i >= len(positional):
                raise LowerError(f"`{name}` is missing an argument", span)
            return self._tensor(b, positional[i], frame)

        match name:
            case "exp" | "log" | "tanh" | "sqrt":
                return b.unary(name, tensor())
            case "relu":
                return b.binary("maximum", tensor(), b.const(0.0))
            case "sigmoid":
                one = b.const(1.0)
                return b.binary(
                    "div", one, b.binary("add", one, b.unary("exp", b.unary("neg", tensor())))
                )
            case "sum" | "max" | "mean":
                axis = self._axis(named, span, required=False)
                keep = self._keep(named, span)
                return self._reduce(b, name, tensor(), axis, keep)
            case "softmax" | "log_softmax":
                axis = self._axis(named, span, required=True)
                x = tensor()
                shifted = b.binary("sub", x, self._reduce(b, "max", x, axis, keep=True))
                e = b.unary("exp", shifted)
                total = self._reduce(b, "sum", e, axis, keep=True)
                if name == "softmax":
                    return b.binary("div", e, total)
                return b.binary("sub", shifted, b.unary("log", total))
            case "one_hot":
                if len(positional) != 2:
                    raise LowerError("`one_hot` takes a tensor and a depth", span)
                return b.one_hot(tensor(), self._static(positional[1], frame))
            case "zeros":
                return b.const(0.0, tuple(self._static(a, frame) for a in positional))
            case _:
                raise LowerError(f"unknown function `{name}`", span)

    def _reduce(self, b: Builder, name: str, x: Value, axis: int | None, keep: bool) -> Value:
        """`sum`, `max` or `mean`; `keep` leaves the axis in place with size 1."""
        op: ReduceOp = "max" if name == "max" else "sum"
        out = b.reduce(op, x, axis)
        if name == "mean":
            count = math.prod(x.type.shape) if axis is None else x.type.shape[axis]
            out = b.binary("div", out, b.const(float(count) if x.type.elem == "f32" else count))
        if keep and axis is not None:
            shape = x.type.shape
            out = b.reshape(out, (*shape[:axis], 1, *shape[axis + 1 :]))
        return out

    def _axis(self, named: dict[str, ast.Expr], span: Span, *, required: bool) -> int | None:
        match named.get("axis"):
            case ast.IntLit(v):
                return v
            case None if not required:
                return None
            case _:
                raise LowerError("`axis` must be an integer literal", span)

    def _keep(self, named: dict[str, ast.Expr], span: Span) -> bool:
        match named.get("keep"):
            case ast.BoolLit(v):
                return v
            case None:
                return False
            case _:
                raise LowerError("`keep` must be `true` or `false`", span)

    # -- constants and dimensions ---------------------------------------------------

    def _struct(self, name: str, span: Span) -> ast.Struct:
        if name not in self.structs:
            raise LowerError(f"`{name}` is not a struct a tensor function can use", span)
        return self.structs[name]

    def _const(self, name: str) -> Number:
        return self._evaluate(self.consts[name].value)

    def _evaluate(self, e: ast.Expr) -> Number:
        """A `const` initialiser: literals, other constants and arithmetic on them."""
        match e:
            case ast.IntLit(v) | ast.FloatLit(v) | ast.BoolLit(v):
                return v
            case ast.Name(name) if name in self.consts:
                return self._const(name)
            case ast.Unary("-", operand):
                return -self._evaluate(operand)
            case ast.Binary("+" | "-" | "*" as op, left, right):
                a, c = self._evaluate(left), self._evaluate(right)
                return a + c if op == "+" else a - c if op == "-" else a * c
            case _:
                raise LowerError(f"`{ast.sexpr(e)}` is not a constant", e.span)

    def _dim(self, d: ast.Dim, dims: dict[str, int]) -> int:
        match d:
            case ast.DimInt(v):
                return v
            case ast.DimName(name) if name in dims:
                return dims[name]
            case ast.DimName(name) if isinstance(v := self._const_or_none(name), int):
                return v
            case ast.DimName(name):
                raise LowerError(f"unknown dimension `{name}`", d.span)
            case ast.DimBinary(op, left, right):
                a, c = self._dim(left, dims), self._dim(right, dims)
                return a + c if op == "+" else a - c
            case ast.DimScale(k, inner):
                return k * self._dim(inner, dims)

    def _const_or_none(self, name: str) -> Number | None:
        return self._const(name) if name in self.consts else None

    def _tensor_type(self, t: ast.ScalarType | ast.TensorType, dims: dict[str, int]) -> TensorType:
        if isinstance(t, ast.ScalarType):
            return TensorType(t.name)
        return TensorType(t.elem, tuple(self._dim(d, dims) for d in t.dims))

    def _static(self, e: ast.Expr, frame: _Frame) -> int:
        """An expression that must come to a known integer, such as `10` or `H`."""
        form = self._linear(e, frame)
        if form is None or form[1]:
            raise LowerError(f"`{ast.sexpr(e)}` must be a constant dimension", e.span)
        return form[0]

    def _linear(self, e: ast.Expr, frame: _Frame) -> Form | None:
        """`e` as `c0 + c1*x1 + ...`: run-time names stay symbols, constants become numbers."""
        match e:
            case ast.IntLit(v):
                return v, {}
            case ast.Name(name) if name in frame.dims:
                return frame.dims[name], {}
            case ast.Name(name) if isinstance(v := self._const_or_none(name), int):
                return v, {}
            case ast.Name(name) if name in frame.env:
                return 0, {name: 1}
            case ast.Unary("-", operand):
                return _scale(self._linear(operand, frame), -1)
            case ast.Binary("+" | "-" as op, left, right):
                a, c = self._linear(left, frame), self._linear(right, frame)
                if a is None or c is None:
                    return None
                return _add(a, _scale(c, 1 if op == "+" else -1))
            case ast.Binary("*", left, right):
                a, c = self._linear(left, frame), self._linear(right, frame)
                if a is not None and not a[1]:
                    return _scale(c, a[0])
                if c is not None and not c[1]:
                    return _scale(a, c[0])
                return None
            case _:
                return None


def _scale(form: Form | None, k: int) -> Form | None:
    if form is None:
        return None
    return form[0] * k, {x: c * k for x, c in form[1].items()}


def _add(a: Form, c: Form | None) -> Form | None:
    if c is None:
        return None
    terms = dict(a[1])
    for x, k in c[1].items():
        terms[x] = terms.get(x, 0) + k
    return a[0] + c[0], {x: k for x, k in terms.items() if k}


def _difference(stop: Form | None, start: Form | None) -> int | None:
    if stop is None or start is None:
        return None
    diff = _add(stop, _scale(start, -1))
    return diff[0] if diff is not None and not diff[1] else None
