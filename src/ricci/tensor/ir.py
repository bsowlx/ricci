"""Tensor IR: a tensor function as a straight list of whole-tensor steps.

Takes the checked AST, produces input for autodiff, the optimisation passes and kernel
selection. Tensor functions have no `if` or loops, so a function is one list of
three-address steps in SSA form, `t3 = matmul t1, t2 : f32[64, 10]`, like a JAX jaxpr.

Every value has an element type and a concrete shape: lowering makes one copy of a
function per set of shapes. Each op has a shape rule (`infer`); the builder uses it to
type new steps and `verify` uses it to check them.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, replace
from typing import Literal

Elem = Literal["f32", "i32", "bool"]
Shape = tuple[int, ...]
UnaryOp = Literal["neg", "abs", "exp", "log", "sqrt", "tanh", "not"]
ArithOp = Literal["add", "sub", "mul", "div", "rem", "maximum", "minimum"]
CompareOp = Literal["lt", "le", "gt", "ge", "eq", "ne"]
LogicOp = Literal["and", "or"]
BinaryOp = ArithOp | CompareOp | LogicOp
ReduceOp = Literal["sum", "max"]

COMPARE: frozenset[str] = frozenset({"lt", "le", "gt", "ge", "eq", "ne"})
NUMBERS: tuple[Elem, ...] = ("f32", "i32")
# The element types an op takes, where they are not NUMBERS.
TAKES: dict[str, tuple[Elem, ...]] = {
    **dict.fromkeys(("exp", "log", "sqrt", "tanh"), ("f32",)),
    **dict.fromkeys(("not", "and", "or"), ("bool",)),
    **dict.fromkeys(("eq", "ne"), ("f32", "i32", "bool")),
    "rem": ("i32",),
}

NAME = re.compile(r"[A-Za-z_][\w.]*")
FUNCTION_NAME = re.compile(r"[A-Za-z_]\w*(\[[^\[\]()]*\])?")


class IRError(Exception):
    """Malformed Tensor IR: a compiler bug, or a mistake in hand-written IR text."""


@dataclass(frozen=True, slots=True)
class TensorType:
    """An element type and a concrete shape; the shape `()` is a scalar."""

    elem: Elem
    shape: Shape = ()

    @property
    def rank(self) -> int:
        return len(self.shape)

    def __str__(self) -> str:
        if not self.shape:
            return self.elem
        return f"{self.elem}[{', '.join(map(str, self.shape))}]"


@dataclass(frozen=True, slots=True)
class Value:
    name: str
    type: TensorType

    def __str__(self) -> str:
        return self.name


# -- steps ------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Const:
    """`value` in every element of a tensor of `shape`."""

    out: Value
    value: float | int | bool
    shape: Shape = ()


@dataclass(frozen=True, slots=True)
class Unary:
    out: Value
    op: UnaryOp
    a: Value


@dataclass(frozen=True, slots=True)
class Binary:
    """Elementwise. Shapes broadcast as in NumPy: aligned from the right, 1s stretch."""

    out: Value
    op: BinaryOp
    a: Value
    b: Value


@dataclass(frozen=True, slots=True)
class Reduce:
    """Over `axis`, which disappears, or over every element when `axis` is None."""

    out: Value
    op: ReduceOp
    a: Value
    axis: int | None


@dataclass(frozen=True, slots=True)
class Matmul:
    out: Value
    a: Value
    b: Value


@dataclass(frozen=True, slots=True)
class Transpose:
    out: Value
    a: Value


@dataclass(frozen=True, slots=True)
class Reshape:
    """The same elements in a new shape, such as `f32[64]` to `f32[64, 1]`."""

    out: Value
    a: Value
    shape: Shape


@dataclass(frozen=True, slots=True)
class Cast:
    out: Value
    a: Value
    elem: Elem


@dataclass(frozen=True, slots=True)
class OneHot:
    """`i32[n]` to `f32[n, depth]`: row `i` is 1.0 in column `a[i]` and 0.0 elsewhere."""

    out: Value
    a: Value
    depth: int


@dataclass(frozen=True, slots=True)
class Slice:
    """Take `size` consecutive elements along `axis` from the runtime index `start`."""

    out: Value
    a: Value
    start: Value
    size: int
    axis: int = 0


Op = Const | Unary | Binary | Reduce | Matmul | Transpose | Reshape | Cast | OneHot | Slice

NAMES: dict[type, str] = {
    Const: "const",
    Matmul: "matmul",
    Transpose: "transpose",
    Reshape: "reshape",
    Cast: "cast",
    OneHot: "one_hot",
    Slice: "slice",
}


def opname(op: Op) -> str:
    match op:
        case Unary(_, name) | Binary(_, name) | Reduce(_, name):
            return name
        case _:
            return NAMES[type(op)]


def operands(op: Op) -> tuple[Value, ...]:
    match op:
        case Const():
            return ()
        case Binary(_, _, a, b) | Matmul(_, a, b) | Slice(_, a, b):
            return a, b
        case (
            Unary(_, _, a)
            | Reduce(_, _, a)
            | Transpose(_, a)
            | Reshape(_, a)
            | Cast(_, a)
            | OneHot(_, a)
        ):
            return (a,)


@dataclass(frozen=True, slots=True)
class Function:
    """One specialisation of a tensor function, such as `loss[B=64]`."""

    name: str
    params: tuple[Value, ...]
    body: tuple[Op, ...]
    results: tuple[Value, ...]

    def __str__(self) -> str:
        return format_function(self)


# -- shape rules ------------------------------------------------------------------


def infer(op: Op) -> TensorType:
    """The type `op.out` must have, from the operands; `IRError` if they do not fit."""
    match op:
        case Const(_, value, shape):
            check_shape(shape)
            return TensorType(literal_elem(value), shape)
        case Unary(_, name, a):
            _takes(name, a)
            return a.type
        case Binary(_, name, a, b):
            if a.type.elem != b.type.elem:
                raise IRError(f"`{name}` operands differ: {a.type} and {b.type}")
            _takes(name, a)
            shape = broadcast(a.type.shape, b.type.shape)
            if shape is None:
                raise IRError(f"`{name}` shapes do not broadcast: {a.type} and {b.type}")
            return TensorType("bool" if name in COMPARE else a.type.elem, shape)
        case Reduce(_, name, a, axis):
            _takes(name, a)
            if axis is None:
                return TensorType(a.type.elem)
            if not 0 <= axis < a.type.rank:
                raise IRError(f"`{name}` axis {axis} is out of range for {a.type}")
            return TensorType(a.type.elem, a.type.shape[:axis] + a.type.shape[axis + 1 :])
        case Matmul(_, a, b):
            _expect(a, "matmul", 2, "f32")
            _expect(b, "matmul", 2, "f32")
            (m, k), (k2, n) = a.type.shape, b.type.shape
            if k != k2:
                raise IRError(f"`matmul` inner dimensions differ: {a.type} and {b.type}")
            return TensorType("f32", (m, n))
        case Transpose(_, a):
            _expect(a, "transpose", 2)
            rows, cols = a.type.shape
            return TensorType(a.type.elem, (cols, rows))
        case Reshape(_, a, shape):
            check_shape(shape)
            out = TensorType(a.type.elem, shape)
            if math.prod(shape) != math.prod(a.type.shape):
                raise IRError(f"cannot reshape {a.type} to {out}")
            return out
        case Cast(_, a, elem):
            return TensorType(elem, a.type.shape)
        case OneHot(_, a, depth):
            _expect(a, "one_hot", 1, "i32")
            if depth < 1:
                raise IRError(f"`one_hot` depth must be positive, got {depth}")
            return TensorType("f32", (a.type.shape[0], depth))
        case Slice(_, a, start, size, axis):
            _expect(start, "slice start", 0, "i32")
            if not 0 <= axis < a.type.rank:
                raise IRError(f"`slice` axis {axis} is out of range for {a.type}")
            check_shape((size,))
            shape = a.type.shape
            return TensorType(a.type.elem, (*shape[:axis], size, *shape[axis + 1 :]))


def broadcast(s: Shape, t: Shape) -> Shape | None:
    """The shape of `s` and `t` broadcast together, or None if they do not broadcast."""
    rank = max(len(s), len(t))
    s, t = (1,) * (rank - len(s)) + s, (1,) * (rank - len(t)) + t
    if any(a != b and 1 not in (a, b) for a, b in zip(s, t, strict=True)):
        return None
    return tuple(max(a, b) for a, b in zip(s, t, strict=True))


def check_shape(shape: Shape) -> None:
    if any(d < 1 for d in shape):
        raise IRError(f"dimensions must be positive, got {list(shape)}")


def literal_elem(value: float | int | bool) -> Elem:
    if isinstance(value, bool):
        return "bool"
    return "i32" if isinstance(value, int) else "f32"


def _takes(name: str, a: Value) -> None:
    if a.type.elem not in TAKES.get(name, NUMBERS):
        raise IRError(f"`{name}` does not take {a.type}")


def _expect(v: Value, what: str, rank: int, elem: Elem | None = None) -> None:
    if v.type.rank != rank or elem not in (None, v.type.elem):
        want = (elem or "T") + ("", "[n]", "[m, n]")[rank]
        raise IRError(f"`{what}` needs {want}, got {v.type}")


# -- builder ----------------------------------------------------------------------

# Stands in for a step's result until `infer` has worked out its type.
_PENDING = Value("", TensorType("f32"))


class Builder:
    """Builds one function step by step; each new step is typed by `infer`."""

    def __init__(self, name: str) -> None:
        self.name = name
        self._params: list[Value] = []
        self._body: list[Op] = []
        self._names: set[str] = set()
        self._count = 0

    def param(self, name: str, elem: Elem = "f32", shape: Shape = ()) -> Value:
        value = Value(name, TensorType(elem, shape))
        self._params.append(value)
        self._names.add(name)
        return value

    def const(self, value: float | int | bool, shape: Shape = ()) -> Value:
        return self._add(Const(_PENDING, value, shape))

    def unary(self, op: UnaryOp, a: Value) -> Value:
        return self._add(Unary(_PENDING, op, a))

    def binary(self, op: BinaryOp, a: Value, b: Value) -> Value:
        return self._add(Binary(_PENDING, op, a, b))

    def reduce(self, op: ReduceOp, a: Value, axis: int | None = None) -> Value:
        return self._add(Reduce(_PENDING, op, a, axis))

    def matmul(self, a: Value, b: Value) -> Value:
        return self._add(Matmul(_PENDING, a, b))

    def transpose(self, a: Value) -> Value:
        return self._add(Transpose(_PENDING, a))

    def reshape(self, a: Value, shape: Shape) -> Value:
        return self._add(Reshape(_PENDING, a, shape))

    def cast(self, a: Value, elem: Elem) -> Value:
        return self._add(Cast(_PENDING, a, elem))

    def one_hot(self, a: Value, depth: int) -> Value:
        return self._add(OneHot(_PENDING, a, depth))

    def slice(self, a: Value, start: Value, size: int, axis: int = 0) -> Value:
        return self._add(Slice(_PENDING, a, start, size, axis))

    def build(self, *results: Value) -> Function:
        function = Function(self.name, tuple(self._params), tuple(self._body), results)
        verify(function)
        return function

    def _add(self, op: Op) -> Value:
        try:
            type = infer(op)
        except IRError as e:
            raise IRError(f"{self.name}: {e}") from None
        out = Value(self._fresh(), type)
        self._body.append(replace(op, out=out))
        return out

    def _fresh(self) -> str:
        """`t1`, `t2`, ..., skipping any name a parameter already has."""
        while True:
            self._count += 1
            name = f"t{self._count}"
            if name not in self._names:
                return name


# -- printer ----------------------------------------------------------------------


def format_function(fn: Function) -> str:
    params = ", ".join(f"{p}: {p.type}" for p in fn.params)
    types = [str(r.type) for r in fn.results]
    ret = types[0] if len(types) == 1 else f"({', '.join(types)})"
    lines = [f"fn {fn.name}({params}) -> {ret} {{"]
    lines += [f"  {op.out} = {_format_step(op)} : {op.out.type}" for op in fn.body]
    lines.append(f"  return {', '.join(map(str, fn.results))}")
    lines.append("}")
    return "\n".join(lines)


def format_literal(value: float | int | bool) -> str:
    return str(value).lower() if isinstance(value, bool) else repr(value)


def _format_step(op: Op) -> str:
    match op:
        case Const(_, value):
            args = [format_literal(value)]
        case Reduce(_, _, a, axis):
            args = [a.name] if axis is None else [a.name, f"axis {axis}"]
        case Slice(_, a, start, _, axis) if axis:
            args = [a.name, start.name, f"axis {axis}"]
        case OneHot(_, a, depth):
            args = [a.name, str(depth)]
        case _:
            args = [v.name for v in operands(op)]
    return f"{opname(op)} {', '.join(args)}"


# -- verifier ---------------------------------------------------------------------


def verify(fn: Function) -> None:
    """Raise `IRError` unless every value is defined once, before use, as its op types it."""
    if not FUNCTION_NAME.fullmatch(fn.name):
        raise IRError(f"`{fn.name}` is not a valid function name")
    defined: dict[str, Value] = {}

    def fail(message: str) -> IRError:
        return IRError(f"{fn.name}: {message}")

    def define(v: Value) -> None:
        if not NAME.fullmatch(v.name):
            raise fail(f"`{v}` is not a valid name")
        if v.name in defined:
            raise fail(f"`{v}` defined twice")
        defined[v.name] = v

    def use(v: Value) -> None:
        seen = defined.get(v.name)
        if seen is None:
            raise fail(f"`{v}` used before it is defined")
        if seen.type != v.type:
            raise fail(f"`{v}` used as {v.type} but defined as {seen.type}")

    for p in fn.params:
        try:
            check_shape(p.type.shape)
        except IRError as e:
            raise fail(f"parameter `{p}`: {e}") from None
        define(p)
    for op in fn.body:
        for v in operands(op):
            use(v)
        try:
            expected = infer(op)
        except IRError as e:
            raise fail(str(e)) from None
        if op.out.type != expected:
            raise fail(f"`{op.out}` is {op.out.type}, but `{opname(op)}` gives {expected}")
        define(op.out)
    if not fn.results:
        raise fail("returns nothing")
    for r in fn.results:
        use(r)
