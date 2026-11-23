"""Kernel IR: what one GPU thread does.

Takes lowered Tensor IR, produces input for the PTX emitter. The body is SSA steps
(`%2 = add %0, %1`) inside structured control flow (`for`, `if`), the same model as
MLIR's `scf` + `arith`. Every value is defined once and has a scalar type.
"""

from __future__ import annotations

from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Literal

Scalar = Literal["f32", "i32", "bool"]
Special = Literal["tid.x", "ntid.x", "ctaid.x", "nctaid.x"]
UnaryOp = Literal["neg", "abs", "exp", "log", "sqrt", "tanh"]
ArithOp = Literal["add", "sub", "mul", "div", "max", "min"]
IntOp = Literal["rem"]
CompareOp = Literal["lt", "le", "gt", "ge", "eq", "ne"]
BinaryOp = ArithOp | IntOp | CompareOp

COMPARE: frozenset[str] = frozenset({"lt", "le", "gt", "ge", "eq", "ne"})
FLOAT_ONLY: frozenset[str] = frozenset({"exp", "log", "sqrt", "tanh"})
INT_ONLY: frozenset[str] = frozenset({"rem"})


class KernelError(Exception):
    """Malformed Kernel IR. Always a compiler bug, never a user error."""


@dataclass(frozen=True, slots=True)
class Value:
    name: str
    type: Scalar

    def __str__(self) -> str:
        return f"%{self.name}"


@dataclass(frozen=True, slots=True)
class Buffer:
    """A kernel parameter pointing at a tensor in global memory."""

    name: str
    elem: Scalar


# -- steps ------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Const:
    out: Value
    value: float | int | bool


@dataclass(frozen=True, slots=True)
class ReadSpecial:
    out: Value
    reg: Special


@dataclass(frozen=True, slots=True)
class Unary:
    out: Value
    op: UnaryOp
    a: Value


@dataclass(frozen=True, slots=True)
class Binary:
    out: Value
    op: BinaryOp
    a: Value
    b: Value


@dataclass(frozen=True, slots=True)
class Load:
    out: Value
    buf: Buffer
    index: Value


@dataclass(frozen=True, slots=True)
class Store:
    buf: Buffer
    index: Value
    value: Value


@dataclass(frozen=True, slots=True)
class For:
    """`var` runs from `start` while `var < stop`, adding `step` each time."""

    var: Value
    start: Value
    stop: Value
    step: Value
    body: tuple[Op, ...]


@dataclass(frozen=True, slots=True)
class If:
    cond: Value
    body: tuple[Op, ...]


Op = Const | ReadSpecial | Unary | Binary | Load | Store | For | If
Param = Buffer | Value


@dataclass(frozen=True, slots=True)
class Kernel:
    name: str
    params: tuple[Param, ...]
    body: tuple[Op, ...]

    def __str__(self) -> str:
        return format_kernel(self)


# -- builder ----------------------------------------------------------------------


class Builder:
    """Builds a kernel step by step; `with b.loop(...)` and `with b.when(...)` nest."""

    def __init__(self, name: str) -> None:
        self.name = name
        self._params: list[Param] = []
        self._blocks: list[list[Op]] = [[]]
        self._count = 0

    def buffer(self, name: str, elem: Scalar = "f32") -> Buffer:
        buf = Buffer(name, elem)
        self._params.append(buf)
        return buf

    def scalar(self, name: str, type: Scalar = "i32") -> Value:
        value = Value(name, type)
        self._params.append(value)
        return value

    def const(self, value: float | int | bool, type: Scalar = "f32") -> Value:
        return self._add(lambda out: Const(out, value), type)

    def special(self, reg: Special) -> Value:
        return self._add(lambda out: ReadSpecial(out, reg), "i32")

    def unary(self, op: UnaryOp, a: Value) -> Value:
        return self._add(lambda out: Unary(out, op, a), a.type)

    def binary(self, op: BinaryOp, a: Value, b: Value) -> Value:
        type: Scalar = "bool" if op in COMPARE else a.type
        return self._add(lambda out: Binary(out, op, a, b), type)

    def load(self, buf: Buffer, index: Value) -> Value:
        return self._add(lambda out: Load(out, buf, index), buf.elem)

    def store(self, buf: Buffer, index: Value, value: Value) -> None:
        self._blocks[-1].append(Store(buf, index, value))

    @contextmanager
    def loop(
        self, start: Value, stop: Value, step: Value, name: str = ""
    ) -> Generator[Value, None, None]:
        var = self._fresh("i32", name)
        self._blocks.append([])
        yield var
        body = self._blocks.pop()
        self._blocks[-1].append(For(var, start, stop, step, tuple(body)))

    @contextmanager
    def when(self, cond: Value) -> Generator[None, None, None]:
        self._blocks.append([])
        yield
        body = self._blocks.pop()
        self._blocks[-1].append(If(cond, tuple(body)))

    def build(self) -> Kernel:
        kernel = Kernel(self.name, tuple(self._params), tuple(self._blocks[0]))
        verify(kernel)
        return kernel

    def _fresh(self, type: Scalar, name: str = "") -> Value:
        if not name:
            name = str(self._count)
            self._count += 1
        return Value(name, type)

    def _add(self, make: Callable[[Value], Op], type: Scalar) -> Value:
        out = self._fresh(type)
        self._blocks[-1].append(make(out))
        return out


# -- printer ----------------------------------------------------------------------


def format_kernel(kernel: Kernel) -> str:
    params = ", ".join(_param(p) for p in kernel.params)
    lines = [f"kernel {kernel.name}({params}) {{"]
    _format_body(kernel.body, 1, lines)
    lines.append("}")
    return "\n".join(lines)


def _param(p: Param) -> str:
    match p:
        case Buffer(name, elem):
            return f"{name}: {elem}*"
        case Value(_, type):
            return f"{p}: {type}"


def _format_body(body: tuple[Op, ...], depth: int, lines: list[str]) -> None:
    pad = "  " * depth
    for op in body:
        match op:
            case Const(out, value):
                lines.append(f"{pad}{out} = const {_literal(value)}: {out.type}")
            case ReadSpecial(out, reg):
                lines.append(f"{pad}{out} = special {reg}")
            case Unary(out, name, a):
                lines.append(f"{pad}{out} = {name} {a}")
            case Binary(out, name, a, b):
                lines.append(f"{pad}{out} = {name} {a}, {b}")
            case Load(out, buf, index):
                lines.append(f"{pad}{out} = load {buf.name}[{index}]")
            case Store(buf, index, value):
                lines.append(f"{pad}store {buf.name}[{index}], {value}")
            case For(var, start, stop, step, inner):
                lines.append(f"{pad}for {var} = {start} to {stop} step {step} {{")
                _format_body(inner, depth + 1, lines)
                lines.append(f"{pad}}}")
            case If(cond, inner):
                lines.append(f"{pad}if {cond} {{")
                _format_body(inner, depth + 1, lines)
                lines.append(f"{pad}}}")


def _literal(value: float | int | bool) -> str:
    return str(value).lower() if isinstance(value, bool) else repr(value)


# -- verifier ---------------------------------------------------------------------


def verify(kernel: Kernel) -> None:
    """Raise `KernelError` unless every value is defined once, before use, with the right type."""
    defined: set[str] = set()
    buffers: set[str] = set()
    for p in kernel.params:
        if p.name in defined | buffers:
            raise KernelError(f"{kernel.name}: parameter `{p.name}` declared twice")
        match p:
            case Buffer(name, elem):
                if elem == "bool":
                    raise KernelError(f"{kernel.name}: buffer `{name}` cannot hold bool")
                buffers.add(name)
            case Value(name, type):
                if type == "bool":
                    raise KernelError(f"{kernel.name}: parameter `%{name}` cannot be bool")
                defined.add(name)
    _verify_body(kernel.name, kernel.body, set(defined), defined, buffers)


def _verify_body(
    kernel: str, body: tuple[Op, ...], scope: set[str], every: set[str], buffers: set[str]
) -> None:
    def fail(message: str) -> KernelError:
        return KernelError(f"{kernel}: {message}")

    def use(*values: Value) -> None:
        for v in values:
            if v.name not in scope:
                raise fail(f"{v} used before it is defined")

    def define(v: Value) -> None:
        if v.name in every:
            raise fail(f"{v} defined twice")
        every.add(v.name)
        scope.add(v.name)

    def buffer(b: Buffer) -> None:
        if b.name not in buffers:
            raise fail(f"`{b.name}` is not a buffer parameter")

    def expect(v: Value, type: Scalar, what: str) -> None:
        if v.type != type:
            raise fail(f"{what} must be {type}, got {v} : {v.type}")

    for op in body:
        match op:
            case Const(out, _):
                define(out)
            case ReadSpecial(out, _):
                expect(out, "i32", "special register")
                define(out)
            case Unary(out, name, a):
                use(a)
                if a.type == "bool" or (name in FLOAT_ONLY and a.type != "f32"):
                    raise fail(f"`{name}` does not take {a.type}")
                expect(out, a.type, f"result of `{name}`")
                define(out)
            case Binary(out, name, a, b):
                use(a, b)
                if a.type != b.type:
                    raise fail(f"`{name}` operands differ: {a.type} vs {b.type}")
                if a.type == "bool" or (name in INT_ONLY and a.type != "i32"):
                    raise fail(f"`{name}` does not take {a.type}")
                expect(out, "bool" if name in COMPARE else a.type, f"result of `{name}`")
                define(out)
            case Load(out, buf, index):
                buffer(buf)
                use(index)
                expect(index, "i32", "index")
                expect(out, buf.elem, f"load from `{buf.name}`")
                define(out)
            case Store(buf, index, value):
                buffer(buf)
                use(index, value)
                expect(index, "i32", "index")
                expect(value, buf.elem, f"store to `{buf.name}`")
            case For(var, start, stop, step, inner):
                use(start, stop, step)
                for v in (var, start, stop, step):
                    expect(v, "i32", "loop bound")
                inner_scope = set(scope)
                if var.name in every:
                    raise fail(f"{var} defined twice")
                every.add(var.name)
                inner_scope.add(var.name)
                _verify_body(kernel, inner, inner_scope, every, buffers)
            case If(cond, inner):
                use(cond)
                expect(cond, "bool", "condition")
                _verify_body(kernel, inner, set(scope), every, buffers)
