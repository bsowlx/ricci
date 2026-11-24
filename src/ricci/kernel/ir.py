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
Special = Literal["tid.x", "tid.y", "ntid.x", "ctaid.x", "ctaid.y", "nctaid.x", "laneid"]
Space = Literal["global", "shared"]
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
    """An array: a kernel parameter in global memory, or the block's own shared memory.

    Shared memory is small and fast, and every thread of a block sees the same copy.
    Only shared buffers have a `size`, in elements.
    """

    name: str
    elem: Scalar
    space: Space = "global"
    size: int = 0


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
class Fma:
    """`a * b + c` with a single rounding."""

    out: Value
    a: Value
    b: Value
    c: Value


@dataclass(frozen=True, slots=True)
class Shuffle:
    """Read `a` from the lane whose id is this lane's id XOR `mask`.

    One butterfly step inside a warp: after masks 16, 8, 4, 2, 1 every lane has seen every
    other lane's value. All 32 lanes of the warp must reach it together.
    """

    out: Value
    a: Value
    mask: int


@dataclass(frozen=True, slots=True)
class Barrier:
    """Wait until every thread of the block gets here. All of them must reach it."""


@dataclass(frozen=True, slots=True)
class Carry:
    """A value handed from each round of a loop to the next, like MLIR's `iter_args`.

    Inside the body it is `acc`. The first round sees `init`, each later round sees the
    `next` of the round before, and after the loop the last `next` is `out`.
    """

    acc: Value
    init: Value
    next: Value
    out: Value


@dataclass(frozen=True, slots=True)
class For:
    """`var` runs from `start` while `var < stop`, adding `step` each time."""

    var: Value
    start: Value
    stop: Value
    step: Value
    body: tuple[Op, ...]
    carry: Carry | None = None


@dataclass(frozen=True, slots=True)
class If:
    cond: Value
    body: tuple[Op, ...]


Op = Const | ReadSpecial | Unary | Binary | Fma | Shuffle | Barrier | Load | Store | For | If
Param = Buffer | Value


@dataclass(frozen=True, slots=True)
class Kernel:
    name: str
    params: tuple[Param, ...]
    body: tuple[Op, ...]
    shared: tuple[Buffer, ...] = ()

    def __str__(self) -> str:
        return format_kernel(self)


# -- builder ----------------------------------------------------------------------


@dataclass(slots=True)
class Fold:
    """What `Builder.fold` hands its body: set `next` there, read `result` after the loop."""

    index: Value
    acc: Value
    next: Value | None = None
    out: Value | None = None

    @property
    def result(self) -> Value:
        if self.out is None:
            raise KernelError("fold result read inside its own loop")
        return self.out


class Builder:
    """Builds a kernel step by step; `with b.loop(...)` and `with b.when(...)` nest."""

    def __init__(self, name: str) -> None:
        self.name = name
        self._params: list[Param] = []
        self._shared: list[Buffer] = []
        self._blocks: list[list[Op]] = [[]]
        self._count = 0

    def buffer(self, name: str, elem: Scalar = "f32") -> Buffer:
        buf = Buffer(name, elem)
        self._params.append(buf)
        return buf

    def shared(self, name: str, size: int, elem: Scalar = "f32") -> Buffer:
        buf = Buffer(name, elem, "shared", size)
        self._shared.append(buf)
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

    def fma(self, a: Value, b: Value, c: Value) -> Value:
        return self._add(lambda out: Fma(out, a, b, c), a.type)

    def barrier(self) -> None:
        self._blocks[-1].append(Barrier())

    def shuffle_xor(self, a: Value, mask: int) -> Value:
        return self._add(lambda out: Shuffle(out, a, mask), a.type)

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
    def fold(
        self, start: Value, stop: Value, step: Value, init: Value, name: str = ""
    ) -> Generator[Fold, None, None]:
        """A loop that carries one value from round to round; see `Carry`."""
        fold = Fold(self._fresh("i32", name), self._fresh(init.type))
        self._blocks.append([])
        yield fold
        body = self._blocks.pop()
        if fold.next is None:
            raise KernelError("fold body never set `next`")
        fold.out = self._fresh(init.type)
        carry = Carry(fold.acc, init, fold.next, fold.out)
        self._blocks[-1].append(For(fold.index, start, stop, step, tuple(body), carry))

    @contextmanager
    def when(self, cond: Value) -> Generator[None, None, None]:
        self._blocks.append([])
        yield
        body = self._blocks.pop()
        self._blocks[-1].append(If(cond, tuple(body)))

    def build(self) -> Kernel:
        kernel = Kernel(self.name, tuple(self._params), tuple(self._blocks[0]), tuple(self._shared))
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
    lines += [f"  shared {s.name}[{s.size}]: {s.elem}" for s in kernel.shared]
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
            case Fma(out, a, b, c):
                lines.append(f"{pad}{out} = fma {a}, {b}, {c}")
            case Shuffle(out, a, mask):
                lines.append(f"{pad}{out} = shuffle.xor {a}, {mask}")
            case Barrier():
                lines.append(f"{pad}barrier")
            case Load(out, buf, index):
                lines.append(f"{pad}{out} = load {buf.name}[{index}]")
            case Store(buf, index, value):
                lines.append(f"{pad}store {buf.name}[{index}], {value}")
            case For(var, start, stop, step, inner, carry):
                head = f"for {var} = {start} to {stop} step {step}"
                if carry:
                    head = f"{carry.out} = {head} carry({carry.acc} = {carry.init})"
                lines.append(f"{pad}{head} {{")
                _format_body(inner, depth + 1, lines)
                if carry:
                    lines.append(f"{pad}  yield {carry.next}")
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

    def fail(message: str) -> KernelError:
        return KernelError(f"{kernel.name}: {message}")

    for p in (*kernel.params, *kernel.shared):
        if p.name in defined | buffers:
            raise fail(f"`{p.name}` declared twice")
        match p:
            case Buffer(name, elem, space, size):
                if elem == "bool":
                    raise fail(f"buffer `{name}` cannot hold bool")
                if (space == "shared") != (p in kernel.shared):
                    raise fail(f"buffer `{name}`: parameters are global, the rest shared")
                if space == "shared" and size <= 0:
                    raise fail(f"shared buffer `{name}` needs a size")
                buffers.add(name)
            case Value(name, type):
                if type == "bool":
                    raise fail(f"parameter `%{name}` cannot be bool")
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

    def define(v: Value, into: set[str] = scope) -> None:
        if v.name in every:
            raise fail(f"{v} defined twice")
        every.add(v.name)
        into.add(v.name)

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
            case Fma(out, a, b, c):
                use(a, b, c)
                for v in (out, a, b, c):
                    expect(v, "f32", "`fma` operand")
                define(out)
            case Barrier():
                pass
            case Shuffle(out, a, mask):
                use(a)
                if a.type == "bool":
                    raise fail("`shuffle` does not take bool")
                if not 0 < mask < 32:
                    raise fail(f"shuffle mask {mask} is outside a warp")
                expect(out, a.type, "result of `shuffle`")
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
            case For(var, start, stop, step, inner, carry):
                use(start, stop, step)
                for v in (var, start, stop, step):
                    expect(v, "i32", "loop bound")
                inner_scope = set(scope)
                define(var, inner_scope)
                if carry:
                    use(carry.init)
                    for v in (carry.acc, carry.next, carry.out):
                        expect(v, carry.init.type, "carried value")
                    define(carry.acc, inner_scope)
                _verify_body(kernel, inner, inner_scope, every, buffers)
                if carry:
                    if carry.next.name not in inner_scope:
                        raise fail(f"{carry.next} is not defined at the end of the loop body")
                    define(carry.out)
            case If(cond, inner):
                use(cond)
                expect(cond, "bool", "condition")
                _verify_body(kernel, inner, set(scope), every, buffers)
