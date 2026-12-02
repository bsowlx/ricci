"""Host IR: a host function as three-address code with labels and jumps.

Host functions hold the program's control flow. `if`, `while` and `for` become labels and
conditional jumps, and each instruction applies one operator to at most two operands:
`t3 = t1 % t2`. Tensor work stays whole: `t5 = call loss[B=64] p, x, y` calls a Tensor IR
function.
"""

from __future__ import annotations

import math
import struct
from collections.abc import Callable
from dataclasses import dataclass

Constant = int | float | bool | str


def f32(x: float) -> float:
    """`x` rounded to single precision, the precision of an f32."""
    try:
        return struct.unpack("f", struct.pack("f", x))[0]
    except OverflowError:  # beyond the largest f32
        return math.copysign(math.inf, x)


@dataclass(frozen=True, slots=True)
class Var:
    """A variable or a temporary, as opposed to a constant."""

    name: str

    def __str__(self) -> str:
        return self.name


Operand = Var | Constant


@dataclass(frozen=True, slots=True)
class Copy:
    dst: str
    src: Operand


@dataclass(frozen=True, slots=True)
class Unary:
    dst: str
    op: str
    a: Operand


@dataclass(frozen=True, slots=True)
class Binary:
    dst: str
    op: str
    a: Operand
    b: Operand


@dataclass(frozen=True, slots=True)
class Cast:
    dst: str
    a: Operand
    to: str


@dataclass(frozen=True, slots=True)
class GetField:
    """`t = p.w1`; also the transpose `t = x.T`."""

    dst: str
    a: Operand
    name: str


@dataclass(frozen=True, slots=True)
class SetField:
    """`p.w1 = t`: replaces one field of the struct in `target`."""

    target: str
    path: tuple[str, ...]
    src: Operand


@dataclass(frozen=True, slots=True)
class Index:
    """`t = x[i .. j]`; an item with no stop picks one position."""

    dst: str
    a: Operand
    items: tuple[tuple[Operand, Operand | None], ...]


@dataclass(frozen=True, slots=True)
class Struct:
    dst: str
    name: str
    fields: tuple[tuple[str, Operand], ...]


@dataclass(frozen=True, slots=True)
class Call:
    """A built-in, host or tensor function; `dst` is None when the result is unused."""

    dst: str | None
    func: str
    args: tuple[tuple[str | None, Operand], ...]


@dataclass(frozen=True, slots=True)
class Grad:
    """The gradient of `func` at `args` with respect to its parameter `wrt`."""

    dst: str
    func: str
    args: tuple[Operand, ...]
    wrt: str


@dataclass(frozen=True, slots=True)
class Label:
    name: str


@dataclass(frozen=True, slots=True)
class Jump:
    label: str


@dataclass(frozen=True, slots=True)
class Branch:
    """Jump to `label` when `cond` is false, else fall through."""

    cond: Operand
    label: str


@dataclass(frozen=True, slots=True)
class Return:
    value: Operand | None


Instr = (
    Copy
    | Unary
    | Binary
    | Cast
    | GetField
    | SetField
    | Index
    | Struct
    | Call
    | Grad
    | Label
    | Jump
    | Branch
    | Return
)


@dataclass(frozen=True, slots=True)
class Function:
    name: str
    params: tuple[tuple[str, str], ...]
    ret: str | None
    body: tuple[Instr, ...]

    def __str__(self) -> str:
        params = ", ".join(f"{name}: {type}" for name, type in self.params)
        lines = [f"fn {self.name}({params}){f' -> {self.ret}' if self.ret else ''} {{"]
        for instr in self.body:
            lines.append(f"{instr.name}:" if isinstance(instr, Label) else f"  {_format(instr)}")
        lines.append("}")
        return "\n".join(lines)


def format_const(fn: Function) -> str:
    """A lowered `const`: one line, `const N: i32 = 59936`, once its value is folded."""
    match fn.body:
        case (Return(value),) if value is not None and not isinstance(value, Var):
            return f"const {fn.name}: {fn.ret} = {_operand(value)}"
        case _:  # a value known only at run time, such as `zeros(3)`
            steps = str(fn).splitlines()[1:]
            return "\n".join([f"const {fn.name}: {fn.ret} {{", *steps])


def defined(instr: Instr) -> str | None:
    """The variable `instr` assigns, if any."""
    match instr:
        case SetField(target):
            return target
        case Label() | Jump() | Branch() | Return():
            return None
        case _:
            return instr.dst


def substitute(instr: Instr, f: Callable[[Operand], Operand]) -> Instr:
    """`instr` with `f` applied to each operand it reads."""
    match instr:
        case Copy(dst, src):
            return Copy(dst, f(src))
        case Unary(dst, op, a):
            return Unary(dst, op, f(a))
        case Binary(dst, op, a, b):
            return Binary(dst, op, f(a), f(b))
        case Cast(dst, a, to):
            return Cast(dst, f(a), to)
        case GetField(dst, a, name):
            return GetField(dst, f(a), name)
        case SetField(target, path, src):
            return SetField(target, path, f(src))
        case Index(dst, a, items):
            return Index(dst, f(a), tuple((f(i), None if j is None else f(j)) for i, j in items))
        case Struct(dst, name, fields):
            return Struct(dst, name, tuple((k, f(v)) for k, v in fields))
        case Call(dst, func, args):
            return Call(dst, func, tuple((k, f(v)) for k, v in args))
        case Grad(dst, func, args, wrt):
            return Grad(dst, func, tuple(map(f, args)), wrt)
        case Branch(cond, label):
            return Branch(f(cond), label)
        case Return(value):
            return Return(None if value is None else f(value))
        case Label() | Jump():
            return instr


# -- printer ----------------------------------------------------------------------


def _float(v: float) -> str:
    """The fewest digits that give back the same f32: `0.1`, not `0.10000000149011612`."""
    target = f32(v)
    shortest = (f"{target:.{digits}g}" for digits in range(1, 10))
    text = next((t for t in shortest if f32(float(t)) == target), str(target))  # NaN: "nan"
    return text if any(c in text for c in ".en") else f"{text}.0"


def _operand(o: Operand) -> str:
    match o:
        case Var(name):
            return name
        case bool():
            return "true" if o else "false"
        case float():
            return _float(o)
        case str():
            return f'"{o}"'
        case int():
            return str(o)


def _format(instr: Instr) -> str:
    match instr:
        case Copy(dst, src):
            return f"{dst} = {_operand(src)}"
        case Unary(dst, op, a):
            return f"{dst} = {op}{_operand(a)}"
        case Binary(dst, op, a, b):
            return f"{dst} = {_operand(a)} {op} {_operand(b)}"
        case Cast(dst, a, to):
            return f"{dst} = {_operand(a)} as {to}"
        case GetField(dst, a, name):
            return f"{dst} = {_operand(a)}.{name}"
        case SetField(target, path, src):
            return f"{'.'.join((target, *path))} = {_operand(src)}"
        case Index(dst, a, items):
            ranges = [_operand(i) + ("" if j is None else f" .. {_operand(j)}") for i, j in items]
            return f"{dst} = {_operand(a)}[{', '.join(ranges)}]"
        case Struct(dst, name, fields):
            inits = ", ".join(f"{k}: {_operand(v)}" for k, v in fields)
            return f"{dst} = {name} {{ {inits} }}"
        case Call(dst, func, args):
            listed = ", ".join((f"{k}: " if k else "") + _operand(v) for k, v in args)
            call = f"call {func} {listed}".rstrip()
            return call if dst is None else f"{dst} = {call}"
        case Grad(dst, func, args, wrt):
            return f"{dst} = grad {func} {', '.join(map(_operand, args))} wrt {wrt}"
        case Jump(label):
            return f"goto {label}"
        case Branch(cond, label):
            return f"if_false {_operand(cond)} goto {label}"
        case Return(value):
            return "return" if value is None else f"return {_operand(value)}"
        case Label(name):
            return f"{name}:"
