"""Constant folding: compute at compile time what does not depend on run time.

One pass over the instructions, in order:

- propagation: a variable assigned once, to a constant, is replaced by that constant
  wherever it is read;
- folding: an operator whose operands are all constants is replaced by its result;
- a branch on a constant either always jumps or never does;
- finally the assignments whose every use was replaced are dropped, and so is the code no
  path reaches any more, such as the body of `while false`.

Assigned once is what makes this safe without a data-flow analysis: lowering puts every
definition before its uses, so the one value is the only value. Results match the run time:
i32 wraps around at 32 bits, `/` rounds towards zero, `%` takes the sign of the dividend and
f32 rounds each step to single precision. Division by zero is left to the run time.
"""

from __future__ import annotations

import math
import operator
from collections import Counter
from collections.abc import Callable
from dataclasses import replace

from ricci.host import ir
from ricci.host.ir import Constant, Operand, Var, f32

_ARITHMETIC: dict[str, Callable[[float, float], float]] = {
    "+": operator.add,
    "-": operator.sub,
    "*": operator.mul,
    "/": lambda a, b: a / b,
    "%": math.fmod,
}
_COMPARE: dict[str, Callable[[float, float], bool]] = {
    "==": operator.eq,
    "!=": operator.ne,
    "<": operator.lt,
    ">": operator.gt,
    "<=": operator.le,
    ">=": operator.ge,
}
_LOGIC: dict[str, Callable[[bool, bool], bool]] = {
    "&&": lambda a, b: a and b,
    "||": lambda a, b: a or b,
    "==": operator.eq,
    "!=": operator.ne,
}


def fold(fn: ir.Function) -> ir.Function:
    assigned = Counter(name for name, _ in fn.params)
    assigned.update(name for i in fn.body if (name := ir.defined(i)))
    known: dict[str, Constant] = {}

    def propagate(o: Operand) -> Operand:
        return known.get(o.name, o) if isinstance(o, Var) else o

    body: list[ir.Instr] = []
    for instr in fn.body:
        instr = ir.substitute(instr, propagate)
        if isinstance(instr, ir.Unary | ir.Binary | ir.Cast):
            value = _evaluate(instr)
            instr = instr if value is None else ir.Copy(instr.dst, value)
        match instr:
            case ir.Copy(dst, src) if not isinstance(src, Var) and assigned[dst] == 1:
                known[dst] = src
            case ir.Branch(True):
                continue  # never jumps
            case ir.Branch(False, label):
                instr = ir.Jump(label)
            case _:
                pass
        body.append(instr)
    body = [i for i in body if not (isinstance(i, ir.Copy) and i.dst in known)]
    return replace(fn, body=tuple(_reachable(body)))


def _reachable(body: list[ir.Instr]) -> list[ir.Instr]:
    """The instructions some path from the start reaches, without needless jumps and labels."""
    at = {instr.name: n for n, instr in enumerate(body) if isinstance(instr, ir.Label)}
    seen: set[int] = set()
    todo = [0]
    while todo:
        n = todo.pop()
        if n in seen or n == len(body):
            continue
        seen.add(n)
        match body[n]:
            case ir.Jump(label):
                todo.append(at[label])
            case ir.Branch(_, label):
                todo += [at[label], n + 1]
            case ir.Return():
                pass
            case _:
                todo.append(n + 1)
    kept = [instr for n, instr in enumerate(body) if n in seen]
    kept = [  # a jump to the very next line does nothing
        instr
        for n, instr in enumerate(kept)
        if not (isinstance(instr, ir.Jump) and kept[n + 1 : n + 2] == [ir.Label(instr.label)])
    ]
    targets = {instr.label for instr in kept if isinstance(instr, ir.Jump | ir.Branch)}
    return [i for i in kept if not isinstance(i, ir.Label) or i.name in targets]


def _evaluate(instr: ir.Unary | ir.Binary | ir.Cast) -> Constant | None:
    """The value of `instr` if its operands are constants and it can safely run now."""
    match instr:
        case ir.Unary(_, "!", bool(a)):
            return not a
        case ir.Unary(_, "-", int(a)) if not isinstance(a, bool):
            return _i32(-a)
        case ir.Unary(_, "-", float(a)):
            return -a
        case ir.Binary(_, op, a, b) if not isinstance(a, Var | str) and type(a) is type(b):
            assert not isinstance(b, Var | str)
            return _binary(op, a, b)
        case ir.Cast(_, a, to) if not isinstance(a, Var | str):
            return _cast(a, to)
        case _:
            return None  # an operand is only known at run time


def _binary(op: str, a: int | float | bool, b: int | float | bool) -> Constant | None:
    if isinstance(a, bool) and isinstance(b, bool):
        return _LOGIC[op](a, b) if op in _LOGIC else None
    if isinstance(a, float):
        a, b = f32(a), f32(b)
    if op in _COMPARE:
        return _COMPARE[op](a, b)
    if op not in _ARITHMETIC or (op in ("/", "%") and b == 0):
        return None
    value = _ARITHMETIC[op](a, b)
    if isinstance(a, float):
        return f32(value)
    return _i32(int(value))  # `/` divides, then rounds towards zero, as at run time


def _cast(a: int | float | bool, to: str) -> Constant | None:
    if to == "bool":
        return a != 0
    if to == "f32":
        return f32(float(a))
    if isinstance(a, float) and not -(2**31) <= a < 2**31:
        return None  # no i32 holds it, or it is NaN
    return int(a)


def _i32(v: int) -> int:
    """`v` wrapped around to 32 bits, as i32 arithmetic does."""
    return (v + 2**31) % 2**32 - 2**31
