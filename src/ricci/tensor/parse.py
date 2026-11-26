"""Read Tensor IR back from its text form: `parse(str(f)) == [f]` for any valid `f`.

Tests and examples can then be written as IR text. Each step is checked as it is read, so
an error names the line it is on.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import get_args

from ricci.tensor.ir import (
    Binary,
    BinaryOp,
    Cast,
    Const,
    Elem,
    Function,
    IRError,
    Matmul,
    OneHot,
    Op,
    Reduce,
    ReduceOp,
    Reshape,
    Slice,
    TensorType,
    Transpose,
    Unary,
    UnaryOp,
    Value,
    infer,
    verify,
)

UNARY: dict[str, UnaryOp] = {op: op for op in get_args(UnaryOp)}
BINARY: dict[str, BinaryOp] = {op: op for t in get_args(BinaryOp) for op in get_args(t)}
REDUCE: dict[str, ReduceOp] = {op: op for op in get_args(ReduceOp)}
ELEMS: dict[str, Elem] = {e: e for e in get_args(Elem)}

TYPE = r"(?:f32|i32|bool)(?:\[[^\]]*\])?"
HEADER = re.compile(r"fn (?P<name>[^(]+)\((?P<params>.*)\) -> (?P<ret>.+) \{")
PARAM = re.compile(rf"(?P<name>[\w.]+): (?P<type>{TYPE})")
STEP = re.compile(r"(?P<out>[\w.]+) = (?P<op>\w+)(?: (?P<args>.*?))? : (?P<type>.+)")
RETURN = re.compile(r"return (?P<values>.+)")
AXIS = re.compile(r"axis (?P<axis>\d+)")


def parse(text: str) -> list[Function]:
    """Every function in `text`, in order, each one verified."""
    functions: list[Function] = []
    current: _Open | None = None
    for number, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        try:
            if current is None:
                current = _header(line)
            elif line == "}":
                functions.append(current.close())
                current = None
            else:
                current.step(line)
        except IRError as e:
            raise IRError(f"line {number}: {e}") from None
    if current is not None:
        raise IRError(f"`{current.name}` has no closing `}}`")
    return functions


def parse_type(text: str) -> TensorType:
    match = re.fullmatch(r"(?P<elem>f32|i32|bool)(?:\[(?P<dims>[^\]]*)\])?", text)
    if match is None:
        raise IRError(f"`{text}` is not a type")
    try:
        shape = tuple(int(d) for d in match["dims"].split(", ")) if match["dims"] else ()
    except ValueError:
        raise IRError(f"`{text}` is not a type") from None
    return TensorType(ELEMS[match["elem"]], shape)


def parse_literal(text: str, elem: Elem) -> float | int | bool:
    try:
        match elem:
            case "f32":
                return float(text)
            case "i32":
                return int(text)
            case "bool":
                return {"true": True, "false": False}[text]
    except (ValueError, KeyError):
        raise IRError(f"`{text}` is not a literal of type {elem}") from None


def _header(line: str) -> _Open:
    match = HEADER.fullmatch(line)
    if match is None:
        raise IRError(f"expected `fn`, found `{line}`")
    current = _Open(match["name"], _types(match["ret"]))
    for text in re.split(r", (?=[\w.]+: )", match["params"]) if match["params"] else []:
        param = PARAM.fullmatch(text)
        if param is None:
            raise IRError(f"`{text}` is not a parameter")
        current.define(Value(param["name"], parse_type(param["type"])))
        current.params.append(current.values[param["name"]])
    return current


def _types(text: str) -> list[TensorType]:
    if text.startswith("(") and text.endswith(")"):
        text = text[1:-1]
    return [parse_type(t) for t in re.split(r", (?=f32|i32|bool)", text)]


@dataclass
class _Open:
    """A function whose closing `}` has not been read yet."""

    name: str
    ret: list[TensorType]
    params: list[Value] = field(default_factory=list[Value])
    values: dict[str, Value] = field(default_factory=dict[str, Value])
    body: list[Op] = field(default_factory=list[Op])
    results: tuple[Value, ...] | None = None

    def define(self, v: Value) -> None:
        if v.name in self.values:
            raise IRError(f"`{v}` defined twice")
        self.values[v.name] = v

    def value(self, name: str) -> Value:
        if name not in self.values:
            raise IRError(f"`{name}` is not defined")
        return self.values[name]

    def step(self, line: str) -> None:
        if self.results is not None:
            raise IRError("nothing may follow `return`")
        if match := STEP.fullmatch(line):
            out = Value(match["out"], parse_type(match["type"]))
            op = self._op(match["op"], out, match["args"].split(", ") if match["args"] else [])
            expected = infer(op)
            if expected != out.type:
                raise IRError(f"`{out}` is {out.type}, but `{match['op']}` gives {expected}")
            self.define(out)
            self.body.append(op)
        elif match := RETURN.fullmatch(line):
            self.results = tuple(self.value(v) for v in match["values"].split(", "))
        else:
            raise IRError(f"cannot read `{line}`")

    def close(self) -> Function:
        if self.results is None:
            raise IRError(f"`{self.name}` has no `return`")
        returned = [r.type for r in self.results]
        if returned != self.ret:
            have = ", ".join(map(str, returned))
            want = ", ".join(map(str, self.ret))
            raise IRError(f"`{self.name}` returns {have}, but its header says {want}")
        function = Function(self.name, tuple(self.params), tuple(self.body), self.results)
        verify(function)
        return function

    def _op(self, name: str, out: Value, args: list[str]) -> Op:
        def take(n: int) -> list[str]:
            if len(args) != n:
                raise IRError(f"`{name}` takes {n} operands, got {len(args)}")
            return args

        def integer(text: str) -> int:
            if not text.isdigit():
                raise IRError(f"`{name}` needs a number, got `{text}`")
            return int(text)

        v, shape = self.value, out.type.shape
        if name == "const":
            return Const(out, parse_literal(take(1)[0], out.type.elem), shape)
        if op := UNARY.get(name):
            return Unary(out, op, v(take(1)[0]))
        if op := BINARY.get(name):
            a, b = take(2)
            return Binary(out, op, v(a), v(b))
        if op := REDUCE.get(name):
            if len(args) == 1:
                return Reduce(out, op, v(args[0]), None)
            a, axis = take(2)
            if (found := AXIS.fullmatch(axis)) is None:
                raise IRError(f"expected `axis N`, found `{axis}`")
            return Reduce(out, op, v(a), int(found["axis"]))
        match name:
            case "matmul":
                a, b = take(2)
                return Matmul(out, v(a), v(b))
            case "transpose":
                return Transpose(out, v(take(1)[0]))
            case "reshape":
                return Reshape(out, v(take(1)[0]), shape)
            case "cast":
                return Cast(out, v(take(1)[0]), out.type.elem)
            case "one_hot":
                a, depth = take(2)
                return OneHot(out, v(a), integer(depth))
            case "slice":
                a, start = take(2)
                if not shape:
                    raise IRError("`slice` gives a tensor, not a scalar")
                return Slice(out, v(a), v(start), shape[0])
            case _:
                raise IRError(f"unknown op `{name}`")
