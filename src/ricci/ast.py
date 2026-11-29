"""Abstract syntax tree.

Built from the parse tree: punctuation is gone, every node keeps its span. Nodes are
immutable; later phases annotate them through side tables keyed by node identity.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Literal, cast

from ricci.span import Span

# Dimensions


@dataclass(frozen=True, slots=True)
class DimInt:
    value: int
    span: Span


@dataclass(frozen=True, slots=True)
class DimName:
    name: str
    span: Span


@dataclass(frozen=True, slots=True)
class DimBinary:
    op: Literal["+", "-"]
    left: Dim
    right: Dim
    span: Span


@dataclass(frozen=True, slots=True)
class DimScale:
    factor: int
    dim: Dim
    span: Span


Dim = DimInt | DimName | DimBinary | DimScale

# Types

ScalarName = Literal["f32", "i32", "bool"]


@dataclass(frozen=True, slots=True)
class ScalarType:
    name: ScalarName
    span: Span


@dataclass(frozen=True, slots=True)
class TensorType:
    elem: ScalarName
    dims: tuple[Dim, ...]
    span: Span


@dataclass(frozen=True, slots=True)
class NamedType:
    name: str
    span: Span


Type = ScalarType | TensorType | NamedType

# Expressions


@dataclass(frozen=True, slots=True)
class IntLit:
    value: int
    span: Span


@dataclass(frozen=True, slots=True)
class FloatLit:
    value: float
    span: Span


@dataclass(frozen=True, slots=True)
class BoolLit:
    value: bool
    span: Span


@dataclass(frozen=True, slots=True)
class StrLit:
    value: str
    span: Span


@dataclass(frozen=True, slots=True)
class Name:
    name: str
    span: Span


@dataclass(frozen=True, slots=True)
class Unary:
    op: Literal["-", "!"]
    operand: Expr
    span: Span


@dataclass(frozen=True, slots=True)
class Binary:
    op: str
    left: Expr
    right: Expr
    span: Span


@dataclass(frozen=True, slots=True)
class Arg:
    name: str | None
    value: Expr
    span: Span


@dataclass(frozen=True, slots=True)
class Call:
    func: Expr
    args: tuple[Arg, ...]
    span: Span


@dataclass(frozen=True, slots=True)
class Slice:
    start: Expr
    stop: Expr | None
    span: Span


@dataclass(frozen=True, slots=True)
class Index:
    target: Expr
    items: tuple[Slice, ...]
    span: Span


@dataclass(frozen=True, slots=True)
class Field:
    target: Expr
    name: str
    span: Span


@dataclass(frozen=True, slots=True)
class Cast:
    value: Expr
    to: ScalarName
    span: Span


@dataclass(frozen=True, slots=True)
class FieldInit:
    name: str
    value: Expr
    span: Span


@dataclass(frozen=True, slots=True)
class StructLit:
    name: str
    fields: tuple[FieldInit, ...]
    span: Span


@dataclass(frozen=True, slots=True)
class Grad:
    func: str
    args: tuple[Arg, ...]
    wrt: Name | Field
    span: Span


Expr = (
    IntLit
    | FloatLit
    | BoolLit
    | StrLit
    | Name
    | Unary
    | Binary
    | Call
    | Index
    | Field
    | Cast
    | StructLit
    | Grad
)

# Statements


@dataclass(frozen=True, slots=True)
class Block:
    stmts: tuple[Stmt, ...]
    tail: Expr | None
    span: Span


@dataclass(frozen=True, slots=True)
class Let:
    name: str
    mutable: bool
    type: Type | None
    value: Expr
    span: Span


@dataclass(frozen=True, slots=True)
class Assign:
    target: Name | Field
    value: Expr
    span: Span


@dataclass(frozen=True, slots=True)
class If:
    cond: Expr
    then: Block
    orelse: Block | If | None
    span: Span


@dataclass(frozen=True, slots=True)
class For:
    var: str
    start: Expr
    stop: Expr
    body: Block
    span: Span


@dataclass(frozen=True, slots=True)
class While:
    cond: Expr
    body: Block
    span: Span


@dataclass(frozen=True, slots=True)
class Return:
    value: Expr | None
    span: Span


@dataclass(frozen=True, slots=True)
class ExprStmt:
    expr: Expr
    span: Span


Stmt = Let | Assign | If | For | While | Return | ExprStmt

# Items


@dataclass(frozen=True, slots=True)
class Param:
    name: str
    type: Type
    span: Span


@dataclass(frozen=True, slots=True)
class Const:
    name: str
    type: Type | None
    value: Expr
    span: Span


@dataclass(frozen=True, slots=True)
class Struct:
    name: str
    fields: tuple[Param, ...]
    span: Span


@dataclass(frozen=True, slots=True)
class Fn:
    name: str
    dims: tuple[str, ...]
    params: tuple[Param, ...]
    ret: Type | None
    body: Block
    span: Span


@dataclass(frozen=True, slots=True)
class Extern:
    name: str
    dims: tuple[str, ...]
    params: tuple[Param, ...]
    ret: Type | None
    span: Span


Item = Const | Struct | Fn | Extern


@dataclass(frozen=True, slots=True)
class Program:
    items: tuple[Item, ...]
    span: Span


# Printing


def source(node: Expr | Type | Dim) -> str:
    """Render an expression, type or dimension as Ricci source, e.g. `((x @ w) + b)`.

    Every unary and binary expression is parenthesised, so the grouping is always explicit.
    """
    match node:
        case IntLit(v) | DimInt(v):
            return str(v)
        case FloatLit(v):
            return repr(v)
        case BoolLit(v):
            return "true" if v else "false"
        case StrLit(v):
            return f'"{v}"'
        case Name(n) | DimName(n) | ScalarType(n) | NamedType(n):
            return n
        case Unary(op, e):
            return f"({op}{source(e)})"
        case Binary(op, a, b):
            return f"({source(a)} {op} {source(b)})"
        case DimBinary(op, a, b):
            right = f"({source(b)})" if isinstance(b, DimBinary) else source(b)
            return f"{source(a)} {op} {right}"
        case DimScale(k, d):
            return f"{k} * ({source(d)})" if isinstance(d, DimBinary) else f"{k} * {source(d)}"
        case TensorType(elem, dims):
            return f"{elem}[{', '.join(source(d) for d in dims)}]"
        case Call(func, args):
            return f"{source(func)}({_args(args)})"
        case Field(target, name):
            return f"{source(target)}.{name}"
        case Cast(value, to):
            return f"({source(value)} as {to})"
        case Index(target, items):
            ranges = [source(i.start) + (f" .. {source(i.stop)}" if i.stop else "") for i in items]
            return f"{source(target)}[{', '.join(ranges)}]"
        case StructLit(name, inits):
            return f"{name} {{ {', '.join(f'{i.name}: {source(i.value)}' for i in inits)} }}"
        case Grad(func, args, wrt):
            return f"grad {func}({_args(args)}) wrt {source(wrt)}"


def _args(args: tuple[Arg, ...]) -> str:
    return ", ".join((f"{a.name}: " if a.name else "") + source(a.value) for a in args)


def tree(node: object, indent: str = "") -> str:
    """Render a node with each child on its own line, indented under its parent.

    `let x = 2 * 3 + 4;` becomes `let x`, then `binary +` one level in, then `binary *` and `4`
    under it: operands sit below their operator, so precedence is visible.
    """
    match node:
        case IntLit() | FloatLit() | BoolLit() | StrLit() | Name():
            return indent + source(node)
        case Field(Name(target), name):
            return f"{indent}{target}.{name}"
        case Arg(None, value) | ExprStmt(value):
            return tree(value, indent)
        case Call(Name(f), args):
            return "\n".join([f"{indent}call {f}", *(tree(a, indent + "  ") for a in args)])
        case _:
            pass
    head = type(node).__name__.lower()
    children: list[object] = []
    for f in fields(cast(Program, node)):
        value: object = getattr(node, f.name)
        if f.name == "span" or value is None or value is False or value == ():
            continue
        if value is True:
            head = head.replace("let", "let mut")
        elif isinstance(value, (str, int)):
            head += f" {value}"
        elif isinstance(value, (ScalarType, TensorType, NamedType)):
            head += (" -> " if f.name == "ret" else ": ") + source(value)
        elif isinstance(value, tuple):
            items = cast(tuple[object, ...], value)
            if all(isinstance(v, str) for v in items):
                head += f"<{', '.join(map(str, items))}>"
            else:
                children.extend(items)
        else:
            children.append(value)
    return "\n".join([indent + head, *(tree(c, indent + "  ") for c in children)])
