"""Collect declarations, then bind lexical names in the immutable AST."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from ricci import ast
from ricci.diagnostics import Diagnostics
from ricci.print_source import format_type

Declaration = ast.Item | ast.Param | ast.Let | ast.For
Use = ast.Expr | ast.DimName | ast.NamedType | ast.Arg | ast.FieldInit
Role = Literal["value", "dimension", "type"]
INFERRED = "<inferred>"  # The type and shape pass fills in computed expression types.

# Signatures from SPEC.md, section 5. Operators are syntax, not global names.
_BUILTINS = {
    "relu": "F[s] -> F[s]",
    "exp": "F[s] -> F[s]",
    "log": "F[s] -> F[s]",
    "tanh": "F[s] -> F[s]",
    "sigmoid": "F[s] -> F[s]",
    "sqrt": "F[s] -> F[s]",
    "sum": "T[s] -> T or T[reduced]",
    "max": "T[s] -> T or T[reduced]",
    "mean": "T[s] -> T or T[reduced]",
    "softmax": "F[s] -> F[s]",
    "log_softmax": "F[s] -> F[s]",
    "one_hot": "(i32[n], Dim) -> f32[n, k]",
    "zeros": "(Dim, ...) -> f32[...]",
    "randn": "(Dim, ...) -> f32[...]",
    "load_mnist_images": "(string, Dim) -> f32[n, 784]",
    "load_mnist_labels": "(string, Dim) -> i32[n]",
    "print": "(...) -> ()",
}


@dataclass(slots=True)
class Symbol:
    name: str
    kind: str
    type: str
    scope: str
    declaration: Declaration | None


@dataclass
class Symbols:
    # Keep the program alive while its node identities serve as binding keys.
    program: ast.Program
    declarations: list[Symbol] = field(default_factory=list[Symbol])
    bindings: dict[int, Symbol] = field(default_factory=dict[int, Symbol])

    def format(self) -> str:
        """The symbol table, one declaration per row; built-ins are left out."""
        rows = [("name", "kind", "type", "scope")]
        rows += [(s.name, s.kind, s.type, s.scope) for s in self.declarations if s.declaration]
        widths = [max(len(row[i]) for row in rows) for i in range(3)]
        return "\n".join(
            "  ".join(cell.ljust(w) for cell, w in zip(row[:3], widths, strict=True))
            + "  "
            + row[3]
            for row in rows
        )


class Scope:
    def __init__(self, name: str, parent: Scope | None = None):
        self.name = f"{parent.name}/{name}" if parent else name
        self.parent = parent
        self.names: dict[str, Symbol] = {}

    def lookup(self, name: str) -> Symbol | None:
        scope: Scope | None = self
        while scope is not None:
            if name in scope.names:
                return scope.names[name]
            scope = scope.parent
        return None


def resolve(program: ast.Program, diagnostics: Diagnostics) -> Symbols:
    resolver = _Resolver(program, diagnostics)
    for item in program.items:
        resolver.collect(item)
    for item in program.items:
        resolver.signature(item)
    for item in program.items:
        resolver.item(item)
    return resolver.table


class _Resolver:
    def __init__(self, program: ast.Program, diagnostics: Diagnostics):
        self.table = Symbols(program=program)
        self.diagnostics = diagnostics
        self.globals = Scope("global")
        self.members: dict[int, Scope] = {}
        self.pending_constants: dict[str, ast.Const] = {}
        self.declare(self.globals, "string", "Type", "string", None)
        for name, signature in _BUILTINS.items():
            self.declare(self.globals, name, "Builtin", signature, None)

    def declare(
        self, scope: Scope, name: str, kind: str, ty: str, decl: Declaration | None
    ) -> None:
        if name in scope.names:
            assert decl is not None
            self.diagnostics.error("E0302", f"duplicate declaration of `{name}`", decl.span)
            return
        symbol = Symbol(name, kind, ty, scope.name, decl)
        scope.names[name] = symbol
        self.table.declarations.append(symbol)

    def collect(self, item: ast.Item) -> None:
        g = self.globals
        if isinstance(item, ast.Const):
            ty = format_type(item.type) if item.type else INFERRED
            if item.name not in g.names:
                self.pending_constants[item.name] = item
            self.declare(g, item.name, "Const", ty, item)
        elif isinstance(item, ast.Struct):
            self.declare(g, item.name, "Struct", item.name, item)
        else:
            ret = format_type(item.ret) if item.ret else "()"
            args = ", ".join(format_type(p.type) for p in item.params)
            dims = "<" + ", ".join(item.dims) + ">" if item.dims else ""
            kind = "Extern" if isinstance(item, ast.Extern) else "Fn"
            self.declare(g, item.name, kind, f"{dims}({args}) -> {ret}", item)

    def signature(self, item: ast.Item) -> None:
        if isinstance(item, ast.Struct):
            fields = Scope(item.name, self.globals)
            self.members[id(item)] = fields
            for f in item.fields:
                self.declare(fields, f.name, "Field", format_type(f.type), f)
        elif isinstance(item, (ast.Fn, ast.Extern)):
            generics = Scope(item.name, self.globals)
            for dim in item.dims:
                self.declare(generics, dim, "Dim", "Dim", item)
            params = Scope("params", generics)
            self.members[id(item)] = params
            for p in item.params:
                self.declare(params, p.name, "Param", format_type(p.type), p)

    def bind(self, scope: Scope, use: Use, name: str, role: Role = "value") -> Symbol | None:
        symbol = scope.lookup(name)
        if symbol is None:
            self.diagnostics.error("E0301", f"cannot find `{name}` in this scope", use.span)
            return None
        if symbol.kind == "Const":
            self.constant(name)
        if role == "dimension":
            if symbol.kind != "Dim" and not (
                symbol.kind == "Const" and symbol.type in {"i32", INFERRED}
            ):
                self.diagnostics.error(
                    "E0304", f"expected dimension, found {symbol.kind.lower()} `{name}`", use.span
                )
                return None
        elif symbol.kind == "Dim":
            self.diagnostics.error("E0304", f"expected {role}, found dimension `{name}`", use.span)
            return None
        elif role == "type" and symbol.kind not in {"Struct", "Type"}:
            self.diagnostics.error("E0301", f"cannot find type `{name}` in this scope", use.span)
            return None
        self.table.bindings[id(use)] = symbol
        return symbol

    def constant(self, name: str) -> None:
        # An earlier shape can refer to a later integer constant or an alias.
        item = self.pending_constants.pop(name, None)
        if item:
            self.type(item.type, self.globals)
            inferred = self.expr(item.value, self.globals)
            if item.type is None:
                self.globals.names[name].type = inferred

    def item(self, item: ast.Item) -> None:
        if isinstance(item, ast.Const):
            if self.globals.names[item.name].declaration is item:
                self.constant(item.name)
            else:
                self.type(item.type, self.globals)
                self.expr(item.value, self.globals)
        elif isinstance(item, ast.Struct):
            for f in item.fields:
                self.type(f.type, self.globals)
        else:
            params = self.members[id(item)]
            for p in item.params:
                self.type(p.type, params)
            self.type(item.ret, params)
            if isinstance(item, ast.Fn):
                self.block(item.body, params)

    def type(self, ty: ast.Type | None, scope: Scope) -> None:
        if isinstance(ty, ast.NamedType):
            self.bind(scope, ty, ty.name, "type")
        elif isinstance(ty, ast.TensorType):
            for dim in ty.dims:
                self.dim(dim, scope)

    def dim(self, dim: ast.Dim, scope: Scope) -> None:
        match dim:
            case ast.DimName(name):
                self.bind(scope, dim, name, "dimension")
            case ast.DimBinary(_, left, right):
                self.dim(left, scope)
                self.dim(right, scope)
            case ast.DimScale(_, term):
                self.dim(term, scope)
            case ast.DimInt():
                pass

    def block(self, block: ast.Block, parent: Scope) -> None:
        scope = Scope(f"block@{block.span.line}:{block.span.col}", parent)
        for stmt in block.stmts:
            self.stmt(stmt, scope)
        if block.tail:
            self.expr(block.tail, scope)

    def stmt(self, stmt: ast.Stmt, scope: Scope) -> None:
        match stmt:
            case ast.Let(name, _, ty, value):
                self.type(ty, scope)
                inferred = self.expr(value, scope)
                self.declare(scope, name, "Local", format_type(ty) if ty else inferred, stmt)
            case ast.Assign(target, value):
                self.expr(target, scope)
                self.expr(value, scope)
            case ast.If(cond, then, other):
                self.expr(cond, scope)
                self.block(then, scope)
                if isinstance(other, ast.Block):
                    self.block(other, scope)
                elif other:
                    self.stmt(other, scope)
            case ast.While(cond, body):
                self.expr(cond, scope)
                self.block(body, scope)
            case ast.For(var, start, stop, body):
                self.expr(start, scope)
                self.expr(stop, scope)
                loop = Scope(f"for@{stmt.span.line}:{stmt.span.col}", scope)
                self.declare(loop, var, "Loop", "i32", stmt)
                self.block(body, loop)
            case ast.Return(value):
                if value:
                    self.expr(value, scope)
            case ast.ExprStmt(value):
                self.expr(value, scope)

    def member(self, owner: str, use: Use, name: str) -> Symbol | None:
        member = self.members[id(self.globals.names[owner].declaration)].names.get(name)
        if member:
            self.table.bindings[id(use)] = member
        elif not isinstance(use, ast.Arg):
            self.diagnostics.error("E0301", f"cannot find field `{name}` in `{owner}`", use.span)
        return member

    def args(self, fn: Symbol | None, args: tuple[ast.Arg, ...], scope: Scope) -> None:
        for i, arg in enumerate(args):
            role: Role = "value"
            if fn and fn.kind == "Builtin":
                if fn.name in {"zeros", "randn"}:
                    role = "dimension"
                elif fn.name in {"one_hot", "load_mnist_images", "load_mnist_labels"}:
                    dimension = "k" if fn.name == "one_hot" else "n"
                    if arg.name == dimension or (arg.name is None and i == 1):
                        role = "dimension"
            elif fn and fn.kind in {"Fn", "Extern"} and arg.name:
                self.member(fn.name, arg, arg.name)
            self.expr(arg.value, scope, role)

    def expr(self, expr: ast.Expr, scope: Scope, role: Role = "value") -> str:
        match expr:
            case ast.Name(name):
                symbol = self.bind(scope, expr, name, role)
                return symbol.type if symbol else INFERRED
            case ast.Field(target, name):
                owner = self.expr(target, scope)
                if owner in self.globals.names and self.globals.names[owner].kind == "Struct":
                    f = self.member(owner, expr, name)
                    return f.type if f else INFERRED
            case ast.StructLit(name, fields):
                symbol = self.bind(scope, expr, name, "type")
                for f in fields:
                    if symbol and symbol.kind == "Struct":
                        self.member(name, f, f.name)
                    self.expr(f.value, scope)
                return name
            case ast.Call(func, args):
                self.expr(func, scope)
                fn = self.table.bindings.get(id(func))
                self.args(fn, args, scope)
                if fn and isinstance(fn.declaration, (ast.Fn, ast.Extern)) and fn.declaration.ret:
                    return format_type(fn.declaration.ret)
            case ast.Grad(name, args, target):
                self.args(self.bind(scope, expr, name), args, scope)
                return self.expr(target, scope)
            case ast.Binary(op, left, right):
                a = self.expr(left, scope, role)
                b = self.expr(right, scope, role)
                if op in {"==", "!=", "<", "<=", ">", ">=", "&&", "||"}:
                    return "bool"
                if a == b and a in {"i32", "f32"}:
                    return a
            case ast.Unary(_, operand):
                return self.expr(operand, scope, role)
            case ast.Cast(value, to):
                source = self.expr(value, scope)
                if source in {"i32", "f32", "bool"}:
                    return to
            case ast.Index(target, indices):
                self.expr(target, scope)
                for i in indices:
                    self.expr(i.start, scope)
                    if i.stop:
                        self.expr(i.stop, scope)
            case ast.IntLit():
                return "i32"
            case ast.FloatLit():
                return "f32"
            case ast.StrLit():
                return "string"
            case ast.BoolLit():
                return "bool"
        return INFERRED
