"""Lowering: a checked host function, with concrete dimensions, to Host IR.

- `if`, `while` and `for` become labels and jumps;
- each operator gets its own instruction, its result a temporary `t1`, `t2`, ...;
- a name declared twice in one function gets a suffix: the second `x` is `x.1`;
- a `const` is replaced by its initialiser, which `fold` then computes;
- a call names the specialisation it runs, such as `loss[B=64]`.

Lowering is deliberately naive; `fold` cleans up after it.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

from ricci import ast
from ricci.checker import UNIT, Checked
from ricci.host import ir
from ricci.host.ir import Operand, Var
from ricci.names import Declaration
from ricci.shapes import Dim
from ricci.tensor.lower import specialisation_name


def lower(checked: Checked, fn: ast.Fn, dims: dict[str, int]) -> ir.Function:
    """`fn` with its dimension parameters set to `dims`, such as `{"B": 64}`."""
    return _Lowerer(checked, dims).function(fn)


def lower_const(checked: Checked, const: ast.Const) -> ir.Function:
    """`const` as a function with no parameters that returns its value."""
    lowerer = _Lowerer(checked, {})
    lowerer.emit(ir.Return(lowerer.expr(const.value)))
    value = checked.types.get(id(const.value))
    return ir.Function(const.name, (), str(value) if value else None, tuple(lowerer.body))


class _Lowerer:
    def __init__(self, checked: Checked, dims: dict[str, int]) -> None:
        self.checked = checked
        self.dims = dims
        self.body: list[ir.Instr] = []
        self.names: dict[int, str] = {}  # declaration identity to its name in this function
        self.used: set[str] = set()
        self.reserved = {s.name for s in checked.symbols.declarations}
        self.temps: set[str] = set()
        self.count = self.labels = 0

    def function(self, fn: ast.Fn) -> ir.Function:
        params = tuple((self.declare(p, p.name), ast.source(p.type)) for p in fn.params)
        for stmt in fn.body.stmts:
            self.stmt(stmt)
        tail = fn.body.tail
        if tail is not None and self.checked.types.get(id(tail)) != UNIT:
            self.emit(ir.Return(self.expr(tail)))
        elif tail is not None:
            self.effect(tail)
        if not self.body or not isinstance(self.body[-1], ir.Return):
            self.emit(ir.Return(None))
        ret = ast.source(fn.ret) if fn.ret else None
        return ir.Function(specialisation_name(fn, self.dims), params, ret, tuple(self.body))

    # -- names ----------------------------------------------------------------------

    def declare(self, decl: Declaration, name: str) -> str:
        unique, n = name, 0
        while unique in self.used:
            n += 1
            unique = f"{name}.{n}"
        self.used.add(unique)
        self.names[id(decl)] = unique
        return unique

    def var(self, name: ast.Name) -> str:
        return self.names[id(self.checked.symbols.bindings[id(name)].declaration)]

    def temp(self) -> str:
        """`t1`, `t2`, ..., skipping any name the program declares."""
        while True:
            self.count += 1
            name = f"t{self.count}"
            if name not in self.reserved:
                self.temps.add(name)
                return name

    def label(self) -> str:
        self.labels += 1
        return f"L{self.labels}"

    def emit(self, instr: ir.Instr) -> None:
        self.body.append(instr)

    def value(self, make: Callable[..., ir.Instr], *args: object) -> Var:
        """Emit `make(t, *args)` for a new temporary `t`, and return `t`."""
        t = self.temp()
        self.emit(make(t, *args))
        return Var(t)

    # -- statements -----------------------------------------------------------------

    def block(self, block: ast.Block) -> None:
        for stmt in block.stmts:
            self.stmt(stmt)
        if block.tail is not None:
            self.effect(block.tail)

    def stmt(self, s: ast.Stmt) -> None:
        match s:
            case ast.Let(name, _, _, value):
                self.assign(self.declare(s, name), value)
            case ast.Assign(ast.Name() as target, value):
                self.assign(self.var(target), value)
            case ast.Assign(target, value):
                src = self.expr(value)
                path: list[str] = []
                while isinstance(target, ast.Field):
                    path.insert(0, target.name)
                    target = target.target
                assert isinstance(target, ast.Name)
                self.emit(ir.SetField(self.var(target), tuple(path), src))
            case ast.ExprStmt(value):
                self.effect(value)
            case ast.Return(value):
                self.emit(ir.Return(None if value is None else self.expr(value)))
            case ast.If(cond, then, orelse):
                other = self.label()
                self.emit(ir.Branch(self.expr(cond), other))
                self.block(then)
                if orelse is None:
                    self.emit(ir.Label(other))
                    return
                end = self.label()
                self.emit(ir.Jump(end))
                self.emit(ir.Label(other))
                if isinstance(orelse, ast.Block):
                    self.block(orelse)
                else:
                    self.stmt(orelse)
                self.emit(ir.Label(end))
            case ast.While(cond, body):
                top, end = self.label(), self.label()
                self.emit(ir.Label(top))
                self.emit(ir.Branch(self.expr(cond), end))
                self.block(body)
                self.emit(ir.Jump(top))
                self.emit(ir.Label(end))
            case ast.For(name, start, stop, body):
                var = self.declare(s, name)
                self.assign(var, start)
                limit = self.expr(stop)
                if isinstance(limit, Var) and limit.name not in self.temps:
                    limit = self.value(ir.Copy, limit)  # the body may change the variable
                top, end = self.label(), self.label()
                self.emit(ir.Label(top))
                self.emit(ir.Branch(self.value(ir.Binary, "<", Var(var), limit), end))
                self.block(body)
                self.emit(ir.Binary(var, "+", Var(var), 1))
                self.emit(ir.Jump(top))
                self.emit(ir.Label(end))

    def assign(self, dst: str, e: ast.Expr) -> None:
        """`dst = e`, written straight into the last step rather than through a temporary."""
        value = self.expr(e)
        if isinstance(value, Var) and value.name in self.temps:
            # The last step made this temporary, the newest one, so its number is free again.
            self.body[-1] = replace(self.body[-1], dst=dst)
            self.temps.remove(value.name)
            self.count -= 1
        else:
            self.emit(ir.Copy(dst, value))

    def effect(self, e: ast.Expr) -> None:
        """Evaluate `e` for its side effects only."""
        if isinstance(e, ast.Call):
            self.call(e, result=False)
        else:
            self.expr(e)

    # -- expressions ----------------------------------------------------------------

    def expr(self, e: ast.Expr) -> Operand:
        match e:
            case ast.IntLit(v) | ast.FloatLit(v) | ast.BoolLit(v) | ast.StrLit(v):
                return v
            case ast.Name():
                decl = self.checked.symbols.bindings[id(e)].declaration
                if isinstance(decl, ast.Const):
                    return self.expr(decl.value)
                return Var(self.names[id(decl)])
            case ast.Unary(op, operand):
                return self.value(ir.Unary, op, self.expr(operand))
            case ast.Binary(op, left, right):
                a = self.expr(left)
                return self.value(ir.Binary, op, a, self.expr(right))
            case ast.Cast(value, to):
                return self.value(ir.Cast, self.expr(value), to)
            case ast.Field(target, name):
                return self.value(ir.GetField, self.expr(target), name)
            case ast.Index(target, items):
                a = self.expr(target)
                ranges = tuple(
                    (self.expr(i.start), None if i.stop is None else self.expr(i.stop))
                    for i in items
                )
                return self.value(ir.Index, a, ranges)
            case ast.StructLit(name, fields):
                inits = tuple((f.name, self.expr(f.value)) for f in fields)
                return self.value(ir.Struct, name, inits)
            case ast.Call():
                result = self.call(e, result=True)
                assert result is not None
                return result
            case ast.Grad(func, args, wrt):
                fn = self.checked.symbols.bindings[id(e)].declaration
                assert isinstance(fn, ast.Fn) and fn.name == func
                values = self.arguments(fn, args)
                return self.value(ir.Grad, self.callee(fn, e), values, self.wrt(fn, args, wrt))

    def call(self, e: ast.Call, *, result: bool) -> Var | None:
        assert isinstance(e.func, ast.Name)
        fn = self.checked.symbols.bindings[id(e.func)].declaration
        if isinstance(fn, ast.Fn):
            func = self.callee(fn, e)
            args = tuple((None, v) for v in self.arguments(fn, e.args))
        else:  # a built-in or an extern
            func = e.func.name
            args = tuple((a.name, self.expr(a.value)) for a in e.args)
        if result:
            return self.value(ir.Call, func, args)
        self.emit(ir.Call(None, func, args))
        return None

    def arguments(self, fn: ast.Fn, args: tuple[ast.Arg, ...]) -> tuple[Operand, ...]:
        """Evaluated in source order, listed in parameter order."""
        values = {a.name or fn.params[i].name: self.expr(a.value) for i, a in enumerate(args)}
        return tuple(values[p.name] for p in fn.params)

    def wrt(self, fn: ast.Fn, args: tuple[ast.Arg, ...], target: ast.Name | ast.Field) -> str:
        """The `wrt` place as `fn` sees it: `grad loss(q, x, y) wrt q.w1` is `wrt p.w1`."""
        place = ast.source(target)
        for i, a in enumerate(args):
            passed = ast.source(a.value)
            if place == passed or place.startswith(passed + "."):
                return (a.name or fn.params[i].name) + place[len(passed) :]
        return place

    def callee(self, fn: ast.Fn, call: ast.Call | ast.Grad) -> str:
        outer = {k: Dim(v) for k, v in self.dims.items()}
        bindings = self.checked.specialisations[id(call)]
        return specialisation_name(fn, {k: d.substitute(outer).offset for k, d in bindings.items()})
