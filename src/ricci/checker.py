"""Semantic checking over the resolved AST. Node identities index all annotations."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field, fields, is_dataclass
from itertools import zip_longest
from typing import cast

from ricci import ast
from ricci.diagnostics import Diagnostics
from ricci.names import INFERRED, Symbol, Symbols, resolve
from ricci.shapes import Dim, linear, unify
from ricci.span import Span


@dataclass(frozen=True, slots=True)
class Type:
    name: str
    shape: tuple[Dim, ...] = ()

    def __str__(self) -> str:
        dims = ", ".join(map(str, self.shape))
        return f"{self.name}[{dims}]" if dims else self.name

    @property
    def tensor(self) -> bool:
        return self.name in {"f32", "i32", "bool"}


I32, F32, BOOL, STRING, UNIT, ERROR = map(Type, ("i32", "f32", "bool", "string", "()", "<error>"))
ONE = Dim(1)


@dataclass
class Checked:
    symbols: Symbols
    types: dict[int, Type] = field(default_factory=dict[int, Type])
    specialisations: dict[int, dict[str, Dim]] = field(default_factory=dict[int, dict[str, Dim]])
    # Each function the program can run, with its dimensions, as `[(loss, {"B": 64}), ...]`.
    instances: list[tuple[ast.Fn, dict[str, int]]] = field(
        default_factory=list[tuple[ast.Fn, dict[str, int]]]
    )


def calls(node: object) -> Iterator[ast.Call | ast.Grad]:
    if isinstance(node, (ast.Call, ast.Grad)):
        yield node
    if isinstance(node, tuple):
        for child in cast(tuple[object, ...], node):
            yield from calls(child)
    elif is_dataclass(node) and not isinstance(node, type):
        for f in fields(node):
            if f.name != "span":
                yield from calls(getattr(node, f.name))


def tensor_functions(symbols: Symbols) -> set[str]:
    # A tensor function may only call other tensor functions and tensor built-ins.
    deps: dict[str, set[str]] = {}
    for f in symbols.program.items:
        if not isinstance(f, ast.Fn) or f.body.tail is None:
            continue
        if any(not isinstance(s, ast.Let) or s.mutable for s in f.body.stmts):
            continue
        callees: set[str] = set()
        for call in calls(f.body):
            fn = symbols.bindings.get(id(call.func if isinstance(call, ast.Call) else call))
            if fn and (
                fn.kind != "Builtin"
                or fn.name in {"print", "randn", "load_mnist_images", "load_mnist_labels"}
            ):
                callees.add(fn.name)
        deps[f.name] = callees
    candidates = set(deps)
    while (remaining := {n for n in candidates if deps[n] <= candidates}) != candidates:
        candidates = remaining
    return candidates


def _recursive(symbols: Symbols, tensors: set[str]) -> Iterator[ast.Fn]:
    """Tensor functions that reach themselves through calls. Inlining them would never end."""
    fns = {f.name: f for f in symbols.program.items if isinstance(f, ast.Fn) and f.name in tensors}
    callees: dict[str, set[str]] = {name: set() for name in fns}
    for name, f in fns.items():
        for call in calls(f.body):
            s = symbols.bindings.get(id(call.func if isinstance(call, ast.Call) else call))
            if s and s.kind == "Fn" and s.name in fns:
                callees[name].add(s.name)
    for name, f in fns.items():
        seen: set[str] = set()
        todo = list(callees[name])
        while todo and name not in seen:
            callee = todo.pop()
            if callee not in seen:
                seen.add(callee)
                todo.extend(callees[callee])
        if name in seen:
            yield f


def _instances(result: Checked, diagnostics: Diagnostics) -> list[tuple[ast.Fn, dict[str, int]]]:
    """Each function the program can run, once per set of dimensions, callers first."""
    found: list[tuple[ast.Fn, dict[str, int]]] = []
    seen: set[tuple[str, tuple[int, ...]]] = set()

    def visit(fn: ast.Fn, dims: dict[str, int], stack: tuple[str, ...], span: Span) -> None:
        key = fn.name, tuple(dims[n] for n in fn.dims)
        if key in seen:
            return
        if fn.name in stack:
            message = f"`{fn.name}` calls itself with different dimensions, so copies never end"
            diagnostics.error("E0409", message, span)
            return
        seen.add(key)
        found.append((fn, dims))
        env = {k: Dim(v) for k, v in dims.items()}
        for call in calls(fn.body):
            symbol = result.symbols.bindings.get(
                id(call.func if isinstance(call, ast.Call) else call)
            )
            if symbol and isinstance(symbol.declaration, ast.Fn):
                values = {
                    k: d.substitute(env).offset for k, d in result.specialisations[id(call)].items()
                }
                visit(symbol.declaration, values, (*stack, fn.name), call.span)

    for item in result.symbols.program.items:
        if isinstance(item, ast.Fn) and not item.dims:
            visit(item, {}, (), item.span)
    return found


def check(program: ast.Program, diagnostics: Diagnostics) -> Checked:
    result = Checked(resolve(program, diagnostics))
    checker = _Checker(result, diagnostics)
    for item in program.items:
        checker.item(item)
    for fn in _recursive(result.symbols, checker.tensor_functions):
        diagnostics.error("E0408", f"`{fn.name}` calls itself, so it can never finish", fn.span)
    if not diagnostics:
        result.instances = _instances(result, diagnostics)
    for symbol in result.symbols.declarations:
        let = symbol.declaration
        if symbol.type == INFERRED and isinstance(let, ast.Let) and id(let.value) in result.types:
            symbol.type = str(result.types[id(let.value)])
    return result


class _Checker:
    def __init__(self, result: Checked, diagnostics: Diagnostics):
        self.result = result
        self.types = result.types
        self.bindings = result.symbols.bindings
        self.diags = diagnostics
        self.structs = {
            s.name: s.declaration
            for s in result.symbols.declarations
            if isinstance(s.declaration, ast.Struct) and s.kind == "Struct"
        }
        self.tensor_functions = tensor_functions(result.symbols)
        self.active_constants: set[int] = set()

    def error(self, code: str, message: str, span: Span) -> Type:
        self.diags.error(code, message, span)
        return ERROR

    def expect(self, got: Type, want: Type, span: Span, code: str = "E0401") -> Type:
        if ERROR in (got, want):
            return ERROR
        if got != want:
            if (
                code == "E0401"
                and got.name == want.name
                and len(got.shape) == len(want.shape)
                and any((a - b).terms for a, b in zip(got.shape, want.shape, strict=True))
            ):
                code = "E0404"
            return self.error(code, f"expected {want}, found {got}", span)
        return got

    def linear(self, e: ast.Expr | ast.Dim, active: frozenset[int] = frozenset()) -> Dim | None:
        def lookup(ref: ast.Name | ast.DimName) -> Dim | None:
            s = self.bindings.get(id(ref))
            if not s:
                return None
            if s.kind == "Dim":
                return Dim.variable(ref.name)
            if isinstance(s.declaration, ast.Const):
                key = id(s.declaration)
                if key in active:
                    return None
                return self.linear(s.declaration.value, active | {key})
            # Run-time names can cancel in a difference, but may not escape as dimensions.
            return Dim.variable("$" + ref.name)

        return linear(e, lookup)

    def dimension(self, d: Dim | None, span: Span) -> bool:
        if d is None or any(name.startswith("$") for name, _ in d.terms):
            self.error("E0404", "cannot prove a static dimension", span)
            return False
        if not d.terms and d.offset < 1:
            self.error("E0404", f"dimension must be positive, found {d}", span)
            return False
        return True

    def annotation(self, t: ast.Type | None) -> Type:
        if t is None:
            return UNIT
        if id(t) in self.types:
            return self.types[id(t)]
        if isinstance(t, ast.TensorType):
            dims: list[Dim] = []
            for expr in t.dims:
                d = self.linear(expr)
                # An unresolved name already carries its own diagnostic.
                if any(
                    (symbol := self.bindings.get(id(n))) is None
                    or (
                        isinstance(symbol.declaration, ast.Const)
                        and self.constant(symbol.declaration) == ERROR
                    )
                    for n in _dim_names(expr)
                ):
                    continue
                if self.dimension(d, expr.span) and d is not None:
                    dims.append(d)
            ty = Type(t.elem, tuple(dims)) if len(dims) == len(t.dims) else ERROR
        elif isinstance(t, ast.NamedType) and id(t) not in self.bindings:
            ty = ERROR
        else:
            ty = Type(t.name)
        self.types[id(t)] = ty
        return ty

    def item(self, item: ast.Item) -> None:
        if isinstance(item, ast.Const):
            self.constant(item)
        elif isinstance(item, ast.Struct):
            for f in item.fields:
                self.types[id(f)] = self.annotation(f.type)
        else:
            for p in item.params:
                self.types[id(p)] = self.annotation(p.type)
            ret = self.annotation(item.ret)
            if isinstance(item, ast.Fn):
                falls_through = self.block(item.body, ret)
                if falls_through or item.body.tail:
                    self.expect(
                        self.types[id(item.body)],
                        ret,
                        item.body.tail.span if item.body.tail else item.body.span,
                        "E0407",
                    )

    def constant(self, item: ast.Const) -> Type:
        if id(item) in self.active_constants:
            return self.error("E0401", f"cyclic initializer for constant `{item.name}`", item.span)
        if id(item) not in self.types:
            self.active_constants.add(id(item))
            value = self.expr(item.value)
            self.types[id(item)] = (
                self.expect(value, self.annotation(item.type), item.span) if item.type else value
            )
            self.active_constants.remove(id(item))
        return self.types[id(item)]

    def block(self, b: ast.Block, ret: Type) -> bool:
        falls = True
        for stmt in b.stmts:
            falls = self.stmt(stmt, ret) and falls
        self.types[id(b)] = self.expr(b.tail) if b.tail else UNIT
        return falls

    def stmt(self, s: ast.Stmt, ret: Type) -> bool:
        match s:
            case ast.Let(_, _, ty, value):
                got = self.expr(value)
                self.types[id(s)] = self.expect(got, self.annotation(ty), value.span) if ty else got
            case ast.Assign(target, value):
                a, b = self.expr(target), self.expr(value)
                root = target
                while isinstance(root, ast.Field):
                    root = root.target
                symbol = self.bindings.get(id(root))
                if symbol and not (
                    isinstance(symbol.declaration, ast.Let) and symbol.declaration.mutable
                ):
                    self.error("E0303", f"cannot assign to immutable `{symbol.name}`", target.span)
                if (
                    isinstance(target, ast.Field)
                    and target.name == "T"
                    and self.expr(target.target).tensor
                    and a != ERROR
                ):
                    self.error("E0401", "cannot assign to a transposed expression", target.span)
                self.expect(b, a, value.span)
            case ast.Return(value):
                self.expect(self.expr(value) if value else UNIT, ret, s.span, "E0407")
                return False
            case ast.If(cond, then, other):
                self.expect(self.expr(cond), BOOL, cond.span)
                yes = self.block(then, ret)
                no = (
                    self.block(other, ret)
                    if isinstance(other, ast.Block)
                    else self.stmt(other, ret)
                    if other
                    else True
                )
                return yes or no
            case ast.While(cond, body):
                self.expect(self.expr(cond), BOOL, cond.span)
                self.block(body, ret)
            case ast.For(_, start, stop, body):
                for bound in (start, stop):
                    self.expect(self.expr(bound), I32, bound.span)
                self.types[id(s)] = I32
                self.block(body, ret)
            case ast.ExprStmt(expr):
                self.expr(expr)
        return True

    def expr(self, e: ast.Expr) -> Type:
        if id(e) not in self.types:
            self.types[id(e)] = self.infer(e)
        return self.types[id(e)]

    def infer(self, e: ast.Expr) -> Type:
        match e:
            case ast.IntLit():
                return I32
            case ast.FloatLit():
                return F32
            case ast.BoolLit():
                return BOOL
            case ast.StrLit():
                return STRING
            case ast.Name():
                symbol = self.bindings.get(id(e))
                if not symbol:
                    return ERROR
                decl = symbol.declaration
                if symbol.kind == "Dim":
                    return I32
                if isinstance(decl, ast.Const):
                    return self.constant(decl)
                if isinstance(decl, ast.Param):
                    return self.annotation(decl.type)
                if isinstance(decl, (ast.Let, ast.For)):
                    return self.types.get(id(decl), ERROR)
                return self.error(
                    "E0401", f"expected a value, found {symbol.kind.lower()} `{e.name}`", e.span
                )
            case ast.Binary(op, left, right):
                return self.binary(op, self.expr(left), self.expr(right), e.span)
            case ast.Unary(op, operand):
                a = self.expr(operand)
                if a == ERROR:
                    return ERROR
                if op == "!":
                    return self.expect(a, BOOL, e.span)
                if a.name in {"f32", "i32"}:
                    return a
                return self.error("E0401", f"expected numeric operand for '-', found {a}", e.span)
            case ast.Cast(value, to):
                a = self.expr(value)
                if a == ERROR:
                    return ERROR
                if a.tensor:
                    return Type(to, a.shape)
                return self.error("E0401", f"cannot cast {a} to {to}", e.span)
            case ast.Field(target, name):
                a = self.expr(target)
                if a == ERROR:
                    return ERROR
                if a.name in self.structs:
                    for f in self.structs[a.name].fields:
                        if f.name == name:
                            return self.annotation(f.type)
                    # Name resolution reports missing declared fields.
                    if not any(d.code == "E0301" and d.span == e.span for d in self.diags):
                        return self.error("E0301", f"cannot find field `{name}` in `{a}`", e.span)
                    return ERROR
                if name == "T" and a.tensor and len(a.shape) == 2:
                    return Type(a.name, a.shape[::-1])
                return self.error("E0401", f"type {a} has no field `{name}`", e.span)
            case ast.StructLit(name, values):
                owner = self.structs.get(name)
                if owner is None and id(e) in self.bindings:
                    self.error("E0401", f"expected struct, found {name}", e.span)
                fields_by_name = {f.name: f for f in owner.fields} if owner else {}
                seen: set[str] = set()
                valid = owner is not None and id(e) in self.bindings
                for init in values:
                    got = self.expr(init.value)
                    if init.name in seen:
                        self.error("E0302", f"duplicate initializer for `{init.name}`", init.span)
                        valid = False
                    seen.add(init.name)
                    f = fields_by_name.get(init.name)
                    if f is None or self.expect(got, self.annotation(f.type), init.span) == ERROR:
                        valid = False
                missing = fields_by_name.keys() - seen
                if missing:
                    return self.error(
                        "E0406", f"missing fields in {name}: {', '.join(sorted(missing))}", e.span
                    )
                return Type(name) if valid else ERROR
            case ast.Index(target, items):
                return self.index(self.expr(target), items, e.span)
            case ast.Call(func, args):
                symbol = self.bindings.get(id(func)) if isinstance(func, ast.Name) else None
                if symbol and symbol.kind in {"Fn", "Extern", "Builtin"}:
                    self.types[id(func)] = Type(symbol.type)
                else:
                    self.expr(func)
                return self.call(e, symbol, args)
            case ast.Grad():
                target = self.expr(e.wrt)
                symbol = self.bindings.get(id(e))
                loss = self.call(e, symbol, e.args)
                valid = target != ERROR and loss != ERROR
                if loss != ERROR and (loss != F32 or e.func not in self.tensor_functions):
                    valid = False
                    self.error(
                        "E0501",
                        f"expected a scalar f32 tensor function, found `{e.func}` returning {loss}",
                        e.span,
                    )
                if target != ERROR and (
                    not self.differentiable(target, set())
                    or not any(_place(a.value) == _place(e.wrt) for a in e.args)
                ):
                    return self.error(
                        "E0502",
                        f"invalid gradient target `{ast.source(e.wrt)}` of type {target}",
                        e.wrt.span,
                    )
                return target if valid else ERROR

    def differentiable(self, ty: Type, seen: set[str]) -> bool:
        if ty == ERROR or ty.name == "f32":
            return True
        struct = self.structs.get(ty.name)
        return bool(
            struct
            and ty.name not in seen
            and all(
                self.differentiable(self.annotation(f.type), seen | {ty.name})
                for f in struct.fields
            )
        )

    def binary(self, op: str, a: Type, b: Type, span: Span) -> Type:
        if ERROR in (a, b):
            return ERROR
        if op == "@":
            if a.name != "f32" or b.name != "f32" or len(a.shape) != 2 or len(b.shape) != 2:
                return self.error(
                    "E0401", f"matmul requires two f32 matrices, found {a} and {b}", span
                )
            k, j = a.shape[1], b.shape[0]
            if k != j:
                code = "E0404" if (k - j).terms else "E0403"
                return self.error(code, f"matmul inner dimensions differ: {k} vs {j}", span)
            return Type("f32", (a.shape[0], b.shape[1]))
        if op in {"&&", "||"}:
            if a == b == BOOL:
                return BOOL
        elif op in {"==", "!=", "<", "<=", ">", ">="}:
            if a == b and not a.shape and a.tensor:
                return BOOL
        elif a.name == b.name and a.name in {"f32", "i32"} and (op != "%" or a.name == "i32"):
            dims: list[Dim] = []
            for x, y in zip_longest(reversed(a.shape), reversed(b.shape), fillvalue=ONE):
                if x != y and ONE not in (x, y):
                    return self.error("E0402", f"shapes do not broadcast: {a} and {b}", span)
                dims.append(y if x == ONE else x)
            return Type(a.name, tuple(reversed(dims)))
        return self.error("E0401", f"incompatible operands for `{op}`: {a} and {b}", span)

    def index(self, a: Type, items: Sequence[ast.Slice], span: Span) -> Type:
        shape: list[Dim] = []
        valid = a != ERROR
        for item in items:
            bounds = (item.start, item.stop) if item.stop else (item.start,)
            good = [self.expect(self.expr(b), I32, b.span) != ERROR for b in bounds]
            if not all(good):
                valid = False
            elif item.stop and a != ERROR:
                start, stop = self.linear(item.start), self.linear(item.stop)
                size = stop - start if start is not None and stop is not None else None
                if self.dimension(size, item.span) and size is not None:
                    shape.append(size)
                else:
                    valid = False
        if a != ERROR and (not a.tensor or len(items) > len(a.shape)):
            return self.error("E0401", f"cannot index {a} with {len(items)} indices", span)
        return Type(a.name, (*shape, *a.shape[len(items) :])) if valid else ERROR

    def call(
        self, call: ast.Call | ast.Grad, symbol: Symbol | None, args: tuple[ast.Arg, ...]
    ) -> Type:
        # Visit siblings even if another argument or the callee failed.
        for arg in args:
            self.expr(arg.value)
        if symbol is None:
            if isinstance(call, ast.Call) and self.types.get(id(call.func), ERROR) != ERROR:
                return self.error("E0406", "callee is not a function", call.func.span)
            return ERROR
        if symbol.kind == "Builtin":
            ty = self.builtin(symbol.name, args, call.span)
            if ty != ERROR:
                self.result.specialisations[id(call)] = {}
            return ty
        fn = symbol.declaration
        if not isinstance(fn, (ast.Fn, ast.Extern)) or symbol.kind not in {"Fn", "Extern"}:
            return self.error("E0406", f"`{symbol.name}` is not a function", call.span)
        params = tuple(p.name for p in fn.params)
        actuals = self.arguments(fn.name, args, params, params, call.span)
        if actuals is None:
            return ERROR
        equations: list[tuple[Dim, Dim]] = []
        valid = True
        for p in fn.params:
            value = actuals[p.name]
            formal, actual = self.annotation(p.type), self.expr(value)
            if ERROR in (formal, actual):
                valid = False
            elif formal.name != actual.name or len(formal.shape) != len(actual.shape):
                self.error(
                    "E0406", f"argument `{p.name}` expects {formal}, found {actual}", value.span
                )
                valid = False
            else:
                equations.extend(zip(formal.shape, actual.shape, strict=True))
        if not valid:
            return ERROR
        dims = unify(fn.dims, equations)
        if dims is None:
            for formal, actual in equations:
                if not formal.terms and actual.terms:
                    return self.error(
                        "E0404", f"cannot prove {actual} equals {formal} in `{fn.name}`", call.span
                    )
            pairs = ", ".join(f"{a} = {b}" for a, b in equations) or "no shape constraints"
            return self.error(
                "E0406", f"cannot match dimensions for `{fn.name}`: {pairs}", call.span
            )
        ret = self.annotation(fn.ret)
        shape = tuple(d.substitute(dims) for d in ret.shape)
        if ret == ERROR or not all(self.dimension(d, call.span) for d in shape):
            return ERROR
        self.result.specialisations[id(call)] = dims
        return Type(ret.name, shape)

    def arguments(
        self,
        name: str,
        args: Sequence[ast.Arg],
        params: Sequence[str],
        required: Sequence[str],
        span: Span,
        positional: int | None = None,
    ) -> dict[str, ast.Expr] | None:
        values: dict[str, ast.Expr] = {}
        limit = len(params) if positional is None else positional
        for index, arg in enumerate(args):
            key = arg.name or (params[index] if index < limit else "")
            if key not in params or key in values:
                self.error(
                    "E0406", f"unexpected argument {arg.name or index + 1} to `{name}`", arg.span
                )
                return None
            values[key] = arg.value
        missing = [p for p in required if p not in values]
        if missing:
            self.error("E0406", f"missing argument `{missing[0]}` to `{name}`", span)
            return None
        return values

    def builtin(self, name: str, args: tuple[ast.Arg, ...], span: Span) -> Type:
        if name == "print":
            if any(a.name for a in args):
                return self.error("E0406", "print takes positional arguments", span)
            return ERROR if any(self.expr(a.value) == ERROR for a in args) else UNIT
        params = ("x",)
        required = params
        positional = 1
        if name in {"zeros", "randn"}:
            params, required, positional = ("d1", "d2"), ("d1",), 2
        elif name in {"load_mnist_images", "load_mnist_labels", "one_hot"}:
            params = ("y", "k") if name == "one_hot" else ("path", "n")
            required, positional = params, 2
        elif name in {"sum", "max", "mean", "softmax", "log_softmax"}:
            soft = name in {"softmax", "log_softmax"}
            params = ("x", "axis") if soft else ("x", "axis", "keep")
            required = ("x", "axis") if soft else ("x",)
        values = self.arguments(name, args, params, required, span, positional)
        if values is None:
            return ERROR
        if name in {"zeros", "randn", "one_hot", "load_mnist_images", "load_mnist_labels"}:
            shape: list[Dim] = []
            valid = True
            for key in ("d1", "d2", "n", "k"):
                if key in values:
                    e = values[key]
                    dim = self.linear(e)
                    if self.expect(self.expr(e), I32, e.span, "E0406") == ERROR:
                        valid = False
                    elif self.dimension(dim, e.span) and dim is not None:
                        shape.append(dim)
                    else:
                        valid = False
            if "y" in values:
                y = self.expr(values["y"])
                if y == ERROR:
                    valid = False
                elif y.name != "i32" or len(y.shape) != 1:
                    return self.error(
                        "E0406", f"one_hot expects i32[n], found {y}", values["y"].span
                    )
                shape = [*y.shape, *shape]
            if (
                "path" in values
                and self.expect(self.expr(values["path"]), STRING, values["path"].span, "E0406")
                == ERROR
            ):
                valid = False
            if name == "load_mnist_images":
                shape.append(Dim(784))
            elem = "i32" if name == "load_mnist_labels" else "f32"
            return Type(elem, tuple(shape)) if valid else ERROR
        x = self.expr(values["x"])
        reduction = name in {"sum", "max", "mean"}
        if x != ERROR and (not x.tensor or (not reduction and x.name != "f32")):
            return self.error(
                "E0406",
                f"`{name}` expects {'a tensor' if reduction else 'f32'}, found {x}",
                values["x"].span,
            )
        if "keep" in values and (
            "axis" not in values or not isinstance(values["keep"], ast.BoolLit)
        ):
            if self.expr(values["keep"]) != ERROR:
                self.error(
                    "E0406", "keep requires an axis and a boolean literal", values["keep"].span
                )
            return ERROR
        if "axis" in values:
            axis = values["axis"]
            if self.expr(axis) == ERROR:
                return ERROR
            if isinstance(axis, ast.IntLit):
                n = axis.value
            elif (
                isinstance(axis, ast.Unary)
                and axis.op == "-"
                and isinstance(axis.operand, ast.IntLit)
            ):
                n = -axis.operand.value
            else:
                return self.error("E0406", "axis must be an integer literal", axis.span)
            if x == ERROR:
                return ERROR
            if not 0 <= n < len(x.shape):
                return self.error("E0405", f"axis {n} is out of range for {x}", axis.span)
            if reduction:
                keep = values.get("keep")
                middle = (ONE,) if isinstance(keep, ast.BoolLit) and keep.value else ()
                return Type(x.name, (*x.shape[:n], *middle, *x.shape[n + 1 :]))
        return Type(x.name) if reduction else x


def _dim_names(d: ast.Dim) -> Iterator[ast.DimName]:
    match d:
        case ast.DimName():
            yield d
        case ast.DimBinary(_, a, b):
            yield from _dim_names(a)
            yield from _dim_names(b)
        case ast.DimScale(_, inner):
            yield from _dim_names(inner)
        case ast.DimInt():
            pass


def _place(e: ast.Expr) -> tuple[str, ...] | None:
    if isinstance(e, ast.Name):
        return (e.name,)
    if isinstance(e, ast.Field) and (base := _place(e.target)):
        return (*base, e.name)
    return None
