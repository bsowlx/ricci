"""Print a parsed AST as Ricci source. Parentheses preserve expression grouping."""

from ricci import ast


def _dim(d: ast.Dim) -> str:
    match d:
        case ast.DimInt(n):
            return str(n)
        case ast.DimName(name):
            return name
        case ast.DimBinary(op, a, b):
            return f"({_dim(a)} {op} {_dim(b)})"
        case ast.DimScale(factor, inner):
            return f"{factor} * ({_dim(inner)})"


def format_type(t: ast.Type) -> str:
    match t:
        case ast.NamedType(name) | ast.ScalarType(name):
            return name
        case ast.TensorType(elem, dims):
            return f"{elem}[{', '.join(_dim(d) for d in dims)}]"


def _annotation(t: ast.Type | None) -> str:
    return f": {format_type(t)}" if t else ""


def _args(args: tuple[ast.Arg, ...]) -> str:
    return ", ".join((f"{a.name}: " if a.name else "") + _expr(a.value) for a in args)


def _expr(e: ast.Expr) -> str:
    match e:
        case ast.IntLit(v):
            return str(v)
        case ast.FloatLit(v):
            return "1e999" if v == float("inf") else repr(v)
        case ast.StrLit(v):
            return f'"{v}"'
        case ast.BoolLit(v):
            return "true" if v else "false"
        case ast.Name(name):
            return name
        case ast.Unary(op, operand):
            return f"({op}{_expr(operand)})"
        case ast.Binary(op, left, right):
            return f"({_expr(left)} {op} {_expr(right)})"
        case ast.Call(func, args):
            return f"{_expr(func)}({_args(args)})"
        case ast.Field(target, name):
            return f"{_expr(target)}.{name}"
        case ast.Cast(value, to):
            return f"({_expr(value)} as {to})"
        case ast.Index(target, items):
            indices = [_expr(i.start) + (" .. " + _expr(i.stop) if i.stop else "") for i in items]
            return f"{_expr(target)}[{', '.join(indices)}]"
        case ast.StructLit(name, fields):
            values = ", ".join(f"{f.name}: {_expr(f.value)}" for f in fields)
            return f"({name} {{ {values} }})"
        case ast.Grad(func, args, wrt):
            return f"(grad {func}({_args(args)}) wrt {_expr(wrt)})"


def _stmt(s: ast.Stmt) -> str:
    match s:
        case ast.Let(name, mutable, ty, value):
            return f"let {'mut ' if mutable else ''}{name}{_annotation(ty)} = {_expr(value)};"
        case ast.Assign(target, value):
            return f"{_expr(target)} = {_expr(value)};"
        case ast.If(cond, then, other):
            statement = f"if {_expr(cond)} {_block(then)}"
            if other:
                statement += " else " + (
                    _block(other) if isinstance(other, ast.Block) else _stmt(other)
                )
            return statement
        case ast.For(var, start, stop, body):
            return f"for {var} in {_expr(start)} .. {_expr(stop)} {_block(body)}"
        case ast.While(cond, body):
            return f"while {_expr(cond)} {_block(body)}"
        case ast.Return(value):
            return f"return {_expr(value)};" if value else "return;"
        case ast.ExprStmt(expr):
            return f"{_expr(expr)};"


def _block(b: ast.Block) -> str:
    lines = [_stmt(s) for s in b.stmts]
    if b.tail:
        lines.append(_expr(b.tail))
    return "{ " + " ".join(lines) + " }"


def _params(params: tuple[ast.Param, ...]) -> str:
    return ", ".join(f"{p.name}: {format_type(p.type)}" for p in params)


def _item(item: ast.Item) -> str:
    if isinstance(item, ast.Const):
        return f"const {item.name}{_annotation(item.type)} = {_expr(item.value)};"
    if isinstance(item, ast.Struct):
        return f"struct {item.name} {{ {_params(item.fields)} }}"
    dims = f"<{', '.join(item.dims)}>" if item.dims else ""
    signature = f"fn {item.name}{dims}({_params(item.params)})"
    if item.ret:
        signature += f" -> {format_type(item.ret)}"
    if isinstance(item, ast.Extern):
        return f"extern {signature};"
    return f"{signature} {_block(item.body)}"


def print_source(program: ast.Program) -> str:
    return "\n".join(_item(i) for i in program.items)
