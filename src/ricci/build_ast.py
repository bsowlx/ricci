"""Build the semantic AST from a successfully parsed concrete tree."""

from typing import cast

from ricci import ast
from ricci.parser import Tree
from ricci.span import Token


def _name(t: Tree) -> str:
    return t.token("IDENT").text


def _int_value(token: Token) -> int:
    return int(token.text.lstrip("0") or "0")


def _dim(t: Tree) -> ast.Dim:
    parts = t.branches
    match t.kind:
        case "dim_int":
            return ast.DimInt(_int_value(t.token("INT")), t.span)
        case "dim_name":
            return ast.DimName(_name(t), t.span)
        case "dim_group":
            return _dim(parts[0])
        case "dim_scale":
            return ast.DimScale(_int_value(t.token("INT")), _dim(parts[0]), t.span)
        case "dim_binary":
            op = "+" if t.children[1].kind == "PLUS" else "-"
            return ast.DimBinary(op, _dim(parts[0]), _dim(parts[1]), t.span)
        case _:
            raise ValueError(t.kind)


def _type(t: Tree) -> ast.Type:
    if t.kind == "named_type":
        return ast.NamedType(_name(t), t.span)
    scalar = cast(ast.ScalarName, next(t.tokens()).text)
    if t.kind == "scalar_type":
        return ast.ScalarType(scalar, t.span)
    (shape,) = t.branches
    return ast.TensorType(scalar, tuple(_dim(d) for d in shape.branches), t.span)


def _args(t: Tree) -> tuple[ast.Arg, ...]:
    return tuple(
        ast.Arg(_name(a) if len(a.children) > 1 else None, _expr(a.branches[0]), a.span)
        for a in t.branches
    )


def _place(t: Tree) -> ast.Name | ast.Field:
    target = _expr(t)
    assert isinstance(target, (ast.Name, ast.Field))
    return target


def _slice(t: Tree) -> ast.Slice:
    parts = t.branches
    return ast.Slice(_expr(parts[0]), _expr(parts[1]) if len(parts) == 2 else None, t.span)


def _expr(t: Tree) -> ast.Expr:
    parts = t.branches
    span = t.span
    match t.kind:
        case "group":
            return _expr(parts[0])
        case "name":
            return ast.Name(_name(t), span)
        case "literal":
            token = next(t.tokens())
            match token.kind:
                case "INT":
                    return ast.IntLit(_int_value(token), span)
                case "FLOAT":
                    return ast.FloatLit(float(token.text), span)
                case "STRING":
                    return ast.StrLit(token.text[1:-1], span)
                case "TRUE" | "FALSE":
                    return ast.BoolLit(token.kind == "TRUE", span)
                case _:
                    raise ValueError(token.kind)
        case "unary":
            return ast.Unary("-" if t.children[0].kind == "MINUS" else "!", _expr(parts[0]), span)
        case "binary":
            op = t.children[1]
            assert isinstance(op, Token)
            return ast.Binary(op.text, _expr(parts[0]), _expr(parts[1]), span)
        case "call":
            return ast.Call(_expr(parts[0]), _args(parts[1]), span)
        case "index":
            return ast.Index(_expr(parts[0]), tuple(_slice(i) for i in parts[1].branches), span)
        case "field":
            return ast.Field(_expr(parts[0]), _name(t), span)
        case "cast":
            scalar = t.children[-1]
            assert isinstance(scalar, Token)
            return ast.Cast(_expr(parts[0]), cast(ast.ScalarName, scalar.text), span)
        case "struct_lit":
            fields = tuple(ast.FieldInit(_name(f), _expr(f.branches[0]), f.span) for f in parts)
            return ast.StructLit(_name(t), fields, span)
        case "grad":
            return ast.Grad(_name(t), _args(parts[0]), _place(parts[1]), span)
        case _:
            raise ValueError(t.kind)


def _block(t: Tree) -> ast.Block:
    parts = t.branches
    if parts and parts[-1].kind == "tail":
        return ast.Block(tuple(_stmt(s) for s in parts[:-1]), _expr(parts[-1].branches[0]), t.span)
    return ast.Block(tuple(_stmt(s) for s in parts), None, t.span)


def _if(t: Tree) -> ast.If:
    parts = t.branches
    other = None
    if len(parts) == 3:
        other = _if(parts[2]) if parts[2].kind == "if" else _block(parts[2])
    return ast.If(_expr(parts[0]), _block(parts[1]), other, t.span)


def _stmt(t: Tree) -> ast.Stmt:
    parts = t.branches
    match t.kind:
        case "let":
            return ast.Let(
                _name(t),
                t.children[1].kind == "MUT",
                _type(parts[0]) if len(parts) == 2 else None,
                _expr(parts[-1]),
                t.span,
            )
        case "assign":
            return ast.Assign(_place(parts[0]), _expr(parts[1]), t.span)
        case "if":
            return _if(t)
        case "while":
            return ast.While(_expr(parts[0]), _block(parts[1]), t.span)
        case "for":
            return ast.For(_name(t), _expr(parts[0]), _expr(parts[1]), _block(parts[2]), t.span)
        case "return":
            return ast.Return(_expr(parts[0]) if parts else None, t.span)
        case "expr_stmt":
            return ast.ExprStmt(_expr(parts[0]), t.span)
        case _:
            raise ValueError(t.kind)


def _param(t: Tree) -> ast.Param:
    return ast.Param(_name(t), _type(t.branches[0]), t.span)


def _item(t: Tree) -> ast.Item:
    name, parts = _name(t), t.branches
    if t.kind == "const":
        return ast.Const(
            name, _type(parts[0]) if len(parts) == 2 else None, _expr(parts[-1]), t.span
        )
    if t.kind == "struct":
        return ast.Struct(name, tuple(_param(f) for f in parts), t.span)
    dims: tuple[str, ...] = ()
    if parts[0].kind == "dim_params":
        dims = tuple(tok.text for tok in parts[0].tokens() if tok.kind == "IDENT")
        parts = parts[1:]
    params = tuple(_param(p) for p in parts[0].branches)
    if t.kind == "extern":
        return ast.Extern(name, dims, params, _type(parts[1]) if len(parts) == 2 else None, t.span)
    return ast.Fn(
        name, dims, params, _type(parts[1]) if len(parts) == 3 else None, _block(parts[-1]), t.span
    )


def build_ast(tree: Tree) -> ast.Program:
    return ast.Program(tuple(_item(item) for item in tree.branches), tree.span)
