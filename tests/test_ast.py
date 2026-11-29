from ricci import ast
from ricci.span import Span

S = Span("test.ri", 1, 1, 1)


def name(n: str) -> ast.Name:
    return ast.Name(n, S)


def test_source_parenthesises_every_operator() -> None:
    matmul = ast.Binary("@", name("x"), name("w"), S)
    assert ast.source(ast.Binary("+", matmul, name("b"), S)) == "((x @ w) + b)"


def test_dimensions_print_as_written() -> None:
    n = ast.DimName("N", S)
    inner = ast.DimBinary("+", n, ast.DimInt(1, S), S)
    dims = (ast.DimBinary("-", n, inner, S), ast.DimScale(2, inner, S), ast.DimInt(784, S))
    assert ast.source(ast.TensorType("f32", dims, S)) == "f32[N - (N + 1), 2 * (N + 1), 784]"


def test_tree_puts_operands_under_their_operator() -> None:
    product = ast.Binary("*", ast.IntLit(2, S), ast.IntLit(3, S), S)
    let = ast.Let("x", True, None, ast.Binary("+", product, ast.IntLit(4, S), S), S)
    assert ast.tree(let).splitlines() == [
        "let mut x",
        "  binary +",
        "    binary *",
        "      2",
        "      3",
        "    4",
    ]


def test_tree_folds_calls_and_fields() -> None:
    call = ast.Call(name("relu"), (ast.Arg(None, ast.Field(name("p"), "w1", S), S),), S)
    assert ast.tree(ast.ExprStmt(call, S)) == "call relu\n  p.w1"
