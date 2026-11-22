from ricci import ast
from ricci.span import Span

S = Span("test.ri", 1, 1, 1)


def name(n: str) -> ast.Name:
    return ast.Name(n, S)


def test_let_sexpr() -> None:
    matmul = ast.Binary("@", name("x"), name("w"), S)
    let = ast.Let("h", False, None, ast.Binary("+", matmul, name("b"), S), S)
    assert ast.sexpr(let) == "(let h (+ (@ x w) b))"


def test_call_and_block() -> None:
    call = ast.Call(name("relu"), (ast.Arg(None, name("h"), S),), S)
    block = ast.Block((), call, S)
    assert ast.sexpr(block) == "(block (call relu (arg h)))"


def test_tensor_type() -> None:
    ty = ast.TensorType("f32", (ast.DimName("B", S), ast.DimInt(784, S)), S)
    assert ast.sexpr(ty) == "f32[B, 784]"
