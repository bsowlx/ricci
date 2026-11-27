"""Lowering, on ASTs written by hand until the parser lands."""

import pytest

from ricci import ast
from ricci.span import Span
from ricci.tensor.lower import Lowerer, LowerError
from ricci.tensor.parse import parse
from snapshot import check_snapshot

S = Span("test.ri", 1, 1, 1)


def name(n: str) -> ast.Name:
    return ast.Name(n, S)


def num(v: float) -> ast.Expr:
    return ast.IntLit(v, S) if isinstance(v, int) else ast.FloatLit(v, S)


def binary(op: str, a: ast.Expr, b: ast.Expr) -> ast.Binary:
    return ast.Binary(op, a, b, S)


def call(fn: str, *args: ast.Expr, **named: ast.Expr) -> ast.Call:
    items = [ast.Arg(None, a, S) for a in args] + [ast.Arg(k, v, S) for k, v in named.items()]
    return ast.Call(name(fn), tuple(items), S)


def field(target: ast.Expr, f: str) -> ast.Field:
    return ast.Field(target, f, S)


def tensor(elem: ast.ScalarName, *dims: int | str) -> ast.TensorType:
    return ast.TensorType(
        elem, tuple(ast.DimInt(d, S) if isinstance(d, int) else ast.DimName(d, S) for d in dims), S
    )


def scalar(elem: ast.ScalarName) -> ast.ScalarType:
    return ast.ScalarType(elem, S)


def let(n: str, value: ast.Expr) -> ast.Let:
    return ast.Let(n, False, None, value, S)


def fn(
    n: str,
    params: dict[str, ast.Type],
    tail: ast.Expr,
    *stmts: ast.Stmt,
    dims: tuple[str, ...] = (),
) -> ast.Fn:
    ps = tuple(ast.Param(p, t, S) for p, t in params.items())
    return ast.Fn(n, dims, ps, None, ast.Block(stmts, tail, S), S)


def const(n: str, value: ast.Expr) -> ast.Const:
    return ast.Const(n, None, value, S)


def struct(n: str, fields: dict[str, ast.Type]) -> ast.Struct:
    return ast.Struct(n, tuple(ast.Param(f, t, S) for f, t in fields.items()), S)


def program(*items: ast.Item) -> ast.Program:
    return ast.Program(items, S)


P = ast.NamedType("Params", S)
PARAMS = struct(
    "Params",
    {
        "w1": tensor("f32", 784, "H"),
        "b1": tensor("f32", "H"),
        "w2": tensor("f32", "H", 10),
        "b2": tensor("f32", 10),
    },
)
# fn forward<B>(p: Params, x: f32[B, 784]) -> f32[B, 10] {
#     let h = relu(x @ p.w1 + p.b1);
#     h @ p.w2 + p.b2
# }
FORWARD = fn(
    "forward",
    {"p": P, "x": tensor("f32", "B", 784)},
    binary("+", binary("@", name("h"), field(name("p"), "w2")), field(name("p"), "b2")),
    let(
        "h",
        call(
            "relu",
            binary("+", binary("@", name("x"), field(name("p"), "w1")), field(name("p"), "b1")),
        ),
    ),
    dims=("B",),
)
# fn loss<B>(p: Params, x: f32[B, 784], y: i32[B]) -> f32 {
#     let lp = log_softmax(forward(p, x), axis: 1);
#     -mean(sum(lp * one_hot(y, 10), axis: 1))
# }
LOSS = fn(
    "loss",
    {"p": P, "x": tensor("f32", "B", 784), "y": tensor("i32", "B")},
    ast.Unary(
        "-",
        call(
            "mean",
            call("sum", binary("*", name("lp"), call("one_hot", name("y"), num(10))), axis=num(1)),
        ),
        S,
    ),
    let("lp", call("log_softmax", call("forward", name("p"), name("x")), axis=num(1))),
    dims=("B",),
)
MAIN = fn("main", {}, call("loss", name("p")), ast.Let("i", True, None, num(0), S))
MLP = program(const("H", num(128)), PARAMS, FORWARD, LOSS, MAIN)


def test_mlp_loss_snapshot() -> None:
    loss = Lowerer(MLP).lower("loss", {"B": 64})
    check_snapshot("loss_b64.tac", str(loss) + "\n")
    assert parse(str(loss)) == [loss]


SOFTMAX = """\
fn softmax_rows[N=4, D=10](x: f32[4, 10]) -> f32[4, 10] {
  t1 = max x, axis 1 : f32[4]
  t2 = reshape t1 : f32[4, 1]
  t3 = sub x, t2 : f32[4, 10]
  t4 = exp t3 : f32[4, 10]
  t5 = sum t4, axis 1 : f32[4]
  t6 = reshape t5 : f32[4, 1]
  t7 = div t4, t6 : f32[4, 10]
  return t7
}"""


def test_softmax_example() -> None:
    # The body of examples/softmax.ri.
    rows = fn(
        "softmax_rows",
        {"x": tensor("f32", "N", "D")},
        binary("/", name("e"), call("sum", name("e"), axis=num(1), keep=ast.BoolLit(True, S))),
        let("m", call("max", name("x"), axis=num(1), keep=ast.BoolLit(True, S))),
        let("e", call("exp", binary("-", name("x"), name("m")))),
        dims=("N", "D"),
    )
    assert str(Lowerer(program(rows)).lower("softmax_rows", {"N": 4, "D": 10})) == SOFTMAX


def test_specialisations_are_cached() -> None:
    lowerer = Lowerer(MLP)
    first = lowerer.lower("loss", {"B": 64})
    assert lowerer.lower("loss", {"B": 64}) is first
    other = lowerer.lower("loss", {"B": 32})
    assert other.name == "loss[B=32]"
    assert other.params[-1].type.shape == (32,)


X = tensor("f32", 8, 3)


def steps(tail: ast.Expr, params: dict[str, ast.Type] | None = None) -> list[str]:
    """The steps of `fn f(x: f32[8, 3], i: i32, s: f32) { tail }`."""
    params = params or {"x": X, "i": scalar("i32"), "s": scalar("f32")}
    f = Lowerer(program(const("SCALE", num(0.5)), fn("f", params, tail))).lower("f")
    return str(f).splitlines()[1:-2]


@pytest.mark.parametrize(
    ("tail", "expected"),
    [
        (call("relu", name("x")), ["t1 = const 0.0 : f32", "t2 = maximum x, t1 : f32[8, 3]"]),
        (
            call("sigmoid", name("x")),
            [
                "t1 = const 1.0 : f32",
                "t2 = neg x : f32[8, 3]",
                "t3 = exp t2 : f32[8, 3]",
                "t4 = add t1, t3 : f32[8, 3]",
                "t5 = div t1, t4 : f32[8, 3]",
            ],
        ),
        (
            call("mean", name("x"), axis=num(0)),
            ["t1 = sum x, axis 0 : f32[3]", "t2 = const 8.0 : f32", "t3 = div t1, t2 : f32[3]"],
        ),
        (
            call("mean", name("x")),
            ["t1 = sum x : f32", "t2 = const 24.0 : f32", "t3 = div t1, t2 : f32"],
        ),
        (call("tanh", name("x")), ["t1 = tanh x : f32[8, 3]"]),
        (call("zeros", num(4), num(2)), ["t1 = const 0.0 : f32[4, 2]"]),
        (ast.Cast(name("x"), "i32", S), ["t1 = cast x : i32[8, 3]"]),
        (ast.Cast(name("x"), "f32", S), []),
        (field(name("x"), "T"), ["t1 = transpose x : f32[3, 8]"]),
        (
            ast.Index(name("x"), (ast.Slice(name("i"), binary("+", name("i"), num(2)), S),), S),
            ["t1 = slice x, i : f32[2, 3]"],
        ),
        (ast.Unary("-", num(1.5), S), ["t1 = const -1.5 : f32"]),
        (binary("*", name("s"), name("SCALE")), ["t1 = const 0.5 : f32", "t2 = mul s, t1 : f32"]),
        (binary("<", name("s"), num(0.0)), ["t1 = const 0.0 : f32", "t2 = lt s, t1 : bool"]),
    ],
)
def test_builtins(tail: ast.Expr, expected: list[str]) -> None:
    assert [line.strip() for line in steps(tail)] == expected


def test_struct_result_follows_field_order() -> None:
    pair = struct("Pair", {"a": tensor("f32", 2), "b": tensor("f32", 2)})
    p = name("p")
    lit = ast.StructLit(
        "Pair",
        (ast.FieldInit("b", field(p, "a"), S), ast.FieldInit("a", field(p, "b"), S)),
        S,
    )
    swap = fn("swap", {"p": ast.NamedType("Pair", S)}, lit)
    text = str(Lowerer(program(pair, swap)).lower("swap")).splitlines()
    assert text[0] == "fn swap(p.a: f32[2], p.b: f32[2]) -> (f32[2], f32[2]) {"
    assert text[1] == "  return p.b, p.a"


def failure(prog: ast.Program, fn_name: str, dims: dict[str, int] | None = None) -> str:
    with pytest.raises(LowerError) as error:
        Lowerer(prog).lower(fn_name, dims)
    return str(error.value)


def test_host_function_does_not_lower() -> None:
    assert failure(MLP, "main") == "`main` is a host function, so it does not lower to Tensor IR"


def test_recursion() -> None:
    f = fn("f", {"x": scalar("f32")}, call("f", name("x")))
    assert failure(program(f), "f") == "`f` calls itself, so it can never finish"


def test_host_only_builtin() -> None:
    f = fn("f", {}, call("randn", num(3)))
    assert failure(program(f), "f") == "`randn` can only be called from a host function"


def test_slice_length_must_be_constant() -> None:
    j = scalar("i32")
    sliced = ast.Index(name("x"), (ast.Slice(name("i"), name("j"), S),), S)
    f = fn("f", {"x": X, "i": scalar("i32"), "j": j}, sliced)
    assert failure(program(f), "f") == "the length of a slice must be a constant"


def test_dimensions_must_match() -> None:
    assert failure(MLP, "loss") == "`loss` takes dimensions B, got []"
    assert failure(MLP, "nope") == "no function `nope`"


def test_dimension_that_cannot_be_solved() -> None:
    g = fn(
        "g",
        {"x": ast.TensorType("f32", (ast.DimScale(2, ast.DimName("N", S), S),), S)},
        name("x"),
        dims=("N",),
    )
    f = fn("f", {"x": tensor("f32", 4)}, call("g", name("x")))
    assert failure(program(g, f), "f") == "cannot work out `N` for `g`"
