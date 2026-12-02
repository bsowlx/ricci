import re

import pytest

from ricci.tensor.ir import (
    Binary,
    Builder,
    Const,
    Function,
    IRError,
    Shape,
    TensorType,
    Unary,
    Value,
    broadcast,
    verify,
)

LAYER = """\
fn layer[B=64](x: f32[64, 784], w: f32[784, 128], b: f32[128]) -> f32[64, 128] {
  t1 = matmul x, w : f32[64, 128]
  t2 = add t1, b : f32[64, 128]
  t3 = const 0.0 : f32
  t4 = maximum t2, t3 : f32[64, 128]
  return t4
}"""


def layer() -> Function:
    """`relu(x @ w + b)`, with relu as `maximum` against 0.0."""
    f = Builder("layer[B=64]")
    x, w, b = (
        f.param("x", "f32", (64, 784)),
        f.param("w", "f32", (784, 128)),
        f.param("b", "f32", (128,)),
    )
    h = f.binary("add", f.matmul(x, w), b)
    return f.build(f.binary("maximum", h, f.const(0.0)))


def test_print() -> None:
    assert str(layer()) == LAYER


def test_types() -> None:
    assert str(TensorType("f32")) == "f32"
    assert str(TensorType("i32", (64,))) == "i32[64]"
    assert TensorType("bool", (2, 3)).rank == 2


def test_temporaries_skip_parameter_names() -> None:
    f = Builder("f")
    t1 = f.param("t1")
    assert f.unary("neg", t1).name == "t2"


def test_several_results() -> None:
    f = Builder("f")
    x = f.param("x", "f32", (3,))
    text = str(f.build(x, f.reduce("sum", x)))
    assert text.splitlines()[0] == "fn f(x: f32[3]) -> (f32[3], f32) {"
    assert text.splitlines()[-2] == "  return x, t1"


@pytest.mark.parametrize(
    ("s", "t", "out"),
    [
        ((64, 10), (10,), (64, 10)),
        ((4, 10), (4, 1), (4, 10)),
        ((1, 10), (4, 1), (4, 10)),
        ((), (3,), (3,)),
        ((3,), (4,), None),
        ((2, 3), (3, 2), None),
        ((64,), (64, 1), (64, 64)),
    ],
)
def test_broadcast(s: Shape, t: Shape, out: Shape | None) -> None:
    assert broadcast(s, t) == out
    assert broadcast(t, s) == out


def test_shape_rules() -> None:
    f = Builder("f")
    x, y = f.param("x", "f32", (64, 10)), f.param("y", "i32", (64,))
    i = f.param("i", "i32")
    assert f.reduce("max", x, 1).type == TensorType("f32", (64,))
    assert f.reduce("sum", x).type == TensorType("f32")
    assert f.reshape(f.reduce("sum", x, 1), (64, 1)).type == TensorType("f32", (64, 1))
    assert f.transpose(x).type == TensorType("f32", (10, 64))
    assert f.binary("lt", x, f.const(0.0)).type == TensorType("bool", (64, 10))
    assert f.binary("rem", y, f.const(3)).type == TensorType("i32", (64,))
    assert f.cast(y, "f32").type == TensorType("f32", (64,))
    assert f.one_hot(y, 10).type == TensorType("f32", (64, 10))
    assert f.slice(x, i, 16).type == TensorType("f32", (16, 10))
    assert f.const(True).type == TensorType("bool")
    assert f.const(0.0, (3, 4)).type == TensorType("f32", (3, 4))


@pytest.mark.parametrize(
    ("step", "message"),
    [
        ("matmul x w", "f: `matmul` inner dimensions differ: f32[64, 784] and f32[128, 10]"),
        ("matmul x y", "f: `matmul` needs f32[m, n], got i32[64]"),
        ("add x y", "f: `add` operands differ: f32[64, 784] and i32[64]"),
        ("add x w", "f: `add` shapes do not broadcast: f32[64, 784] and f32[128, 10]"),
        ("exp y", "f: `exp` does not take i32[64]"),
        ("rem x x", "f: `rem` does not take f32[64, 784]"),
        ("sum x 2", "f: `sum` axis 2 is out of range for f32[64, 784]"),
        ("reshape x", "f: cannot reshape f32[64, 784] to f32[64, 785]"),
        ("transpose y", "f: `transpose` needs T[m, n], got i32[64]"),
        ("one_hot x", "f: `one_hot` needs i32[n], got f32[64, 784]"),
        ("one_hot y 0", "f: `one_hot` depth must be positive, got 0"),
        ("not x", "f: `not` does not take f32[64, 784]"),
        ("sum bool", "f: `sum` does not take bool[64]"),
        ("slice x y", "f: `slice start` needs i32, got i32[64]"),
        ("zeros", "f: dimensions must be positive, got [0, 3]"),
    ],
)
def test_shape_errors(step: str, message: str) -> None:
    f = Builder("f")
    x, w, y = (
        f.param("x", "f32", (64, 784)),
        f.param("w", "f32", (128, 10)),
        f.param("y", "i32", (64,)),
    )
    steps = {
        "matmul x w": lambda: f.matmul(x, w),
        "matmul x y": lambda: f.matmul(x, y),
        "add x y": lambda: f.binary("add", x, y),
        "add x w": lambda: f.binary("add", x, w),
        "exp y": lambda: f.unary("exp", y),
        "rem x x": lambda: f.binary("rem", x, x),
        "sum x 2": lambda: f.reduce("sum", x, 2),
        "reshape x": lambda: f.reshape(x, (64, 785)),
        "transpose y": lambda: f.transpose(y),
        "one_hot x": lambda: f.one_hot(x, 10),
        "one_hot y 0": lambda: f.one_hot(y, 0),
        "not x": lambda: f.unary("not", x),
        "sum bool": lambda: f.reduce("sum", f.binary("lt", y, y)),
        "slice x y": lambda: f.slice(x, y, 8),
        "zeros": lambda: f.const(0.0, (0, 3)),
    }
    with pytest.raises(IRError) as error:
        steps[step]()
    assert str(error.value) == message


def test_slice_bounds() -> None:
    f = Builder("f")
    x, i = f.param("x", "f32", (64, 10)), f.param("i", "i32")
    # Bounds are checked at runtime. Only the axis and result shape must be valid IR.
    assert f.slice(x, i, 65).type == TensorType("f32", (65, 10))
    with pytest.raises(IRError, match="axis 2 is out of range"):
        f.slice(x, i, 1, axis=2)
    with pytest.raises(IRError, match="dimensions must be positive"):
        f.slice(x, i, 0)


F32 = TensorType("f32", (4,))
X, T1 = Value("x", F32), Value("t1", F32)


@pytest.mark.parametrize(
    ("function", "message"),
    [
        (Function("f", (X,), (Unary(T1, "neg", Value("y", F32)),), (T1,)), "`y` used before"),
        (Function("f", (X,), (Unary(X, "neg", X),), (X,)), "`x` defined twice"),
        (Function("f", (X, X), (), (X,)), "`x` defined twice"),
        (
            Function("f", (X,), (Unary(T1, "neg", Value("x", TensorType("f32"))),), (T1,)),
            "used as f32",
        ),
        (
            Function("f", (X,), (Unary(Value("t1", TensorType("f32")), "neg", X),), (X,)),
            "`neg` gives",
        ),
        (Function("f", (X,), (Binary(T1, "add", X, X),), ()), "returns nothing"),
        (Function("f", (X,), (), (T1,)), "`t1` used before"),
        (Function("f", (Value("x", TensorType("f32", (0,))),), (), (X,)), "parameter `x`"),
        (Function("f", (Value("a b", F32),), (), (X,)), "`a b` is not a valid name"),
        (Function("f(x)", (X,), (), (X,)), "`f(x)` is not a valid function name"),
        (Function("f", (), (Const(T1, 1, (4,)),), (T1,)), "`const` gives i32"),
    ],
)
def test_verify_rejects(function: Function, message: str) -> None:
    with pytest.raises(IRError, match=re.escape(message)):
        verify(function)


def test_verify_accepts_built_function() -> None:
    verify(layer())
