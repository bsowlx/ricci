import re

import pytest

from ricci.tensor.ir import Builder, IRError, TensorType, format_functions
from ricci.tensor.parse import parse, parse_type

# One of every op.
EVERY = """\
fn every[N=4](x: f32[4, 3], y: i32[4], i: i32, m: bool) -> (f32[2, 3], f32, bool) {
  t1 = const 0.5 : f32
  t2 = const 2 : i32
  t3 = const true : bool
  t4 = const -inf : f32[4, 3]
  t5 = neg x : f32[4, 3]
  t6 = exp t5 : f32[4, 3]
  t7 = maximum t6, t4 : f32[4, 3]
  t8 = rem y, t2 : i32[4]
  t9 = lt x, t1 : bool[4, 3]
  t10 = and m, t3 : bool
  t11 = not t10 : bool
  t12 = sum t7, axis 1 : f32[4]
  t13 = reshape t12 : f32[4, 1]
  t14 = max t7 : f32
  t15 = transpose x : f32[3, 4]
  t16 = matmul t15, t13 : f32[3, 1]
  t17 = cast y : f32[4]
  t18 = one_hot y, 3 : f32[4, 3]
  t19 = slice t18, i : f32[2, 3]
  return t19, t14, t11
}"""


def test_round_trip() -> None:
    [every] = parse(EVERY)
    assert str(every) == EVERY
    assert parse(str(every)) == [every]


def test_round_trip_from_builder() -> None:
    f = Builder("softmax[N=4, D=10]")
    x = f.param("x", "f32", (4, 10))
    m = f.reshape(f.reduce("max", x, 1), (4, 1))
    e = f.unary("exp", f.binary("sub", x, m))
    s = f.reshape(f.reduce("sum", e, 1), (4, 1))
    softmax = f.build(f.binary("div", e, s))
    assert parse(str(softmax)) == [softmax]


def test_several_functions() -> None:
    a = Builder("a")
    a_out = a.unary("neg", a.param("x"))
    b = Builder("b")
    b_out = b.unary("abs", b.param("x", "i32", (3,)))
    functions = [a.build(a_out), b.build(b_out)]
    assert parse(format_functions(functions)) == functions


def test_types() -> None:
    assert parse_type("f32") == TensorType("f32")
    assert parse_type("bool[2, 3]") == TensorType("bool", (2, 3))


def program(*steps: str, header: str = "fn f(x: f32) -> f32 {") -> str:
    return "\n".join([header, *(f"  {s}" for s in steps), "}"])


@pytest.mark.parametrize(
    ("text", "message"),
    [
        (program("t1 = neg y : f32", "return t1"), "line 2: `y` is not defined"),
        (
            program("t1 = neg x : f32[2]", "return t1"),
            "line 2: `t1` is f32[2], but `neg` gives f32",
        ),
        (program("t1 = frob x : f32", "return t1"), "line 2: unknown op `frob`"),
        (program("t1 = add x : f32", "return t1"), "line 2: `add` takes 2 operands, got 1"),
        (program("t1 = const 1.5 : i32", "return x"), "line 2: `1.5` is not a literal of type i32"),
        (
            program("t1 = sum x, dim 0 : f32", "return t1"),
            "line 2: expected `axis N`, found `dim 0`",
        ),
        (program("t1 = neg x : f64", "return t1"), "line 2: `f64` is not a type"),
        (program("t1 = neg x : f32[a]", "return t1"), "line 2: `f32[a]` is not a type"),
        (program("t1 = one_hot x, k : f32", "return t1"), "`one_hot` needs a number, got `k`"),
        (program("t1 = slice x, x : f32", "return t1"), "`slice` gives a tensor, not a scalar"),
        (program("return x", header="fn f(x f32) -> f32 {"), "line 1: `x f32` is not a parameter"),
        (
            program("t1 = matmul x, x : f32", "return t1"),
            "line 2: `matmul` needs f32[m, n], got f32",
        ),
        (program("t1 = neg x : f32", "t1 = neg x : f32"), "line 3: `t1` defined twice"),
        (program("return x", "t1 = neg x : f32"), "line 3: nothing may follow `return`"),
        (program("whatever"), "line 2: cannot read `whatever`"),
        (program(), "line 2: `f` has no `return`"),
        (
            program("return x", header="fn f(x: f32) -> i32 {"),
            "line 3: `f` returns f32, but its header says i32",
        ),
        (program("return x", header="fn f(x: f32, x: f32) -> f32 {"), "line 1: `x` defined twice"),
        ("x = 1", "line 1: expected `fn`, found `x = 1`"),
        ("fn f(x: f32) -> f32 {\n  return x", "`f` has no closing `}`"),
    ],
)
def test_errors(text: str, message: str) -> None:
    with pytest.raises(IRError, match=re.escape(message)):
        parse(text)
