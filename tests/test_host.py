"""Host IR: lowering from source, and the fold pass on IR written out by hand."""

from pathlib import Path

import pytest

from ricci import stages
from ricci.build_ast import build_ast
from ricci.checker import check
from ricci.diagnostics import Diagnostics
from ricci.host import ir
from ricci.host.fold import fold
from ricci.host.ir import Var
from ricci.host.lower import lower
from ricci.lexer import lex
from ricci.parser import parse
from ricci.span import Source
from snapshot import check_snapshot

ROOT = Path(__file__).resolve().parent.parent


def host(text: str, name: str = "main", *, folded: bool = True) -> str:
    """The Host IR of function `name` in `text`."""
    diagnostics = Diagnostics()
    checked = check(
        build_ast(parse(lex(Source("t.ri", text), diagnostics), diagnostics)), diagnostics
    )
    assert not list(diagnostics), list(diagnostics)
    fn, dims = next((f, d) for f, d in checked.instances if f.name == name)
    function = lower(checked, fn, dims)
    return str(fold(function) if folded else function)


def body(text: str, *, folded: bool = True) -> list[str]:
    """The instructions of `main`, with indentation and the braces stripped."""
    return [line.strip() for line in host(text, folded=folded).splitlines()[1:-1]]


def function(*instrs: ir.Instr) -> ir.Function:
    return ir.Function("f", (("n", "i32"),), None, instrs)


# -- lowering ---------------------------------------------------------------------


def test_snapshot_mlp() -> None:
    diagnostics = Diagnostics()
    text = (ROOT / "examples/mlp.ri").read_text(encoding="utf-8")
    checked = check(
        build_ast(parse(lex(Source("mlp.ri", text), diagnostics), diagnostics)), diagnostics
    )
    check_snapshot("mlp.tac", stages.tac(checked) + "\n")


def test_expression_is_one_operator_per_step() -> None:
    assert body("fn main() { let a = 2; let b = (a + 3) * a; print(b); }", folded=False) == [
        "a = 2",
        "t1 = a + 3",
        "b = t1 * a",
        "call print b",
        "return",
    ]


def test_for_loop_is_written_out() -> None:
    assert body("fn main() { for i in 0 .. 3 { print(i); } }") == [
        "i = 0",
        "L1:",
        "t1 = i < 3",
        "if_false t1 goto L2",
        "call print i",
        "i = i + 1",
        "goto L1",
        "L2:",
        "return",
    ]


def test_for_loop_bound_is_read_once() -> None:
    lines = body("fn main() { let mut n = 3; for i in 0 .. n { n = n - 1; } }")
    assert lines[2:4] == ["t1 = n", "L1:"] and "t2 = i < t1" in lines


def test_if_else_jumps_over_the_other_branch() -> None:
    assert body("fn main() { let mut x = 1; if x > 0 { x = 2; } else { x = 3; } }") == [
        "x = 1",
        "t1 = x > 0",
        "if_false t1 goto L1",
        "x = 2",
        "goto L2",
        "L1:",
        "x = 3",
        "L2:",
        "return",
    ]


def test_while_loop() -> None:
    lines = body("fn main() { let mut k = 0; while k < 5 { k = k + 1; } }")
    assert lines == [
        "k = 0",
        "L1:",
        "t1 = k < 5",
        "if_false t1 goto L2",
        "k = k + 1",
        "goto L1",
        "L2:",
        "return",
    ]


def test_shadowed_names_stay_apart() -> None:
    text = "fn main() { let x = 1; if true { let x = 2; print(x); } print(x); }"
    assert body(text, folded=False) == [
        "x = 1",
        "if_false true goto L1",
        "x.1 = 2",
        "call print x.1",
        "L1:",
        "call print x",
        "return",
    ]


def test_temporaries_skip_program_names() -> None:
    assert body("fn main() { let t1 = 2; let mut y = t1; y = y + y * y; }")[-2:] == [
        "y = y + t2",
        "return",
    ]


def test_calls_name_the_specialisation() -> None:
    text = """
    fn double<N>(x: f32[N]) -> f32[N] { x + x }
    fn main() { print(double(zeros(3)), double(x: zeros(5))); }
    """
    lines = body(text)
    assert "t2 = call double[N=3] t1" in lines and "t4 = call double[N=5] t3" in lines


def test_host_function_returns_its_tail() -> None:
    text = "fn fact(n: i32) -> i32 { if n <= 1 { return 1; } n * fact(n - 1) }  fn main() {}"
    assert host(text, "fact").splitlines()[-3:] == ["  t4 = n * t3", "  return t4", "}"]


def test_grad_names_the_parameter() -> None:
    text = """
    fn sq(x: f32) -> f32 { x * x }
    fn main() { let w = 3.0; print(grad sq(w) wrt w); }
    """
    assert body(text)[0] == "t1 = grad sq 3.0 wrt x"


def test_struct_fields() -> None:
    text = """
    struct P { w: f32[2] }
    fn main() { let mut p = P { w: zeros(2) }; p.w = p.w * 2.0; }
    """
    assert body(text)[:5] == [
        "t1 = call zeros 2",
        "p = P { w: t1 }",
        "t2 = p.w",
        "t3 = t2 * 2.0",
        "p.w = t3",
    ]


def test_consts_print_their_folded_value() -> None:
    diagnostics = Diagnostics()
    text = "const N = 60000; const STEPS = (N - 64) / 64; const W = zeros(3);"
    checked = check(
        build_ast(parse(lex(Source("t.ri", text), diagnostics), diagnostics)), diagnostics
    )
    assert stages.tac(checked).splitlines() == [
        "const N: i32 = 60000",
        "const STEPS: i32 = 936",
        "const W: f32[3] {",
        "  t1 = call zeros 3",
        "  return t1",
        "}",
    ]


# -- folding ----------------------------------------------------------------------


def test_fold_propagates_and_computes() -> None:
    text = "const N = 60000; const B = 64; fn main() { let n = 7; print(n % (N - B)); }"
    assert body(text, folded=False) == [
        "n = 7",
        "t1 = 60000 - 64",
        "t2 = n % t1",
        "call print t2",
        "return",
    ]
    assert body(text) == ["call print 7", "return"]


@pytest.mark.parametrize(
    ("op", "a", "b", "result"),
    [
        ("+", 2147483647, 1, -2147483648),  # i32 wraps around
        ("/", -7, 2, -3),  # rounds towards zero
        ("%", -7, 2, -1),  # takes the sign of the dividend
        ("*", 0.1, 3.0, 0.30000001192092896),  # each f32 step is rounded to single precision
        ("<", 1, 2, True),
        ("==", True, False, False),
        ("&&", True, False, False),
    ],
)
def test_fold_matches_the_run_time(
    op: str, a: ir.Constant, b: ir.Constant, result: ir.Constant
) -> None:
    folded = fold(function(ir.Binary("t1", op, a, b), ir.Call(None, "print", ((None, Var("t1")),))))
    assert folded.body[0] == ir.Call(None, "print", ((None, result),))


@pytest.mark.parametrize("op", ["/", "%"])
def test_fold_leaves_division_by_zero_to_the_run_time(op: str) -> None:
    step = ir.Binary("t1", op, 1, 0)
    assert fold(function(step, ir.Return(Var("t1")))).body[0] == step


def test_fold_keeps_variables_assigned_twice() -> None:
    steps = (ir.Copy("k", 0), ir.Binary("k", "+", Var("k"), 1), ir.Return(Var("k")))
    assert fold(function(*steps)).body == steps


def test_fold_removes_constant_branches_and_dead_code() -> None:
    folded = fold(
        function(
            ir.Label("L1"),
            ir.Branch(False, "L2"),  # `while false`
            ir.Call(None, "print", ((None, 1),)),
            ir.Jump("L1"),
            ir.Label("L2"),
            ir.Branch(True, "L3"),  # `if true`
            ir.Call(None, "print", ((None, 2),)),
            ir.Label("L3"),
            ir.Return(None),
        )
    )
    assert folded.body == (ir.Call(None, "print", ((None, 2),)), ir.Return(None))
