from pathlib import Path

import pytest

from ricci import ast
from ricci.build_ast import build_ast
from ricci.checker import Checked, check
from ricci.cli import main
from ricci.diagnostics import Diagnostics
from ricci.lexer import lex
from ricci.parser import parse
from ricci.shapes import Dim
from ricci.span import Source

TESTS = Path(__file__).resolve().parent


def analyze(text: str, errors: str = "") -> Checked:
    diagnostics = Diagnostics()
    program = build_ast(parse(lex(Source("test.ri", text), diagnostics), diagnostics))
    assert not list(diagnostics)
    result = check(program, diagnostics)
    assert [d.code for d in diagnostics.sorted()] == errors.split(), list(diagnostics.sorted())
    return result


@pytest.mark.parametrize("path", sorted((TESTS.parent / "examples").glob("*.ri")))
def test_examples(path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--phase", "sema", str(path)]) == 0
    assert capsys.readouterr().err == ""


def test_independent_errors_in_one_file() -> None:
    analyze(
        (TESTS / "check/catalogue.ri").read_text(),
        "E0301 E0302 E0303 E0304 E0401 E0402 E0403 E0404 E0405 E0406 E0501 E0502 E0407",
    )


def test_inferred_types_fill_the_symbol_table() -> None:
    table = analyze("fn f(x: f32[4, 3]) -> f32[4] { let s = sum(x, axis: 1); s }").symbols
    assert {s.name: s.type for s in table.declarations}["s"] == "f32[4]"


def test_recursive_tensor_functions() -> None:
    analyze("fn f(x: f32) -> f32 { g(x) }  fn g(x: f32) -> f32 { f(x) }", "E0408 E0408")


def test_fresh_specialisations_and_normal_forms() -> None:
    result = analyze("""
        fn split<N, M>(x: f32[N+M], y: f32[N-M]) -> f32[N, M] { zeros(N, M) }
        fn use<N>(x: f32[2*N+2], y: f32[2]) -> f32[2+N,N] { split(x, y) }
        fn main() { let a = split(zeros(8), zeros(2)); let b = split(zeros(5), zeros(3)); }
    """)
    _, wrapper, main_fn = result.symbols.program.items
    assert isinstance(wrapper, ast.Fn) and isinstance(main_fn, ast.Fn)
    n = Dim.variable("N")
    assert result.specialisations[id(wrapper.body.tail)] == {"N": n + Dim(2), "M": n}
    a, b = main_fn.body.stmts
    assert isinstance(a, ast.Let) and isinstance(b, ast.Let)
    assert result.specialisations[id(a.value)] == {"N": Dim(5), "M": Dim(3)}
    assert result.specialisations[id(b.value)] == {"N": Dim(4), "M": Dim(1)}
    assert str(result.types[id(a)]) == "f32[5, 3]"
    assert str(result.types[id(b.value)]) == "f32[4, 1]"


def test_slicing_broadcast_and_reductions() -> None:
    result = analyze("""
        const WIDTH = 8 * 8;
        fn f<N>(x: f32[N,WIDTH], i: i32) -> f32[64] {
            let rows = x[i..i+WIDTH];
            let col = x[i..64+i, i];
            let m = max(rows, axis: 0, keep: true);
            let scores = log_softmax(rows - m, axis: 1);
            sum(scores.T, axis: 1) + col
        }
    """)
    f = result.symbols.program.items[1]
    assert isinstance(f, ast.Fn)
    assert [str(result.types[id(s)]) for s in f.body.stmts] == [
        "f32[64, 64]",
        "f32[64]",
        "f32[1, 64]",
        "f32[64, 64]",
    ]
    assert str(result.types[id(f.body.tail)]) == "f32[64]"


def test_structs_control_flow_and_grad() -> None:
    analyze("""
        struct Box { weight: f32[2] }
        fn loss(p: Box) -> f32 { sum(p.weight) }
        fn get(p: Box, active: bool) -> Box {
            let mut q = p;
            if active { q.weight = zeros(2); } else { return p; }
            grad loss(q) wrt q
        }
    """)


@pytest.mark.parametrize(
    ("program", "errors"),
    [
        ("fn f(x: i32) { x = 1; }", "E0303"),
        ("struct S { x: f32 } fn f(p:S) { p.x = 1.0; }", "E0303"),
        ("fn f(){ if 1 {} while 3.0 {} for i in false .. 1 {} }", "E0401 E0401 E0401"),
        ("fn f(x:i32) -> f32 { x }", "E0407"),
        ("fn f(x:bool) -> f32 { if x {return 1.0;} }", "E0407"),
        ("fn f(x:bool) -> f32 { if x {return 1.0;} else {return 2.0;} }", ""),
        ("fn f(x:f32[2]) { x as i32; x.T; }", "E0401"),
        ("fn f(x:i32[2]) { x == x; }", "E0401"),
        ("fn f(x:f32[2], i:i32) { x[0..i]; x[true]; x[0,0]; }", "E0404 E0401 E0401"),
        ("fn f(x:f32[2], i:i32) { sum(x, axis: i); mean(x, axis: -1); }", "E0406 E0405"),
        ("fn f(x:f32[2]) { sum(x, keep:true); softmax(x); }", "E0406 E0406"),
        ("fn f<N>(x:f32[N]) { let y:f32[3] = x; }", "E0404"),
        ("fn pair<N>(x:f32[N],y:f32[N]) {} fn g(){pair(zeros(2),zeros(3));}", "E0406"),
        ("extern fn f<N>(x:f32[2*N]); fn g(){f(zeros(3));}", "E0406"),
        ("extern fn f<N,M>(x:f32[N+M]); fn g(){f(zeros(3));}", "E0406"),
        ("fn f(x:f32) {} fn g(){f(b:1.0); f(1);}", "E0406 E0406"),
        ("struct S {x:i32} fn f(){S{x:true}; S{}; S{x:1,x:1};}", "E0401 E0406 E0302"),
        ("fn f(x:f32)->f32 { print(x); x } fn g(y:f32){grad f(y) wrt y;}", "E0501"),
        ("fn loss(x:f32)->f32 { x } fn g(x:f32,y:f32){grad loss(x) wrt y;}", "E0502"),
        ("struct S {x:i32} fn loss(x:S)->f32 {0.0} fn g(x:S){grad loss(x) wrt x;}", "E0502"),
        ("fn f(){ let bad=missing; exp(bad)+2; if bad {} true+0; }", "E0301 E0401"),
        ("fn f(x:f32[NO]) { x+x; }", "E0301"),
        ("fn f(){ string{}; }", "E0401"),
        ("const A = B; const B = A;", "E0401"),
        ("fn f(){} fn f(){ missing; } fn g(){ 1+true; }", "E0302 E0301 E0401"),
    ],
)
def test_bad_programs(program: str, errors: str) -> None:
    analyze(program, errors)


@pytest.mark.parametrize(
    ("expr", "expected"),
    [
        ("relu(x)", "f32[2, 3]"),
        ("exp(x)", "f32[2, 3]"),
        ("log(x)", "f32[2, 3]"),
        ("tanh(x)", "f32[2, 3]"),
        ("sigmoid(x)", "f32[2, 3]"),
        ("sqrt(x)", "f32[2, 3]"),
        ("softmax(x, axis: 0)", "f32[2, 3]"),
        ("sum(x)", "f32"),
        ("mean(x, axis: 1)", "f32[2]"),
        ("max(x, axis: 1, keep: true)", "f32[2, 1]"),
        ("one_hot(y, 5)", "f32[2, 5]"),
        ("x @ x.T", "f32[2, 2]"),
        ("x + zeros(3)", "f32[2, 3]"),
        ("x as i32", "i32[2, 3]"),
        ('load_mnist_images("x", 2)', "f32[2, 784]"),
        ('load_mnist_labels("x", 2)', "i32[2]"),
        ("randn(1, 3)", "f32[1, 3]"),
    ],
)
def test_builtin_shapes(expr: str, expected: str) -> None:
    checked = analyze(f"fn f(x:f32[2,3], y:i32[2]) {{ let a = {expr}; }}")
    fn = checked.symbols.program.items[0]
    assert isinstance(fn, ast.Fn)
    assert str(checked.types[id(fn.body.stmts[0])]) == expected


def test_failed_declarations_do_not_hide_other_errors() -> None:
    analyze("const X = 2; const X = missing; fn g(){ false - 1; }", "E0302 E0301 E0401")
    analyze("const X = missing; fn f(x:f32[X]) { sum(x); }", "E0301")
    analyze("extern fn fixed(x:f32[784]); fn g<N>(x:f32[N]) { fixed(x); }", "E0404")


def test_independent_grad_errors() -> None:
    analyze("fn g(x:i32)->i32 {x} fn f(x:i32){grad g(x) wrt x;}", "E0501 E0502")
