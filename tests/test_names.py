from pathlib import Path

import pytest

from ricci import ast
from ricci.build_ast import build_ast
from ricci.cli import main
from ricci.diagnostics import Diagnostics
from ricci.lexer import lex
from ricci.names import Symbols, resolve
from ricci.parser import parse
from ricci.span import Source

TESTS = Path(__file__).resolve().parent
FILES = TESTS / "names"


def analyze(text: str) -> tuple[Symbols, Diagnostics]:
    diags = Diagnostics()
    program = build_ast(parse(lex(Source("test.ri", text), diags), diags))
    assert not list(diags)
    return resolve(program, diags), diags


@pytest.mark.parametrize("path", sorted((TESTS.parent / "examples").glob("*.ri")))
def test_examples(path: Path) -> None:
    _, diags = analyze(path.read_text())
    assert not list(diags)


@pytest.mark.parametrize("code", ["E0301", "E0302", "E0304"])
def test_error_golden(
    code: str, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(FILES)
    assert main(["build", "--emit=symbols", f"{code}.ri"]) == 1
    out = capsys.readouterr()
    assert not out.out
    assert out.err == (TESTS / "diag" / f"{code}.stderr").read_text()


def test_symbols_snapshot(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["build", "--emit=symbols", str(FILES / "symbols.ri")]) == 0
    out = capsys.readouterr()
    assert not out.err
    assert out.out == (TESTS / "snapshots/symbols.txt").read_text()


def test_forward_bindings() -> None:
    table, diags = analyze((FILES / "symbols.ri").read_text())
    assert not list(diags)
    first, make, box, width, _ = table.program.items
    assert (
        isinstance(first, ast.Fn) and isinstance(make, ast.Extern) and isinstance(box, ast.Struct)
    )
    x = first.params[0].type
    assert isinstance(x, ast.TensorType)
    n = table.bindings[id(x.dims[0])]
    assert n.kind == "Dim" and n.declaration is first
    assert table.bindings[id(x.dims[1])].declaration is width
    assert table.bindings[id(first.ret)].declaration is box
    b, loop = first.body.stmts
    assert isinstance(b, ast.Let) and isinstance(b.value, ast.Call) and isinstance(loop, ast.For)
    assert table.bindings[id(b.value.func)].declaration is make
    arg = b.value.args[0]
    assert table.bindings[id(arg)].declaration is make.params[0]
    assert table.bindings[id(arg.value)].declaration is first.params[0]
    output = loop.body.stmts[0]
    assert isinstance(output, ast.ExprStmt) and isinstance(output.expr, ast.Call)
    field, i = output.expr.args
    assert table.bindings[id(field.value)].declaration is box.fields[0]
    assert table.bindings[id(i.value)].declaration is loop


def test_shadowing_and_initializer_visibility() -> None:
    table, diags = analyze("fn f(x: i32) { let x = x; for x in x .. x { let x = x; print(x); } x }")
    assert not list(diags)
    f = table.program.items[0]
    assert isinstance(f, ast.Fn)
    x, loop = f.body.stmts
    assert isinstance(x, ast.Let) and isinstance(loop, ast.For)
    inner, output = loop.body.stmts
    assert isinstance(inner, ast.Let) and isinstance(output, ast.ExprStmt)
    assert isinstance(output.expr, ast.Call)
    for use, decl in [
        (x.value, f.params[0]),
        (loop.start, x),
        (loop.stop, x),
        (inner.value, loop),
        (output.expr.args[0].value, inner),
        (f.body.tail, x),
    ]:
        assert table.bindings[id(use)].declaration is decl


@pytest.mark.parametrize(
    ("source", "code"),
    [
        ("fn f() {} const f = 2;", "E0302"),
        ("fn f<N,N>() {}", "E0302"),
        ("fn f(x: i32, x: f32) {}", "E0302"),
        ("struct S { x: i32, x: f32 }", "E0302"),
        ("const print = 2;", "E0302"),
        ("fn f(){ let x = x; }", "E0301"),
        ("fn f(){ if true { let x = 1; } x }", "E0301"),
        ("fn f(x: Missing) {}", "E0301"),
        ("fn f(){ grad missing(1) wrt missing_target }", "E0301 E0301"),
        ("fn f(){ let v = Unknown { a: z }; }", "E0301 E0301"),
        ("struct S {} fn f(x: S) { x.missing }", "E0301"),
        ("fn f(x: f32[M]) {}", "E0301"),
        ("fn f(x: f32[M]) {} const M = A; const A = 2.0 + 1.0;", "E0304"),
        ("fn f<N>(x: i32) { zeros(x); print(N); }", "E0304 E0304"),
        ("fn f<N>() { let N = 2; let x: f32[N] = 0; }", "E0304"),
    ],
)
def test_name_errors(source: str, code: str) -> None:
    _, diags = analyze(source)
    assert [d.code for d in diags] == code.split()


def test_dimension_arguments() -> None:
    _, diags = analyze(
        "fn f<N>(y: i32[N]) { zeros(N+1); randn(N); one_hot(y, N); one_hot(k: N, y: y); }"
    )
    assert not list(diags)


def test_mutually_recursive_functions() -> None:
    table, diags = analyze("fn a() { b() } fn b() { a() }")
    assert not list(diags)
    a, b = table.program.items
    for caller, callee in [(a, b), (b, a)]:
        assert isinstance(caller, ast.Fn) and isinstance(caller.body.tail, ast.Call)
        assert table.bindings[id(caller.body.tail.func)].declaration is callee
