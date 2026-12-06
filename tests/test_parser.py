from pathlib import Path

import pytest

from ricci import ast
from ricci.build_ast import build_ast
from ricci.cli import main
from ricci.diagnostics import Diagnostics
from ricci.lexer import lex
from ricci.parser import Tree, format_tree, parse
from ricci.span import Source
from snapshot import check_snapshot

TESTS = Path(__file__).resolve().parent
FILES = TESTS / "parser"


def tree_for(text: str, diagnostics: Diagnostics) -> Tree:
    tokens = lex(Source("test.ri", text), diagnostics)
    tree = parse(tokens, diagnostics)
    assert list(tree.tokens()) == tokens
    return tree


def program_for(text: str) -> ast.Program:
    diagnostics = Diagnostics()
    tree = tree_for(text, diagnostics)
    assert not list(diagnostics)
    return build_ast(tree)


@pytest.mark.parametrize(
    "path", [*sorted((TESTS.parent / "examples").glob("*.ri")), FILES / "forms.ri"]
)
def test_parses_cleanly(path: Path) -> None:
    program = program_for(path.read_text())
    assert program.items


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("a || b && c == d + e @ -x as f32", "(a || (b && (c == (d + (e @ (-(x as f32)))))))"),
        ("a - b - c", "((a - b) - c)"),
        ("!-x", "(!(-x))"),
        ("(a < b) == c", "((a < b) == c)"),
        ("p.f(x, axis: 1)[i..j].T", "p.f(x, axis: 1)[i .. j].T"),
    ],
)
def test_precedence(source: str, expected: str) -> None:
    item = program_for(f"const result = {source};").items[0]
    assert isinstance(item, ast.Const)
    assert ast.source(item.value) == expected


def test_parse_tree_keeps_every_token() -> None:
    tree = format_tree(tree_for("const x = 2 + 3 * 4;", Diagnostics()))
    assert tree.splitlines()[:8] == [
        "program",
        "  const",
        "    CONST const",
        "    IDENT x",
        "    EQ =",
        "    binary",
        "      literal",
        "        INT 2",
    ]
    assert "      binary\n        literal\n          INT 3\n        STAR *" in tree
    assert tree.endswith("    SEMI ;\n  EOF")


def test_tree_snapshot(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--phase", "parse", str(FILES / "sample.ri")]) == 0
    out = capsys.readouterr()
    check_snapshot("sample.tree", out.out)
    assert not out.err


@pytest.mark.parametrize(
    ("file", "codes"),
    [
        ("four.ri", ["E0201", "E0203", "E0204", "E0205"]),
        ("unclosed.ri", ["E0202"]),
    ],
)
def test_reports_every_syntax_error(
    file: str, codes: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["--phase", "parse", str(FILES / file)]) == 2
    out = capsys.readouterr()
    assert not out.out
    assert [line.split("error[")[1][:5] for line in out.err.splitlines()] == codes


@pytest.mark.parametrize(
    ("source", "code"),
    [
        ("fn f(){ let x = a < b < c; }", "E0201"),
        ("fn f(){ let x = a + grad f(x) wrt x; }", "E0201"),
        ("fn f(){ (x).y = 1; }", "E0204"),
        ("fn f(){ a().b = 1; }", "E0204"),
        ("fn f(){ x[0] = 1; }", "E0204"),
        ("fn f(){ let x = f(a b); }", "E0201"),
        ("fn f(){ let x = f(a; let y = 1; }", "E0202"),
        ("fn f(){ let x = (; }", "E0202"),
        ("const x = a[1;", "E0202"),
        ("struct A { x: i32", "E0202"),
        ("fn f(x: f32[2,3,4]) { let n = 1; }", "E0203"),
        ("fn f(x: f32[]) {}", "E0203"),
        ("fn f(x: f32[n*m]) {}", "E0203"),
        ("fn f(x: f32[n/2]) {}", "E0203"),
        ("fn f(x: f32[2*(n*m)]) {}", "E0203"),
        ("const p = P{ x: ; };", "E0201"),
        ("fn f() { x", "E0202"),
        ("fn f(x: f32[2*3]) {}", "E0203"),
        ("fn f(){ let x = 1 let y = 2; }", "E0201"),
        ("fn f(){ let x = grad f(x); }", "E0205"),
    ],
)
def test_syntax_error(source: str, code: str) -> None:
    diags = Diagnostics()
    tree = tree_for(source + "\nconst after = 42;", diags)
    assert [d.code for d in diags] == [code]
    assert tree.branches[-1].kind == "const"


def test_resumes_at_statements_and_items() -> None:
    diags = Diagnostics()
    tree = tree_for(
        "fn f(){ let x = 1 let y = ; let ok = 2; } const bad = fn g(){ } struct S {}", diags
    )
    assert [d.code for d in diags] == ["E0201"] * 3
    assert [item.kind for item in tree.branches] == ["fn", "error", "fn", "struct"]
    assert [stmt.kind for stmt in tree.branches[0].branches[-1].branches] == [
        "error",
        "error",
        "let",
    ]


def test_bad_signature_recovers_into_body() -> None:
    diags = Diagnostics()
    tree_for("fn bad(x: f32[]) { let y = ; } fn good() {}", diags)
    assert [d.code for d in diags] == ["E0203", "E0201"]
