from pathlib import Path

import pytest

from ricci.cli import main
from ricci.diagnostics import Diagnostics
from ricci.lexer import lex
from ricci.span import Source

TESTS = Path(__file__).resolve().parent


@pytest.mark.parametrize(
    "path", sorted((TESTS.parent / "examples").glob("*.ri")), ids=lambda p: p.name
)
def test_examples(path: Path) -> None:
    diags = Diagnostics()
    tokens = lex(Source(str(path), path.read_text()), diags)
    assert not list(diags)
    assert tokens[-1].kind == "EOF"


def test_token_dump(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    Path("tokens.ri").write_bytes(
        b"// ignored\r\n/* outer\n /* inner */ end */\t"
        b"const struct fn extern let mut if else for in while return\r"
        b"grad wrt as true false f32 i32 bool if_ string _a2\n"
        b'0..5 0.05 1e-3 2.5E+4 "// /* */"\n'
        b"-> == != <= >= && || - + * / % @ = < > ! . , : ; ( ) [ ] { }"
    )
    assert main(["build", "--emit=tokens", "tokens.ri"]) == 0
    out = capsys.readouterr()
    assert out.out == (TESTS / "snapshots/tokens.txt").read_text()
    assert out.err == ""


@pytest.mark.parametrize(
    ("code", "source", "survivors"),
    [
        ("E0101", "$x#\n?y", ["x", "y"]),
        ("E0102", '"open\nnext "also open', ["next"]),
        ("E0103", "ok /* outer\n /* inner */", ["ok"]),
        ("E0104", "1e 3abc 1.2.3 3_4 4E+; 5..6", [";", "5", "..", "6"]),
    ],
)
def test_error_golden(
    code: str,
    source: str,
    survivors: list[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    Path("bad.ri").write_text(source, encoding="utf-8", newline="\n")
    assert main(["build", "--emit=tokens", "bad.ri"]) == 1
    out = capsys.readouterr()
    assert out.err == (TESTS / "diag" / f"{code}.stderr").read_text()
    assert [line.split(" ", 2)[2] for line in out.out.splitlines()] == [
        repr(text) for text in [*survivors, ""]
    ]
