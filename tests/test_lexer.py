from pathlib import Path

import pytest

from ricci.cli import main
from ricci.diagnostics import Diagnostics
from ricci.lexer import lex
from ricci.span import Source
from snapshot import check_snapshot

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
    assert main(["--phase", "lex", "tokens.ri"]) == 0
    out = capsys.readouterr()
    check_snapshot("tokens.txt", out.out)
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
def test_recovery(code: str, source: str, survivors: list[str]) -> None:
    diags = Diagnostics()
    tokens = lex(Source("bad.ri", source), diags)
    assert {d.code for d in diags} == {code}
    assert [t.text for t in tokens] == [*survivors, ""]


@pytest.mark.parametrize("source", ["", "  \n\t", "// only a comment\n/* and a block */"])
def test_no_code(source: str) -> None:
    diags = Diagnostics()
    lex(Source("empty.ri", source), diags)
    assert [str(d) for d in diags] == ["empty.ri:1:1: error[E0105]: the file has no code"]
