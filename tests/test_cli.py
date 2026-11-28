from pathlib import Path

import pytest

from ricci import __version__
from ricci.cli import PHASES, main

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def test_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        main(["--version"])
    assert __version__ in capsys.readouterr().out


@pytest.mark.parametrize(
    ("phase", "fragment"),
    [
        ("lex", "IDENT      softmax_rows"),
        ("parse", "fn softmax_rows<N, D> -> f32[N, D]"),
        ("sema", "softmax_rows"),
        ("ir", "fn softmax_rows[N=4, D=10]"),
        ("ptx", ".visible .entry max_f32_row"),
    ],
)
def test_phase_output(phase: str, fragment: str, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--phase", phase, str(EXAMPLES / "softmax.ri")]) == 0
    out = capsys.readouterr()
    assert fragment in out.out
    assert out.err == ""


def test_run(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    src = tmp_path / "main.ri"
    src.write_text("""
        fn total<N>(x: f32[N]) -> f32 { sum(x) }
        fn main() { let mut n = 0; for i in 0 .. 4 { n = n + i; }
          print(n, total(zeros(5) + 1.0)); }
    """)
    assert main(["--phase", "run", str(src)]) == 0
    assert capsys.readouterr() == ("6 5.0\n", "")


def test_specialised_at_the_call(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    src = tmp_path / "nested.ri"
    src.write_text("""
        fn combine<N>(x: f32[2*N], y: f32[2*N]) -> f32[2*N] { x - y }
        fn outer(x: f32[6], y: f32[6]) -> f32[6] { combine(y: x, x: y) }
    """)
    assert main(["--phase", "ir", str(src)]) == 0
    ir = capsys.readouterr().out
    assert "fn combine[N=3]" in ir and "sub y, x" in ir


def test_mlp_kernels(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--phase", "ptx", str(EXAMPLES / "mlp.ri")]) == 0
    ptx = capsys.readouterr().out
    assert ".entry one_hot_i32_f32(" in ptx
    assert ptx.count(".entry matmul_f32_nn(") == 1


def test_missing_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--phase", "lex", str(tmp_path / "nope.ri")]) == 2
    assert "cannot read the file" in capsys.readouterr().err


@pytest.mark.parametrize("phase", PHASES)
@pytest.mark.parametrize(
    "content",
    [
        b"",
        b"\x00\xff\xfe\x80garbage\x1b[0m",
        'fn main() { print("é中"); }'.encode(),
        b"\xef\xbb\xbf",
        b"fn main() { let x = " + b"(" * 600 + b"1" + b")" * 600 + b"; }",
        b"}}}{{{ fn fn let = = ;;",
    ],
    ids=["empty", "binary", "unicode", "bom", "deep", "symbols"],
)
def test_never_crashes(
    phase: str, content: bytes, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "input.ri"
    path.write_bytes(content)
    assert main(["--phase", phase, str(path)]) in (0, 2)
    assert "Traceback" not in capsys.readouterr().err


def test_compiler_bug_exits_1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def broken(*_: object) -> None:
        raise KeyError("oops")

    monkeypatch.setattr("ricci.cli.lex", broken)
    path = tmp_path / "ok.ri"
    path.write_text("fn main() {}")
    assert main(["--phase", "lex", str(path)]) == 1
    assert capsys.readouterr().err == "ricci: internal error: KeyError: 'oops'\n"


@pytest.mark.gpu
def test_doctor() -> None:
    assert main(["doctor"]) == 0
