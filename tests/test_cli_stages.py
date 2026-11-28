import io
import re
from pathlib import Path

import pytest

from ricci import cli
from ricci.diagnostics import Diagnostics, report
from ricci.span import Source, Span

TESTS = Path(__file__).resolve().parent
SOFTMAX = TESTS.parent / "examples/softmax.ri"


@pytest.mark.parametrize(
    ("stage", "fragment"),
    [
        ("tokens", "IDENT 'softmax_rows'"),
        ("parse-tree", "program"),
        ("ast", "(program"),
        ("symbols", "softmax_rows\tFn"),
        ("tac", "fn softmax_rows[N=4, D=10]"),
        ("kernels", "kernel max_f32_row"),
        ("ptx", ".visible .entry max_f32_row"),
    ],
)
def test_build_stage(
    stage: str, fragment: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "artifact"
    assert cli.main(["build", str(SOFTMAX), f"--emit={stage}", "-o", str(out)]) == 0
    assert fragment in out.read_text()
    assert capsys.readouterr() == ("", "")


def test_default_build_and_failed_output(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["build", str(SOFTMAX)]) == 0
    assert capsys.readouterr().out.startswith(".version")
    src, out = tmp_path / "invalid.ri", tmp_path / "out"
    src.write_text("fn f(){ missing; let x = ; }")
    out.write_text("previous")
    for command in (["run"], ["check"], ["build", "-o", str(out)]):
        assert cli.main([*command, str(src)]) == 1
        stderr = capsys.readouterr().err
        assert "E0201" in stderr and "E0301" not in stderr
    assert out.read_text() == "previous"


def test_run_main(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    src = tmp_path / "main.ri"
    src.write_text("""
        fn total<N>(x: f32[N]) -> f32 { sum(x) }
        fn main() { let mut n = 0; for i in 0 .. 4 { n = n+i; }
          print(n, total(zeros(5)+1.0)); }
    """)
    assert cli.main(["run", str(src)]) == 0
    assert capsys.readouterr().out == "6 5.0\n"


@pytest.mark.parametrize(
    ("code", "program", "status"),
    [
        ("R01", "fn main() { let x = zeros(2); print(x[1..3]); }", 1),
        ("R02", "fn main() { print(1); }", 0),
        ("R03", 'fn main() { load_mnist_labels("labels.idx", 2); }', 1),
    ],
)
def test_runtime_golden(
    code: str,
    program: str,
    status: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NO_COLOR", "")
    monkeypatch.setattr(cli, "_gpu_available", lambda: code != "R02")
    Path("bad.ri").write_text(program)
    Path("labels.idx").write_bytes(bytes.fromhex("00000801 00000001 07"))
    assert cli.main(["run", "bad.ri"]) == status
    assert capsys.readouterr().err == (TESTS / "diag" / f"{code}.stderr").read_text()


class Terminal(io.StringIO):
    def isatty(self) -> bool:
        return True


def test_colour_and_spans(monkeypatch: pytest.MonkeyPatch) -> None:
    diags = Diagnostics()
    diags.error("E0101", "later", Span("x", 2, 1, 1))
    diags.error("E0101", "[earlier]", Span("x", 1, 3, 3))
    src = Source("x", "\tλabc\nx")
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")
    terminal = Terminal()
    assert report(diags, src, terminal) == 1
    assert "\x1b[" in terminal.getvalue()
    for stream in [io.StringIO(), Terminal()]:
        if stream.isatty():
            monkeypatch.setenv("NO_COLOR", "")
        assert report(diags, src, stream) == 1
        out = stream.getvalue()
        assert "\x1b" not in out
        assert out.index("1. error[E0101]: [earlier]") < out.index("2. error[E0101]: later")
        assert "|      ^~~" in out and out.endswith("2 errors\n")


def test_nested_specialisation_and_named_arguments(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    src = tmp_path / "nested.ri"
    src.write_text("""
        fn combine<N>(x: f32[2*N], y: f32[2*N]) -> f32[2*N] { x-y }
        fn outer(x: f32[6], y: f32[6]) -> f32[6] { combine(y: x, x: y) }
    """)
    assert cli.main(["build", "--emit=tac", str(src)]) == 0
    ir = capsys.readouterr().out
    assert "fn combine[N=3]" in ir and "sub y, x" in ir


def test_mlp_kernel_module(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["build", "--emit=ptx", str(SOFTMAX.with_name("mlp.ri"))]) == 0
    ptx = capsys.readouterr().out
    assert ".entry one_hot_i32_f32(" in ptx
    assert ptx.count(".entry matmul_f32_nn(") == 1


def test_error_catalogue_has_stderr_goldens() -> None:
    codes = set(
        re.findall(
            r"^\| [^|\n]+ \| (E\d{4}|R\d{2}) \|",
            (TESTS.parent / "SPEC.md").read_text(encoding="utf-8"),
            re.MULTILINE,
        )
    )
    golden = "\n".join(p.read_text(encoding="utf-8") for p in (TESTS / "diag").glob("*.stderr"))
    assert set(re.findall(r"(?:error|notice)\[(\w+)\]", golden)) == codes
