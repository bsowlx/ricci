from pathlib import Path

import pytest

from ricci import __version__
from ricci.cli import main


def test_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        main(["--version"])
    assert __version__ in capsys.readouterr().out


def test_missing_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--phase", "lex", str(tmp_path / "nope.ri")]) == 2
    assert "cannot read the file" in capsys.readouterr().err


@pytest.mark.parametrize(
    "content",
    [b"", b"\x00\xff\xfe\x80garbage\x1b[0m", 'let s = "é中";'.encode(), b"\xef\xbb\xbf"],
    ids=["empty", "binary", "unicode", "bom"],
)
def test_never_crashes(content: bytes, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "input.ri"
    path.write_bytes(content)
    assert main(["--phase", "lex", str(path)]) in (0, 2)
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
