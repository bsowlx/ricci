"""Every code in docs/errors.md is triggered by a program in tests/diag."""

import re
from pathlib import Path

import pytest

from ricci.cli import main

ROOT = Path(__file__).resolve().parent.parent
DIAG = ROOT / "tests" / "diag"
CODES = re.findall(r"^\| (E\d{4}|R\d\d) \|", (ROOT / "docs/errors.md").read_text(), re.M)


def test_every_code_has_a_program() -> None:
    assert sorted(CODES) == sorted(p.stem for p in DIAG.glob("*.ri"))


@pytest.mark.parametrize("code", CODES)
def test_error(
    code: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(DIAG)
    phase = "ptx" if code.startswith("E06") else "run"
    assert main(["--phase", phase, f"{code}.ri"]) == 2
    out = capsys.readouterr()
    assert out.out == ""
    assert all(f"error[{code}]" in line for line in out.err.splitlines())
    assert out.err == (DIAG / f"{code}.txt").read_text(encoding="utf-8")
