import pytest

from ricci import __version__
from ricci.cli import main


def test_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        main(["--version"])
    assert __version__ in capsys.readouterr().out


@pytest.mark.gpu
def test_doctor() -> None:
    assert main(["doctor"]) == 0
