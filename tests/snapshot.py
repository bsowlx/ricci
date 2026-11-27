"""Golden-file comparison for printed IR and PTX."""

import os
from pathlib import Path

SNAPSHOTS = Path(__file__).parent / "snapshots"


def check_snapshot(name: str, text: str) -> None:
    """Compare with `tests/snapshots/<name>`; `RICCI_UPDATE_SNAPSHOTS=1` rewrites it."""
    path = SNAPSHOTS / name
    if os.environ.get("RICCI_UPDATE_SNAPSHOTS"):
        path.write_text(text, encoding="utf-8", newline="\n")
    assert text == path.read_text(encoding="utf-8")
