"""Diagnostics: every phase records errors here and keeps going."""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass

from ricci.span import Span

_CODE = re.compile(r"E0[1-5]\d\d|R\d\d")

PHASES = {
    "E01": "lexer",
    "E02": "parser",
    "E03": "names",
    "E04": "types",
    "E05": "grad",
    "R": "runtime",
}


@dataclass(frozen=True, slots=True)
class Diagnostic:
    code: str
    message: str
    span: Span
    label: str = ""
    notes: tuple[str, ...] = ()
    help: str | None = None

    def __post_init__(self) -> None:
        if not _CODE.fullmatch(self.code):
            raise ValueError(f"bad diagnostic code {self.code!r}")

    @property
    def phase(self) -> str:
        return PHASES[self.code[:3] if self.code.startswith("E") else "R"]


class Diagnostics:
    """Errors in the order they were found."""

    def __init__(self) -> None:
        self._items: list[Diagnostic] = []

    def error(
        self,
        code: str,
        message: str,
        span: Span,
        *,
        label: str = "",
        notes: tuple[str, ...] = (),
        help: str | None = None,
    ) -> Diagnostic:
        d = Diagnostic(code, message, span, label, notes, help)
        self._items.append(d)
        return d

    def sorted(self) -> list[Diagnostic]:
        return sorted(self._items, key=lambda d: (d.span.file, d.span.line, d.span.col))

    def __iter__(self) -> Iterator[Diagnostic]:
        return iter(self._items)

    def __len__(self) -> int:
        return len(self._items)
