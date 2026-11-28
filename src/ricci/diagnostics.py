"""Diagnostics: every phase records errors here and keeps going."""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass

from ricci.span import Span

_CODE = re.compile(r"E0[1-5]\d\d|R\d\d")


@dataclass(frozen=True, slots=True)
class Diagnostic:
    code: str
    message: str
    span: Span

    def __post_init__(self) -> None:
        if not _CODE.fullmatch(self.code):
            raise ValueError(f"bad diagnostic code {self.code!r}")

    def __str__(self) -> str:
        return f"{self.span}: error[{self.code}]: {self.message}"


class Diagnostics:
    """Errors in the order they were found."""

    def __init__(self) -> None:
        self._items: list[Diagnostic] = []

    def error(self, code: str, message: str, span: Span) -> Diagnostic:
        d = Diagnostic(code, message, span)
        self._items.append(d)
        return d

    def sorted(self) -> list[Diagnostic]:
        return sorted(self._items, key=lambda d: (d.span.file, d.span.line, d.span.col))

    def __iter__(self) -> Iterator[Diagnostic]:
        return iter(self._items)

    def __len__(self) -> int:
        return len(self._items)
