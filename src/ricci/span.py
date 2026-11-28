"""Source text, spans and tokens: the positions every phase reports against."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Source:
    """One source file."""

    name: str
    text: str

    def line(self, number: int) -> str:
        """Line `number` (1-based), without its newline."""
        lines = self.text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
        return lines[number - 1] if 0 < number <= len(lines) else ""


@dataclass(frozen=True, slots=True)
class Span:
    """`length` characters starting at `line`:`col` (both 1-based) of `file`."""

    file: str
    line: int
    col: int
    length: int

    def __str__(self) -> str:
        return f"{self.file}:{self.line}:{self.col}"

    def to(self, end: Span) -> Span:
        """The span from the start of `self` to the end of `end`, on `self`'s line."""
        if end.line != self.line:
            return self
        return Span(self.file, self.line, self.col, end.col + end.length - self.col)


@dataclass(frozen=True, slots=True)
class Token:
    kind: str
    text: str
    span: Span
