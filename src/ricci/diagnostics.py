"""Diagnostics: every phase records errors here and keeps going."""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass

from ricci.span import Source, Span

_CODE = re.compile(r"E0[1-5]\d\d|R\d\d")

PHASES = {
    "E01": "lexer",
    "E02": "parser",
    "E03": "names",
    "E04": "types",
    "E05": "grad",
    "R": "runtime",
}


# Shared explanations for the semantic catalogue. A check can supply more specific advice.
_ADVICE = {
    "E0301": ("names must be visible at their use", "check the spelling and enclosing scope"),
    "E0302": ("each scope permits one declaration per name", "rename or remove the duplicate"),
    "E0303": (
        "parameters and ordinary let bindings are immutable",
        "use a mutable local declared with let mut",
    ),
    "E0304": (
        "dimension parameters and run-time values have different roles",
        "use a dimension parameter or an integer constant in a shape",
    ),
    "E0401": (
        "Ricci has no implicit conversions",
        "match the expected type or use an explicit numeric cast",
    ),
    "E0402": ("trailing axes must be equal or one", "align the shapes or retain a singleton axis"),
    "E0403": ("matmul requires f32[m, k] @ f32[k, n]", "match the left columns to the right rows"),
    "E0404": (
        "shape equalities must hold for every specialization",
        "use matching dimension expressions or a statically known length",
    ),
    "E0405": ("axes are zero-based", "choose an axis smaller than the tensor rank"),
    "E0406": (
        "arguments must satisfy the callee's signature",
        "check argument names, types and dimensions",
    ),
    "E0407": (
        "every return path must match the declared result",
        "change the returned expression or the return annotation",
    ),
    "E0501": (
        "grad differentiates a scalar tensor computation",
        "use a tensor function and reduce its result to a scalar f32",
    ),
    "E0502": (
        "the differentiation target must be a float argument of the loss",
        "pass the target place to the loss and use f32 for its fields",
    ),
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
        if code in _ADVICE:
            note, suggestion = _ADVICE[code]
            notes = notes or (note,)
            help = help or suggestion
        d = Diagnostic(code, message, span, label, notes, help)
        self._items.append(d)
        return d

    def sorted(self) -> list[Diagnostic]:
        return sorted(self._items, key=lambda d: (d.span.file, d.span.line, d.span.col))

    def __iter__(self) -> Iterator[Diagnostic]:
        return iter(self._items)

    def __len__(self) -> int:
        return len(self._items)


def render(d: Diagnostic, source: Source) -> str:
    line = source.line(d.span.line)
    width = len(str(d.span.line))
    gutter = " " * width
    caret = " " * (d.span.col - 1) + "^" * max(1, min(d.span.length, len(line) - d.span.col + 1))
    lines = [
        f"error[{d.code}]: {d.message}",
        f" --> {d.span}",
        f"{gutter} |",
        f"{d.span.line} | {line}",
        f"{gutter} | {caret} {d.label}".rstrip(),
    ]
    lines.extend(f"  = note: {note}" for note in d.notes)
    if d.help:
        lines.append(f"help: {d.help}")
    return "\n".join(lines)
