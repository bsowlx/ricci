"""Diagnostics: every phase records errors here and keeps going."""

from __future__ import annotations

import os
import re
from collections.abc import Iterator
from dataclasses import dataclass
from typing import TextIO

from rich.cells import cell_len
from rich.console import Console
from rich.text import Text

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
    start = d.span.col - 1
    prefix = cell_len(line[:start].expandtabs(4))
    end = cell_len(line[: start + d.span.length].expandtabs(4))
    caret = " " * prefix + "^" + "~" * max(0, end - prefix - 1)
    severity = "notice" if d.code == "R02" else "error"
    lines = [
        f"{severity}[{d.code}]: {d.message}",
        f" --> {d.span}",
        f"{gutter} |",
        f"{d.span.line} | {line.expandtabs(4)}",
        f"{gutter} | {caret} {d.label}".rstrip(),
    ]
    lines.extend(f"  = note: {note}" for note in d.notes)
    if d.help:
        lines.append(f"help: {d.help}")
    return "\n".join(lines)


def report(diagnostics: Diagnostics, source: Source, stream: TextIO) -> int:
    """Print errors in source order. R02 announces a successful CPU fallback."""
    colour = stream.isatty() and "NO_COLOR" not in os.environ
    console = Console(
        file=stream,
        force_terminal=colour,
        color_system="auto" if colour else None,
        highlight=False,
        markup=False,
    )
    count = 0
    for d in diagnostics.sorted():
        body = render(d, source)
        if d.code != "R02":
            count += 1
            body = f"{count}. {body}"
        text = Text(body)
        text.stylize("bold yellow" if d.code == "R02" else "bold red", 0, body.index("\n"))
        console.print(text, soft_wrap=True)
    if count:
        console.print(f"{count} error{'s' if count != 1 else ''}", style="bold red", soft_wrap=True)
    return int(count > 0)
