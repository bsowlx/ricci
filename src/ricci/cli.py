"""Command-line entry point: `ricci --phase <phase> FILE`, also run by `run.sh`.

Exit codes: 0 when the program is valid, 2 when it has errors, 1 when the compiler itself fails.
"""

from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path

from ricci import __version__
from ricci.diagnostics import Diagnostics
from ricci.lexer import format_tokens, lex
from ricci.span import Source

PHASES = ("lex",)
OK, INVALID, CRASH = 0, 2, 1


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(encoding="utf-8", errors="replace")
    if argv[:1] == ["doctor"]:
        from ricci.doctor import run

        return run()

    parser = argparse.ArgumentParser(
        prog="ricci",
        description="Ricci: a shape-typed tensor language that compiles to NVIDIA PTX.",
        epilog="`ricci doctor` checks the NVIDIA driver and GPU.",
    )
    parser.add_argument("--version", action="version", version=f"ricci {__version__}")
    parser.add_argument("--phase", choices=PHASES, required=True, help="the last phase to run")
    parser.add_argument("file", type=Path)
    args = parser.parse_args(argv)
    try:
        return compile_file(args.phase, args.file)
    except Exception as exc:  # a bug in the compiler, never in the program
        print(f"ricci: internal error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return CRASH


def compile_file(phase: str, path: Path) -> int:
    """Run every phase up to `phase` and print its output, or the errors that stopped it."""
    try:
        text = path.read_bytes().decode("utf-8", errors="replace")
    except OSError as exc:
        print(f"{path}: error: cannot read the file: {exc.strerror}", file=sys.stderr)
        return INVALID
    diagnostics = Diagnostics()
    tokens = lex(Source(str(path), text), diagnostics)
    if diagnostics:
        return report(diagnostics)
    print(format_tokens(tokens))
    return OK


def report(diagnostics: Diagnostics) -> int:
    for d in diagnostics.sorted():
        print(d, file=sys.stderr)
    return INVALID
