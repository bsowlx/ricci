"""Command-line entry point for the compiler and reference runtime."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import NoReturn

from ricci import __version__, ast, stages
from ricci.build_ast import build_ast
from ricci.checker import check
from ricci.diagnostics import Diagnostics, report
from ricci.lexer import lex
from ricci.names import resolve
from ricci.parser import format_tree, parse
from ricci.runtime.cuda import CudaError, Driver
from ricci.runtime.reference import Reference, RuntimeFault
from ricci.span import Source
from ricci.tensor.ir import IRError
from ricci.tensor.lower import LowerError

STAGES = ("tokens", "parse-tree", "ast", "symbols", "tac", "kernels", "ptx")


def _gpu_available() -> bool:
    try:
        return bool(Driver().devices())
    except CudaError:
        return False


def _compile(source: Source, stage: str, diagnostics: Diagnostics) -> str | None:
    tokens = lex(source, diagnostics)
    if stage == "tokens":
        return "\n".join(f"{t.span}+{t.span.length} {t.kind} {t.text!r}" for t in tokens)
    tree = parse(tokens, diagnostics)
    if stage == "parse-tree":
        return format_tree(tree)
    if diagnostics:
        return None
    program = build_ast(tree)
    if stage == "ast":
        return ast.sexpr(program)
    if stage == "symbols":
        table = resolve(program, diagnostics)
        return None if diagnostics else table.format()
    checked = check(program, diagnostics)
    if diagnostics or stage == "check":
        return None
    if stage == "run":
        if not _gpu_available():
            diagnostics.error(
                "R02", "no GPU available; using the NumPy reference backend", program.span
            )
        try:
            Reference(checked, print).run()
        except RuntimeFault as exc:
            diagnostics.error(exc.code, str(exc), exc.span)
        return None
    return stages.emit(checked, stage)


class _Arguments(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        self.print_usage(sys.stderr)
        self.exit(1, f"{self.prog}: {message}\n")


def main(argv: list[str] | None = None) -> int:
    parser = _Arguments(prog="ricci", description="Check, compile and run Ricci tensor programs.")
    parser.add_argument("--version", action="version", version=f"ricci {__version__}")
    commands = parser.add_subparsers(dest="command", metavar="<command>")
    build = commands.add_parser("build", help="compile a program (default: PTX)")
    build.add_argument("--emit", choices=STAGES, default="ptx")
    build.add_argument("-o", type=Path, metavar="FILE", help="write output to FILE")
    build.add_argument("file", type=Path)
    for name, description in (("check", "check names, types and shapes"), ("run", "execute main")):
        commands.add_parser(name, help=description).add_argument("file", type=Path)
    commands.add_parser("doctor", help="check the NVIDIA driver and GPU, then run a PTX smoke test")

    args = parser.parse_args(argv)
    if args.command == "doctor":
        from ricci.doctor import run

        return run()
    if args.command is None:
        parser.print_help()
        return 0

    path: Path = args.file
    try:
        source = Source(str(path), path.read_bytes().decode("utf-8"))
        diagnostics = Diagnostics()
        stage = args.emit if args.command == "build" else args.command
        result = _compile(source, stage, diagnostics)
        status = report(diagnostics, source, sys.stderr)
        if result is not None:
            text = result.rstrip("\n") + "\n" if result else ""
            if args.command == "build" and args.o is not None:
                output: Path = args.o
                if not status:
                    if output.exists() and output.samefile(path):
                        raise ValueError("output file is the input file")
                    output.write_text(text, encoding="utf-8", newline="\n")
            else:
                sys.stdout.write(text)
        return status
    except (OSError, ValueError, ArithmeticError, LowerError, IRError, RecursionError) as exc:
        print(f"1. error: {exc}\n1 error", file=sys.stderr)
        return 1
