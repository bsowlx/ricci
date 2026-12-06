"""Command-line entry point: `ricci --phase <phase> FILE`, also run by `run.sh`.

Exit codes: 0 when the program is valid, 2 when it has errors, 1 when the compiler itself fails.
"""

from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path

from ricci import __version__, ast, stages
from ricci.build_ast import build_ast
from ricci.checker import check
from ricci.diagnostics import Diagnostics
from ricci.lexer import format_tokens, lex
from ricci.parser import format_tree, parse
from ricci.runtime.cuda import CudaError
from ricci.span import Source, Span

PHASES = ("lex", "parse", "sema", "ir", "ptx", "run", "gpu")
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
    except ModuleNotFoundError as missing:  # NumPy, which only `--phase run` needs
        print(
            f"ricci: --phase {args.phase} needs {missing.name}: pip install {missing.name}",
            file=sys.stderr,
        )
        return CRASH
    except CudaError as exc:  # no NVIDIA driver or GPU, which only `--phase gpu` needs
        print(f"ricci: --phase {args.phase}: {exc}", file=sys.stderr)
        return CRASH
    except Exception as exc:  # a bug in the compiler, never in the program
        print(f"ricci: internal error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return CRASH


def compile_file(phase: str, path: Path) -> int:
    """Run every phase up to `phase` and print its output, or the errors that stopped it."""
    try:
        text = path.read_bytes().decode("utf-8-sig", errors="replace")
    except OSError as exc:
        print(f"{path}: error: cannot read the file: {exc.strerror}", file=sys.stderr)
        return INVALID
    diagnostics = Diagnostics()
    try:
        output = run_phases(phase, Source(str(path), text), diagnostics)
    except RecursionError:
        span = Span(str(path), 1, 1, 0)
        diagnostics.error("E0206", "the program is nested too deeply to compile", span)
        output = None
    for d in diagnostics.sorted():
        print(d, file=sys.stderr)
    if diagnostics:
        return INVALID
    if output:
        print(output)
    return OK


def run_phases(phase: str, source: Source, diagnostics: Diagnostics) -> str | None:
    """The output of `phase`, or None once a phase has reported errors."""
    tokens = lex(source, diagnostics)
    if diagnostics:
        return None
    if phase == "lex":
        return format_tokens(tokens)
    tree = parse(tokens, diagnostics)
    if diagnostics:
        return None
    program = build_ast(tree)
    if phase == "parse":
        return f"{format_tree(tree)}\n\n{ast.tree(program)}"
    checked = check(program, diagnostics)
    if diagnostics:
        return None
    if phase == "sema":
        return checked.symbols.format()
    if phase == "ir":
        return stages.tac(checked)
    if phase == "ptx":
        try:
            return stages.ptx(checked)
        except stages.NoKernel as missing:
            diagnostics.error("E0601", str(missing), program.span)
            return None
    from ricci.runtime.reference import Reference, RuntimeFault

    try:
        gpu = None
        if phase == "gpu":
            from ricci.runtime.gpu import Gpu

            gpu = Gpu(checked)
        Reference(checked, print, gpu).run()
    except stages.NoKernel as missing:
        diagnostics.error("E0601", str(missing), program.span)
    except RuntimeFault as fault:
        diagnostics.error(fault.code, str(fault), fault.span)
    return None
