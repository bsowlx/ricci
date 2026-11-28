"""Command-line entry point: `ricci <command>`."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ricci import __version__, ast
from ricci.build_ast import build_ast
from ricci.diagnostics import Diagnostics
from ricci.lexer import lex
from ricci.names import resolve
from ricci.parser import format_tree, parse
from ricci.span import Source


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="ricci",
        description="Ricci: a shape-typed tensor language that compiles to NVIDIA PTX.",
    )
    parser.add_argument("--version", action="version", version=f"ricci {__version__}")
    commands = parser.add_subparsers(dest="command", metavar="<command>")
    build = commands.add_parser("build", help="emit a compiler stage")
    build.add_argument("--emit", choices=["tokens", "parse-tree", "ast", "symbols"], required=True)
    build.add_argument("file", type=Path)
    commands.add_parser(
        "doctor",
        help="check the NVIDIA driver and GPU, then run a PTX smoke test",
    )

    args = parser.parse_args(argv)
    if args.command == "build":
        path: Path = args.file
        try:
            source = Source(str(path), path.read_bytes().decode("utf-8"))
        except (OSError, UnicodeError) as exc:
            print(f"cannot read {path}: {exc}", file=sys.stderr)
            return 1
        diagnostics = Diagnostics()
        tokens = lex(source, diagnostics)
        if args.emit == "tokens":
            for token in tokens:
                print(f"{token.span}+{token.span.length} {token.kind} {token.text!r}")
        else:
            tree = parse(tokens, diagnostics)
            if args.emit == "parse-tree":
                print(format_tree(tree))
            elif not diagnostics:
                program = build_ast(tree)
                if args.emit == "ast":
                    print(ast.sexpr(program))
                else:
                    symbols = resolve(program, diagnostics)
                    if not diagnostics:
                        print(symbols.format())
        for number, error in enumerate(diagnostics.sorted(), 1):
            prefix = f"{number}. " if args.emit != "tokens" else ""
            print(
                f"{prefix}{error.span}+{error.span.length} {error.code} {error.message}",
                file=sys.stderr,
            )
        return int(bool(diagnostics))
    if args.command == "doctor":
        from ricci.doctor import run

        return run()

    parser.print_help()
    return 0
