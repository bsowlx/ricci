"""Command-line entry point: `ricci <command>`."""

from __future__ import annotations

import argparse

from ricci import __version__


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="ricci",
        description="Ricci: a shape-typed tensor language that compiles to NVIDIA PTX.",
    )
    parser.add_argument("--version", action="version", version=f"ricci {__version__}")
    commands = parser.add_subparsers(dest="command", metavar="<command>")
    commands.add_parser(
        "doctor",
        help="check the NVIDIA driver and GPU, then run a PTX smoke test",
    )

    args = parser.parse_args(argv)
    if args.command == "doctor":
        from ricci.doctor import run

        return run()

    parser.print_help()
    return 0
