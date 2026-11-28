#!/bin/sh
# Usage: ./run.sh --phase lex|parse|sema|ir FILE
# Exit code: 0 valid program, 2 program with errors, 1 compiler failure.
root=$(dirname "$0")
for python in python3 python py; do
    if "$python" -c "import sys; sys.exit(sys.version_info < (3, 10))" 2>/dev/null; then
        PYTHONPATH="$root/src" exec "$python" -m ricci "$@"
    fi
done
echo "run.sh: Python 3.10 or newer is required" >&2
exit 1
