"""Reductions: fold each row, or each column, of a row-major `[rows, cols]` view.

Any reduction the language allows lands on one of two views. Reducing the last axis is a
row reduction: `sum(x, axis: 1)` on `[64, 10]`, or a whole tensor as a single row.
Reducing the first axis is a column reduction: the bias gradient, `[64, 128] -> [128]`.

    row   one warp per row. Each lane folds every 32nd element, then five shuffle steps
          combine the 32 partial results. Lanes read neighbouring elements.
    col   one thread per column, folding down the rows. Neighbouring threads read
          neighbouring elements.

`mean` is `sum` followed by an elementwise divide. `keep: true` changes the shape but not
the data, so it needs no kernel of its own.
"""

from __future__ import annotations

import math
from typing import Literal

from ricci.kernel import elementwise
from ricci.kernel.elementwise import Dims, grid_stride, thread_index
from ricci.kernel.ir import ArithOp, Buffer, Builder, Kernel, Value

WARP = 32

ReduceOp = Literal["sum", "max"]
Axis = Literal["row", "col"]

_COMBINE: dict[ReduceOp, ArithOp] = {"sum": "add", "max": "max"}
_IDENTITY: dict[ReduceOp, float] = {"sum": 0.0, "max": -math.inf}


def reduction(op: ReduceOp, axis: Axis) -> Kernel:
    """`out[r] = op(x[r, :])` for a row reduction, `out[c] = op(x[:, c])` for a column one."""
    b = Builder(f"{op}_f32_{axis}")
    x, out = b.buffer("x"), b.buffer("out")
    rows, cols = b.scalar("rows"), b.scalar("cols")
    if axis == "row":
        _rows(b, op, x, out, rows, cols)
    else:
        _cols(b, op, x, out, rows, cols)
    return b.build()


def _rows(b: Builder, op: ReduceOp, x: Buffer, out: Buffer, rows: Value, cols: Value) -> None:
    combine = _COMBINE[op]
    identity = b.const(_IDENTITY[op])
    warp = b.const(WARP, "i32")
    lane = b.special("laneid")
    first_lane = b.binary("eq", lane, b.const(0, "i32"))
    thread, threads = thread_index(b)
    # Every lane of a warp gets the same row, so the warp stays together for the shuffles.
    with b.loop(b.binary("div", thread, warp), rows, b.binary("div", threads, warp), "r") as r:
        start = b.binary("mul", r, cols)
        stop = b.binary("add", start, cols)
        with b.fold(b.binary("add", start, lane), stop, warp, identity, "k") as f:
            f.next = b.binary(combine, f.acc, b.load(x, f.index))
        total = f.result
        for mask in (16, 8, 4, 2, 1):
            total = b.binary(combine, total, b.shuffle_xor(total, mask))
        with b.when(first_lane):
            b.store(out, r, total)


def _cols(b: Builder, op: ReduceOp, x: Buffer, out: Buffer, rows: Value, cols: Value) -> None:
    identity = b.const(_IDENTITY[op])
    n = b.binary("mul", rows, cols)
    with grid_stride(b, cols, "c") as c:
        with b.fold(c, n, cols, identity, "k") as f:
            f.next = b.binary(_COMBINE[op], f.acc, b.load(x, f.index))
        b.store(out, c, f.result)


def launch_dims(axis: Axis, rows: int, cols: int, sm_count: int) -> tuple[Dims, Dims]:
    """Grid and block sizes: a warp for each row, or a thread for each column."""
    return elementwise.launch_dims(rows * WARP if axis == "row" else cols, sm_count)
