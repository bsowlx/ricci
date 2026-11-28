"""Elementwise kernels: a grid-stride loop with one step per element.

Every thread starts at its global index and jumps by the total number of threads, so a
fixed grid covers a tensor of any size.

Broadcasting is settled at compile time. The shape checker knows how each input lines
up with the output, so each kernel carries exactly the index math its inputs need:

    full     x[i]          same shape as the output
    row      x[i % d]      one row, repeated down the rows      f32[D]    into f32[N, D]
    col      x[i / d]      one column, repeated across          f32[N, 1] into f32[N, D]
    scalar   x             a host value passed as a parameter   f32
"""

from __future__ import annotations

from contextlib import AbstractContextManager
from typing import Literal

from ricci.kernel.ir import ArithOp, Buffer, Builder, IntOp, Kernel, UnaryOp, Value

THREADS = 256
BLOCKS_PER_SM = 8

Dims = tuple[int, int, int]
Pattern = Literal["full", "row", "col", "scalar"]


def thread_index(b: Builder) -> tuple[Value, Value]:
    """This thread's index in the whole grid, and the number of threads in the grid."""
    block, size, thread = b.special("ctaid.x"), b.special("ntid.x"), b.special("tid.x")
    index = b.binary("add", b.binary("mul", block, size), thread)
    return index, b.binary("mul", b.special("nctaid.x"), size)


def grid_stride(b: Builder, n: Value, name: str = "i") -> AbstractContextManager[Value]:
    """`for i = global thread index to n step total threads`."""
    start, stride = thread_index(b)
    return b.loop(start, n, stride, name=name)


def unary(op: UnaryOp) -> Kernel:
    """`out[i] = op(x[i])` over f32."""
    b = Builder(f"{op}_f32")
    x, out = b.buffer("x"), b.buffer("out")
    n = b.scalar("n")
    with grid_stride(b, n) as i:
        b.store(out, i, b.unary(op, b.load(x, i)))
    return b.build()


def binary(op: ArithOp, x: Pattern = "full", y: Pattern = "full") -> Kernel:
    """`out = x op y` over f32, each input broadcast to `out` by its pattern.

    `out` is `n` elements, row-major with `d` columns; `d` is a parameter only when a
    pattern needs it.
    """
    if x == y == "scalar":
        raise ValueError("a kernel needs at least one tensor input")
    suffix = "" if x == y == "full" else f"_{x}_{y}"
    b = Builder(f"{op}_f32{suffix}")
    sources = {"x": _source(b, "x", x), "y": _source(b, "y", y)}
    out = b.buffer("out")
    n = b.scalar("n")
    d = b.scalar("d") if {x, y} & {"row", "col"} else None
    with grid_stride(b, n) as i:
        read = _Reader(b, i, d)
        lhs, rhs = read(sources["x"], x), read(sources["y"], y)
        b.store(out, i, b.binary(op, lhs, rhs))
    return b.build()


def one_hot() -> Kernel:
    """Expand one integer label per row into a dense f32 indicator matrix."""
    b = Builder("one_hot_i32_f32")
    labels, out = b.buffer("labels", "i32"), b.buffer("out")
    n, depth = b.scalar("n"), b.scalar("depth")
    with grid_stride(b, n) as i:
        row, col = b.binary("div", i, depth), b.binary("rem", i, depth)
        b.store(out, i, b.const(0.0))
        with b.when(b.binary("eq", b.load(labels, row), col)):
            b.store(out, i, b.const(1.0))
    return b.build()


def _source(b: Builder, name: str, pattern: Pattern) -> Buffer | Value:
    return b.scalar(name, "f32") if pattern == "scalar" else b.buffer(name)


class _Reader:
    """Loads element `i` of the output's view of an input; row and column indices are shared."""

    def __init__(self, b: Builder, i: Value, d: Value | None) -> None:
        self.b, self.i, self.d = b, i, d
        self.index: dict[Pattern, Value] = {"full": i}

    def __call__(self, source: Buffer | Value, pattern: Pattern) -> Value:
        if isinstance(source, Value):
            return source
        return self.b.load(source, self._index(pattern))

    def _index(self, pattern: Pattern) -> Value:
        if pattern not in self.index:
            assert self.d is not None
            op: IntOp | ArithOp = "rem" if pattern == "row" else "div"
            self.index[pattern] = self.b.binary(op, self.i, self.d)
        return self.index[pattern]


def launch_dims(n: int, sm_count: int) -> tuple[Dims, Dims]:
    """Grid and block sizes: enough blocks to cover `n`, at most `BLOCKS_PER_SM` per SM."""
    blocks = max(1, min(-(-n // THREADS), BLOCKS_PER_SM * sm_count))
    return (blocks, 1, 1), (THREADS, 1, 1)
