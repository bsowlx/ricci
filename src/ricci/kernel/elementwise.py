"""Elementwise kernels: a grid-stride loop with one step per element.

Every thread starts at its global index and jumps by the total number of threads, so a
fixed grid covers a tensor of any size.
"""

from __future__ import annotations

from contextlib import AbstractContextManager

from ricci.kernel.ir import ArithOp, Builder, Kernel, UnaryOp, Value

THREADS = 256
BLOCKS_PER_SM = 8

Dims = tuple[int, int, int]


def grid_stride(b: Builder, n: Value) -> AbstractContextManager[Value]:
    """`for i = global thread index to n step total threads`."""
    block, size, thread = b.special("ctaid.x"), b.special("ntid.x"), b.special("tid.x")
    start = b.binary("add", b.binary("mul", block, size), thread)
    stride = b.binary("mul", b.special("nctaid.x"), size)
    return b.loop(start, n, stride, name="i")


def unary(op: UnaryOp) -> Kernel:
    """`out[i] = op(x[i])` over f32."""
    b = Builder(f"{op}_f32")
    x, out = b.buffer("x"), b.buffer("out")
    n = b.scalar("n")
    with grid_stride(b, n) as i:
        b.store(out, i, b.unary(op, b.load(x, i)))
    return b.build()


def binary(op: ArithOp) -> Kernel:
    """`out[i] = x[i] op y[i]` over f32."""
    b = Builder(f"{op}_f32")
    x, y, out = b.buffer("x"), b.buffer("y"), b.buffer("out")
    n = b.scalar("n")
    with grid_stride(b, n) as i:
        b.store(out, i, b.binary(op, b.load(x, i), b.load(y, i)))
    return b.build()


def launch_dims(n: int, sm_count: int) -> tuple[Dims, Dims]:
    """Grid and block sizes: enough blocks to cover `n`, at most `BLOCKS_PER_SM` per SM."""
    blocks = max(1, min(-(-n // THREADS), BLOCKS_PER_SM * sm_count))
    return (blocks, 1, 1), (THREADS, 1, 1)
