"""Matrix multiply: `out[m, n] = x[m, k] @ y[k, n]`, tiled through shared memory.

Each block computes one 16x16 tile of `out`, one thread per element. It walks along `k`
16 at a time: the block copies a 16x16 tile of `x` and of `y` into shared memory, waits
at a barrier, and each thread does 16 multiply-adds from there. Every element is read
from global memory once per tile instead of once per thread, the classic tiled matmul.

Either input may be stored transposed (`x` as `[k, m]`, `y` as `[n, k]`), which is what
backpropagation needs: `xT @ g` and `g @ wT`. As with BLAS's `transa` and `transb`, only
the reads change, so no transpose ever runs on its own.
"""

from __future__ import annotations

from ricci.kernel.elementwise import Dims
from ricci.kernel.ir import Buffer, Builder, Kernel, Value

TILE = 16
# One spare column per row: threads that copy a transposed tile write down a column,
# and the padding spreads those writes over different shared-memory banks.
STRIDE = TILE + 1


def matmul(transpose_x: bool = False, transpose_y: bool = False) -> Kernel:
    """`out = x @ y` over f32; `x` is `[m, k]` (or `[k, m]` transposed), `y` is `[k, n]`."""
    suffix = "".join("t" if t else "n" for t in (transpose_x, transpose_y))
    b = Builder(f"matmul_f32_{suffix}")
    x, y, out = b.buffer("x"), b.buffer("y"), b.buffer("out")
    m, k, n = b.scalar("m"), b.scalar("k"), b.scalar("n")
    blk = _Block(b)
    xs, ys = b.shared("xs", TILE * STRIDE), b.shared("ys", TILE * STRIDE)
    row0 = b.binary("mul", b.special("ctaid.y"), blk.tile)
    col0 = b.binary("mul", b.special("ctaid.x"), blk.tile)
    row, col = b.binary("add", row0, blk.ty), b.binary("add", col0, blk.tx)
    zero_i, one_i = b.const(0, "i32"), b.const(1, "i32")

    with b.fold(zero_i, k, blk.tile, blk.zero, "t") as f:
        # xs gets rows row0.. and columns t.. of x; ys gets rows t.. and columns col0.. of y.
        if transpose_x:
            blk.stage(x, xs, f.index, row0, k, m, transposed=True)
        else:
            blk.stage(x, xs, row0, f.index, m, k, transposed=False)
        if transpose_y:
            blk.stage(y, ys, col0, f.index, n, k, transposed=True)
        else:
            blk.stage(y, ys, f.index, col0, k, n, transposed=False)
        b.barrier()
        with b.fold(zero_i, blk.tile, one_i, f.acc, "j") as dot:
            a = b.load(xs, blk.slot(blk.ty, dot.index))
            c = b.load(ys, blk.slot(dot.index, blk.tx))
            dot.next = b.fma(a, c, dot.acc)
        # No thread may refill the tiles while another is still reading them.
        b.barrier()
        f.next = dot.result

    with b.when(b.binary("lt", row, m)), b.when(b.binary("lt", col, n)):
        b.store(out, b.binary("add", b.binary("mul", row, n), col), f.result)
    return b.build()


class _Block:
    """Values every thread of the block needs, read once at the top of the kernel."""

    def __init__(self, b: Builder) -> None:
        self.b = b
        self.tile, self.stride = b.const(TILE, "i32"), b.const(STRIDE, "i32")
        self.zero = b.const(0.0)
        self.tx, self.ty = b.special("tid.x"), b.special("tid.y")

    def slot(self, r: Value, c: Value) -> Value:
        """Index of (r, c) in a shared tile."""
        return self.b.binary("add", self.b.binary("mul", r, self.stride), c)

    def stage(
        self,
        src: Buffer,
        tile: Buffer,
        p0: Value,
        q0: Value,
        rows: Value,
        cols: Value,
        *,
        transposed: bool,
    ) -> None:
        """Copy the 16x16 block at (`p0`, `q0`) of `src`, stored `[rows, cols]`, into `tile`.

        Thread (ty, tx) reads element (p0 + ty, q0 + tx), so neighbouring threads read
        neighbouring addresses. A transposed source is written transposed, so `tile` always
        holds the block the way the multiply reads it. Past the edges it holds zeros.
        """
        b, tx, ty = self.b, self.tx, self.ty
        slot = self.slot(tx, ty) if transposed else self.slot(ty, tx)
        b.store(tile, slot, self.zero)
        p, q = b.binary("add", p0, ty), b.binary("add", q0, tx)
        with b.when(b.binary("lt", p, rows)), b.when(b.binary("lt", q, cols)):
            b.store(tile, slot, b.load(src, b.binary("add", b.binary("mul", p, cols), q)))


def launch_dims(m: int, n: int) -> tuple[Dims, Dims]:
    """One 16x16 block for each tile of `out`."""
    return (-(-n // TILE), -(-m // TILE), 1), (TILE, TILE, 1)
