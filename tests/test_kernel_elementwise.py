import ctypes
from collections.abc import Callable, Iterator

import numpy as np
import pytest
from numpy.typing import NDArray

from ricci.kernel.elementwise import THREADS, binary, launch_dims, unary
from ricci.kernel.ir import ArithOp, Kernel, UnaryOp
from ricci.kernel.ptx import emit
from ricci.runtime.cuda import Context, Device, Driver

F32 = NDArray[np.float32]

BINARY: dict[ArithOp, Callable[[F32, F32], F32]] = {
    "add": np.add,
    "sub": np.subtract,
    "mul": np.multiply,
    "div": np.divide,
    "max": np.maximum,
    "min": np.minimum,
}
# Exact ops must match NumPy bit for bit; the rest go through approximate hardware units.
UNARY: dict[UnaryOp, tuple[Callable[[F32], F32], float]] = {
    "neg": (np.negative, 0.0),
    "abs": (np.abs, 0.0),
    "sqrt": (np.sqrt, 0.0),
    "exp": (np.exp, 1e-5),
    "log": (np.log, 1e-5),
    "tanh": (np.tanh, 1e-3),
}

# Bigger than one full grid on any GPU, so every thread loops several times.
N = 1_000_003


@pytest.fixture(scope="module")
def gpu() -> Iterator[tuple[Context, Device]]:
    driver = Driver()
    yield driver.context(), driver.devices()[0]


def run(gpu: tuple[Context, Device], kernel: Kernel, *inputs: F32) -> F32:
    ctx, device = gpu
    n = inputs[0].size
    nbytes = 4 * n
    module = ctx.load_ptx(emit([kernel], device.target))
    buffers = [ctx.alloc(max(nbytes, 4)) for _ in range(len(inputs) + 1)]
    try:
        for buf, array in zip(buffers, inputs, strict=False):
            ctx.to_device(buf, array.ctypes.data, nbytes)
        grid, block = launch_dims(n, device.sm_count)
        ctx.launch(module.function(kernel.name), grid, block, [*buffers, ctypes.c_int32(n)])
        ctx.synchronize()
        out = np.empty(n, np.float32)
        ctx.to_host(out.ctypes.data, buffers[-1], nbytes)
        return out
    finally:
        for buf in buffers:
            ctx.free(buf)
        module.unload()


def random(n: int, seed: int = 0) -> F32:
    return np.random.default_rng(seed).standard_normal(n, dtype=np.float32)


@pytest.mark.gpu
@pytest.mark.parametrize("op", list(BINARY))
def test_binary(gpu: tuple[Context, Device], op: ArithOp) -> None:
    x, y = random(N, 1), random(N, 2)
    with np.errstate(divide="ignore"):
        expected = BINARY[op](x, y)
    np.testing.assert_array_equal(run(gpu, binary(op), x, y), expected)


@pytest.mark.gpu
@pytest.mark.parametrize("op", list(UNARY))
def test_unary(gpu: tuple[Context, Device], op: UnaryOp) -> None:
    x = random(N)
    if op in ("log", "sqrt"):
        x = np.abs(x) + np.float32(0.01)
    reference, rtol = UNARY[op]
    np.testing.assert_allclose(run(gpu, unary(op), x), reference(x), rtol=rtol, atol=1e-6)


@pytest.mark.gpu
@pytest.mark.parametrize("n", [1, THREADS - 1, THREADS, THREADS + 1, 3 * THREADS + 7])
def test_sizes(gpu: tuple[Context, Device], n: int) -> None:
    x, y = random(n, 1), random(n, 2)
    np.testing.assert_array_equal(run(gpu, binary("add"), x, y), x + y)


def test_launch_dims() -> None:
    assert launch_dims(0, 20) == ((1, 1, 1), (THREADS, 1, 1))
    assert launch_dims(THREADS + 1, 20)[0] == (2, 1, 1)
    assert launch_dims(10**9, 20)[0] == (160, 1, 1)
