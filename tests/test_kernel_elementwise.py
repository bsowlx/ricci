import ctypes
import itertools
import math
from collections.abc import Callable, Iterator
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from ricci.kernel.elementwise import THREADS, Pattern, binary, launch_dims, unary
from ricci.kernel.ir import ArithOp, Buffer, Kernel, UnaryOp
from ricci.kernel.ptx import emit
from ricci.runtime.cuda import Context, Device, Driver

F32 = NDArray[np.float32]
Operand = F32 | np.float32

BINARY: dict[ArithOp, Callable[[Operand, Operand], F32]] = {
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
# Odd sizes, so rows never line up with blocks.
ROWS, COLS = 1009, 131

PATTERNS: list[Pattern] = ["full", "row", "col", "scalar"]
PAIRS = [(x, y) for x, y in itertools.product(PATTERNS, PATTERNS) if (x, y) != ("scalar", "scalar")]


@pytest.fixture(scope="module")
def gpu() -> Iterator[tuple[Context, Device]]:
    driver = Driver()
    yield driver.context(), driver.devices()[0]


def run(
    gpu: tuple[Context, Device], kernel: Kernel, inputs: dict[str, Operand], shape: tuple[int, ...]
) -> F32:
    """Launch `kernel` with arguments matched to its parameters by name."""
    ctx, device = gpu
    out = np.empty(shape, np.float32)
    sizes = {"n": math.prod(shape), "d": shape[-1]}
    module = ctx.load_ptx(emit([kernel], device.target))
    buffers: dict[str, ctypes.c_uint64] = {}
    args: list[Any] = []
    try:
        for p in kernel.params:
            value = inputs.get(p.name)
            if isinstance(p, Buffer):
                host = out if p.name == "out" else np.ascontiguousarray(value, np.float32)
                buf = buffers[p.name] = ctx.alloc(max(host.nbytes, 4))
                if p.name != "out" and host.nbytes:
                    ctx.to_device(buf, host.ctypes.data, host.nbytes)
                args.append(buf)
            elif value is not None:
                args.append(ctypes.c_float(float(value)))
            else:
                args.append(ctypes.c_int32(sizes[p.name]))
        grid, block = launch_dims(sizes["n"], device.sm_count)
        ctx.launch(module.function(kernel.name), grid, block, args)
        ctx.synchronize()
        ctx.to_host(out.ctypes.data, buffers["out"], out.nbytes)
        return out
    finally:
        for buf in buffers.values():
            ctx.free(buf)
        module.unload()


def random(shape: int | tuple[int, ...], seed: int = 0) -> F32:
    return np.random.default_rng(seed).standard_normal(shape, dtype=np.float32)


def operand(pattern: Pattern, seed: int) -> Operand:
    match pattern:
        case "full":
            return random((ROWS, COLS), seed)
        case "row":
            return random(COLS, seed)
        case "col":
            return random((ROWS, 1), seed)
        case "scalar":
            return random(1, seed)[0]


@pytest.mark.gpu
@pytest.mark.parametrize("op", list(BINARY))
def test_binary(gpu: tuple[Context, Device], op: ArithOp) -> None:
    x, y = random(N, 1), random(N, 2)
    with np.errstate(divide="ignore"):
        expected = BINARY[op](x, y)
    np.testing.assert_array_equal(run(gpu, binary(op), {"x": x, "y": y}, (N,)), expected)


@pytest.mark.gpu
@pytest.mark.parametrize("op", ["sub", "div"])
@pytest.mark.parametrize(("px", "py"), PAIRS)
def test_broadcast(gpu: tuple[Context, Device], op: ArithOp, px: Pattern, py: Pattern) -> None:
    x, y = operand(px, 1), operand(py, 2)
    with np.errstate(divide="ignore"):
        expected = BINARY[op](x, y) + np.zeros((ROWS, COLS), np.float32)
    got = run(gpu, binary(op, px, py), {"x": x, "y": y}, (ROWS, COLS))
    np.testing.assert_array_equal(got, expected)


@pytest.mark.gpu
@pytest.mark.parametrize("op", list(UNARY))
def test_unary(gpu: tuple[Context, Device], op: UnaryOp) -> None:
    x = random(N)
    if op in ("log", "sqrt"):
        x = np.abs(x) + np.float32(0.01)
    reference, rtol = UNARY[op]
    got = run(gpu, unary(op), {"x": x}, (N,))
    np.testing.assert_allclose(got, reference(x), rtol=rtol, atol=1e-6)


@pytest.mark.gpu
@pytest.mark.parametrize("n", [1, THREADS - 1, THREADS, THREADS + 1, 3 * THREADS + 7])
def test_sizes(gpu: tuple[Context, Device], n: int) -> None:
    x, y = random(n, 1), random(n, 2)
    np.testing.assert_array_equal(run(gpu, binary("add"), {"x": x, "y": y}, (n,)), x + y)


def test_kernel_names() -> None:
    assert binary("add").name == "add_f32"
    assert binary("add", "full", "row").name == "add_f32_full_row"


def test_only_needed_parameters() -> None:
    assert [p.name for p in binary("mul", "scalar", "full").params] == ["x", "y", "out", "n"]
    assert [p.name for p in binary("sub", "full", "col").params] == ["x", "y", "out", "n", "d"]


def test_two_scalars_rejected() -> None:
    with pytest.raises(ValueError, match="at least one tensor"):
        binary("add", "scalar", "scalar")


def test_launch_dims() -> None:
    assert launch_dims(0, 20) == ((1, 1, 1), (THREADS, 1, 1))
    assert launch_dims(THREADS + 1, 20)[0] == (2, 1, 1)
    assert launch_dims(10**9, 20)[0] == (160, 1, 1)
