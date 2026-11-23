import itertools
import math
from collections.abc import Callable

import numpy as np
import pytest

import harness
from harness import F32, GPU
from ricci.kernel.elementwise import THREADS, Pattern, binary, launch_dims, unary
from ricci.kernel.ir import ArithOp, Kernel, UnaryOp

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


def run(gpu: GPU, kernel: Kernel, inputs: dict[str, Operand], shape: tuple[int, ...]) -> F32:
    n = math.prod(shape)
    sizes = {"n": n, "d": shape[-1]}
    return harness.run(gpu, kernel, {**sizes, **inputs}, shape, launch_dims(n, gpu[1].sm_count))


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
def test_binary(gpu: GPU, op: ArithOp) -> None:
    x, y = random(N, 1), random(N, 2)
    with np.errstate(divide="ignore"):
        expected = BINARY[op](x, y)
    np.testing.assert_array_equal(run(gpu, binary(op), {"x": x, "y": y}, (N,)), expected)


@pytest.mark.gpu
@pytest.mark.parametrize("op", ["sub", "div"])
@pytest.mark.parametrize(("px", "py"), PAIRS)
def test_broadcast(gpu: GPU, op: ArithOp, px: Pattern, py: Pattern) -> None:
    x, y = operand(px, 1), operand(py, 2)
    with np.errstate(divide="ignore"):
        expected = BINARY[op](x, y) + np.zeros((ROWS, COLS), np.float32)
    got = run(gpu, binary(op, px, py), {"x": x, "y": y}, (ROWS, COLS))
    np.testing.assert_array_equal(got, expected)


@pytest.mark.gpu
@pytest.mark.parametrize("op", list(UNARY))
def test_unary(gpu: GPU, op: UnaryOp) -> None:
    x = random(N)
    if op in ("log", "sqrt"):
        x = np.abs(x) + np.float32(0.01)
    reference, rtol = UNARY[op]
    got = run(gpu, unary(op), {"x": x}, (N,))
    np.testing.assert_allclose(got, reference(x), rtol=rtol, atol=1e-6)


@pytest.mark.gpu
@pytest.mark.parametrize("n", [1, THREADS - 1, THREADS, THREADS + 1, 3 * THREADS + 7])
def test_sizes(gpu: GPU, n: int) -> None:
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
