import numpy as np
import pytest
from numpy.typing import NDArray

import harness
from harness import F32, GPU
from ricci.kernel.reduction import WARP, Axis, ReduceOp, launch_dims, reduction

# Narrower than a warp, MNIST's 784, more rows than the grid has warps, more columns than
# the grid has threads, and one long row (a whole-tensor reduction).
SHAPES = [(64, 10), (64, 784), (1009, 131), (5000, 7), (7, 50_000), (1, 100_003)]

F64 = NDArray[np.float64]


def random(shape: tuple[int, int]) -> F32:
    return np.random.default_rng(0).standard_normal(shape, dtype=np.float32)


def run(gpu: GPU, op: ReduceOp, axis: Axis, x: F32) -> F32:
    rows, cols = x.shape
    shape = (rows,) if axis == "row" else (cols,)
    dims = launch_dims(axis, rows, cols, gpu[1].sm_count)
    return harness.run(gpu, reduction(op, axis), {"x": x, "rows": rows, "cols": cols}, shape, dims)


@pytest.mark.gpu
@pytest.mark.parametrize("axis", ["row", "col"])
@pytest.mark.parametrize("shape", SHAPES)
def test_sum(gpu: GPU, axis: Axis, shape: tuple[int, int]) -> None:
    x = random(shape)
    along = 1 if axis == "row" else 0
    # A float sum depends on the order of the adds. Compare with the exact (f64) sum; the
    # rounding error grows with the magnitudes summed, so the bound scales with them.
    exact: F64 = x.sum(along, dtype=np.float64)
    scale: F64 = np.abs(x).sum(along, dtype=np.float64)
    np.testing.assert_array_less(np.abs(run(gpu, "sum", axis, x) - exact), 1e-6 * scale)


@pytest.mark.gpu
@pytest.mark.parametrize("axis", ["row", "col"])
@pytest.mark.parametrize("shape", SHAPES)
def test_max(gpu: GPU, axis: Axis, shape: tuple[int, int]) -> None:
    x = random(shape)
    np.testing.assert_array_equal(run(gpu, "max", axis, x), x.max(1 if axis == "row" else 0))


@pytest.mark.gpu
def test_max_of_negatives(gpu: GPU) -> None:
    x = -np.abs(random((3, 5))) - 1
    np.testing.assert_array_equal(run(gpu, "max", "row", x), x.max(1))


def test_kernel_names() -> None:
    assert reduction("sum", "row").name == "sum_f32_row"
    assert reduction("max", "col").name == "max_f32_col"


def test_launch_dims() -> None:
    assert launch_dims("row", 64, 784, 20) == ((WARP * 64 // 256, 1, 1), (256, 1, 1))
    assert launch_dims("col", 64, 784, 20)[0] == (4, 1, 1)
