import numpy as np
import pytest
from numpy.typing import NDArray

import harness
from harness import F32, GPU
from ricci.kernel.matmul import TILE, launch_dims, matmul

F64 = NDArray[np.float64]

# (m, k, n): the MNIST layers forward and backward, then edges: exact tiles, sizes just
# past a tile, k shorter than a tile, and single rows and columns.
SHAPES = [
    (64, 784, 128),
    (64, 128, 10),
    (784, 64, 128),
    (64, 10, 128),
    (16, 16, 16),
    (33, 17, 31),
    (100, 1, 100),
    (1, 300, 1),
]
LAYOUTS = [(False, False), (True, False), (False, True), (True, True)]


@pytest.mark.gpu
@pytest.mark.parametrize(("tx", "ty"), LAYOUTS)
@pytest.mark.parametrize("shape", SHAPES)
def test_matmul(gpu: GPU, tx: bool, ty: bool, shape: tuple[int, int, int]) -> None:
    m, k, n = shape
    # Inputs are made in their stored layout; the einsum subscripts say what that is.
    xs, ys = ("km" if tx else "mk"), ("nk" if ty else "kn")
    dims = {"m": m, "k": k, "n": n}
    rng = np.random.default_rng(0)
    x: F32 = rng.standard_normal([dims[d] for d in xs], dtype=np.float32)
    y: F32 = rng.standard_normal([dims[d] for d in ys], dtype=np.float32)
    got = harness.run(gpu, matmul(tx, ty), {"x": x, "y": y, **dims}, (m, n), launch_dims(m, n))
    # Each output is a dot product, so the same bound as a sum applies.
    spec = f"{xs},{ys}->mn"
    exact: F64 = np.einsum(spec, x.astype(np.float64), y.astype(np.float64))
    scale: F64 = np.einsum(spec, np.abs(x).astype(np.float64), np.abs(y).astype(np.float64))
    np.testing.assert_array_less(np.abs(got - exact), 1e-6 * scale)


def test_kernel_names() -> None:
    assert matmul().name == "matmul_f32_nn"
    assert matmul(transpose_x=True).name == "matmul_f32_tn"
    assert matmul(transpose_y=True).name == "matmul_f32_nt"


def test_launch_dims() -> None:
    assert launch_dims(64, 10) == ((1, 4, 1), (TILE, TILE, 1))
    assert launch_dims(784, 128)[0] == (8, 49, 1)
