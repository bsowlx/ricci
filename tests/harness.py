"""Runs one kernel on the GPU with NumPy arrays in and out."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from ricci.kernel.elementwise import Dims
from ricci.kernel.ir import Kernel
from ricci.kernel.ptx import emit
from ricci.runtime.cuda import Context, Device
from ricci.runtime.gpu import launch

F32 = NDArray[np.float32]
GPU = tuple[Context, Device]
Arg = F32 | np.float32 | int


def run(
    gpu: GPU, kernel: Kernel, args: dict[str, Arg], shape: tuple[int, ...], dims: tuple[Dims, Dims]
) -> F32:
    """Launch `kernel` with each parameter taken from `args` by name; return `out`."""
    ctx, device = gpu
    module = ctx.load_ptx(emit([kernel], device.target))
    try:
        result: Any = launch(ctx, module.function(kernel.name), kernel, dict(args), shape, dims)
        return result
    finally:
        module.unload()
