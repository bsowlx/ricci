"""Runs one kernel on the GPU with NumPy arrays in and out."""

from __future__ import annotations

import ctypes
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ricci.kernel.elementwise import Dims
from ricci.kernel.ir import Buffer, Kernel
from ricci.kernel.ptx import emit
from ricci.runtime.cuda import Context, Device

F32 = NDArray[np.float32]
GPU = tuple[Context, Device]
Arg = F32 | np.float32 | int


def run(
    gpu: GPU, kernel: Kernel, args: dict[str, Arg], shape: tuple[int, ...], dims: tuple[Dims, Dims]
) -> F32:
    """Launch `kernel` with each parameter taken from `args` by name; return `out`."""
    ctx, device = gpu
    out = np.empty(shape, np.float32)
    module = ctx.load_ptx(emit([kernel], device.target))
    buffers: dict[str, ctypes.c_uint64] = {}
    params: list[Any] = []
    try:
        for p in kernel.params:
            if isinstance(p, Buffer):
                host = out if p.name == "out" else np.ascontiguousarray(args[p.name], np.float32)
                buf = buffers[p.name] = ctx.alloc(max(host.nbytes, 4))
                if p.name != "out" and host.nbytes:
                    ctx.to_device(buf, host.ctypes.data, host.nbytes)
                params.append(buf)
            elif p.type == "f32":
                params.append(ctypes.c_float(float(args[p.name])))
            else:
                params.append(ctypes.c_int32(int(args[p.name])))
        ctx.launch(module.function(kernel.name), *dims, params)
        ctx.synchronize()
        ctx.to_host(out.ctypes.data, buffers["out"], out.nbytes)
        return out
    finally:
        for buf in buffers.values():
            ctx.free(buf)
        module.unload()
