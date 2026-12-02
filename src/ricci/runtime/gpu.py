"""Run tensor functions on the GPU, one kernel launch per Tensor IR step.

Host code still runs on the reference backend. Each call to a tensor function is lowered to
Tensor IR, and each arithmetic step launches the PTX kernel that `--phase ptx` emits for it.
Steps that only move data (constants, reshapes, transposes, slices) stay on the host. Every
launch copies its inputs to the GPU and its result back: simple, not fast.
"""

from __future__ import annotations

import ctypes
from typing import Any

import numpy as np

from ricci import ast
from ricci.checker import Checked
from ricci.kernel import elementwise, matmul, reduction
from ricci.kernel.ir import Buffer, Kernel
from ricci.kernel.ptx import emit
from ricci.runtime.cuda import Context, Driver
from ricci.stages import kernel_for, lower, pattern
from ricci.tensor import ir
from ricci.tensor.lower import Lowerer

Dims = tuple[elementwise.Dims, elementwise.Dims]
_DTYPES = {"f32": np.float32, "i32": np.int32, "bool": np.bool_}
_ON_HOST = (ir.Const, ir.Reshape, ir.Transpose, ir.Slice)  # steps that only move data


def launch(
    ctx: Context,
    function: ctypes.c_void_p,
    kernel: Kernel,
    args: dict[str, Any],
    shape: tuple[int, ...],
    dims: Dims,
) -> np.ndarray[Any, np.dtype[np.float32]]:
    """Launch `kernel` with each parameter taken from `args` by name, and return `out`."""
    out = np.empty(shape, np.float32)
    buffers: dict[str, ctypes.c_uint64] = {}
    params: list[Any] = []
    try:
        for p in kernel.params:
            if isinstance(p, Buffer):
                host = (
                    out if p.name == "out" else np.ascontiguousarray(args[p.name], _DTYPES[p.elem])
                )
                buffer = buffers[p.name] = ctx.alloc(max(host.nbytes, 4))
                if p.name != "out" and host.nbytes:
                    ctx.to_device(buffer, host.ctypes.data, host.nbytes)
                params.append(buffer)
            elif p.type == "f32":
                params.append(ctypes.c_float(float(args[p.name])))
            else:
                params.append(ctypes.c_int32(int(args[p.name])))
        ctx.launch(function, *dims, params)
        ctx.synchronize()
        ctx.to_host(out.ctypes.data, buffers["out"], out.nbytes)
        return out
    finally:
        for buffer in buffers.values():
            ctx.free(buffer)


class Gpu:
    """Runs tensor functions with our own kernels on the first GPU."""

    def __init__(self, checked: Checked) -> None:
        for fn in lower(checked):  # a step with no kernel fails here, before anything runs
            if isinstance(fn, ir.Function):
                for op in fn.body:
                    if not isinstance(op, _ON_HOST):
                        kernel_for(op)
        driver = Driver()
        self.device = driver.devices()[0]
        self.ctx = driver.context()
        self.lowerer = Lowerer(checked.symbols.program, checked.specialisations)
        self.loaded: dict[str, ctypes.c_void_p] = {}

    def call(self, fn: ast.Fn, args: dict[str, Any], dims: dict[str, int]) -> Any:
        """`fn` with its dimensions set to `dims`, on values as the reference backend holds them."""
        function = self.lowerer.lower(fn.name, dims)
        values = {p.name: _argument(args, p) for p in function.params}
        for op in function.body:
            values[op.out.name] = self.step(op, values)
        results = iter(values[r.name] for r in function.results)
        return self.rebuild(fn.ret, results)

    def step(self, op: ir.Op, values: dict[str, Any]) -> Any:
        match op:
            case ir.Const(out, value, shape):
                return np.full(shape, value, _DTYPES[out.type.elem])
            case ir.Reshape(_, a, shape):
                return values[a.name].reshape(shape)
            case ir.Transpose(_, a):
                return np.ascontiguousarray(values[a.name].T)
            case ir.Slice(_, a, start, size):
                first = int(values[start.name])
                return values[a.name][first : first + size]
            case _:
                return self.run(op, values)

    def run(self, op: ir.Op, values: dict[str, Any]) -> Any:
        """One arithmetic step as one kernel launch."""
        kernel = kernel_for(op)
        assert kernel is not None
        shape = op.out.type.shape
        size = int(np.prod(shape))
        sms = self.device.sm_count
        match op:
            case ir.Unary(_, _, a):
                args = {"x": values[a.name], "n": size}
                dims = elementwise.launch_dims(size, sms)
            case ir.Binary(out, _, a, b):
                args = {
                    name: _scalar(values[v.name]) if pattern(v, out) == "scalar" else values[v.name]
                    for name, v in (("x", a), ("y", b))
                }
                args |= {"n": size, "d": shape[-1] if shape else 1}
                dims = elementwise.launch_dims(size, sms)
            case ir.Reduce(_, _, a, axis):
                if a.type.rank == 2 and axis is not None:
                    (rows, cols), axes = a.type.shape, "col" if axis == 0 else "row"
                else:  # every element: one long row
                    rows, cols, axes = 1, int(np.prod(a.type.shape)), "row"
                args = {"x": values[a.name], "rows": rows, "cols": cols}
                dims = reduction.launch_dims(axes, rows, cols, sms)
            case ir.Matmul(_, a, b):
                (m, k), n = a.type.shape, b.type.shape[1]
                args = {"x": values[a.name], "y": values[b.name], "m": m, "k": k, "n": n}
                dims = matmul.launch_dims(m, n)
            case ir.OneHot(_, a, depth):
                args = {"labels": values[a.name], "n": size, "depth": depth}
                dims = elementwise.launch_dims(size, sms)
            case _:
                raise AssertionError(f"no launch rule for `{ir.opname(op)}`")
        return launch(self.ctx, self.load(kernel), kernel, args, shape, dims)

    def load(self, kernel: Kernel) -> ctypes.c_void_p:
        """The kernel's GPU function, compiled from our PTX the first time it is needed."""
        if kernel.name not in self.loaded:
            module = self.ctx.load_ptx(emit([kernel], self.device.target))
            self.loaded[kernel.name] = module.function(kernel.name)
        return self.loaded[kernel.name]

    def rebuild(self, t: ast.Type | None, results: Any) -> Any:
        """Results in field order back into the struct the function returns."""
        if isinstance(t, ast.NamedType) and t.name in self.lowerer.structs:
            fields = self.lowerer.structs[t.name].fields
            return {f.name: self.rebuild(f.type, results) for f in fields}
        value = next(results)
        return value[()] if value.ndim == 0 else value


def _argument(args: dict[str, Any], param: ir.Value) -> Any:
    """The array for a flattened parameter such as `p.w1`, out of the struct `p`."""
    first, *path = param.name.split(".")
    value = args[first]
    for name in path:
        value = value[name]
    return np.asarray(value, _DTYPES[param.type.elem])


def _scalar(value: Any) -> float:
    """A one-element tensor as a kernel parameter: `f32[1, 1]` broadcast as a scalar."""
    array: np.ndarray[Any, np.dtype[np.float32]] = np.asarray(value, np.float32)
    return float(array.item(0))
