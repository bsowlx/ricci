"""Connect checked source specialisations to the Host IR, Tensor IR and GPU emitters."""

from __future__ import annotations

from ricci import ast
from ricci.checker import Checked, tensor_functions
from ricci.host import ir as host
from ricci.host.fold import fold
from ricci.host.lower import lower as lower_host
from ricci.host.lower import lower_const
from ricci.kernel import elementwise, matmul, reduction
from ricci.kernel.ir import Kernel
from ricci.kernel.ptx import emit
from ricci.tensor import ir
from ricci.tensor.lower import Lowerer


class NoKernel(Exception):
    """A Tensor IR step that the GPU backend has no kernel for yet."""


def lower(checked: Checked) -> list[ir.Function | host.Function]:
    """Host IR for host functions, Tensor IR for tensor functions; host code is folded."""
    lowerer = Lowerer(checked.symbols.program, checked.specialisations)
    tensors = tensor_functions(checked.symbols)
    return [
        lowerer.lower(fn.name, dims) if fn.name in tensors else fold(lower_host(checked, fn, dims))
        for fn, dims in checked.instances
    ]


def pattern(value: ir.Value, out: ir.Value) -> elementwise.Pattern:
    """How `value` lines up with the step's result `out` in an elementwise kernel."""
    shape = value.type.shape
    if shape == out.type.shape:
        return "full"
    if all(d == 1 for d in shape):
        return "scalar"
    if len(shape) == 2 and shape[-1] == 1:
        return "col"
    return "row"


def kernel_for(op: ir.Op) -> Kernel | None:
    """The kernel that runs `op` on the GPU; None for steps that need none."""
    if isinstance(op, (ir.Reshape, ir.Const)):
        return None  # Metadata and constant buffers require no GPU entry point.
    if isinstance(op, ir.OneHot):
        return elementwise.one_hot()
    if isinstance(op, ir.Matmul):
        return matmul.matmul()
    if op.out.type.elem == "f32":
        if isinstance(op, ir.Unary) and op.op != "not":
            return elementwise.unary(op.op)
        if isinstance(op, ir.Reduce):
            return reduction.reduction(
                op.op, "col" if op.axis == 0 and op.a.type.rank == 2 else "row"
            )
        if isinstance(op, ir.Binary):
            name = {"maximum": "max", "minimum": "min"}.get(op.op, op.op)
            if name in ("add", "sub", "mul", "div", "min", "max"):
                return elementwise.binary(name, pattern(op.a, op.out), pattern(op.b, op.out))
    raise NoKernel(f"no GPU kernel for `{ir.opname(op)}` on {op.out.type} yet")


def tac(checked: Checked) -> str:
    """Three-address code: each `const` folded, then each function specialisation the
    program can run."""
    consts = "\n".join(
        host.format_const(fold(lower_const(checked, item)))
        for item in checked.symbols.program.items
        if isinstance(item, ast.Const)
    )
    return "\n\n".join(filter(None, [consts, *map(str, lower(checked))]))


def ptx(checked: Checked) -> str:
    """One PTX module with each kernel the program's Tensor IR needs, once."""
    kernels: dict[str, Kernel] = {}
    for fn in lower(checked):
        if isinstance(fn, host.Function):
            continue
        for op in fn.body:
            kernel = kernel_for(op)
            if kernel and kernel.name not in kernels:
                kernels[kernel.name] = kernel
    return emit(list(kernels.values()))
