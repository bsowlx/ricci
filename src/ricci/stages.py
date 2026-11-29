"""Connect checked source specialisations to the Tensor IR and GPU emitters."""

from __future__ import annotations

from ricci import ast
from ricci.checker import Checked, calls, tensor_functions
from ricci.kernel import elementwise, matmul, reduction
from ricci.kernel.ir import Kernel
from ricci.kernel.ptx import emit
from ricci.shapes import Dim
from ricci.tensor import ir
from ricci.tensor.lower import Lowerer, LowerError


class NoKernel(Exception):
    """A Tensor IR step that the GPU backend has no kernel for yet."""


def lower(checked: Checked) -> list[ir.Function]:
    program = checked.symbols.program
    lowerer = Lowerer(program, checked.specialisations)
    tensors = tensor_functions(checked.symbols)
    functions: list[ir.Function] = []
    seen: set[tuple[str, tuple[int, ...]]] = set()

    def visit(fn: ast.Fn, dims: dict[str, int], stack: tuple[str, ...]) -> None:
        key = fn.name, tuple(dims[n] for n in fn.dims)
        if key in seen:
            return
        if fn.name in stack:
            raise LowerError(f"recursive specialisation of `{fn.name}`", fn.span)
        seen.add(key)
        if fn.name in tensors:
            function = lowerer.lower(fn.name, dims)
            ir.verify(function)
            functions.append(function)
        env = {k: Dim(v) for k, v in dims.items()}
        for call in calls(fn.body):
            symbol = checked.symbols.bindings.get(
                id(call.func if isinstance(call, ast.Call) else call)
            )
            if symbol and isinstance(symbol.declaration, ast.Fn):
                values = checked.specialisations[id(call)]
                visit(
                    symbol.declaration,
                    {k: d.substitute(env).offset for k, d in values.items()},
                    (*stack, fn.name),
                )

    for fn in lowerer.functions.values():
        if not fn.dims:
            visit(fn, {}, ())
    return functions


def _pattern(value: ir.Value, out: ir.Value) -> elementwise.Pattern:
    shape = value.type.shape
    if shape == out.type.shape:
        return "full"
    if all(d == 1 for d in shape):
        return "scalar"
    if len(shape) == 2 and shape[-1] == 1:
        return "col"
    return "row"


def _kernel(op: ir.Op) -> Kernel | None:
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
                return elementwise.binary(name, _pattern(op.a, op.out), _pattern(op.b, op.out))
    raise NoKernel(f"no GPU kernel for `{ir.opname(op)}` on {op.out.type} yet")


def tac(checked: Checked) -> str:
    """Three-address code for every tensor function specialisation the program uses."""
    return ir.format_functions(lower(checked))


def ptx(checked: Checked) -> str:
    """One PTX module with each kernel the program's Tensor IR needs, once."""
    kernels: dict[str, Kernel] = {}
    for fn in lower(checked):
        for op in fn.body:
            kernel = _kernel(op)
            if kernel and kernel.name not in kernels:
                kernels[kernel.name] = kernel
    return emit(list(kernels.values()))
