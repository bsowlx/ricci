import os
from pathlib import Path

import pytest

from ricci.kernel.elementwise import binary, unary
from ricci.kernel.ir import ArithOp, Builder, UnaryOp
from ricci.kernel.matmul import matmul
from ricci.kernel.ptx import emit
from ricci.kernel.reduction import reduction

SNAPSHOTS = Path(__file__).parent / "snapshots"


def check_snapshot(name: str, text: str) -> None:
    """Compare with `tests/snapshots/<name>`; `RICCI_UPDATE_SNAPSHOTS=1` rewrites it."""
    path = SNAPSHOTS / name
    if os.environ.get("RICCI_UPDATE_SNAPSHOTS"):
        path.write_text(text, encoding="utf-8", newline="\n")
    assert text == path.read_text(encoding="utf-8")


def test_add_snapshot() -> None:
    check_snapshot("add_f32.ptx", emit([binary("add")]))


def test_exp_snapshot() -> None:
    check_snapshot("exp_f32.ptx", emit([unary("exp")]))


def test_broadcast_snapshot() -> None:
    check_snapshot("sub_f32_col_row.ptx", emit([binary("sub", "col", "row")]))


def test_reduction_snapshot() -> None:
    check_snapshot("sum_f32_row.ptx", emit([reduction("sum", "row")]))


def test_matmul_snapshot() -> None:
    check_snapshot("matmul_f32_nn.ptx", emit([matmul()]))


def test_shared_memory() -> None:
    ptx = emit([matmul()])
    assert "    .shared .align 4 .f32 xs[272];" in ptx
    assert "mov.u64 %rd6, xs;" in ptx
    assert "ld.shared.f32" in ptx
    assert "st.shared.f32" in ptx
    assert ptx.count("    bar.sync 0;") == 2
    assert "    fma.rn.f32 " in ptx


def test_shuffle() -> None:
    assert "    shfl.sync.bfly.b32 %f4, %f1, 16, 31, -1;" in emit([reduction("sum", "row")])


def test_max_starts_at_negative_infinity() -> None:
    assert "mov.f32 %f0, 0fFF800000;" in emit([reduction("max", "row")])


def test_scalar_parameter() -> None:
    ptx = emit([binary("mul", "scalar", "full")])
    assert "    .param .f32 x," in ptx
    assert "ld.param.f32 %f0, [x];" in ptx


@pytest.mark.parametrize(
    ("op", "instruction"),
    [("add", "add.rn.f32"), ("mul", "mul.rn.f32"), ("div", "div.rn.f32"), ("max", "max.f32")],
)
def test_binary_instruction(op: ArithOp, instruction: str) -> None:
    assert f"    {instruction} %f2, %f0, %f1;" in emit([binary(op)])


@pytest.mark.parametrize(
    ("op", "instruction"),
    [("sqrt", "sqrt.rn.f32"), ("tanh", "tanh.approx.f32"), ("log", "lg2.approx.f32")],
)
def test_unary_instruction(op: UnaryOp, instruction: str) -> None:
    assert f"    {instruction} " in emit([unary(op)])


def test_target_and_header() -> None:
    assert emit([], "sm_75") == ".version 7.8\n.target sm_75\n.address_size 64\n"


def test_float_constant_is_exact_hex() -> None:
    b = Builder("k")
    out = b.buffer("out")
    b.store(out, b.const(0, "i32"), b.const(1.0))
    assert "mov.f32 %f0, 0f3F800000;" in emit([b.build()])


def test_not_equal_is_unordered() -> None:
    b = Builder("k")
    out = b.buffer("out", "i32")
    x = b.const(1.0)
    zero = b.const(0, "i32")
    with b.when(b.binary("ne", x, x)):
        b.store(out, zero, zero)
    assert "setp.neu.f32" in emit([b.build()])
