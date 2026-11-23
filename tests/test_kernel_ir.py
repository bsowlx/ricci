import pytest

from ricci.kernel.elementwise import binary
from ricci.kernel.ir import Buffer, Builder, Kernel, KernelError, Load, Store, Value, verify

ADD = """\
kernel add_f32(x: f32*, y: f32*, out: f32*, %n: i32) {
  %0 = special ctaid.x
  %1 = special ntid.x
  %2 = special tid.x
  %3 = mul %0, %1
  %4 = add %3, %2
  %5 = special nctaid.x
  %6 = mul %5, %1
  for %i = %4 to %n step %6 {
    %7 = load x[%i]
    %8 = load y[%i]
    %9 = add %7, %8
    store out[%i], %9
  }
}"""

GUARDED = """\
kernel k(out: f32*, %n: i32) {
  %0 = const 0: i32
  %1 = const 1: i32
  for %2 = %0 to %n step %1 {
    %3 = lt %2, %n
    if %3 {
      %4 = const 1.0: f32
      store out[%2], %4
    }
  }
}"""


COL_ROW = """\
  for %i = %4 to %n step %6 {
    %7 = div %i, %d
    %8 = load x[%7]
    %9 = rem %i, %d
    %10 = load y[%9]
    %11 = sub %8, %10
    store out[%i], %11
  }"""


def test_print() -> None:
    assert str(binary("add")) == ADD


def test_print_broadcast() -> None:
    assert COL_ROW in str(binary("sub", "col", "row"))


def test_rem_needs_ints() -> None:
    b = Builder("k")
    out = b.buffer("out")
    x = b.const(1.0)
    b.store(out, b.const(0, "i32"), b.binary("rem", x, x))
    with pytest.raises(KernelError, match="`rem` does not take f32"):
        b.build()


def test_builder_nests() -> None:
    b = Builder("k")
    out = b.buffer("out")
    n = b.scalar("n")
    with b.loop(b.const(0, "i32"), n, b.const(1, "i32")) as i, b.when(b.binary("lt", i, n)):
        b.store(out, i, b.const(1.0))
    assert str(b.build()) == GUARDED


def test_use_before_define() -> None:
    b = Builder("k")
    out = b.buffer("out")
    b.store(out, Value("9", "i32"), b.const(1.0))
    with pytest.raises(KernelError, match="used before"):
        b.build()


def test_loop_var_out_of_scope() -> None:
    b = Builder("k")
    out = b.buffer("out")
    n = b.scalar("n")
    with b.loop(n, n, n) as i:
        pass
    b.store(out, i, b.const(1.0))
    with pytest.raises(KernelError, match="used before"):
        b.build()


def test_type_mismatch() -> None:
    b = Builder("k")
    out = b.buffer("out")
    n = b.scalar("n")
    b.store(out, n, n)
    with pytest.raises(KernelError, match="store to `out` must be f32"):
        b.build()


def test_defined_twice() -> None:
    buf, i, v = Buffer("x", "f32"), Value("i", "i32"), Value("0", "f32")
    k = Kernel("k", (buf, i), (Load(v, buf, i), Load(v, buf, i), Store(buf, i, v)))
    with pytest.raises(KernelError, match="defined twice"):
        verify(k)


def test_bool_buffer() -> None:
    b = Builder("k")
    b.buffer("mask", "bool")
    with pytest.raises(KernelError, match="cannot hold bool"):
        b.build()
