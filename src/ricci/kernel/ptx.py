"""PTX emitter: Kernel IR in, PTX text out.

Targets PTX ISA 7.8, which the NVIDIA driver JIT-compiles at load time. Each SSA value
gets its own virtual register; ptxas does the real register allocation.
"""

from __future__ import annotations

import struct
from collections.abc import Sequence

from ricci.kernel.ir import (
    Barrier,
    Binary,
    Buffer,
    Const,
    Fma,
    For,
    If,
    Kernel,
    Load,
    Op,
    ReadSpecial,
    Scalar,
    Shuffle,
    Store,
    Unary,
    Value,
)

PTX_VERSION = "7.8"

_PREFIX: dict[Scalar, str] = {"f32": "%f", "i32": "%r", "bool": "%p"}
_TYPE: dict[Scalar, str] = {"f32": "f32", "i32": "s32", "bool": "pred"}
_BYTES: dict[Scalar, int] = {"f32": 4, "i32": 4}
_DECLS = (("%p", "pred"), ("%r", "b32"), ("%f", "f32"), ("%rd", "b64"))

# Round-to-nearest on add/sub/mul stops ptxas fusing them into fma, so results match
# NumPy bit for bit. div and sqrt use the IEEE-exact .rn forms for the same reason.
_FLOAT_BINARY = {
    "add": "add.rn.f32",
    "sub": "sub.rn.f32",
    "mul": "mul.rn.f32",
    "div": "div.rn.f32",
    "max": "max.f32",
    "min": "min.f32",
}
_INT_BINARY = {
    "add": "add.s32",
    "sub": "sub.s32",
    "mul": "mul.lo.s32",
    "div": "div.s32",
    "max": "max.s32",
    "min": "min.s32",
    "rem": "rem.s32",
}
# `ne` is unordered so that NaN != NaN holds, as in IEEE 754 and NumPy.
_COMPARE = {"lt": "lt", "le": "le", "gt": "gt", "ge": "ge", "eq": "eq", "ne": "neu"}

_LOG2_E = 1.4426950408889634
_LN_2 = 0.6931471805599453


def emit(kernels: Sequence[Kernel], target: str = "sm_89") -> str:
    """One PTX module holding every kernel, for a GPU target like `sm_89`."""
    header = f".version {PTX_VERSION}\n.target {target}\n.address_size 64"
    return "\n\n".join([header, *(_Emitter(k).run() for k in kernels)]) + "\n"


def _f32(value: float) -> str:
    return "0f" + struct.pack(">f", value).hex().upper()


class _Emitter:
    def __init__(self, kernel: Kernel) -> None:
        self.kernel = kernel
        self.counts: dict[str, int] = dict.fromkeys(("%p", "%r", "%f", "%rd"), 0)
        self.regs: dict[str, str] = {}
        self.bases: dict[str, str] = {}
        self.lines: list[str] = []
        self.labels = 0

    def run(self) -> str:
        k = self.kernel
        params: list[str] = []
        for p in k.params:
            match p:
                case Buffer(name, _):
                    params.append(f"    .param .u64 {name}")
                    raw, base = self.new("%rd"), self.new("%rd")
                    self.ins(f"ld.param.u64 {raw}, [{name}]")
                    self.ins(f"cvta.to.global.u64 {base}, {raw}")
                    self.bases[name] = base
                case Value(name, type):
                    params.append(f"    .param .{_TYPE[type]} {name}")
                    self.ins(f"ld.param.{_TYPE[type]} {self.define(p)}, [{name}]")
        for s in k.shared:
            self.bases[s.name] = base = self.new("%rd")
            self.ins(f"mov.u64 {base}, {s.name}")
        self.body(k.body)
        self.ins("ret")

        decls = [
            f"    .reg .{kind} {prefix}<{n}>;"
            for prefix, kind in _DECLS
            if (n := self.counts[prefix])
        ]
        decls += [f"    .shared .align 4 .{_TYPE[s.elem]} {s.name}[{s.size}];" for s in k.shared]
        listed = ",\n".join(params)
        signature = (
            f".visible .entry {k.name}(\n{listed}\n)" if params else f".visible .entry {k.name}()"
        )
        return "\n".join([signature, "{", *decls, "", *self.lines, "}"])

    # -- registers and lines --------------------------------------------------------

    def new(self, prefix: str) -> str:
        n = self.counts[prefix]
        self.counts[prefix] = n + 1
        return f"{prefix}{n}"

    def define(self, v: Value) -> str:
        reg = self.new(_PREFIX[v.type])
        self.regs[v.name] = reg
        return reg

    def reg(self, v: Value) -> str:
        return self.regs[v.name]

    def ins(self, text: str) -> None:
        self.lines.append(f"    {text};")

    def label(self) -> str:
        name = f"L{self.labels}"
        self.labels += 1
        return name

    def move(self, reg: str, value: Value) -> None:
        self.ins(f"mov.{_TYPE[value.type]} {reg}, {self.reg(value)}")

    def address(self, buf: Buffer, index: Value) -> str:
        offset, addr = self.new("%rd"), self.new("%rd")
        self.ins(f"mul.wide.s32 {offset}, {self.reg(index)}, {_BYTES[buf.elem]}")
        self.ins(f"add.s64 {addr}, {self.bases[buf.name]}, {offset}")
        return addr

    # -- steps ------------------------------------------------------------------------

    def body(self, ops: tuple[Op, ...]) -> None:
        for op in ops:
            self.op(op)

    def op(self, op: Op) -> None:
        match op:
            case Const(out, value):
                self.const(out, value)
            case ReadSpecial(out, reg):
                self.ins(f"mov.u32 {self.define(out)}, %{reg}")
            case Unary():
                self.unary(op)
            case Binary(out, name, a, b):
                x, y = self.reg(a), self.reg(b)
                if out.type == "bool":
                    self.ins(f"setp.{_COMPARE[name]}.{_TYPE[a.type]} {self.define(out)}, {x}, {y}")
                else:
                    table = _FLOAT_BINARY if a.type == "f32" else _INT_BINARY
                    self.ins(f"{table[name]} {self.define(out)}, {x}, {y}")
            case Fma(out, a, b, c):
                regs = ", ".join(self.reg(v) for v in (a, b, c))
                self.ins(f"fma.rn.f32 {self.define(out)}, {regs}")
            case Barrier():
                self.ins("bar.sync 0")
            case Shuffle(out, a, mask):
                # Clamp 31: the whole warp is one segment. Member mask -1: all 32 lanes.
                self.ins(f"shfl.sync.bfly.b32 {self.define(out)}, {self.reg(a)}, {mask}, 31, -1")
            case Load(out, buf, index):
                addr = self.address(buf, index)
                self.ins(f"ld.{buf.space}.{_TYPE[buf.elem]} {self.define(out)}, [{addr}]")
            case Store(buf, index, value):
                addr = self.address(buf, index)
                self.ins(f"st.{buf.space}.{_TYPE[buf.elem]} [{addr}], {self.reg(value)}")
            case For(var, start, stop, step, inner, carry):
                i, done = self.define(var), self.new("%p")
                head = self.label()
                end = f"{head}_end"
                self.ins(f"mov.s32 {i}, {self.reg(start)}")
                # A carried value lives in one register for the whole loop; that register
                # is also the loop's result.
                acc = self.define(carry.acc) if carry else ""
                if carry:
                    self.move(acc, carry.init)
                self.lines.append(f"{head}:")
                self.ins(f"setp.ge.s32 {done}, {i}, {self.reg(stop)}")
                self.ins(f"@{done} bra {end}")
                self.body(inner)
                if carry:
                    self.move(acc, carry.next)
                self.ins(f"add.s32 {i}, {i}, {self.reg(step)}")
                self.ins(f"bra.uni {head}")
                self.lines.append(f"{end}:")
                if carry:
                    self.regs[carry.out.name] = acc
            case If(cond, inner):
                end = f"{self.label()}_end"
                self.ins(f"@!{self.reg(cond)} bra {end}")
                self.body(inner)
                self.lines.append(f"{end}:")

    def const(self, out: Value, value: float | int | bool) -> None:
        match out.type:
            case "f32":
                self.ins(f"mov.f32 {self.define(out)}, {_f32(float(value))}")
            case "i32":
                self.ins(f"mov.s32 {self.define(out)}, {int(value)}")
            case "bool":
                tmp = self.new("%r")
                self.ins(f"mov.s32 {tmp}, {int(bool(value))}")
                self.ins(f"setp.ne.s32 {self.define(out)}, {tmp}, 0")

    def unary(self, op: Unary) -> None:
        x = self.reg(op.a)
        if op.a.type == "i32":
            self.ins(f"{op.op}.s32 {self.define(op.out)}, {x}")
            return
        match op.op:
            case "neg" | "abs":
                self.ins(f"{op.op}.f32 {self.define(op.out)}, {x}")
            case "sqrt":
                self.ins(f"sqrt.rn.f32 {self.define(op.out)}, {x}")
            case "tanh":
                self.ins(f"tanh.approx.f32 {self.define(op.out)}, {x}")
            case "exp":
                # e^x = 2^(x * log2 e); ex2 is a single hardware instruction.
                t = self.new("%f")
                self.ins(f"mul.f32 {t}, {x}, {_f32(_LOG2_E)}")
                self.ins(f"ex2.approx.f32 {self.define(op.out)}, {t}")
            case "log":
                # ln x = log2 x * ln 2
                t = self.new("%f")
                self.ins(f"lg2.approx.f32 {t}, {x}")
                self.ins(f"mul.f32 {self.define(op.out)}, {t}, {_f32(_LN_2)}")
