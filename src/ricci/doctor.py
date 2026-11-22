"""`ricci doctor`: can this machine run the PTX that Ricci generates?

1. Find the NVIDIA driver and list GPUs.
2. Ask the driver's JIT which PTX ISA versions it accepts for this GPU.
3. Load a hand-written vector-add kernel, run it on 16M floats, check the
   result and report the achieved memory bandwidth.
"""

from __future__ import annotations

import array
import ctypes
import random
import sys

from ricci import __version__
from ricci.runtime.cuda import CudaError, Driver, DriverNotFound, PtxError

# PTX ISA versions to probe, oldest first. 7.8 is the first with sm_89 (RTX 40);
# 8.7 is the first with sm_120 (RTX 50).
PTX_VERSIONS = [
    "7.8",
    "8.0",
    "8.1",
    "8.2",
    "8.3",
    "8.4",
    "8.5",
    "8.6",
    "8.7",
    "8.8",
    "9.0",
    "9.1",
    "9.2",
]

# c[i] = a[i] + b[i] for i < n. Written by hand; Ricci's code generator will emit
# kernels of exactly this shape.
VADD_PTX = """\
.version {version}
.target {target}
.address_size 64

.visible .entry vadd(.param .u64 pa, .param .u64 pb, .param .u64 pc, .param .u32 pn)
{{
    .reg .pred  %p<2>;
    .reg .b32   %r<6>;
    .reg .f32   %f<4>;
    .reg .b64   %rd<8>;

    ld.param.u64    %rd1, [pa];
    ld.param.u64    %rd2, [pb];
    ld.param.u64    %rd3, [pc];
    ld.param.u32    %r1, [pn];
    mov.u32         %r2, %ctaid.x;
    mov.u32         %r3, %ntid.x;
    mov.u32         %r4, %tid.x;
    mad.lo.s32      %r5, %r2, %r3, %r4;      // i = blockIdx.x * blockDim.x + threadIdx.x
    setp.ge.u32     %p1, %r5, %r1;
    @%p1 bra        DONE;                    // threads past the end do nothing
    mul.wide.u32    %rd4, %r5, 4;            // byte offset of element i
    add.s64         %rd5, %rd1, %rd4;
    add.s64         %rd6, %rd2, %rd4;
    add.s64         %rd7, %rd3, %rd4;
    ld.global.f32   %f1, [%rd5];
    ld.global.f32   %f2, [%rd6];
    add.f32         %f3, %f1, %f2;
    st.global.f32   [%rd7], %f3;
DONE:
    ret;
}}
"""


def _say(status: str, message: str) -> None:
    print(f"  [{status:^4}] {message}")


def run() -> int:
    print(f"ricci {__version__} doctor (Python {sys.version.split()[0]}, {sys.platform})\n")

    try:
        driver = Driver()
    except DriverNotFound as exc:
        _say("info", str(exc))
        _say("info", "Ricci will run programs on its CPU reference backend on this machine.")
        return 0
    except CudaError as exc:
        _say("fail", f"the NVIDIA driver is present but could not start: {exc}")
        return 1

    major, minor = driver.version()
    _say("ok", f"NVIDIA driver found, supports CUDA {major}.{minor}")
    devices = driver.devices()
    if not devices:
        _say("fail", "the driver reports no GPUs")
        return 1
    for d in devices:
        _say(
            "ok",
            f"GPU {d.index}: {d.name}, {d.target}, {d.sm_count} SMs, "
            f"{d.total_memory / 2**30:.1f} GiB",
        )

    gpu = devices[0]
    ctx = driver.context(gpu.index)

    accepted: list[str] = []
    for version in PTX_VERSIONS:
        try:
            ctx.load_ptx(VADD_PTX.format(version=version, target=gpu.target)).unload()
            accepted.append(version)
        except PtxError:
            pass
    if not accepted:
        _say(
            "fail",
            f"the driver accepted none of PTX ISA {PTX_VERSIONS[0]}..{PTX_VERSIONS[-1]} "
            f"for {gpu.target}",
        )
        return 1
    _say("ok", f"driver JIT accepts PTX ISA {accepted[0]} to {accepted[-1]} for {gpu.target}")

    module = ctx.load_ptx(VADD_PTX.format(version=accepted[0], target=gpu.target))
    kernel = module.function("vadd")
    n = 1 << 24
    nbytes = 4 * n
    a = array.array("f", (float(i % 1000) for i in range(n)))
    b = array.array("f", (float((7 * i) % 1000) for i in range(n)))
    c = array.array("f", bytes(nbytes))
    da, db, dc = ctx.alloc(nbytes), ctx.alloc(nbytes), ctx.alloc(nbytes)
    try:
        ctx.to_device(da, a.buffer_info()[0], nbytes)
        ctx.to_device(db, b.buffer_info()[0], nbytes)
        block = 256
        args = [da, db, dc, ctypes.c_uint32(n)]
        ms = ctx.time_ms(
            lambda: ctx.launch(kernel, ((n + block - 1) // block, 1, 1), (block, 1, 1), args)
        )
        ctx.to_host(c.buffer_info()[0], dc, nbytes)
    finally:
        for ptr in (da, db, dc):
            ctx.free(ptr)
        module.unload()

    wrong = sum(1 for i in random.sample(range(n), 10_000) if c[i] != a[i] + b[i])
    if wrong:
        _say("fail", f"vector add gave {wrong} wrong values out of 10,000 checked")
        return 1
    gbps = 3 * nbytes / (ms / 1e3) / 1e9
    _say("ok", f"PTX vector add on 16M floats: correct, {ms:.2f} ms, {gbps:.0f} GB/s")
    print("\nThis machine can run Ricci's GPU backend.")
    return 0
