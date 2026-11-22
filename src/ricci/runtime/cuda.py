"""A minimal binding to the CUDA *driver* API through ctypes.

Ricci never needs the CUDA toolkit (nvcc, NVRTC) at run time. The compiler
writes PTX text; the NVIDIA driver, which every machine with an NVIDIA GPU
already has, JIT-compiles that PTX to machine code inside `cuModuleLoadDataEx`.

Only the handful of driver calls Ricci uses are wrapped here: init, device
queries, PTX loading, memory, kernel launch and event timing.

Pitfall worth remembering: device pointers are 64-bit, so they must be passed
as `c_uint64` / `c_void_p`, never as bare Python ints (ctypes would truncate
them to 32 bits).
"""

from __future__ import annotations

import ctypes
import sys
from dataclasses import dataclass
from typing import Any

# CUdevice_attribute values from cuda.h
_ATTR_MULTIPROCESSOR_COUNT = 16
_ATTR_COMPUTE_CAPABILITY_MAJOR = 75
_ATTR_COMPUTE_CAPABILITY_MINOR = 76

# CUjit_option values from cuda.h
_JIT_INFO_LOG_BUFFER = 3
_JIT_INFO_LOG_BUFFER_SIZE_BYTES = 4
_JIT_ERROR_LOG_BUFFER = 5
_JIT_ERROR_LOG_BUFFER_SIZE_BYTES = 6

_LOG_SIZE = 8192


class CudaError(RuntimeError):
    """A CUDA driver call returned an error code."""


class DriverNotFound(CudaError):
    """No NVIDIA driver library on this machine (e.g. macOS, or no NVIDIA GPU)."""


class PtxError(CudaError):
    """The driver's JIT rejected a PTX module; `log` holds ptxas's message."""

    def __init__(self, message: str, log: str) -> None:
        super().__init__(f"{message}\n{log}" if log else message)
        self.log = log


def _load_library() -> Any:
    if sys.platform == "win32":
        candidates, loader = ["nvcuda.dll"], ctypes.WinDLL
    elif sys.platform.startswith("linux"):
        candidates, loader = ["libcuda.so.1", "libcuda.so"], ctypes.CDLL
    else:
        raise DriverNotFound(f"CUDA is not available on {sys.platform}")
    for name in candidates:
        try:
            return loader(name)
        except OSError:
            continue
    raise DriverNotFound("no NVIDIA driver found (looked for " + ", ".join(candidates) + ")")


@dataclass(frozen=True)
class Device:
    index: int
    name: str
    compute_capability: tuple[int, int]
    sm_count: int
    total_memory: int  # bytes

    @property
    def target(self) -> str:
        """PTX target name, e.g. 'sm_89' for an RTX 40-series GPU."""
        major, minor = self.compute_capability
        return f"sm_{major}{minor}"


class Driver:
    """The process-wide CUDA driver. Create one, then ask it for a `Context`."""

    def __init__(self) -> None:
        self.lib = _load_library()
        self.check(self.lib.cuInit(0), "cuInit")

    def check(self, result: int, what: str) -> None:
        if result != 0:
            name = ctypes.c_char_p()
            self.lib.cuGetErrorName(result, ctypes.byref(name))
            label = name.value.decode() if name.value else f"error {result}"
            raise CudaError(f"{what} failed: {label}")

    def version(self) -> tuple[int, int]:
        """Highest CUDA version the driver supports, e.g. (13, 0)."""
        v = ctypes.c_int()
        self.check(self.lib.cuDriverGetVersion(ctypes.byref(v)), "cuDriverGetVersion")
        return v.value // 1000, (v.value % 1000) // 10

    def devices(self) -> list[Device]:
        count = ctypes.c_int()
        self.check(self.lib.cuDeviceGetCount(ctypes.byref(count)), "cuDeviceGetCount")
        return [self._device(i) for i in range(count.value)]

    def _device(self, index: int) -> Device:
        dev = ctypes.c_int()
        self.check(self.lib.cuDeviceGet(ctypes.byref(dev), index), "cuDeviceGet")
        name = ctypes.create_string_buffer(256)
        self.check(self.lib.cuDeviceGetName(name, 256, dev), "cuDeviceGetName")

        def attr(code: int) -> int:
            out = ctypes.c_int()
            self.check(
                self.lib.cuDeviceGetAttribute(ctypes.byref(out), code, dev), "cuDeviceGetAttribute"
            )
            return out.value

        mem = ctypes.c_size_t()
        self.check(self.lib.cuDeviceTotalMem_v2(ctypes.byref(mem), dev), "cuDeviceTotalMem")
        return Device(
            index=index,
            name=name.value.decode(errors="replace"),
            compute_capability=(
                attr(_ATTR_COMPUTE_CAPABILITY_MAJOR),
                attr(_ATTR_COMPUTE_CAPABILITY_MINOR),
            ),
            sm_count=attr(_ATTR_MULTIPROCESSOR_COUNT),
            total_memory=mem.value,
        )

    def context(self, device_index: int = 0) -> Context:
        return Context(self, device_index)


class Module:
    """A loaded PTX module; look kernels up by name."""

    def __init__(self, ctx: Context, handle: ctypes.c_void_p) -> None:
        self._ctx = ctx
        self.handle = handle

    def function(self, name: str) -> ctypes.c_void_p:
        fn = ctypes.c_void_p()
        self._ctx.driver.check(
            self._ctx.lib.cuModuleGetFunction(ctypes.byref(fn), self.handle, name.encode()),
            f"cuModuleGetFunction({name})",
        )
        return fn

    def unload(self) -> None:
        self._ctx.lib.cuModuleUnload(self.handle)


class Context:
    """A CUDA context on one device: memory, modules, launches and timing."""

    def __init__(self, driver: Driver, device_index: int) -> None:
        self.driver = driver
        self.lib = driver.lib
        dev = ctypes.c_int()
        driver.check(self.lib.cuDeviceGet(ctypes.byref(dev), device_index), "cuDeviceGet")
        self.handle = ctypes.c_void_p()
        driver.check(
            self.lib.cuDevicePrimaryCtxRetain(ctypes.byref(self.handle), dev),
            "cuDevicePrimaryCtxRetain",
        )
        driver.check(self.lib.cuCtxSetCurrent(self.handle), "cuCtxSetCurrent")

    # -- modules -----------------------------------------------------------------

    def load_ptx(self, ptx: str) -> Module:
        """JIT-compile PTX text with the driver's built-in ptxas."""
        error_log = ctypes.create_string_buffer(_LOG_SIZE)
        info_log = ctypes.create_string_buffer(_LOG_SIZE)
        options = (ctypes.c_int * 4)(
            _JIT_ERROR_LOG_BUFFER,
            _JIT_ERROR_LOG_BUFFER_SIZE_BYTES,
            _JIT_INFO_LOG_BUFFER,
            _JIT_INFO_LOG_BUFFER_SIZE_BYTES,
        )
        values = (ctypes.c_void_p * 4)(
            ctypes.cast(error_log, ctypes.c_void_p),
            ctypes.c_void_p(_LOG_SIZE),
            ctypes.cast(info_log, ctypes.c_void_p),
            ctypes.c_void_p(_LOG_SIZE),
        )
        handle = ctypes.c_void_p()
        result = self.lib.cuModuleLoadDataEx(
            ctypes.byref(handle), ptx.encode() + b"\0", 4, options, values
        )
        if result != 0:
            raise PtxError(
                f"the driver rejected the PTX module (error {result})",
                error_log.value.decode(errors="replace").strip(),
            )
        return Module(self, handle)

    # -- memory --------------------------------------------------------------------

    def alloc(self, nbytes: int) -> ctypes.c_uint64:
        ptr = ctypes.c_uint64()
        self.driver.check(
            self.lib.cuMemAlloc_v2(ctypes.byref(ptr), ctypes.c_size_t(nbytes)), "cuMemAlloc"
        )
        return ptr

    def free(self, ptr: ctypes.c_uint64) -> None:
        self.driver.check(self.lib.cuMemFree_v2(ptr), "cuMemFree")

    def to_device(self, dst: ctypes.c_uint64, host_address: int, nbytes: int) -> None:
        self.driver.check(
            self.lib.cuMemcpyHtoD_v2(dst, ctypes.c_void_p(host_address), ctypes.c_size_t(nbytes)),
            "cuMemcpyHtoD",
        )

    def to_host(self, host_address: int, src: ctypes.c_uint64, nbytes: int) -> None:
        self.driver.check(
            self.lib.cuMemcpyDtoH_v2(ctypes.c_void_p(host_address), src, ctypes.c_size_t(nbytes)),
            "cuMemcpyDtoH",
        )

    # -- launch and timing -------------------------------------------------------------

    def launch(
        self,
        fn: ctypes.c_void_p,
        grid: tuple[int, int, int],
        block: tuple[int, int, int],
        args: list[Any],
        shared_bytes: int = 0,
    ) -> None:
        """Launch a kernel. `args` are ctypes values (c_uint64 pointers, c_uint32, c_float...).

        The driver wants an array of *pointers to* each argument, hence the byref casts.
        """
        params = (ctypes.c_void_p * len(args))(
            *(ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in args)
        )
        self.driver.check(
            self.lib.cuLaunchKernel(fn, *grid, *block, shared_bytes, None, params, None),
            "cuLaunchKernel",
        )

    def synchronize(self) -> None:
        self.driver.check(self.lib.cuCtxSynchronize(), "cuCtxSynchronize")

    def time_ms(self, body: Any, repeat: int = 20, warmup: int = 3) -> float:
        """Average milliseconds per call of `body()` over `repeat` calls, after `warmup`."""
        for _ in range(warmup):
            body()
        self.synchronize()
        start, stop = ctypes.c_void_p(), ctypes.c_void_p()
        self.driver.check(self.lib.cuEventCreate(ctypes.byref(start), 0), "cuEventCreate")
        self.driver.check(self.lib.cuEventCreate(ctypes.byref(stop), 0), "cuEventCreate")
        try:
            self.driver.check(self.lib.cuEventRecord(start, None), "cuEventRecord")
            for _ in range(repeat):
                body()
            self.driver.check(self.lib.cuEventRecord(stop, None), "cuEventRecord")
            self.driver.check(self.lib.cuEventSynchronize(stop), "cuEventSynchronize")
            elapsed = ctypes.c_float()
            self.driver.check(
                self.lib.cuEventElapsedTime(ctypes.byref(elapsed), start, stop),
                "cuEventElapsedTime",
            )
            return elapsed.value / repeat
        finally:
            self.lib.cuEventDestroy_v2(start)
            self.lib.cuEventDestroy_v2(stop)
