"""Every kernel the generators can make must assemble with ptxas, NVIDIA's PTX assembler.

This catches invalid PTX on machines without a GPU. ptxas comes from the
`nvidia-cuda-nvcc-cu12` wheel in the dev extras, or from a CUDA toolkit. Without it the
tests skip, unless `RICCI_REQUIRE_PTXAS` is set, as it is in CI.
"""

import importlib.util
import itertools
import os
import shutil
import subprocess
from pathlib import Path
from typing import get_args

import pytest

from ricci.kernel.elementwise import Pattern, binary, one_hot, unary
from ricci.kernel.ir import ArithOp, Kernel, UnaryOp
from ricci.kernel.matmul import matmul
from ricci.kernel.ptx import emit
from ricci.kernel.reduction import Axis, ReduceOp, reduction

# Turing, Ampere (A100 and RTX 30), Ada (RTX 40) and Hopper.
TARGETS = ["sm_75", "sm_80", "sm_86", "sm_89", "sm_90"]


def all_kernels() -> list[Kernel]:
    patterns: tuple[Pattern, ...] = get_args(Pattern)
    pairs = [p for p in itertools.product(patterns, patterns) if p != ("scalar", "scalar")]
    return [
        one_hot(),
        *(unary(op) for op in get_args(UnaryOp)),
        *(binary(op, x, y) for op in get_args(ArithOp) for x, y in pairs),
        *(reduction(op, axis) for op in get_args(ReduceOp) for axis in get_args(Axis)),
        *(matmul(tx, ty) for tx in (False, True) for ty in (False, True)),
    ]


def find_ptxas() -> str | None:
    """The pip wheel first (a known version), then `PATH`, then `CUDA_PATH`."""
    name = "ptxas.exe" if os.name == "nt" else "ptxas"
    candidates: list[Path] = []
    if nvidia := importlib.util.find_spec("nvidia"):
        locations = nvidia.submodule_search_locations or []
        candidates += [Path(d) / "cuda_nvcc" / "bin" / name for d in locations]
    if on_path := shutil.which("ptxas"):
        candidates.append(Path(on_path))
    if cuda := os.environ.get("CUDA_PATH"):
        candidates.append(Path(cuda) / "bin" / name)
    return next((str(p) for p in candidates if p.is_file()), None)


@pytest.fixture(scope="module")
def ptxas() -> str:
    found = find_ptxas()
    if found is None:
        if os.environ.get("RICCI_REQUIRE_PTXAS"):
            pytest.fail("RICCI_REQUIRE_PTXAS is set but ptxas was not found")
        pytest.skip("ptxas not found")
    return found


def assemble(ptxas: str, ptx: str, target: str, tmp_path: Path) -> subprocess.CompletedProcess[str]:
    source = tmp_path / "kernels.ptx"
    source.write_text(ptx, encoding="utf-8")
    command = [ptxas, "--warning-as-error", f"--gpu-name={target}", str(source)]
    command += ["--output-file", str(tmp_path / "kernels.cubin")]
    return subprocess.run(command, capture_output=True, text=True, check=False)


@pytest.mark.parametrize("target", TARGETS)
def test_ptxas_accepts_every_kernel(ptxas: str, target: str, tmp_path: Path) -> None:
    result = assemble(ptxas, emit(all_kernels(), target), target, tmp_path)
    assert result.returncode == 0, result.stderr


def test_ptxas_rejects_invalid_ptx(ptxas: str, tmp_path: Path) -> None:
    broken = emit([unary("neg")]).replace("neg.f32", "neg.f99")
    assert assemble(ptxas, broken, "sm_89", tmp_path).returncode != 0


def test_catalogue_is_complete() -> None:
    # 6 unary, 6 ops x 15 broadcast pairs, 2 x 2 reductions, 4 matmul layouts.
    assert len(all_kernels()) == 6 + 6 * 15 + 4 + 4 + 1
