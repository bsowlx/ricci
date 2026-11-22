from __future__ import annotations

import pytest

from ricci.runtime.cuda import CudaError, Driver, DriverNotFound


def _has_gpu() -> bool:
    try:
        return bool(Driver().devices())
    except (DriverNotFound, CudaError):
        return False


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if _has_gpu():
        return
    skip = pytest.mark.skip(reason="no NVIDIA GPU")
    for item in items:
        if "gpu" in item.keywords:
            item.add_marker(skip)
