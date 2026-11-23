from __future__ import annotations

from collections.abc import Iterator

import pytest

from harness import GPU
from ricci.runtime.cuda import CudaError, Driver, DriverNotFound


@pytest.fixture(scope="session")
def gpu() -> Iterator[GPU]:
    driver = Driver()
    yield driver.context(), driver.devices()[0]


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
