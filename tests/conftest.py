"""Shared fixtures for the cuTensor test-suite."""
import pytest


@pytest.fixture(scope="session")
def ct():
    """Return the compiled cuTensor module or skip when it / the GPU is missing."""
    module = pytest.importorskip("cuTensor")
    try:
        module.cuTensor([1]).to_numpy()
    except RuntimeError as exc:
        pytest.skip(f"CUDA device not available: {exc}")
    return module
