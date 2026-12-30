"""Shared fixtures for the cuTensor test-suite."""
import pytest


def _cuda_available(module):
    """Return (ok, reason) after checking that a CUDA device can be used."""
    try:
        module.cuTensor([1]).to_numpy()
    except RuntimeError as exc:
        return False, str(exc)
    return True, ""


@pytest.fixture(scope="session")
def ct_module():
    """Return the compiled cuTensor module without touching CUDA."""
    return pytest.importorskip("cuTensor")


@pytest.fixture(scope="session")
def ct():
    """Return the compiled cuTensor module or skip when it / the GPU is missing."""
    module = pytest.importorskip("cuTensor")
    ok, reason = _cuda_available(module)
    if not ok:
        pytest.skip(f"CUDA device not available: {reason}")
    return module


def pytest_configure(config):
    config.addinivalue_line("markers", "gpu: test requires a CUDA-capable GPU")


def pytest_collection_modifyitems(config, items):
    """Tests that request the `ct` fixture need CUDA: mark them as gpu."""
    for item in items:
        if "ct" in getattr(item, "fixturenames", ()):
            item.add_marker(pytest.mark.gpu)
