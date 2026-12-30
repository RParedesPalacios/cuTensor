"""from_file validation: CPU-only error paths and GPU roundtrips."""
import numpy as np
import pytest


def test_from_file_rejects_missing_file(ct_module, tmp_path):
    with pytest.raises(ValueError, match="failed to load"):
        ct_module.cuTensor.from_file(str(tmp_path / "missing.npy"))


def test_from_file_rejects_npz_archive(ct_module, tmp_path):
    path = tmp_path / "archive.npz"
    np.savez(path, a=np.arange(4, dtype=np.float32))
    with pytest.raises(ValueError, match="npz"):
        ct_module.cuTensor.from_file(str(path))


def test_from_file_rejects_object_arrays(ct_module, tmp_path):
    path = tmp_path / "objects.npy"
    np.save(path, np.array([{"a": 1}], dtype=object), allow_pickle=True)
    with pytest.raises(ValueError, match="failed to load"):
        ct_module.cuTensor.from_file(str(path))


def test_from_file_rejects_non_numeric_dtype(ct_module, tmp_path):
    path = tmp_path / "strings.npy"
    np.save(path, np.array(["a", "b"]))
    with pytest.raises(ValueError, match="dtype"):
        ct_module.cuTensor.from_file(str(path))


def test_from_file_rejects_complex_dtype(ct_module, tmp_path):
    path = tmp_path / "complex.npy"
    np.save(path, np.array([1 + 2j], dtype=np.complex64))
    with pytest.raises(ValueError, match="dtype"):
        ct_module.cuTensor.from_file(str(path))


@pytest.mark.gpu
def test_from_file_loads_integer_array(ct, tmp_path):
    arr = np.arange(6, dtype=np.int32).reshape(2, 3)
    path = tmp_path / "int32.npy"
    np.save(path, arr)
    t = ct.cuTensor.from_file(str(path))
    assert list(t.shape) == [2, 3]
    np.testing.assert_array_equal(t.to_numpy(), arr.astype(np.float32))


@pytest.mark.gpu
def test_from_file_loads_float32_and_float64(ct, tmp_path):
    f32 = np.arange(6, dtype=np.float32).reshape(2, 3)
    f64 = (np.arange(6, dtype=np.float64).reshape(3, 2) * 0.5)
    p32 = tmp_path / "f32.npy"
    p64 = tmp_path / "f64.npy"
    np.save(p32, f32)
    np.save(p64, f64)

    t32 = ct.cuTensor.from_file(str(p32), name="f32")
    assert list(t32.shape) == [2, 3]
    assert t32.name == "f32"
    np.testing.assert_array_equal(t32.to_numpy(), f32)

    t64 = ct.cuTensor.from_file(str(p64))
    assert list(t64.shape) == [3, 2]
    np.testing.assert_allclose(t64.to_numpy(), f64.astype(np.float32))
