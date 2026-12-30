"""Shape manipulation, constructors and empty-tensor behaviour."""
import numpy as np
import pytest

pytestmark = pytest.mark.gpu


def test_constructor_properties(ct):
    t = ct.cuTensor([2, 3, 4], name="t")
    assert list(t.shape) == [2, 3, 4]
    assert t.dim == 3
    assert t.size == 24
    assert list(t.stride) == [12, 4, 1]
    assert t.name == "t"
    # __len__ matches NumPy: length of the first dimension, not total size.
    assert len(t) == 2
    t.setName("renamed")
    assert t.name == "renamed"


def test_len_scalar_raises_type_error(ct):
    scalar = ct.cuTensor([])
    with pytest.raises(TypeError):
        len(scalar)


def test_fill_arange_and_scalar(ct):
    t = ct.cuTensor([2, 3])
    t.fill()
    np.testing.assert_array_equal(t.to_numpy(), np.arange(6, dtype=np.float32).reshape(2, 3))
    t.fill(2.5)
    np.testing.assert_allclose(t.to_numpy(), np.full((2, 3), 2.5, dtype=np.float32))


def test_from_numpy_roundtrip(ct):
    arr = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    t = ct.cuTensor.from_numpy(arr, name="arr")
    assert list(t.shape) == [2, 3, 4]
    assert t.name == "arr"
    np.testing.assert_array_equal(t.to_numpy(), arr)
    # Non C-contiguous input is converted to the same values.
    t2 = ct.cuTensor.from_numpy(np.asfortranarray(arr))
    np.testing.assert_array_equal(t2.to_numpy(), arr)


def test_reshape_inplace_squeeze_unsqueeze(ct):
    arr = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    t = ct.cuTensor.from_numpy(arr)
    t.reshape([-1, 4])
    assert list(t.shape) == [6, 4]
    assert list(t.stride) == [4, 1]
    np.testing.assert_array_equal(t.to_numpy(), arr.reshape(6, 4))
    t.reshape([2, 3, 4])
    t.reshape([1, 1, 2, 1, 3, 1, 4])
    t.squeeze()
    assert list(t.shape) == [2, 3, 4]
    np.testing.assert_array_equal(t.to_numpy(), arr)
    t.unsqueeze(0)
    assert list(t.shape) == [1, 2, 3, 4]
    t.unsqueeze(t.dim)
    assert list(t.shape) == [1, 2, 3, 4, 1]
    t.squeeze()
    assert list(t.shape) == [2, 3, 4]
    np.testing.assert_array_equal(t.to_numpy(), arr)


def test_squeeze_all_ones_keeps_one_dim(ct):
    t = ct.cuTensor([1, 1])
    t.fill(7)
    t.squeeze()
    assert list(t.shape) == [1]
    np.testing.assert_allclose(t.to_numpy(), np.array([7], dtype=np.float32))


def test_zero_dim_tensor_is_valid_scalar(ct):
    t = ct.cuTensor([])
    assert t.dim == 0
    assert list(t.shape) == []
    assert t.size == 1
    t.fill(3)


def test_squeeze_zero_dim_keeps_scalar(ct):
    t = ct.cuTensor([])
    t.fill(3)
    t.squeeze()
    assert list(t.shape) == []
    assert t.size == 1
    np.testing.assert_allclose(t.to_numpy(), np.array(3, dtype=np.float32))


def test_from_numpy_numeric_dtypes(ct):
    ints = np.array([[1, 2], [3, 4]], dtype=np.int64)
    t = ct.cuTensor.from_numpy(ints)
    np.testing.assert_array_equal(t.to_numpy(), ints.astype(np.float32))
    bools = np.array([True, False, True])
    tb = ct.cuTensor.from_numpy(bools)
    np.testing.assert_array_equal(tb.to_numpy(), bools.astype(np.float32))


def test_constructor_invalid_device(ct):
    with pytest.raises(ValueError, match="device"):
        ct.cuTensor([2], device=99)
    with pytest.raises(ValueError, match="device"):
        ct.cuTensor([2], device=-1)


def test_constructor_invalid_shape(ct):
    with pytest.raises(ValueError):
        ct.cuTensor([2, 0])
    with pytest.raises(ValueError):
        ct.cuTensor([-3, 4])


def test_reshape_errors_keep_tensor_intact(ct):
    t = ct.cuTensor([2, 3])
    with pytest.raises(ValueError):
        t.reshape([4, 2])
    with pytest.raises(ValueError):
        t.reshape([-1, -1])
    with pytest.raises(ValueError):
        t.reshape([0, 6])
    assert list(t.shape) == [2, 3]
    assert t.size == 6


def test_unsqueeze_axis_errors(ct):
    t = ct.cuTensor([2, 3])
    with pytest.raises(ValueError):
        t.unsqueeze(-1)
    with pytest.raises(ValueError):
        t.unsqueeze(3)
    assert list(t.shape) == [2, 3]


def test_empty_tensor_operations_fail_cleanly(ct):
    empty = ct.cuTensor()
    assert empty.size == 0
    assert list(empty.shape) == []
    assert empty.dim == 0
    with pytest.raises(ValueError):
        empty.to_numpy()
    with pytest.raises(ValueError):
        empty.clone()
    with pytest.raises(ValueError):
        empty.apply(lambda data: None)
    with pytest.raises(ValueError):
        empty.squeeze()
