"""CPU-only validation of shapes, strides, broadcasting, reshape and permute."""
import numpy as np
import pytest


def test_validate_shape_accepts_positive(ct_module):
    assert ct_module._validate_shape([2, 3, 4]) == 24
    assert ct_module._validate_shape([]) == 1


def test_validate_shape_rejects_invalid(ct_module):
    with pytest.raises(ValueError, match="positive"):
        ct_module._validate_shape([2, 0])
    with pytest.raises(ValueError, match="positive"):
        ct_module._validate_shape([-3, 4])


def test_contiguous_strides(ct_module):
    assert list(ct_module._contiguous_strides([2, 3, 4])) == [12, 4, 1]
    assert list(ct_module._contiguous_strides([5])) == [1]
    assert list(ct_module._contiguous_strides([])) == []


def test_broadcast_shapes(ct_module):
    assert list(ct_module._broadcast_shapes([4, 2, 3, 5], [2, 3, 5])) == [4, 2, 3, 5]
    assert list(ct_module._broadcast_shapes([2, 3, 5], [4, 2, 3, 5])) == [4, 2, 3, 5]
    assert list(ct_module._broadcast_shapes([2, 1, 3], [1, 4, 3])) == [2, 4, 3]


def test_broadcast_shapes_incompatible(ct_module):
    with pytest.raises(ValueError, match="broadcasting"):
        ct_module._broadcast_shapes([2, 3], [4, 3])


def test_infer_reshape_shape(ct_module):
    assert ct_module._infer_reshape_shape([2, 3, 5], [-1, 5]) == [6, 5]
    assert ct_module._infer_reshape_shape([2, 3, 5], [6, 5]) == [6, 5]
    with pytest.raises(ValueError, match="multiple"):
        ct_module._infer_reshape_shape([2, 3], [-1, -1])
    with pytest.raises(ValueError, match="mismatch"):
        ct_module._infer_reshape_shape([2, 3], [4, 2])
    with pytest.raises(ValueError, match="positive"):
        ct_module._infer_reshape_shape([2, 3], [0, 6])


def test_validate_permutation(ct_module):
    ct_module._validate_permutation([2, 3, 4], [2, 0, 1])
    for bad in ([0, 1], [0, 1, 3], [0, 0, 1], [0, 1, -1]):
        with pytest.raises(ValueError):
            ct_module._validate_permutation([2, 3, 4], bad)


def test_validate_shape_overflow(ct_module):
    with pytest.raises(ValueError, match="overflow"):
        ct_module._validate_shape([2147483647, 2147483647, 4])


def test_infer_reshape_overflow(ct_module):
    with pytest.raises(ValueError, match="overflow"):
        ct_module._infer_reshape_shape([2, 3], [2147483647, 2147483647, 8])


def test_mm_rejects_none_arguments(ct_module):
    with pytest.raises((TypeError, ValueError)):
        ct_module.cuTensor.mm(None, None)
    with pytest.raises((TypeError, ValueError)):
        ct_module.cuTensor.mm_out(None, None, None)


def test_from_numpy_rejects_non_numeric_dtypes(ct_module):
    for arr in (
        np.array([1 + 2j], dtype=np.complex64),
        np.array([{"a": 1}], dtype=object),
        np.array(["a", "b"]),
    ):
        with pytest.raises(ValueError, match="dtype"):
            ct_module.cuTensor.from_numpy(arr)


def test_from_numpy_rejects_dimension_overflow(ct_module):
    arr = np.broadcast_to(np.array([1.0], dtype=np.float32), (2, 2**31))
    with pytest.raises(ValueError, match="dimension"):
        ct_module.cuTensor.from_numpy(arr)
