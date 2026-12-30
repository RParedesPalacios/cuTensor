"""CPU-only validation of shapes, strides, broadcasting, reshape and permute."""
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
