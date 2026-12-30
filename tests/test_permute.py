"""Permutation / transpose correctness against numpy."""
import numpy as np
import pytest

pytestmark = pytest.mark.gpu


def test_permute_cyclic_regression_c1(ct):
    base = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    t = ct.cuTensor.from_numpy(base)
    r = t.permute([2, 0, 1])
    expected = np.transpose(base, (2, 0, 1))
    assert list(r.shape) == list(expected.shape)
    np.testing.assert_array_equal(r.to_numpy(), expected)
    # The source tensor is not modified by permute().
    np.testing.assert_array_equal(t.to_numpy(), base)


def test_permute_other_cyclic_permutation(ct):
    base = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    t = ct.cuTensor.from_numpy(base)
    expected = np.transpose(base, (1, 2, 0))
    r = t.permute([1, 2, 0])
    assert list(r.shape) == list(expected.shape)
    np.testing.assert_array_equal(r.to_numpy(), expected)


def test_permute_transpositions(ct):
    base = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    t = ct.cuTensor.from_numpy(base)
    for perm in ([1, 0, 2], [0, 2, 1], [2, 1, 0]):
        r = t.permute(perm)
        expected = np.transpose(base, perm)
        assert list(r.shape) == list(expected.shape)
        np.testing.assert_array_equal(r.to_numpy(), expected)


def test_permute_and_inverse_roundtrip(ct):
    base = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    t = ct.cuTensor.from_numpy(base)
    back = t.permute([2, 0, 1]).permute([1, 2, 0])
    assert list(back.shape) == [2, 3, 4]
    np.testing.assert_array_equal(back.to_numpy(), base)


def test_transpose_2d_forms(ct):
    base = np.arange(6, dtype=np.float32).reshape(2, 3)
    t = ct.cuTensor.from_numpy(base)
    expected = base.T
    np.testing.assert_array_equal(t.transpose().to_numpy(), expected)
    np.testing.assert_array_equal((~t).to_numpy(), expected)
    np.testing.assert_array_equal(t.permute([1, 0]).to_numpy(), expected)
    # Original unchanged.
    np.testing.assert_array_equal(t.to_numpy(), base)


def test_transpose_requires_2d(ct):
    t = ct.cuTensor([2, 3, 4])
    with pytest.raises(ValueError):
        t.transpose()
    with pytest.raises(ValueError):
        ~t


def test_permute_with_singleton_dimensions(ct):
    base = np.arange(6, dtype=np.float32).reshape(1, 2, 3, 1)
    t = ct.cuTensor.from_numpy(base)
    for perm in ([3, 2, 1, 0], [1, 0, 3, 2], [2, 0, 1, 3]):
        r = t.permute(perm)
        expected = np.transpose(base, perm)
        assert list(r.shape) == list(expected.shape)
        np.testing.assert_array_equal(r.to_numpy(), expected)


def test_permute_validation_errors(ct):
    t = ct.cuTensor([2, 3, 4])
    for bad in ([0, 1], [0, 1, 3], [0, 0, 1], [0, 1, -1]):
        with pytest.raises(ValueError):
            t.permute(bad)
    assert list(t.shape) == [2, 3, 4]
