"""Operators, broadcasting, apply, matmul and error paths against numpy."""
import numpy as np
import pytest

pytestmark = pytest.mark.gpu


def randn(shape, seed):
    rng = np.random.default_rng(seed)
    return rng.standard_normal(shape).astype(np.float32)


def assert_matches(ct, np_result, tensor, rtol=1e-4, atol=1e-4):
    assert list(tensor.shape) == list(np.shape(np_result))
    np.testing.assert_allclose(tensor.to_numpy(), np_result, rtol=rtol, atol=atol)


def test_tensor_binary_operators_match_numpy(ct):
    a_np = randn((2, 3), 1)
    b_np = np.random.default_rng(2).uniform(0.5, 1.5, (2, 3)).astype(np.float32)
    a = ct.cuTensor.from_numpy(a_np)
    b = ct.cuTensor.from_numpy(b_np)
    assert_matches(ct, a_np + b_np, a + b)
    assert_matches(ct, a_np - b_np, a - b)
    assert_matches(ct, a_np * b_np, a * b)
    assert_matches(ct, a_np / b_np, a / b)
    assert_matches(ct, a_np ** 2, a ** 2)
    assert_matches(ct, -a_np, -a)


def test_tensor_scalar_operators_match_numpy(ct):
    a_np = np.random.default_rng(3).uniform(0.5, 1.5, (2, 3)).astype(np.float32)
    a = ct.cuTensor.from_numpy(a_np)
    assert_matches(ct, a_np + 2.5, a + 2.5)
    assert_matches(ct, 2.5 + a_np, 2.5 + a)
    assert_matches(ct, a_np - 2.5, a - 2.5)
    assert_matches(ct, 2.5 - a_np, 2.5 - a)
    assert_matches(ct, a_np * 2.5, a * 2.5)
    assert_matches(ct, 2.5 * a_np, 2.5 * a)
    assert_matches(ct, a_np / 2.0, a / 2.0)
    assert_matches(ct, 2.0 / a_np, 2.0 / a)


def test_broadcasting_sum_matches_numpy(ct):
    a_np = randn((4, 2, 3, 5), 4)
    b_np = randn((2, 3, 5), 5)
    a = ct.cuTensor.from_numpy(a_np)
    b = ct.cuTensor.from_numpy(b_np)
    assert_matches(ct, a_np + b_np, a + b)
    assert_matches(ct, b_np + a_np, b + a)
    c_np = randn((2, 1, 3), 6)
    d_np = randn((1, 4, 3), 7)
    c = ct.cuTensor.from_numpy(c_np)
    d = ct.cuTensor.from_numpy(d_np)
    assert_matches(ct, c_np + d_np, c + d)


def test_broadcast_incompatible_shapes_raise(ct):
    a = ct.cuTensor([2, 3])
    b = ct.cuTensor([4, 3])
    with pytest.raises(ValueError):
        a + b


def test_elementwise_requires_equal_shape(ct):
    a = ct.cuTensor.from_numpy(randn((2, 3), 8))
    b = ct.cuTensor.from_numpy(randn((3, 2), 9))
    with pytest.raises(ValueError, match="shape mismatch"):
        a * b
    with pytest.raises(ValueError, match="shape mismatch"):
        a / b
    # Same total size but different shape must not be accepted either.
    c = ct.cuTensor.from_numpy(randn((6,), 10))
    with pytest.raises(ValueError, match="shape mismatch"):
        a * c


def test_apply_and_clone(ct):
    base = np.arange(6, dtype=np.float32).reshape(2, 3)
    t = ct.cuTensor.from_numpy(base, name="t")

    def double(data):
        data[:] *= 2

    t.apply(double)
    np.testing.assert_array_equal(t.to_numpy(), base * 2)

    def scale(data, factor):
        data[:] *= factor

    t.apply(scale, 3)
    np.testing.assert_array_equal(t.to_numpy(), base * 6)

    c = t.clone("copy")
    assert c.name == "copy"
    np.testing.assert_array_equal(c.to_numpy(), base * 6)
    # The clone owns its own buffer, independent from the source.
    t.fill(0)
    np.testing.assert_array_equal(c.to_numpy(), base * 6)


def test_apply_uses_returned_array(ct):
    base = np.arange(6, dtype=np.float32).reshape(2, 3)
    t = ct.cuTensor.from_numpy(base)

    # Returning a new array replaces the tensor content.
    t.apply(lambda data: data * 2)
    np.testing.assert_array_equal(t.to_numpy(), base * 2)

    # Non-float32 return values are converted to float32.
    t.apply(lambda data: (data + 1).astype(np.float64))
    np.testing.assert_allclose(t.to_numpy(), base * 2 + 1)

    # Returning an array with a different shape is rejected and leaves data intact.
    before = t.to_numpy().copy()
    with pytest.raises(ValueError, match="shape mismatch"):
        t.apply(lambda data: data.reshape(3, 2))
    np.testing.assert_array_equal(t.to_numpy(), before)

    # Returning an unsupported object is rejected.
    with pytest.raises(ValueError):
        t.apply(lambda data: {"not": "an array"})
    np.testing.assert_array_equal(t.to_numpy(), before)


def test_apply_with_keyword_arguments(ct):
    base = np.arange(6, dtype=np.float32).reshape(2, 3)
    t = ct.cuTensor.from_numpy(base)

    def scale_shift(data, scale=1.0, shift=0.0):
        return data * scale + shift

    t.apply(scale_shift, scale=2.0, shift=1.0)
    np.testing.assert_allclose(t.to_numpy(), base * 2.0 + 1.0)

    def add_in_place(data, *, add):
        data[:] += add

    t.apply(add_in_place, add=0.5)
    np.testing.assert_allclose(t.to_numpy(), base * 2.0 + 1.5)


def test_matmul_matches_numpy(ct):
    a_np = randn((3, 4), 11)
    b_np = randn((4, 5), 12)
    a = ct.cuTensor.from_numpy(a_np)
    b = ct.cuTensor.from_numpy(b_np)
    expected = a_np @ b_np
    assert_matches(ct, expected, ct.cuTensor.mm(a, b))
    assert_matches(ct, expected, a @ b)
    # Leading dimensions (batched-style) matmul: (2,3,4) @ (4,5) -> (2,3,5).
    a3_np = randn((2, 3, 4), 13)
    b2_np = randn((4, 5), 14)
    a3 = ct.cuTensor.from_numpy(a3_np)
    b2 = ct.cuTensor.from_numpy(b2_np)
    assert_matches(ct, a3_np @ b2_np, ct.cuTensor.mm(a3, b2))
    # Transposed operand via ~ (2D).
    x_np = randn((3, 5), 15)
    y_np = randn((3, 5), 16)
    x = ct.cuTensor.from_numpy(x_np)
    y = ct.cuTensor.from_numpy(y_np)
    assert_matches(ct, x_np @ y_np.T, ct.cuTensor.mm(x, ~y))


def test_matmul_documented_4d_suffix_prefix(ct):
    a_np = randn((2, 10, 3, 5), 22)
    b_np = randn((3, 5, 4, 7), 23)
    a = ct.cuTensor.from_numpy(a_np)
    b = ct.cuTensor.from_numpy(b_np)
    expected = (a_np.reshape(20, 15) @ b_np.reshape(15, 28)).reshape(2, 10, 4, 7)
    assert_matches(ct, expected, ct.cuTensor.mm(a, b))


def test_matmul_ambiguous_match_prefers_shortest_blocks(ct):
    # (2,4,6) @ (6,4,5): the shortest trailing block of a (6) and the
    # shortest leading prefix of b (6) win -> (2,4,4,5).
    a_np = randn((2, 4, 6), 24)
    b_np = randn((6, 4, 5), 25)
    a = ct.cuTensor.from_numpy(a_np)
    b = ct.cuTensor.from_numpy(b_np)
    expected = (a_np.reshape(8, 6) @ b_np.reshape(6, 20)).reshape(2, 4, 4, 5)
    assert_matches(ct, expected, ct.cuTensor.mm(a, b))

    # (2,4,2,3) @ (3,2,5): both 3 and 6 are ambiguous matches; 3 wins.
    c_np = randn((2, 4, 2, 3), 26)
    d_np = randn((3, 2, 5), 27)
    c = ct.cuTensor.from_numpy(c_np)
    d = ct.cuTensor.from_numpy(d_np)
    expected2 = (c_np.reshape(16, 3) @ d_np.reshape(3, 10)).reshape(2, 4, 2, 2, 5)
    assert_matches(ct, expected2, ct.cuTensor.mm(c, d))


def test_mm_out(ct):
    a_np = randn((3, 4), 17)
    b_np = randn((4, 5), 18)
    a = ct.cuTensor.from_numpy(a_np)
    b = ct.cuTensor.from_numpy(b_np)
    out = ct.cuTensor([3, 5])
    ct.cuTensor.mm_out(a, b, out)
    assert_matches(ct, a_np @ b_np, out)


def test_mm_errors(ct):
    a = ct.cuTensor.from_numpy(randn((3, 4), 19))
    b = ct.cuTensor.from_numpy(randn((4, 5), 20))
    wrong_shape = ct.cuTensor([5, 3])
    with pytest.raises(ValueError, match="shape"):
        ct.cuTensor.mm_out(a, b, wrong_shape)
    square = ct.cuTensor.from_numpy(randn((4, 4), 21))
    with pytest.raises(ValueError, match="alias"):
        ct.cuTensor.mm_out(square, square, square)
    with pytest.raises(ValueError):
        ct.cuTensor.mm(ct.cuTensor([2, 3]), ct.cuTensor([4, 5]))
    with pytest.raises(ValueError):
        ct.cuTensor.mm(ct.cuTensor([3]), ct.cuTensor([3, 2]))
