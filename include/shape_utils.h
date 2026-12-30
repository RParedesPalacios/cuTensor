#pragma once
#include <algorithm>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

typedef std::vector<int> tshape;
typedef std::vector<size_t> tstrides;

// Pure CPU validation/metadata helpers shared by the core library and the
// Python binding layer. They throw std::invalid_argument for invalid user
// input (mapped to ValueError by pybind11) so they can also be tested without
// a CUDA device.
namespace cutensor_detail {

inline size_t checked_shape_size(const tshape &shape)
{
    size_t size = 1;
    for (int i = static_cast<int>(shape.size()) - 1; i >= 0; --i) {
        if (shape[i] <= 0) throw std::invalid_argument("error: shape values must be positive");
        if (size > std::numeric_limits<size_t>::max() / static_cast<size_t>(shape[i]))
            throw std::invalid_argument("error: tensor size overflow");
        size *= static_cast<size_t>(shape[i]);
    }
    if (size > std::numeric_limits<size_t>::max() / sizeof(float))
        throw std::invalid_argument("error: tensor byte size overflow");
    return size;
}

inline tstrides contiguous_strides(const tshape &shape)
{
    tstrides strides;
    const int ndim = static_cast<int>(shape.size());
    if (ndim > 0) {
        strides.resize(ndim);
        strides[ndim - 1] = 1;
        for (int i = ndim - 2; i >= 0; --i) {
            strides[i] = strides[i + 1] * static_cast<size_t>(shape[i + 1]);
        }
    }
    return strides;
}

inline tshape broadcast_shape(const tshape &a, const tshape &b)
{
    const size_t rank = std::max(a.size(), b.size());
    tshape out(rank, 1);
    for (size_t i = 0; i < rank; ++i) {
        const int adim = i < rank - a.size() ? 1 : a[i - (rank - a.size())];
        const int bdim = i < rank - b.size() ? 1 : b[i - (rank - b.size())];
        if (adim != bdim && adim != 1 && bdim != 1)
            throw std::invalid_argument("error tensor shape mismatch for broadcasting\n");
        out[i] = std::max(adim, bdim);
    }
    return out;
}

inline tshape infer_reshape_shape(size_t old_size, const tshape &requested)
{
    tshape newshape = requested;
    size_t newsize = 1;
    int neg_index = -1;

    for (int i = 0; i < static_cast<int>(newshape.size()); i++) {
        if (newshape[i] == -1) {
            if (neg_index != -1)
                throw std::invalid_argument("error: multiple occurrences of -1 in new shape\n");
            neg_index = i;
        } else {
            if (newshape[i] <= 0)
                throw std::invalid_argument("error: shape values must be positive or -1\n");
            if (newsize > std::numeric_limits<size_t>::max() / static_cast<size_t>(newshape[i]))
                throw std::invalid_argument("error: tensor size overflow");
            newsize *= static_cast<size_t>(newshape[i]);
        }
    }

    if (neg_index != -1) {
        if (newsize == 0 || old_size % newsize != 0)
            throw std::invalid_argument("error: size mismatch. cannot reshape tensor\n");
        if (old_size / newsize > static_cast<size_t>(std::numeric_limits<int>::max()))
            throw std::invalid_argument("error: inferred shape exceeds dimension limits\n");
        int inferred = static_cast<int>(old_size / newsize);
        if (inferred <= 0)
            throw std::invalid_argument("error: inferred shape is not positive\n");
        newshape[neg_index] = inferred;
        newsize *= static_cast<size_t>(inferred);
    } else {
        if (newsize != old_size)
            throw std::invalid_argument("error: size mismatch. cannot reshape tensor\n");
    }
    return newshape;
}

inline void validate_permutation(const tshape &shape, const tshape &perm)
{
    if (perm.size() != shape.size())
        throw std::invalid_argument("error: permute must have the same number of dimensions\n");
    const int ndim = static_cast<int>(shape.size());
    if (ndim == 0) return;
    std::vector<bool> seen(static_cast<size_t>(ndim), false);
    for (int i = 0; i < ndim; i++) {
        int p = perm[i];
        if (p < 0 || p >= ndim)
            throw std::invalid_argument("error: permute index out of range\n");
        if (seen[static_cast<size_t>(p)])
            throw std::invalid_argument("error: permute indices must be unique\n");
        seen[static_cast<size_t>(p)] = true;
    }
}

} // namespace cutensor_detail
