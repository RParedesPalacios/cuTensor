#include <iostream>
#include <iomanip>
#include <memory>
#include <algorithm>
#include <limits>
#include "cutensor.h"
#include "gpu_ops.h"

using namespace std;

/// reshape tensor to a new shape, admiting "-1" e.g. (2,3,5) to (-1,5) should be (6,5) 
void cuTensor::reshape(const tshape &nshape)
{
    size_t newsize = 1;
    int neg_index = -1;
    tshape newshape = nshape;

    for (int i = 0; i < newshape.size(); i++)
    {
        if (newshape[i] == -1)
        {
            if (neg_index != -1) msg("error: multiple occurrences of -1 in new shape\n");
            neg_index = i;
        }
        else {
            if (newshape[i] <= 0) msg("error: shape values must be positive or -1\n");
            if (newsize > std::numeric_limits<size_t>::max() / static_cast<size_t>(newshape[i])) msg("error: tensor size overflow");
            newsize *= static_cast<size_t>(newshape[i]);
        }
    }

    if (neg_index != -1)
    {
        if (newsize == 0 || size % newsize != 0) msg("error: size mismatch. cannot reshape tensor\n");
        if (size / newsize > static_cast<size_t>(std::numeric_limits<int>::max())) msg("error: inferred shape exceeds dimension limits\n");
        int inferred = static_cast<int>(size / newsize);
        if (inferred <= 0) msg("error: inferred shape is not positive\n");
        newshape[neg_index] = inferred;
        newsize *= static_cast<size_t>(inferred);
    }
    else
    {
        if (newsize != size) msg("error: size mismatch. cannot reshape tensor\n");
    }

    shape = newshape;
    ndim = shape.size();
    strides.clear();
    if (ndim > 0) {
        strides.resize(ndim);
        strides[ndim - 1] = 1;
        for (int i = static_cast<int>(ndim) - 2; i >= 0; i--) {
            strides[i] = strides[i + 1] * shape[i + 1];
        }
    }
}



void cuTensor::squeeze()
{
    if (size == 0) msg("error: cannot squeeze an empty tensor\n");
    tshape nshape;
    for (int i = 0; i < ndim; i++)
    {
        if (shape[i] != 1) nshape.push_back(shape[i]);
    }
    if (nshape.size() == 0) nshape.push_back(1);
    reshape(nshape);
}

void cuTensor::unsqueeze(int axis)
{
    if (axis < 0 || axis > ndim) msg("error: axis out of range\n");
    tshape nshape;
    for (int i = 0; i < axis; i++) nshape.push_back(shape[i]);
    nshape.push_back(1);
    for (int i = axis; i < ndim; i++) nshape.push_back(shape[i]);
    reshape(nshape);
}



////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////
cuTensor* cuTensor::permute(tshape perm)
{
    std::unique_ptr<cuTensor> C(clone());
    C->permute_(perm);
    return C.release();
}

void cuTensor::permute_(tshape perm)
{
    if (perm.size() != ndim) msg("error: permute must have the same number of dimensions\n");

    if (ndim == 0) return;

    // validate permutation indices [0, ndim)
    vector<bool> seen(ndim, false);
    for (int i = 0; i < static_cast<int>(ndim); i++)
    {
        int p = perm[i];
        if (p < 0 || p >= static_cast<int>(ndim)) msg("error: permute index out of range\n");
        if (seen[p]) msg("error: permute indices must be unique\n");
        seen[p] = true;
    }

    // update shape
    tshape nshape(ndim);
    for (int i = 0; i < static_cast<int>(ndim); i++)
    {
        nshape[i] = shape[perm[i]];
    }
    // new strides
    tstrides nstrides(ndim);
    nstrides[ndim - 1] = 1;
    for (int i = static_cast<int>(ndim) - 2; i >= 0; i--) {
        nstrides[i] = nstrides[i + 1] * nshape[i + 1];
    }    
    gpu_permute_(device, size, ndim, strides.data(), nstrides.data(), perm.data(), ptr);

    shape.swap(nshape);
    strides.swap(nstrides);
}


///////////////////////////////////////////
// OPS
///////////////////////////////////////////
cuTensor * cuTensor::sum(cuTensor *A, cuTensor *B)
{
    if (A->device != B->device) msg("error tensor device mismatch\n");
    if (A->size == 0 || B->size == 0) msg("error: cannot sum an empty tensor\n");
    const size_t rank = std::max(A->shape.size(), B->shape.size());
    tshape outshape(rank, 1);
    for (size_t i = 0; i < rank; ++i) {
        const int adim = i < rank - A->shape.size() ? 1 : A->shape[i - (rank - A->shape.size())];
        const int bdim = i < rank - B->shape.size() ? 1 : B->shape[i - (rank - B->shape.size())];
        if (adim != bdim && adim != 1 && bdim != 1) msg("error tensor shape mismatch for broadcasting\n");
        outshape[i] = std::max(adim, bdim);
    }
    std::unique_ptr<cuTensor> C(new cuTensor(outshape, A->device));
    gpu_sum(A->ptr, B->ptr, C->ptr, C->size, A->size, B->size, A->shape, B->shape, outshape, A->device);
    return C.release();
}

cuTensor * cuTensor::sumf(cuTensor *A, float s)
{
    if (A->size == 0) msg("error: cannot operate on an empty tensor\n");
    std::unique_ptr<cuTensor> C(new cuTensor(A->shape,A->device));
    gpu_sumf(A->ptr,C->ptr,A->size,s,A->device);
    return C.release();
}

void find_match_dims(const tshape &a, const tshape &b, int &apos, int &bpos, int &match)
{
    for (int i = static_cast<int>(a.size()) - 1; i >= 1; --i) {
        long long m = 1;
        for (size_t j = i; j < a.size(); ++j) {
            if (m > std::numeric_limits<int>::max() / a[j]) msg("error tensor size exceeds matrix limits\n");
            m *= a[j];
        }
        long long s = 1;
        for (size_t j = 0; j + 1 < b.size(); ++j) {
            if (s > std::numeric_limits<int>::max() / b[j]) break;
            s *= b[j];
            if (s == m) { apos = i; bpos = static_cast<int>(j); match = static_cast<int>(m); return; }
        }
    }
    match = -1;
}

cuTensor * cuTensor::mult2D(cuTensor *A, cuTensor *B)
{
    if (A->ndim < 2 || B->ndim < 2) msg("error: matrix multiplication requires at least 2 dimensions\n");
    if (A->device != B->device) msg("error tensor device mismatch\n");
    int apos, bpos, match;
    find_match_dims(A->shape, B->shape, apos, bpos, match);
    if (match == -1) msg("error tensor size mismatch\n");
    const auto m = A->size / match;
    const auto k = B->size / match;
    if (m > static_cast<decltype(m)>(std::numeric_limits<int>::max()) ||
        k > static_cast<decltype(k)>(std::numeric_limits<int>::max()))
        msg("error tensor size exceeds matrix limits\n");
    tshape outshape(A->shape.begin(), A->shape.begin() + apos);
    outshape.insert(outshape.end(), B->shape.begin() + bpos + 1, B->shape.end());
    std::unique_ptr<cuTensor> C(new cuTensor(outshape, A->device));
    gpu_mult2D(A->ptr, B->ptr, C->ptr, static_cast<int>(m), match, static_cast<int>(k), A->device);
    return C.release();
}

void cuTensor::mult2D_out(cuTensor *A, cuTensor *B, cuTensor *C)
{
    if (A->ndim < 2 || B->ndim < 2) msg("error: matrix multiplication requires at least 2 dimensions\n");
    if (A->device != B->device || C->device != A->device) msg("error tensor device mismatch\n");
    int apos, bpos, match;
    find_match_dims(A->shape, B->shape, apos, bpos, match);
    if (match == -1) msg("error tensor size mismatch\n");
    tshape outshape(A->shape.begin(), A->shape.begin() + apos);
    outshape.insert(outshape.end(), B->shape.begin() + bpos + 1, B->shape.end());
    if (C->shape != outshape) msg("error output tensor shape mismatch\n");
    if (C == A || C == B) msg("error: output tensor must not alias an input\n");
    const auto m = A->size / match;
    const auto k = B->size / match;
    if (m > static_cast<decltype(m)>(std::numeric_limits<int>::max()) ||
        k > static_cast<decltype(k)>(std::numeric_limits<int>::max()))
        msg("error tensor size exceeds matrix limits\n");
    gpu_mult2D(A->ptr, B->ptr, C->ptr, static_cast<int>(m), match, static_cast<int>(k), A->device);
}

cuTensor * cuTensor::mult(cuTensor *A, float s)
{
    if (A->size == 0) msg("error: cannot operate on an empty tensor\n");
    std::unique_ptr<cuTensor> C(new cuTensor(A->shape,A->device));
    gpu_mult(A->ptr,C->ptr,A->size,s,A->device);
    return C.release();
}

cuTensor * cuTensor::elementwise_product(cuTensor *A, cuTensor *B)
{
    if (A->device!=B->device) msg("error tensor device mismatch\n");
    if (A->size == 0 || B->size == 0) msg("error: cannot operate on an empty tensor\n");
    // Elementwise operations require identical shapes (no broadcasting);
    // comparing only size would accept e.g. (2,3) * (3,2).
    if (A->shape != B->shape) throw std::invalid_argument("error: shape mismatch for elementwise product\n");

    std::unique_ptr<cuTensor> C(new cuTensor(A->shape,A->device));
    gpu_elementwise_product(A->ptr,B->ptr,C->ptr,A->size,A->device);
    return C.release();
}

cuTensor * cuTensor::inv()
{
    if (size == 0) msg("error: cannot operate on an empty tensor\n");
    std::unique_ptr<cuTensor> C(new cuTensor(shape,device));
    gpu_inv(ptr,C->ptr,size,device);
    return C.release();
}

cuTensor * cuTensor::pow(float s)
{
    if (size == 0) msg("error: cannot operate on an empty tensor\n");
    std::unique_ptr<cuTensor> C(new cuTensor(shape,device));
    gpu_pow(ptr,C->ptr,size,s,device);
    return C.release();
}
