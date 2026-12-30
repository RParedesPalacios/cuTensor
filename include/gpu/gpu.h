#pragma once
#include <cstddef>
#include <stdexcept>
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <cublas_v2.h>
#include <cublasLt.h>


// MAX THREADS PER BLOCK
#define MAX_TPB 1024

// Launch configuration for 1D kernels over `size` elements.
// Replaces the old setDims macro: throws std::invalid_argument (ValueError in
// Python) when the tensor is empty or exceeds CUDA's grid limit, and keeps
// temporary variables out of the caller scope.
struct LaunchDims {
    dim3 grid;
    dim3 block;
};

inline LaunchDims compute_launch_dims(size_t size)
{
    if (size == 0) throw std::invalid_argument("error: empty tensor operation");
    const size_t blocks = (size - 1) / MAX_TPB + 1;
    if (blocks > 2147483647u) throw std::invalid_argument("error: tensor exceeds CUDA grid limit");
    const unsigned int threads = size < MAX_TPB ? static_cast<unsigned int>(size) : static_cast<unsigned int>(MAX_TPB);
    LaunchDims dims;
    dims.grid = dim3(static_cast<unsigned int>(blocks));
    dims.block = dim3(threads);
    return dims;
}

extern cublasHandle_t hcublas[64];
extern cublasLtHandle_t hcublaslt[64];

void check_cuda(cudaError_t err,const char *msg);
void check_cublas(cublasStatus_t status, const char *f);
// Validates the device index and checks cudaSetDevice; throws
// std::invalid_argument for out-of-range devices and std::runtime_error for
// CUDA failures.
void set_device_or_throw(int dev, const char *where);

void hw_info();
void gpu_init();

float* gpu_create_tensor(int dev,size_t size);
// Never throws: safe to call from noexcept destructors.
void gpu_delete_tensor(int dev,float* p) noexcept;
void gpu_copy_from(int device, size_t size, float *src, float *dst);
void gpu_copy_to(int device, size_t size, float *src, float *dst);
void gpu_copy_device(int device, size_t size, float *src, float *dst);

void gpu_fill(int device, size_t size, float *ptr, float v);
void gpu_fill_void(int device, size_t size, float *ptr);

void gpu_permute_(int device, size_t size, int dim, size_t *strides, size_t *nstrides,int *perm, float *ptr);
