#pragma once
#include <cstddef>
#include <stdexcept>
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <cublas_v2.h>
#include <cublasLt.h>


// MAX THREADS PER BLOCK
#define MAX_TPB 1024
#define setDims(size) size_t setdim_size = (size); if (setdim_size == 0) throw std::runtime_error("error: empty tensor operation"); size_t setdim_r = (setdim_size - 1) / MAX_TPB + 1; if (setdim_r > 2147483647u) throw std::runtime_error("error: tensor exceeds CUDA grid limit"); unsigned int setdim_c = setdim_size < MAX_TPB ? static_cast<unsigned int>(setdim_size) : MAX_TPB; dim3 dimGrid(static_cast<unsigned int>(setdim_r)); dim3 dimBlock(setdim_c);

extern cublasHandle_t hcublas[64];
extern cublasLtHandle_t hcublaslt[64];

void check_cuda(cudaError_t err,const char *msg);
void check_cublas(cublasStatus_t status, const char *f);

void hw_info();
void gpu_init();

float* gpu_create_tensor(int dev,size_t size);
void gpu_delete_tensor(int dev,float* p);
void gpu_copy_from(int device, size_t size, float *src, float *dst);
void gpu_copy_to(int device, size_t size, float *src, float *dst);
void gpu_copy_device(int device, size_t size, float *src, float *dst);

void gpu_fill(int device, size_t size, float *ptr, float v);
void gpu_fill_void(int device, size_t size, float *ptr);

void gpu_permute_(int device, size_t size, int dim, size_t *strides, size_t *nstrides,int *perm, float *ptr);

