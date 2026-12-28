#pragma once
#include <vector>
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <cublas_v2.h>


#include "gpu.h"

// sum of two tensor in gpu
// C=A+B with NumPy-style broadcasting
void gpu_sum(float *ptrA, float *ptrB, float *ptrC, size_t size, size_t Asize, size_t Bsize, const std::vector<int>& ashape, const std::vector<int>& bshape, const std::vector<int>& outshape, int device);

// sum of tensor and escalar in gpu
void gpu_sumf(float *ptrA, float *ptrC, size_t size, float s, int device);

// matrix multiplication of two tensor in gpu
// C=A*B
void gpu_mult2D(float *ptrA, float *ptrB, float *ptrC, int m, int n, int k, int device);

// matrix multiplication escalar * tensor in gpu
void gpu_mult(float *ptrA, float *ptrC,size_t size,float s,int device);

void gpu_elementwise_product(float *ptrA, float *ptrB, float *ptrC, size_t size, int device);

void gpu_inv(float *ptrA, float * ptrC, size_t size, int device);
void gpu_pow(float *ptrA, float * ptrC, size_t size, float s, int device);
