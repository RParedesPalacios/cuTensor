#include <cstdio>
#include <string>
#include <stdexcept>
#include <iostream>
#include <mutex>
#include <vector>

#include "../../include/gpu/gpu.h"

cublasHandle_t hcublas[64];
cublasLtHandle_t hcublaslt[64];


void check_cuda(cudaError_t err,const char *msg)
{
    if(err!=cudaSuccess)
    {
        std::string error_type = cudaGetErrorString(err);
        std::string text = "[CUDA ERROR]: " + error_type + " ("+ std::to_string(err) + ") raised in " + std::string(msg) + " | (check_cuda)";
        throw std::runtime_error(text);
    }

}
void check_cublas(cublasStatus_t status, const char *f)
{
    if ( status!=  CUBLAS_STATUS_SUCCESS)
    {
        std::string text = "error in cublas execution in " + std::string(f) + " | (check_cublas)";
        throw std::runtime_error(text);
    }
}

void set_device_or_throw(int dev, const char *where)
{
    if (dev < 0 || dev >= 64) {
        std::string text = "error: invalid CUDA device " + std::to_string(dev) + " in " + std::string(where);
        throw std::invalid_argument(text);
    }
    check_cuda(cudaSetDevice(dev), where);
}

void hw_info()
{
    int nDevices = 0;
    check_cuda(cudaGetDeviceCount(&nDevices), "cudaGetDeviceCount");
    for (int i=0;i<nDevices;i++)
    {
        cudaDeviceProp prop;
        check_cuda(cudaGetDeviceProperties(&prop,i), "hw_info_device_properties");
        fprintf(stderr,"GPU device %d, %s\n",i,prop.name);
    }
}

void gpu_init()
{

    int nDevices = 0;
    check_cuda(cudaGetDeviceCount(&nDevices), "cudaGetDeviceCount");
    if (nDevices == 0) throw std::runtime_error("error: no CUDA devices available");
    if (nDevices > 64) nDevices = 64;

    for (int i=0;i<nDevices;i++)
    {
        try {
            check_cuda(cudaSetDevice(i), "gpu_init_set_device");
            cudaDeviceProp prop;
            check_cuda(cudaGetDeviceProperties(&prop,i), "gpu_init_device_properties");
            check_cublas(cublasCreate(&(hcublas[i])),"cublasCreate");
            check_cublas(cublasLtCreate(&(hcublaslt[i])),"cublasLtCreate");
        } catch (...) {
            for (int j = 0; j <= i; ++j) {
                if (hcublaslt[j]) { cublasLtDestroy(hcublaslt[j]); hcublaslt[j] = nullptr; }
                if (hcublas[j]) { cublasDestroy(hcublas[j]); hcublas[j] = nullptr; }
            }
            throw;
        }
        //fprintf(stderr,"CuBLAS running on GPU device %s\n",prop.name);
    }
}

/////////////////////////////////////////////////////////////////////////////////////////////////
/////////////////////////////////////////////////////////////////////////////////////////////////
/////////////////////////////////////////////////////////////////////////////////////////////////

/////////////////////////////////////////////////////////////////////////////////////////////////
/////////////////////////////////////////////////////////////////////////////////////////////////
/////////////////////////////////////////////////////////////////////////////////////////////////

float* gpu_create_tensor(int dev,size_t size)
{
    static std::once_flag init_flag;
    std::call_once(init_flag, gpu_init);
    if (dev < 0 || dev >= 64)
    {
        std::string text = "error: invalid CUDA device " + std::to_string(dev) + " in gpu_create_tensor";
        throw std::invalid_argument(text);
    }
    float* devicePointer = nullptr;
    check_cuda(cudaSetDevice(dev), "gpu_create_tensor_set_device");
    check_cuda(cudaMalloc(reinterpret_cast<void**>(&devicePointer), size*sizeof(float)),"create_tensor");
    return devicePointer;
}

// Never throws: called from noexcept destructors and move assignment.
void gpu_delete_tensor(int dev, float* p) noexcept
{
    if (p == nullptr) return;
    if (dev < 0 || dev >= 64) {
        fprintf(stderr, "[cuTensor][gpu_delete_tensor] invalid CUDA device %d\n", dev);
        return;
    }
    cudaError_t err = cudaSetDevice(dev);
    if (err != cudaSuccess) {
        fprintf(stderr, "[cuTensor][gpu_delete_tensor] cudaSetDevice(%d) failed: %s\n", dev, cudaGetErrorString(err));
        return;
    }
    err = cudaFree(p);
    if (err != cudaSuccess) {
        fprintf(stderr, "[cuTensor][gpu_delete_tensor] cudaFree failed: %s\n", cudaGetErrorString(err));
    }
}

/////////////////////////////////////////////////////////////////////////////////////////////////
/////////////////////////////////////////////////////////////////////////////////////////////////
/////////////////////////////////////////////////////////////////////////////////////////////////
void gpu_copy_from(int device, size_t size, float *ptr, float *cpu_ptr)
{
    // Empty tensors own no buffer: never call cudaMemcpy with null pointers.
    if (size == 0) return;
    set_device_or_throw(device, "gpu_copy_from_set_device");
    check_cuda(cudaMemcpy(cpu_ptr,ptr,size*sizeof(float),cudaMemcpyDeviceToHost),"gpu_copy");
}

void gpu_copy_to(int device, size_t size, float *cpu_ptr, float *ptr)
{
    if (size == 0) return;
    set_device_or_throw(device, "gpu_copy_to_set_device");
    //copy to device
    check_cuda(cudaMemcpy(ptr,cpu_ptr,size*sizeof(float),cudaMemcpyHostToDevice),"gpu_copy");
}

void gpu_copy_device(int device, size_t size, float *src, float *dst)
{
    if (size == 0) return;
    set_device_or_throw(device, "gpu_copy_device_set_device");
    check_cuda(cudaMemcpy(dst, src, size * sizeof(float), cudaMemcpyDeviceToDevice), "gpu_copy_device");
}

/////////////////////////////////////////////////////////////////////////////////////////////////

__global__ void fill_(float* a, float v, size_t size){
    size_t thread_id_x = static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;

    if (thread_id_x < size){
        a[thread_id_x]=v;
    }
}
void gpu_fill(int device, size_t size, float *ptr, float v) {
    set_device_or_throw(device, "gpu_fill_set_device");

    LaunchDims dims = compute_launch_dims(size);

    fill_<<<dims.grid,dims.block>>>(ptr,v,size);
    check_cuda(cudaDeviceSynchronize(),"gpu_fill");
}

/////////////////////////////////////////////////////////////////////////////////////////////////

__global__ void fill_void_(float* a, size_t size){
    size_t thread_id_x = static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;

    if (thread_id_x < size){
        a[thread_id_x]=thread_id_x;
    }
}
void gpu_fill_void(int device, size_t size, float *ptr) {
    set_device_or_throw(device, "gpu_fill_void_set_device");

    LaunchDims dims = compute_launch_dims(size);

    fill_void_<<<dims.grid,dims.block>>>(ptr,size);
    check_cuda(cudaDeviceSynchronize(),"gpu_fill_void");
}


/////////////////////////////////////////////////////////////////////////////////////////////////
/////////////////////////////////////////////////////////////////////////////////////////////////
/////////////////////////////////////////////////////////////////////////////////////////////////
__global__ void fill_strides_(float* a, float *b, int dim, size_t *strides,size_t *nstrides,int *inv,size_t size){
    size_t thread_id_x = static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;

    if (thread_id_x < size){
        size_t offset = 0;
        size_t pos=static_cast<size_t>(thread_id_x);
        for (int i=0;i<dim-1;i++){
            // Old axis i corresponds to new axis inv[i] (inv[perm[i]] = i).
            offset += (pos/strides[i])*nstrides[inv[i]];
            pos=pos%strides[i];
        }
        offset+=pos*nstrides[inv[dim-1]];
    
        b[offset]=a[thread_id_x];
    }
}
void gpu_permute_(int device, size_t size, int dim, size_t *strides, size_t *nstrides,int *perm, float *ptr)
{
    if (size == 0 || dim <= 0) return;
    set_device_or_throw(device, "gpu_permute_set_device");
    LaunchDims dims = compute_launch_dims(size);
    // Host defines nshape[i] = shape[perm[i]] (numpy/torch convention), so new
    // axis j contains old axis i with j == inv[i]. Passing the inverse
    // permutation to the kernel keeps cyclic permutations (e.g. [2,0,1]) correct.
    std::vector<int> inv(static_cast<size_t>(dim), 0);
    for (int i = 0; i < dim; ++i) inv[static_cast<size_t>(perm[i])] = i;
    struct Buffer {
        void *ptr = nullptr;
        ~Buffer() { if (ptr) cudaFree(ptr); }
    } output, old_strides, new_strides, permutation;
    check_cuda(cudaMalloc(&output.ptr, size * sizeof(float)), "gpu_contiguous");
    check_cuda(cudaMalloc(&old_strides.ptr, dim * sizeof(size_t)), "gpu_contiguous");
    check_cuda(cudaMalloc(&new_strides.ptr, dim * sizeof(size_t)), "gpu_contiguous");
    check_cuda(cudaMalloc(&permutation.ptr, dim * sizeof(int)), "gpu_contiguous");
    check_cuda(cudaMemcpy(old_strides.ptr, strides, dim * sizeof(size_t), cudaMemcpyHostToDevice), "gpu_contiguous");
    check_cuda(cudaMemcpy(new_strides.ptr, nstrides, dim * sizeof(size_t), cudaMemcpyHostToDevice), "gpu_contiguous");
    check_cuda(cudaMemcpy(permutation.ptr, inv.data(), dim * sizeof(int), cudaMemcpyHostToDevice), "gpu_contiguous");
    fill_strides_<<<dims.grid,dims.block>>>(ptr, static_cast<float *>(output.ptr), dim,
        static_cast<size_t *>(old_strides.ptr), static_cast<size_t *>(new_strides.ptr),
        static_cast<int *>(permutation.ptr), size);
    check_cuda(cudaDeviceSynchronize(), "gpu_contiguous");
    check_cuda(cudaMemcpy(ptr, output.ptr, size * sizeof(float), cudaMemcpyDeviceToDevice), "gpu_contiguous");
}
