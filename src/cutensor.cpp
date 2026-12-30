#include <iostream>
#include <iomanip>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <vector>
#include <limits>
#include <type_traits>
#include "cutensor.h"

using namespace std;

// Compile-time ownership contract: cuTensor must be non-copyable and movable.
static_assert(!std::is_copy_constructible<cuTensor>::value, "cuTensor must not be copy constructible");
static_assert(!std::is_copy_assignable<cuTensor>::value, "cuTensor must not be copy assignable");
static_assert(std::is_move_constructible<cuTensor>::value, "cuTensor must be move constructible");
static_assert(std::is_move_assignable<cuTensor>::value, "cuTensor must be move assignable");

// User-input validation errors: std::invalid_argument maps to ValueError in
// Python. CUDA/cuBLAS failures throw std::runtime_error (RuntimeError).
void msg(const char *s)
{
    throw std::invalid_argument(s);
}

////////////////////////////////////////
// Constructor and Destructor
////////////////////////////////////////
cuTensor::cuTensor()
{
    ndim = 0;
    size = 0;
    shape = {};
    ptr = nullptr;
    name = "";
    device = 0;
}
cuTensor::cuTensor(const tshape &s, const int dev, const string n)
{
    ndim = static_cast<unsigned int>(s.size());
    shape = s;
    device = dev;
    name = n;

    size = cutensor_detail::checked_shape_size(shape);
    strides = cutensor_detail::contiguous_strides(shape);

    ptr = gpu_create_tensor(device, size);
}

cuTensor::cuTensor(const tshape &shape):cuTensor(shape,0,""){}
cuTensor::cuTensor(const tshape &shape, const string n):cuTensor(shape,0,n){}
cuTensor::cuTensor(const tshape &shape, const int dev):cuTensor(shape,dev, ""){}
cuTensor::cuTensor(const tshape &shape, float *cpu_ptr, const int dev, const string n):cuTensor(shape,dev,n)
{
  gpu_copy_to(device,size,cpu_ptr,ptr);
}

cuTensor::~cuTensor() noexcept
{
    if (ptr != nullptr) {
        gpu_delete_tensor(device, ptr);
    }
}

cuTensor::cuTensor(cuTensor&& other) noexcept
    : ndim(other.ndim),
      size(other.size),
      shape(std::move(other.shape)),
      device(other.device),
      ptr(other.ptr),
      strides(std::move(other.strides)),
      name(std::move(other.name))
{
    // Transfer ownership: the source no longer owns (or points to) the buffer.
    other.ndim = 0;
    other.size = 0;
    other.device = 0;
    other.ptr = nullptr;
    other.shape.clear();
    other.strides.clear();
    other.name.clear();
}

cuTensor& cuTensor::operator=(cuTensor&& other) noexcept
{
    if (this != &other) {
        if (ptr != nullptr) {
            gpu_delete_tensor(device, ptr);
        }
        ndim = other.ndim;
        size = other.size;
        shape = std::move(other.shape);
        device = other.device;
        ptr = other.ptr;
        strides = std::move(other.strides);
        name = std::move(other.name);
        other.ndim = 0;
        other.size = 0;
        other.device = 0;
        other.ptr = nullptr;
        other.shape.clear();
        other.strides.clear();
        other.name.clear();
    }
    return *this;
}

////////////////////////////////////////
// Methods
////////////////////////////////////////
int cuTensor::get_ndim() const
{
    return static_cast<int>(ndim);
}

cuTensor *cuTensor::clone() const
{
    if (size == 0) msg("error: cannot clone an empty tensor\n");
    std::unique_ptr<cuTensor> B(new cuTensor(shape, device));
    B->name = name;
    gpu_copy_device(device, size, ptr, B->ptr);
    return B.release();
}

void cuTensor::fill(float value)
{
    gpu_fill(device, size, ptr, value);
}
void cuTensor::fill()
{
    gpu_fill_void(device, size, ptr);
}

void cuTensor::print()
{
    cout << tostr();
}
void cuTensor::info()
{
    cout << "---- Tensor content ----\n";
    vector<float> ptr2(size);
    gpu_copy_from(device, size, ptr, ptr2.data());
    std::ostringstream out;
    out << name << " : ";
    for (size_t i = 0; i < size; i++)
    {
        out << fixed << setprecision(4) << ptr2[i] << " ";
    }
    out << endl << "------------------------\n";
    cout << out.str();
}

string shape_to_string(const tshape &shape)
{
    string str = "";
    for (int i = 0; i < shape.size(); i++)
    {
        str += to_string(shape[i]) + " ";
    }
    return str;
}

string cuTensor::tostr() const
{
    string str = ""; 
    str = str + "------------------------\n";
    str = str + "Tensor name: " + name + "\n";
    str = str + "Tensor in device: GPU " + to_string(device) + "\n";
    str = str + "Tensor shape: " + shape_to_string(shape) + "\n";
    str = str + "Tensor size: " + to_string(size) + "\n";
    str = str + "------------------------\n";
    return str;
}


const tshape& cuTensor::getShape() const 
{
    return shape;
}
const tstrides& cuTensor::getStride() const 
{
    return strides;
}
int cuTensor::getDim() const
{
    return static_cast<int>(ndim);
}
int cuTensor::getDevice() const
{
    return device;
}
size_t cuTensor::getSize() const 
{
    return size;
}
const string& cuTensor::getName() const
{
    return name;
}
void cuTensor::setName(const string &n)
{
    name = n;
}
float* cuTensor::getPtr() const
{
    return ptr;
}
