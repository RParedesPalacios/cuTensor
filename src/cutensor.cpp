#include <iostream>
#include <iomanip>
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

void msg(const char *s)
{
    throw std::runtime_error(s);
}

void print_shape(const tshape &shape)
{
    for (int i = 0; i < shape.size(); i++)
    {
        cout << shape[i] << " ";
    }
    cout << endl;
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
    ndim = s.size();
    shape = s;
    device = dev;
    name = n;

    size = 1;
    for (int i = static_cast<int>(ndim) - 1; i >= 0; i--) {
        if (shape[i] <= 0) msg("error: shape values must be positive");
        if (size > std::numeric_limits<size_t>::max() / static_cast<size_t>(shape[i])) msg("error: tensor size overflow");
        size *= static_cast<size_t>(shape[i]);
    }

    // initialize strides for contiguous layout
    strides.clear();
    if (ndim > 0) {
        strides.resize(ndim);
        strides[ndim - 1] = 1;
        for (int i = static_cast<int>(ndim) - 2; i >= 0; i--) {
            strides[i] = strides[i + 1] * shape[i + 1];
        }
    }

    if (size > std::numeric_limits<size_t>::max() / sizeof(float)) msg("error: tensor byte size overflow");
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
        try { gpu_delete_tensor(device, ptr); } catch (...) { }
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
            try { gpu_delete_tensor(device, ptr); } catch (...) { }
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
int cuTensor::get_ndim() {
    return ndim;
}

cuTensor *cuTensor::clone() const
{
    if (size == 0) msg("error: cannot clone an empty tensor\n");
    cuTensor *B = new cuTensor(shape, device);
    B->name = name;
    gpu_copy_device(device, size, ptr, B->ptr);
    return B;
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
    cout << "------------------------\n";
    cout << "Tensor name: " << name << endl;
    cout << "Tensor in device: GPU " << device << endl;    
    
    cout << "Tensor shape: ";
    for (int i = 0; i < shape.size(); i++)
    {
        cout << shape[i] << " ";
    }
    cout << endl;
    cout << "Tensor size: " << size << endl;
    cout << "------------------------\n";
}
void cuTensor::info()
{
    cout << "---- Tensor content ----\n";
    vector<float> ptr2(size);
    gpu_copy_from(device, size, ptr, ptr2.data());
    cout << name << " : ";
    for (size_t i = 0; i < size; i++)
    {
        cout << fixed << setprecision(4) << ptr2[i] << " ";
    }   
    cout << endl << "------------------------\n";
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

string cuTensor::tostr()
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
const int cuTensor::getDim() const 
{
    return ndim;
}
const int cuTensor::getDevice() const 
{
    return device;
}
size_t cuTensor::getSize() const 
{
    return size;
}
const string cuTensor::getName() const 
{
    return name;
}
