#pragma once
#include <cstddef>
#include <string>
#include <iostream>
#include <vector>
#include "gpu.h"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/numpy.h>

namespace py = pybind11;
typedef std::vector<int> tshape;
typedef std::vector<size_t> tstrides;

void msg(const char *s);

// Ownership semantics: a cuTensor owns one device buffer (ptr) and frees it in
// its destructor. Copying is disabled because a copy would duplicate ownership
// and cause a double cudaFree; moving transfers ptr and all metadata to the
// destination and leaves the source empty (ptr == nullptr, size == 0).
// Factory methods (sum, mult, mult2D, elementwise_product, clone, permute, inv,
// pow, ...) return owning raw pointers; pybind11 takes ownership of them when
// they cross into Python. A default-constructed cuTensor() is an empty tensor
// (size == 0, ptr == nullptr); operations needing data reject it with an error.
class cuTensor {
    
    private:
        unsigned int ndim;
        size_t size;
        tshape shape;
        int device;
        float *ptr = nullptr;

    // I want to add a new property to the class, the stride of the tensor
    tstrides strides;

    public:
        std::string name;

        cuTensor();
        cuTensor(const tshape &s, const int dev, const std::string n);
        cuTensor(const tshape &shape);
        cuTensor(const tshape &shape, const std::string n);
        cuTensor(const tshape &shape, const int dev);
        cuTensor(const tshape &shape, float *ptr, const int dev, const std::string n);

        ~cuTensor() noexcept;

        // Non-copyable: copying would duplicate ownership of ptr.
        cuTensor(const cuTensor&) = delete;
        cuTensor& operator=(const cuTensor&) = delete;
        // Movable: transfers ptr and metadata, source ends empty (ptr == nullptr).
        cuTensor(cuTensor&& other) noexcept;
        cuTensor& operator=(cuTensor&& other) noexcept;

    // Methods
    int get_ndim();
    cuTensor *clone() const;
    void fill();
    void fill(float value);
    void info();
    void print();
    std::string tostr();
    void reshape(const tshape &newshape);
    void squeeze();
    void unsqueeze(int axis);
    const tshape& getShape() const;
    const int getDim() const;
    const int getDevice() const;
    size_t getSize() const;
    const tstrides& getStride() const;    
    const std::string getName() const;
    void apply(py::function func, py::args args, py::kwargs kwargs);
    py::array_t<float> to_numpy();

    //OPS
    static cuTensor *sum(cuTensor *A, cuTensor *B);
    static cuTensor *sumf(cuTensor *A, float s);
    static cuTensor *mult2D(cuTensor *A, cuTensor *B);
    static void mult2D_out(cuTensor *A, cuTensor *B, cuTensor *C);
    static cuTensor *mult(cuTensor *A, float s);
    static cuTensor *elementwise_product(cuTensor *A, cuTensor *B);
    
    cuTensor *inv();
    cuTensor *pow(float s);

    void permute_(tshape perm);
    cuTensor* permute(tshape perm);
};


