#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/numpy.h>

#include "cutensor.h"

namespace py = pybind11;
using std::string;

#include "version.h"

static std::vector<py::ssize_t> to_py_shape(const tshape &shape) {
    std::vector<py::ssize_t> py_shape;
    py_shape.reserve(shape.size());
    for (int dim : shape) {
        py_shape.push_back(static_cast<py::ssize_t>(dim));
    }
    return py_shape;
}

// Python binding helpers live in this file so that include/cutensor.h stays a
// pure C++ header without pybind11 dependencies.

// Apply a Python function to the tensor contents on the host.
// - If `func` returns None, the array it mutated in place is copied back.
// - If `func` returns an array-like object, that result becomes the new tensor
//   content (it is converted to a contiguous float32 array and its shape must
//   match the tensor shape).
static void apply_impl(cuTensor &self, py::function func, py::args args, py::kwargs kwargs) {
    if (self.getSize() == 0) throw std::invalid_argument("error: cannot apply a function to an empty tensor\n");
    py::array_t<float> data_array(to_py_shape(self.getShape()));
    gpu_copy_from(self.getDevice(), self.getSize(), self.getPtr(), static_cast<float *>(data_array.mutable_data()));

    py::object result = func(data_array, *args, **kwargs);
    if (result.is_none()) {
        // In-place path: the function mutated `data_array` in place.
        gpu_copy_to(self.getDevice(), self.getSize(), static_cast<float *>(data_array.mutable_data()), self.getPtr());
        return;
    }

    if (!py::isinstance<py::array>(result) && !py::hasattr(result, "__array__")) {
        throw std::invalid_argument("error: apply function must return None or a numpy-compatible array\n");
    }
    auto returned = py::array_t<float, py::array::c_style | py::array::forcecast>::ensure(result);
    if (!returned) {
        throw std::invalid_argument("error: apply function must return None or a numpy-compatible array\n");
    }
    const auto &shape = self.getShape();
    if (returned.ndim() != static_cast<py::ssize_t>(shape.size())) {
        throw std::invalid_argument("error: shape mismatch. apply function must return an array with the tensor shape\n");
    }
    for (size_t i = 0; i < shape.size(); ++i) {
        if (returned.shape()[i] != static_cast<py::ssize_t>(shape[i])) {
            throw std::invalid_argument("error: shape mismatch. apply function must return an array with the tensor shape\n");
        }
    }
    gpu_copy_to(self.getDevice(), self.getSize(), static_cast<float *>(returned.mutable_data()), self.getPtr());
}

static py::array_t<float> to_numpy_impl(cuTensor &self) {
    if (self.getSize() == 0) throw std::invalid_argument("error: cannot convert an empty tensor to numpy\n");
    py::array_t<float> data_array(to_py_shape(self.getShape()));
    gpu_copy_from(self.getDevice(), self.getSize(), self.getPtr(), static_cast<float *>(data_array.mutable_data()));
    return data_array;
}

// create tensor from numpy array
static cuTensor* from_numpy(const py::array& arr, const int device=0, const string name="") {
    std::string kind = py::str(arr.dtype().attr("kind")).cast<std::string>();
    if (kind != "f" && kind != "i" && kind != "u" && kind != "b") {
        throw std::invalid_argument("error: unsupported dtype: expected a real numeric array convertible to float32\n");
    }
    py::buffer_info buf = arr.request();
    if (buf.ndim < 0 || buf.ndim > std::numeric_limits<int>::max()) {
        throw std::invalid_argument("error: array has too many dimensions\n");
    }
    std::vector<int> shape;
    for (auto dim : buf.shape) {
        if (dim < 0 || dim > static_cast<py::ssize_t>(std::numeric_limits<int>::max())) {
            throw std::invalid_argument("error: array dimension exceeds int limits\n");
        }
        shape.push_back(static_cast<int>(dim));
    }
    auto arr32 = py::array_t<float, py::array::c_style | py::array::forcecast>::ensure(arr);
    if (!arr32) {
        throw std::invalid_argument("error: could not convert array to a contiguous float32 array\n");
    }
    py::buffer_info buf32 = arr32.request();
    float *ptr = static_cast<float *>(buf32.ptr);
    return new cuTensor(shape, ptr, device, name);
}

// create a tensor from a numpy array loaded from a file
// The file must contain a single .npy ndarray of a real numeric dtype
// (float16/float32/float64, integers or bool); it is converted to a contiguous
// float32 array. Pickled/object arrays and .npz archives are rejected.
static cuTensor* from_file(const string filename, const int device=0, const string name="") {
    py::module_ np = py::module_::import("numpy");
    py::object loaded;
    try {
        py::object np_load = np.attr("load");
        py::tuple load_args = py::make_tuple(py::str(filename));
        py::dict load_kwargs;
        load_kwargs["allow_pickle"] = py::bool_(false);
        loaded = py::reinterpret_steal<py::object>(
            PyObject_Call(np_load.ptr(), load_args.ptr(), load_kwargs.ptr()));
        if (!loaded) throw py::error_already_set();
    } catch (py::error_already_set &err) {
        throw std::invalid_argument("error: failed to load numpy file '" + filename + "': " + std::string(err.what()));
    }
    if (!py::isinstance<py::array>(loaded)) {
        throw std::invalid_argument("error: file '" + filename + "' does not contain a single numpy ndarray (npz archives are not supported)\n");
    }
    py::array arr = py::reinterpret_borrow<py::array>(loaded);
    std::string kind = py::str(arr.dtype().attr("kind")).cast<std::string>();
    if (kind != "f" && kind != "i" && kind != "u" && kind != "b") {
        throw std::invalid_argument("error: unsupported dtype in '" + filename + "': expected a real numeric array convertible to float32\n");
    }
    auto arr32 = py::array_t<float, py::array::c_style | py::array::forcecast>::ensure(arr);
    if (!arr32) {
        throw std::invalid_argument("error: could not convert '" + filename + "' to a contiguous float32 array\n");
    }
    return from_numpy(arr32, device, name);
}

PYBIND11_MODULE(cuTensor, m) {  
    m.def("hw_info", &hw_info);
    m.attr("__version__") = CUTENSOR_VERSION;

    // CPU-only validation helpers (used by the test-suite and by the core
    // library); they throw ValueError on invalid input and never touch CUDA.
    m.def("_validate_shape", [](const tshape &shape) {
        return cutensor_detail::checked_shape_size(shape);
    }, py::arg("shape"));
    m.def("_contiguous_strides", [](const tshape &shape) {
        return cutensor_detail::contiguous_strides(shape);
    }, py::arg("shape"));
    m.def("_broadcast_shapes", [](const tshape &a, const tshape &b) {
        return cutensor_detail::broadcast_shape(a, b);
    }, py::arg("a"), py::arg("b"));
    m.def("_infer_reshape_shape", [](const tshape &old_shape, const tshape &new_shape) {
        size_t old_size = cutensor_detail::checked_shape_size(old_shape);
        return cutensor_detail::infer_reshape_shape(old_size, new_shape);
    }, py::arg("old_shape"), py::arg("new_shape"));
    m.def("_validate_permutation", [](const tshape &shape, const tshape &perm) {
        cutensor_detail::validate_permutation(shape, perm);
    }, py::arg("shape"), py::arg("perm"));
    
    py::class_<cuTensor>(m, "cuTensor")
        .def(py::init<>())
        
        // Constructor with shape, device, and name arguments
        .def(py::init<const tshape&, int, string>(),
            py::arg("shape"), py::arg("device") = 0, py::arg("name") = std::string())
                
        .def("fill", (void (cuTensor::*)()) &cuTensor::fill)
        .def("fill", (void (cuTensor::*)(float)) &cuTensor::fill, py::arg("value"))
        .def("print_array", &cuTensor::info)
        .def("print", &cuTensor::print)
        .def("reshape", &cuTensor::reshape)
        .def("squeeze", &cuTensor::squeeze)       
        .def("unsqueeze", &cuTensor::unsqueeze)
        .def("permute", &cuTensor::permute)
        .def("apply", &apply_impl,
            "Apply a Python function to the tensor contents on the host.\n\n"
            "The tensor data is copied to a temporary numpy float32 array, the\n"
            "function is called with that array, and the result is copied back:\n"
            "- if the function returns None, the (possibly mutated) array is used;\n"
            "- if it returns an array-like value, that value becomes the new tensor\n"
            "  content (must have the tensor shape; converted to float32).")
        .def("to_numpy", &to_numpy_impl,
            "Return a copy of the tensor contents as a numpy float32 array.")

        // static
        .def_static("mm", &cuTensor::mult2D,
            py::arg("a").none(false), py::arg("b").none(false),
            "Matrix multiplication with suffix/prefix contraction.\n\n"
            "Finds a trailing block of 'a' whose element count equals a leading\n"
            "prefix of 'b' ('match'), flattens the remaining leading dimensions of\n"
            "'a' into rows (m) and the remaining trailing dimensions of 'b' into\n"
            "columns (k), computes the product and returns shape\n"
            "a_leading_shape + b_trailing_shape.\n\n"
            "Tie-break: trailing blocks of 'a' are tried from shortest to longest\n"
            "(starting at the last axis) and, for each, leading prefixes of 'b'\n"
            "from shortest to longest (always leaving at least one trailing axis\n"
            "in 'b'), so the shortest trailing block of 'a' and the shortest\n"
            "leading prefix of 'b' win.\n\n"
            "This is NOT NumPy-style batched matmul broadcasting: batch\n"
            "dimensions are flattened into rows, not broadcast.\n\n"
            "Examples:\n"
            "  a=(3,4), b=(4,5) -> (3,5)\\n"
            "  a=(2,10,3,5), b=(3,5,4,7) -> (2,10,4,7)\\n"
            "  a=(2,4,6), b=(6,4,5) -> (2,4,4,5)\\n"
            "  (trailing (3,5) of a matches leading (3,5) of b, so it is equivalent\n"
            "   to (20,15) @ (15,28) reshaped to (2,10,4,7)\n")
        .def_static("mm_out", [](cuTensor &a, cuTensor &b, cuTensor &out) {
            cuTensor::mult2D_out(&a, &b, &out);
        }, py::arg("a").none(false), py::arg("b").none(false), py::arg("out").none(false),
            "Same semantics as mm(), writing the result into 'out' (shape must match).")
        .def_static("from_numpy", from_numpy, py::arg("array"), py::arg("device")=0, py::arg("name")="",
            "Create a tensor copying data from a numpy array (converted to float32).")
        .def_static("from_file", from_file, py::arg("filename"), py::arg("device")=0, py::arg("name")="",
            "Create a tensor from a .npy file loaded with allow_pickle=False.\n\n"
            "The file must contain a single ndarray of a real numeric dtype\n"
            "(float16/float32/float64, integers or bool), which is converted to a\n"
            "contiguous float32 array. Object/pickled arrays and .npz archives are\n"
            "rejected with ValueError.")


        // Lambdas
        .def("setName", &cuTensor::setName, py::arg("name"))
        .def("clone", [](const cuTensor &self) {
            return self.clone();
        })
        .def("clone", [](cuTensor& self, const std::string& n) {
            cuTensor *t=self.clone();
            t->setName(n);
            return t;
        })
        .def("transpose",[](cuTensor &self) {
            if (self.get_ndim()!=2){
                throw py::value_error("transpose only for 2D Tensor, use permute instead");
            }
            return self.permute({1,0});
        })
        
        // Properties
        .def_property_readonly("dim", &cuTensor::getDim)
        .def_property_readonly("device", &cuTensor::getDevice)
        .def_property_readonly("shape", &cuTensor::getShape)
        .def_property_readonly("stride", &cuTensor::getStride)
        .def_property_readonly("size", &cuTensor::getSize)
        .def_property_readonly("name", &cuTensor::getName)

        // operator overloading
        .def("__str__", &cuTensor::tostr)
        .def("__len__", [](const cuTensor &self) -> py::ssize_t {
            // NumPy semantics: len(t) == shape[0]; scalars (0-d) have no len().
            if (self.getDim() == 0) {
                throw py::type_error("len() of unsized object");
            }
            return static_cast<py::ssize_t>(self.getShape()[0]);
        })
        .def("__invert__",[](cuTensor &self) {
            if (self.get_ndim()!=2){
                throw py::value_error("~ (transpose) only for 2D Tensor, use permute instead");
            }
            return self.permute({1,0});
        })
        .def("__add__", [](cuTensor& t1, cuTensor& t2) {
            cuTensor *t = cuTensor::sum(&t1, &t2);
            return t;
        })
        .def("__sub__", [](cuTensor& t1, cuTensor& t2) {
            std::unique_ptr<cuTensor> neg(cuTensor::mult(&t2, -1));
            cuTensor *out = cuTensor::sum(&t1, neg.get());
            return out;
        })
        .def("__add__", [](cuTensor& t1, float s) {
            cuTensor *t = cuTensor::sumf(&t1, s);
            return t;
        })
        .def("__radd__", [](cuTensor& t1, float s) {
            cuTensor *t = cuTensor::sumf(&t1, s);
            return t;
        })
        .def("__sub__", [](cuTensor& t1, float s) {
            cuTensor *t = cuTensor::sumf(&t1, -s);
            return t;
        })
        .def("__rsub__", [](cuTensor& t1, float s) {
            std::unique_ptr<cuTensor> t(cuTensor::mult(&t1, -1));
            cuTensor *t2 = cuTensor::sumf(t.get(), s);
            return t2;
        })
        .def("__neg__", [](cuTensor& t1) {
            cuTensor *t = cuTensor::mult(&t1, -1);
            return t;
        })
        .def("__mul__", [](cuTensor& t1, float s) {
            cuTensor *t = cuTensor::mult(&t1, s);
            return t;
        })
        .def("__rmul__", [](cuTensor& t1, float s) {
            cuTensor *t = cuTensor::mult(&t1, s);
            return t;
        })
        .def("__mul__", [](cuTensor& t1, cuTensor& t2) {
            cuTensor *t = cuTensor::elementwise_product(&t1, &t2);
            return t;
        })
        .def("__matmul__", [](cuTensor& t1, cuTensor& t2) {
            cuTensor *t = cuTensor::mult2D(&t1, &t2);
            return t;
        })
        .def("__truediv__", [](cuTensor& t1, float s) {
            cuTensor *t = cuTensor::mult(&t1, 1.0/s);
            return t;
        }) 
        .def("__truediv__", [](cuTensor& t1, cuTensor& t2) {
            if (t1.getShape() != t2.getShape()) {
                throw std::invalid_argument("error: shape mismatch for elementwise division\n");
            }
            std::unique_ptr<cuTensor> aux(t2.inv());
            cuTensor *t = cuTensor::elementwise_product(&t1, aux.get());
            return t;
        })
        .def("__rtruediv__", [](cuTensor& t1, float s) {
            std::unique_ptr<cuTensor> t(t1.inv());
            cuTensor *t2 = cuTensor::mult(t.get(), s);
            return t2;
        })
        .def("__pow__", [](cuTensor& t1, float s) {
            cuTensor *t =t1.pow(s);
            return t;
        });

}
