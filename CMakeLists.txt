cmake_minimum_required(VERSION 3.18)
project(cuTensor LANGUAGES CXX CUDA)

find_package(CUDAToolkit REQUIRED)
find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
find_package(pybind11 REQUIRED)

include_directories(include)
include_directories(include/gpu)

file(GLOB_RECURSE CPP_SOURCES CONFIGURE_DEPENDS "src/*.cpp")
file(GLOB_RECURSE CUDA_SOURCES CONFIGURE_DEPENDS "src/gpu/*.cu")

add_library(cuTensor SHARED ${CPP_SOURCES} ${CUDA_SOURCES})
set_target_properties(cuTensor PROPERTIES OUTPUT_NAME "cuTensor")

set_target_properties(cuTensor PROPERTIES
                      PREFIX ""
                      OUTPUT_NAME "cuTensor"
                      POSITION_INDEPENDENT_CODE ON
                      CUDA_SEPARABLE_COMPILATION ON)

target_link_libraries(cuTensor PRIVATE CUDA::cublas CUDA::cublasLt pybind11::pybind11)
