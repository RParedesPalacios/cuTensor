cmake_minimum_required(VERSION 3.18)
project(cuTensor LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Direct cmake builds mirror the defaults applied by setup.py.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64)$")
  # CUDA host compiler: explicit user choice first, then g++-12/g++-11.
  if(NOT CMAKE_CUDA_HOST_COMPILER AND DEFINED ENV{CUDAHOSTCXX})
    set(CMAKE_CUDA_HOST_COMPILER "$ENV{CUDAHOSTCXX}")
  endif()
  if(NOT CMAKE_CUDA_HOST_COMPILER)
    find_program(CUTENSOR_GXX_12 NAMES g++-12)
    find_program(CUTENSOR_GXX_11 NAMES g++-11)
    if(CUTENSOR_GXX_12)
      set(CMAKE_CUDA_HOST_COMPILER "${CUTENSOR_GXX_12}")
    elseif(CUTENSOR_GXX_11)
      set(CMAKE_CUDA_HOST_COMPILER "${CUTENSOR_GXX_11}")
    endif()
  endif()

  # ARM64 nvcc compatibility shim for glibc's bits/math-vector.h.
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/compat/nvcc/include" AND NOT CMAKE_CUDA_FLAGS MATCHES "compat/nvcc/include")
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -I${CMAKE_CURRENT_SOURCE_DIR}/compat/nvcc/include")
  endif()

  # CMAKE_CUDA_ARCHITECTURES=native requires CMake >= 3.24 and all-major
  # requires CMake >= 3.23. This mirrors _resolve_cuda_architectures() in
  # setup.py; CMakeLists.txt keeps the 3.18 minimum for non-ARM64 builds.
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.24)
      set(CMAKE_CUDA_ARCHITECTURES native)
    elseif(CMAKE_VERSION VERSION_GREATER_EQUAL 3.23)
      set(CMAKE_CUDA_ARCHITECTURES all-major)
    endif()
  endif()
endif()

enable_language(CUDA)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Output base name. setup.py passes the full extension file name given by
# setuptools (e.g. cuTensor.cpython-312-x86_64-linux-gnu) so wheels and
# build_ext --inplace produce an importable extension module; a direct cmake
# build keeps the plain 'cuTensor.so' name.
set(CUTENSOR_OUTPUT_NAME "cuTensor" CACHE STRING "Base output name of the cuTensor extension library")

find_package(CUDAToolkit REQUIRED)
find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
find_package(pybind11 REQUIRED)

include_directories(include)
include_directories(include/gpu)

file(GLOB_RECURSE CPP_SOURCES CONFIGURE_DEPENDS "src/*.cpp")
file(GLOB_RECURSE CUDA_SOURCES CONFIGURE_DEPENDS "src/gpu/*.cu")

add_library(cuTensor SHARED ${CPP_SOURCES} ${CUDA_SOURCES})
set_target_properties(cuTensor PROPERTIES
                      PREFIX ""
                      OUTPUT_NAME "${CUTENSOR_OUTPUT_NAME}"
                      POSITION_INDEPENDENT_CODE ON
                      CUDA_SEPARABLE_COMPILATION ON)

target_link_libraries(cuTensor PRIVATE CUDA::cublas CUDA::cublasLt pybind11::pybind11)
target_compile_options(cuTensor PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra>)
