# cuTensor

Provides a Python interface to float32 tensors stored on a CUDA GPU, with a
C++/CUDA core and pybind11 bindings. Personal project to learn how to manage
tensors and expose a C++/CUDA library to Python.

## Supported platforms

- **Linux** with an NVIDIA GPU and a CUDA toolkit (`nvcc`, cuBLAS, cuBLASLt).
  CUDA builds are only supported on Linux (no macOS/Windows support).
- Python >= 3.8 with `numpy`.
- Build tools: CMake >= 3.18, a C++17 compiler, `pybind11`
  (`pybind11-dev`), `setuptools >= 64` and `wheel`.

## Install

```console
sudo apt update
sudo apt install g++ gcc-12 g++-12
sudo apt install cmake
sudo apt install nvidia-cuda-toolkit
sudo apt install pybind11-dev

git clone https://github.com/RParedesPalacios/cuTensor.git

cd cuTensor

# Optional: force CUDA host compiler (recommended on Linux ARM64)
export CUDAHOSTCXX=/usr/bin/g++-12

python setup.py build_ext --inplace
pip install .
```

`pip install .` builds a wheel using `pyproject.toml` (PEP 517). The CMake
build receives the extension file name expected by setuptools (for example
`cuTensor.cpython-312-x86_64-linux-gnu.so`), so both the installed wheel and
`build_ext --inplace` produce an importable `cuTensor` module. Project
metadata (name, dependencies, Python requirement, license) lives in
`pyproject.toml`; the version is read from `include/version.h` by `setup.py`.

### Linux ARM64 notes

If `python setup.py build_ext --inplace` fails on ARM64 with errors in
`/usr/include/aarch64-linux-gnu/bits/math-vector.h`, install `g++-12` and set
`CUDAHOSTCXX=/usr/bin/g++-12` before building.

This repository also includes an ARM64 nvcc compatibility shim
(`compat/nvcc/include/bits/math-vector.h`). It is added automatically to
`CMAKE_CUDA_FLAGS` by `setup.py` and by `CMakeLists.txt` when building on
Linux ARM64.

On Linux ARM64, CMake picks the CUDA architectures automatically:

- CMake >= 3.24: `CMAKE_CUDA_ARCHITECTURES=native` (avoids old architecture
  probes like `sm_52` that fail on CUDA 13).
- CMake 3.23: `CMAKE_CUDA_ARCHITECTURES=all-major`.
- Older CMake: left unset (CMake default probe).

`native` requires CMake >= 3.24, which is why the minimum CMake version in
`CMakeLists.txt` stays at 3.18 (other platforms do not need `native`) while
`setup.py` and `CMakeLists.txt` both detect the CMake version before using it.
Note that a direct `cmake` invocation with
`-DCMAKE_CUDA_ARCHITECTURES=native` manually still needs CMake >= 3.24.
You can always override the architectures from the environment:

```console
export CMAKE_CUDA_ARCHITECTURES=100
```

If you have multiple CUDA toolchains installed, pin the compiler explicitly:

```console
export CUDACXX=/usr/local/cuda/bin/nvcc
```

### Direct CMake build (optional)

`CMakeLists.txt` applies the same ARM64 defaults as `setup.py` (host compiler
`CUDAHOSTCXX` or `g++-12`/`g++-11`, the `compat/nvcc/include` shim, and CUDA
architectures), so a direct build behaves like the `setup.py` one:

```console
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

This produces `build/cuTensor.so` (plain name). `setup.py` passes
`-DCUTENSOR_OUTPUT_NAME=<setuptools extension name>` so wheels contain the
full extension file name.

## Basic API

```python
import numpy as np
from cuTensor import cuTensor as T

a = T([2, 3], name="a")        # allocate on GPU 0
a.fill(1.0)                    # fill with a value (fill() -> arange-like)
b = T.from_numpy(np.arange(6, dtype=np.float32).reshape(2, 3), name="b")

print(a.shape, a.stride, a.size, a.dim, a.device, a.name)
print(len(b))                  # 2 == b.shape[0] (NumPy semantics)

c = b + a                      # elementwise sum (NumPy-style broadcasting)
c = b * 2 - 1                  # scalar operators, elementwise product/division
c = b ** 2                     # power
d = b.permute([1, 0])          # new tensor; transpose() and ~ also work on 2D
e = T.mm(b, ~b)                # matrix multiplication (see semantics below)

arr = c.to_numpy()             # host copy as float32 ndarray
d.reshape([-1])                # in-place reshape, -1 is inferred
d.squeeze()                    # in-place
d.unsqueeze(0)                 # in-place
```

Main entry points:

- Constructors: `cuTensor()`, `cuTensor(shape, device=0, name="")`.
- Factory methods: `from_numpy(array, device=0, name="")`,
  `from_file(filename, device=0, name="")`.
- Operations: `+`, `-`, `*`, `/`, `**`, unary `-`, `@`, `mm`, `mm_out`,
  `elementwise_product` (via `*`). The `inv` and `pow` factory methods are
  not exposed as Python methods; they are only reachable through `/`
  (division by a tensor inverts that operand, and `scalar / tensor` inverts
  the tensor) and `**` (power).
- Transformations: `reshape`, `squeeze`, `unsqueeze`, `permute`, `transpose`,
  `~`, `clone`.
- Host interop: `to_numpy`, `apply`, `print`, `print_array` (`info`), `str()`,
  `setName`, properties `shape`, `stride`, `size`, `dim`, `device`, `name`.
- `cuTensor.hw_info()` prints the visible CUDA devices; `cuTensor.__version__`
  holds the library version.

## Copies vs views, and asynchronous behaviour

- `to_numpy()` copies the device buffer into a **new** host `numpy.ndarray`.
- `from_numpy()` and `from_file()` copy host data into a **new** device buffer.
  The tensor owns its buffer and frees it in its destructor; there are no
  zero-copy views between NumPy arrays and GPU tensors.
- `clone()`, `permute()`/`transpose()`/`~`, arithmetic operators, `mm` and
  `apply` returning an array return **new** tensors (except `apply` with a
  function returning `None`, which mutates the tensor in place).
- `reshape()`, `squeeze()`, `unsqueeze()`, `fill()` and `apply()` mutate in
  place; `reshape`/`squeeze`/`unsqueeze` only change metadata.
- Operations are **synchronous**: every kernel launch ends with
  `cudaDeviceSynchronize()` and copies use blocking `cudaMemcpy`, so there is
  no overlap or asynchronous execution exposed to Python. No CUDA streams are
  used.

## `mm` / `@` semantics

`mm(a, b)` (and `a @ b`, `mm_out(a, b, out)`) is **not** NumPy-style batched
matmul broadcasting. It contracts a trailing block of `a` with a leading block
of `b`:

1. Finds a trailing block of `a` whose element count equals a leading block
   of `b` (`match`). Trailing blocks of `a` are tried from shortest to
   longest (starting at the last axis); for each one, leading prefixes of
   `b` are tried from shortest to longest (always leaving at least one
   trailing axis in `b`). In ambiguous cases (e.g. dimensions of `1` or
   repeated products), the shortest trailing block of `a` and the shortest
   leading prefix of `b` win.
2. Flattens the remaining leading dimensions of `a` into rows (`m`) and the
   remaining trailing dimensions of `b` into columns (`k`).
3. Computes the `(m, match) @ (match, k)` product and returns a tensor with
   shape `a_leading_shape + b_trailing_shape`.

Both operands need at least 2 dimensions. Leading dimensions of `a` are
flattened into the rows, not broadcast, so this differs from
`numpy.matmul`/`@` for batched tensors.

```python
# 2D: standard matrix multiplication
T.mm(T.from_numpy(A3x4), T.from_numpy(B4x5)).shape   # (3, 5)

# 3D x 2D: leading dims of a become rows -> equivalent to a.reshape(-1, 4) @ b
T.mm(T.from_numpy(A2x3x4), T.from_numpy(B4x5)).shape # (2, 3, 5)

# Trailing (3, 5) of a matches leading (3, 5) of b: equivalent to
# a.reshape(20, 15) @ b.reshape(15, 28), result reshaped to (2, 10, 4, 7).
# This is NOT what numpy.matmul does for those shapes (NumPy rejects them).
T.mm(T.from_numpy(A2x10x3x5), T.from_numpy(B3x5x4x7)).shape  # (2, 10, 4, 7)

# Ambiguous match: the shortest trailing block of a (6) and the shortest
# leading prefix of b (6) win -> a_leading (2, 4) + b_trailing (4, 5).
T.mm(T.from_numpy(A2x4x6), T.from_numpy(B6x4x5)).shape        # (2, 4, 4, 5)
```

`mm` and `mm_out` accept transposed operands via `~` (2D only). `mm_out`
requires `out.shape` to match the expected result and rejects aliasing between
`out` and the inputs.

## `apply` semantics

`tensor.apply(func, *args, **kwargs)` copies the tensor data to a temporary
host `numpy.float32` array, calls `func(array, *args, **kwargs)` and copies the
result back:

- If `func` returns `None`, the (possibly mutated in place) temporary array is
  copied back into the tensor.
- If `func` returns an array-like value, that returned value becomes the new
  tensor content. It must have the same shape as the tensor and is converted
  to a contiguous `float32` array; otherwise `ValueError` is raised and the
  tensor is left unchanged.

## `from_file` semantics

`cuTensor.from_file(filename, device=0, name="")` loads a single `.npy` file
with `numpy.load(..., allow_pickle=False)`:

- The file must contain a single `numpy.ndarray` (`.npz` archives are
  rejected).
- The dtype must be real numeric (float16/float32/float64, integers or bool);
  it is converted to a contiguous `float32` array. Object/pickled arrays and
  string/complex dtypes are rejected.
- Read/validation errors raise `ValueError` with a clear message; CUDA
  allocation failures raise `RuntimeError`.

## Error semantics

- `ValueError` (`std::invalid_argument` in C++): invalid user input, such as
  non-positive shapes, shape overflows, incompatible broadcasting shapes,
  mismatched shapes for elementwise operations, invalid reshape/permute
  arguments, operations on empty tensors, shape mismatches in `apply`/`mm_out`,
  aliasing in `mm_out`, invalid CUDA device index, unsupported dtypes
  (object/complex/string) or out-of-range dimensions in `from_numpy`, and
  unsupported files or dtypes in `from_file`.
- `RuntimeError` (`std::runtime_error` in C++): CUDA/cuBLAS runtime failures,
  such as no CUDA device available, `cudaSetDevice`/`cudaMalloc`/`cudaMemcpy`/
  kernel errors, cuBLAS/cuBLASLt failures (including out-of-memory).

## Testing

```console
python -m pytest tests/ -v
```

Tests that need a CUDA device are marked with `@pytest.mark.gpu` (tests using
the `ct` fixture are marked automatically) and are skipped when no GPU is
available. CPU-only tests (shape/strides/broadcasting/reshape/permute
validation and `from_file` error paths) use the `ct_module` fixture and run
without CUDA:

```console
python -m pytest tests/ -v -m "not gpu"
```

Development dependencies are listed in `requirements-dev.txt`.

## Benchmark

See [benchmark/](benchmark/) for the PyTorch CUDA vs cuTensor matmul
benchmark.

## See [examples](examples/)

## Troubleshooting

- ARM64 `bits/math-vector.h` errors: install `g++-12`, set
  `CUDAHOSTCXX=/usr/bin/g++-12` (the `compat/nvcc/include` shim is applied
  automatically for CUDA compilation on Linux ARM64).
- CUDA 13 old architecture probes (`sm_52`): set
  `CMAKE_CUDA_ARCHITECTURES=native` on CMake >= 3.24 or `all-major` on CMake
  3.23 (done automatically on Linux ARM64).
- Multiple CUDA toolchains: pin `CUDACXX=/usr/local/cuda/bin/nvcc`.

## License

MIT, see [LICENSE](LICENSE).
