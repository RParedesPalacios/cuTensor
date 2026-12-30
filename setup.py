from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext

import os
import platform
import re
import shutil
import subprocess


def _read_version():
    version_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'include', 'version.h')
    with open(version_file, encoding='utf-8') as fh:
        match = re.search(r'^#define CUTENSOR_VERSION "([^"]+)"', fh.read(), re.MULTILINE)
    if not match:
        raise RuntimeError('Could not find CUTENSOR_VERSION in include/version.h')
    return match.group(1)


def _cmake_version():
    """Return the installed CMake version as a tuple, or None if unknown."""
    try:
        out = subprocess.check_output(['cmake', '--version'], text=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    match = re.search(r'cmake version (\d+)\.(\d+)(?:\.(\d+))?', out)
    if not match:
        return None
    return tuple(int(part or 0) for part in match.groups())


class CMakeExtension(Extension):
    def __init__(self, name, sourcedir=''):
        Extension.__init__(self, name, sources=[])
        self.sourcedir = os.path.abspath(sourcedir)


class CMakeBuild(build_ext):
    def run(self):
        for ext in self.extensions:
            self.build_extension(ext)

    def build_extension(self, ext):
        fullpath = self.get_ext_fullpath(ext.name)
        extdir = os.path.abspath(os.path.dirname(fullpath))
        ext_filename = os.path.basename(fullpath)
        # CMake appends the platform suffix (.so) to OUTPUT_NAME. Passing the
        # setuptools extension file name (e.g. cuTensor.cpython-312-x86_64-
        # linux-gnu) makes build_ext/bdist_wheel find the module where
        # setuptools expects it, and keeps build_ext --inplace importable.
        output_name = ext_filename[:-3] if ext_filename.endswith('.so') else ext.name
        cmake_args = ['-DCMAKE_LIBRARY_OUTPUT_DIRECTORY=' + extdir,
                      '-DCUTENSOR_OUTPUT_NAME=' + output_name,
                      '-DPython_EXECUTABLE=' + os.sys.executable]
        cuda_compiler = self._resolve_cuda_compiler()
        if cuda_compiler:
            cmake_args.append('-DCMAKE_CUDA_COMPILER=' + cuda_compiler)
        cuda_architectures = self._resolve_cuda_architectures()
        if cuda_architectures:
            cmake_args.append('-DCMAKE_CUDA_ARCHITECTURES=' + cuda_architectures)
        cuda_host_compiler = self._resolve_cuda_host_compiler()
        if cuda_host_compiler:
            cmake_args.append('-DCMAKE_CUDA_HOST_COMPILER=' + cuda_host_compiler)
        cuda_flags = self._resolve_cuda_flags(ext.sourcedir)
        if cuda_flags:
            cmake_args.append('-DCMAKE_CUDA_FLAGS=' + cuda_flags)
        try:
            import pybind11
            cmake_args.append('-Dpybind11_DIR=' + pybind11.get_cmake_dir())
        except ImportError:
            pass

        cfg = 'Debug' if self.debug else 'Release'
        cmake_args.append('-DCMAKE_BUILD_TYPE=' + cfg)
        build_args = ['--config', cfg]

        os.makedirs(self.build_temp, exist_ok=True)

        subprocess.check_call(['cmake', ext.sourcedir] + cmake_args, cwd=self.build_temp)
        subprocess.check_call(['cmake', '--build', '.', '--target', ext.name] + build_args, cwd=self.build_temp)

    @staticmethod
    def _resolve_cuda_host_compiler():
        # Highest priority: explicit user choice.
        explicit = os.environ.get('CUDAHOSTCXX')
        if explicit:
            return explicit

        # On Linux ARM64, nvcc from distro CUDA often fails with g++-13 system headers.
        # Prefer older host compilers when they are present.
        if platform.system() == 'Linux' and platform.machine() in ('aarch64', 'arm64'):
            for candidate in ('g++-12', 'g++-11'):
                compiler = shutil.which(candidate)
                if compiler:
                    return compiler

        return None

    @staticmethod
    def _resolve_cuda_compiler():
        explicit = os.environ.get('CUDACXX')
        if explicit:
            return explicit
        return None

    @staticmethod
    def _resolve_cuda_architectures():
        # Respect explicit configuration first.
        explicit = os.environ.get('CMAKE_CUDA_ARCHITECTURES') or os.environ.get('CUDAARCHS')
        if explicit:
            return explicit

        # CUDA 13 dropped support for very old SM targets (e.g. sm_52),
        # while CMake compiler probing can still try them if unspecified.
        # 'native' needs CMake >= 3.24; fall back to 'all-major' (CMake >= 3.23).
        if platform.system() == 'Linux' and platform.machine() in ('aarch64', 'arm64'):
            version = _cmake_version()
            if version is not None and version >= (3, 24):
                return 'native'
            if version is not None and version >= (3, 23):
                return 'all-major'

        return None

    @staticmethod
    def _resolve_cuda_flags(source_dir):
        # Linux ARM64 + nvcc can fail with glibc's aarch64 bits/math-vector.h.
        # Prepend a stub-compatible header for CUDA compilation only.
        if platform.system() == 'Linux' and platform.machine() in ('aarch64', 'arm64'):
            compat_include = os.path.join(source_dir, 'compat', 'nvcc', 'include')
            if os.path.isdir(compat_include):
                return '-I' + compat_include
        return None


# Project metadata lives in pyproject.toml; only the dynamic version and the
# CMake-driven build configuration are provided here.
setup(
    version=_read_version(),
    ext_modules=[CMakeExtension('cuTensor', '.')],
    cmdclass=dict(build_ext=CMakeBuild),
    zip_safe=False,
)
