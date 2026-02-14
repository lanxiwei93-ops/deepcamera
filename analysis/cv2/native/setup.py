from __future__ import annotations

from pathlib import Path
import os
import sys

from setuptools import Extension, setup

import numpy as np
import pybind11


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _opencv_root() -> Path:
    env = os.getenv("DEEPCAMERA_OPENCV_ROOT", "").strip()
    if env:
        return Path(env)
    return _repo_root() / "third_party" / "opencv_cuda12_install_min"


def _ext() -> Extension:
    opencv_root = _opencv_root()
    include_dirs = [
        pybind11.get_include(),
        np.get_include(),
        str(opencv_root / "include"),
    ]
    library_dirs = [
        str(opencv_root / "x64" / "vc17" / "lib"),
    ]
    libraries = [
        "opencv_core4120",
        "opencv_imgproc4120",
        "opencv_cudaimgproc4120",
    ]
    extra_compile_args: list[str] = []
    if sys.platform.startswith("win"):
        extra_compile_args = ["/std:c++17", "/O2", "/EHsc"]
    else:
        extra_compile_args = ["-std=c++17", "-O3"]
    return Extension(
        "analysis.cv2.native._cc_ring_cuda",
        sources=[str(Path(__file__).resolve().parent / "cc_ring_cuda.cpp")],
        include_dirs=include_dirs,
        library_dirs=library_dirs,
        libraries=libraries,
        language="c++",
        extra_compile_args=extra_compile_args,
    )


setup(
    name="deepcamera-cc-ring-cuda",
    version="0.1.0",
    ext_modules=[_ext()],
)

