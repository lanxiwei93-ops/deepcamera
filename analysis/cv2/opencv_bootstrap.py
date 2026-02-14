"""Load project-local OpenCV CUDA build first when available."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import ctypes
import importlib.util

_DLL_HANDLES: list[object] = []


def _candidate_build_root() -> Path:
    env = os.getenv("DEEPCAMERA_OPENCV_ROOT", "").strip()
    if env:
        return Path(env)
    repo_root = Path(__file__).resolve().parents[2]
    return repo_root / "third_party" / "opencv_cuda12_install_min"


def _candidate_cuda_bin() -> Path | None:
    env = os.getenv("CUDA_PATH", "").strip()
    if env:
        p = Path(env) / "bin"
        if p.exists():
            return p
    repo_root = Path(__file__).resolve().parents[2]
    p = repo_root / "third_party" / "cuda_toolkit_12_4_full" / "bin"
    if p.exists():
        return p
    return None


def _candidate_python_pyd_root(py_root: Path) -> Path | None:
    py_tag = f"python-{sys.version_info.major}.{sys.version_info.minor}"
    preferred = py_root / "cv2" / py_tag
    if preferred.exists():
        return preferred
    parent = py_root / "cv2"
    if not parent.exists():
        return None
    candidates = sorted(parent.glob("python-*"))
    if not candidates:
        return None
    return candidates[-1]


def _candidate_site_package_pyd_root() -> Path | None:
    py_tag = f"python-{sys.version_info.major}.{sys.version_info.minor}"
    candidate = Path(sys.prefix) / "Lib" / "site-packages" / "cv2" / py_tag
    if candidate.exists():
        return candidate
    return None


def _preload_system_vc_runtime() -> None:
    system_root = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32"
    for name in ("MSVCP140.dll", "VCRUNTIME140.dll", "VCRUNTIME140_1.dll", "CONCRT140.dll"):
        path = system_root / name
        if path.exists():
            ctypes.WinDLL(str(path))


def _find_pyd(pyd_root: Path) -> Path | None:
    for p in pyd_root.glob("cv2*.pyd"):
        return p
    return None


def _bootstrap_local_opencv() -> object | None:
    root = _candidate_build_root()
    py_root = root / "python"
    pyd_root = _candidate_python_pyd_root(py_root)
    if pyd_root is None:
        pyd_root = _candidate_site_package_pyd_root()
    dll_dir = root / "x64" / "vc17" / "bin"
    if pyd_root is None:
        return None
    pyd_path = _find_pyd(pyd_root)
    if pyd_path is None:
        return None
    for p in (py_root, pyd_root):
        if not p.exists():
            continue
        s = str(p)
        if s not in sys.path:
            sys.path.insert(0, s)
    _preload_system_vc_runtime()
    add_dll = getattr(os, "add_dll_directory", None)
    if add_dll is not None and dll_dir.exists():
        _DLL_HANDLES.append(add_dll(str(dll_dir)))
    cuda_bin = _candidate_cuda_bin()
    if add_dll is not None and cuda_bin is not None:
        _DLL_HANDLES.append(add_dll(str(cuda_bin)))
    spec = importlib.util.spec_from_file_location("cv2", str(pyd_path))
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    sys.modules["cv2"] = module
    spec.loader.exec_module(module)
    return module


cv2 = _bootstrap_local_opencv()
if cv2 is None:
    import cv2  # type: ignore  # noqa: E402
