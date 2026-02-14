"""Optional native CUDA-assisted ring filtering bridge."""

from __future__ import annotations

import importlib
import os
from typing import Any

import numpy as np

# Ensure OpenCV/CUDA DLL paths are prepared before loading the native module.
from . import opencv_bootstrap  # noqa: F401

_NATIVE_MOD: Any | None = None
_NATIVE_ERR: Exception | None = None
_TRIED_LOAD = False


def _load_native() -> Any | None:
    global _NATIVE_MOD, _NATIVE_ERR, _TRIED_LOAD
    if _TRIED_LOAD:
        return _NATIVE_MOD
    _TRIED_LOAD = True
    try:
        _NATIVE_MOD = importlib.import_module("analysis.cv2.native._cc_ring_cuda")
    except Exception as exc:  # noqa: BLE001
        _NATIVE_ERR = exc
        _NATIVE_MOD = None
    return _NATIVE_MOD


def filter_by_ring_components_native(
    mask: np.ndarray,
    mode: str,
    min_area: int,
    min_hole_area: int,
) -> tuple[np.ndarray, np.ndarray, int] | None:
    if os.getenv("DEEPCAMERA_CV2_NATIVE_DISABLE", "").strip() == "1":
        return None
    mod = _load_native()
    if mod is None:
        return None
    mask_u8 = (mask > 0).astype(np.uint8) * 255
    out, removed, removed_components, used_cuda = mod.filter_by_ring_components_cuda(
        mask_u8,
        str(mode),
        int(min_area),
        int(min_hole_area),
    )
    if os.getenv("DEEPCAMERA_CV2_NATIVE_DEBUG", "").strip() == "1":
        print(f"native_ring_filter=on cuda_labels={bool(used_cuda)}")
    return np.asarray(out, dtype=np.uint8), np.asarray(removed, dtype=np.uint8), int(removed_components)


def native_unavailable_reason() -> str:
    _load_native()
    return "" if _NATIVE_ERR is None else str(_NATIVE_ERR)
