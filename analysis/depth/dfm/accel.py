"""Hardware acceleration detection and OpenCV runtime setup."""

from __future__ import annotations

from typing import Any

import cv2  # type: ignore


def configure_runtime(requested: str) -> dict[str, Any]:
    """Configure OpenCV runtime acceleration and return status."""
    mode = (requested or "auto").strip().lower()
    status: dict[str, Any] = {
        "requested": mode,
        "effective": "cpu",
        "cuda_devices": 0,
        "opencl_available": False,
        "opencl_enabled": False,
        "reason": "",
    }
    cv2.setUseOptimized(True)
    status["opencl_available"] = bool(hasattr(cv2, "ocl") and cv2.ocl.haveOpenCL())
    status["opencl_enabled"] = bool(hasattr(cv2, "ocl") and cv2.ocl.useOpenCL())
    status["cuda_devices"] = _cuda_devices()
    if mode == "none":
        return status
    if mode in {"auto", "cuda"} and status["cuda_devices"] > 0:
        status["effective"] = "cuda"
        status["reason"] = "cuda_device_detected"
        return status
    if mode == "cuda":
        status["reason"] = "opencv_without_cuda_or_no_device"
        return status
    if mode in {"auto", "ocl", "opencl"} and status["opencl_available"]:
        if hasattr(cv2, "ocl"):
            cv2.ocl.setUseOpenCL(True)
        status["effective"] = "opencl"
        status["opencl_enabled"] = bool(hasattr(cv2, "ocl") and cv2.ocl.useOpenCL())
        status["reason"] = "using_umat_opencl"
        return status
    if mode in {"ocl", "opencl"}:
        status["reason"] = "opencl_unavailable"
        return status
    status["reason"] = "fallback_cpu"
    return status


def use_umat(accel_status: dict[str, Any]) -> bool:
    """Whether UMat path should be enabled."""
    return str(accel_status.get("effective", "cpu")) == "opencl" and bool(accel_status.get("opencl_enabled"))


def _cuda_devices() -> int:
    if not hasattr(cv2, "cuda"):
        return 0
    try:
        return int(cv2.cuda.getCudaEnabledDeviceCount())
    except Exception:  # noqa: BLE001
        return 0
