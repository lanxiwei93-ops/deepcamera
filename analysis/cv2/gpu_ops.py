"""GPU/OpenCL accelerated CV2 ops with CPU fallback."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .opencv_bootstrap import cv2


@dataclass(frozen=True)
class ComputeBackend:
    """Resolved compute backend."""

    name: str
    detail: str


def resolve_backend(requested: str) -> ComputeBackend:
    mode = (requested or "auto").strip().lower()
    if mode not in {"auto", "cuda", "opencl", "cpu"}:
        raise ValueError(f"invalid compute backend: {requested}")
    if mode in {"auto", "cuda"} and _cuda_available():
        return ComputeBackend(name="cuda", detail="opencv-cuda")
    if mode == "opencl" and _opencl_available():
        cv2.ocl.setUseOpenCL(True)
        return ComputeBackend(name="opencl", detail="opencv-umat")
    if mode == "cuda":
        return ComputeBackend(name="cpu", detail="cuda-unavailable")
    if mode == "opencl":
        return ComputeBackend(name="cpu", detail="opencl-unavailable")
    return ComputeBackend(name="cpu", detail="opencv-cpu")


def bgr_to_gray(frame: np.ndarray, backend: ComputeBackend) -> np.ndarray:
    if backend.name == "cuda":
        out = _cuda_cvt_color(frame, cv2.COLOR_BGR2GRAY)
        if out is not None:
            return out
    if backend.name == "opencl":
        return cv2.cvtColor(cv2.UMat(frame), cv2.COLOR_BGR2GRAY).get()
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def unsharp(gray: np.ndarray, sigma: float, amount: float, backend: ComputeBackend) -> np.ndarray:
    safe_sigma = max(float(sigma), 0.1)
    safe_amount = max(float(amount), 0.0)
    if backend.name == "cuda":
        blur = _cuda_gaussian(gray, safe_sigma)
        if blur is not None:
            sharpened = cv2.addWeighted(gray, safe_amount, blur, -(safe_amount - 1.0), 0)
            return np.clip(sharpened, 0, 255).astype(np.uint8)
    if backend.name == "opencl":
        blur_u = cv2.GaussianBlur(cv2.UMat(gray), (0, 0), sigmaX=safe_sigma, sigmaY=safe_sigma)
        sharpened = cv2.addWeighted(gray, safe_amount, blur_u.get(), -(safe_amount - 1.0), 0)
        return np.clip(sharpened, 0, 255).astype(np.uint8)
    blurred = cv2.GaussianBlur(gray, (0, 0), sigmaX=safe_sigma, sigmaY=safe_sigma)
    sharpened = cv2.addWeighted(gray, safe_amount, blurred, -(safe_amount - 1.0), 0)
    return np.clip(sharpened, 0, 255).astype(np.uint8)


def denoise(gray: np.ndarray, denoise_h: float, backend: ComputeBackend) -> np.ndarray:
    h = float(denoise_h)
    if h <= 0:
        return gray
    if backend.name == "cuda":
        out = _cuda_fast_nlmeans(gray, h)
        if out is not None:
            return out
    if backend.name == "opencl":
        gray_u = cv2.UMat(gray)
        return cv2.fastNlMeansDenoising(gray_u, None, h=h, templateWindowSize=7, searchWindowSize=21).get()
    return cv2.fastNlMeansDenoising(gray, None, h=h, templateWindowSize=7, searchWindowSize=21)


def log_mask(gray: np.ndarray, mode: str, sigma: float, ksize: int, threshold: int, backend: ComputeBackend) -> np.ndarray:
    safe_sigma = max(float(sigma), 0.1)
    safe_ksize = max(1, int(ksize) | 1)
    lap = None
    if backend.name == "cuda":
        lap = _cuda_log(gray, safe_sigma, safe_ksize)
    elif backend.name == "opencl":
        blur_u = cv2.GaussianBlur(cv2.UMat(gray), (0, 0), sigmaX=safe_sigma, sigmaY=safe_sigma)
        lap = cv2.Laplacian(blur_u, cv2.CV_32F, ksize=safe_ksize).get()
    if lap is None:
        blur = cv2.GaussianBlur(gray, (0, 0), sigmaX=safe_sigma, sigmaY=safe_sigma)
        lap = cv2.Laplacian(blur, cv2.CV_32F, ksize=safe_ksize)
    response = -lap if mode == "dark" else lap
    response = np.maximum(response, 0.0)
    response_u8 = np.clip(response * 255.0 / (float(response.max()) + 1e-6), 0, 255).astype(np.uint8)
    thr = int(np.clip(int(threshold), 0, 255))
    _, mask = cv2.threshold(response_u8, thr, 255, cv2.THRESH_BINARY)
    return mask


def close_mask(mask: np.ndarray, kernel: int, iters: int, backend: ComputeBackend) -> np.ndarray:
    k = max(int(kernel), 1)
    n = max(int(iters), 1)
    if k <= 1:
        return mask.copy()
    kernel_np = np.ones((k, k), dtype=np.uint8)
    if backend.name == "cuda":
        out = _cuda_close(mask, kernel_np, n)
        if out is not None:
            return out
    if backend.name == "opencl":
        out_u = cv2.morphologyEx(cv2.UMat(mask), cv2.MORPH_CLOSE, kernel_np, iterations=n)
        return out_u.get()
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_np, iterations=n)


def remove_single_pixel_parts(mask: np.ndarray, backend: ComputeBackend) -> np.ndarray:
    fg = (mask > 0).astype(np.uint8) * 255
    if backend.name == "cuda":
        out = _cuda_remove_single_pixel(fg)
        if out is not None:
            return out
    if backend.name == "opencl":
        fg_u = cv2.UMat(fg)
        kernel = np.ones((3, 3), dtype=np.uint8)
        core_u = cv2.erode(fg_u, kernel, iterations=1)
        return core_u.get()
    dist = cv2.distanceTransform((fg > 0).astype(np.uint8), cv2.DIST_L2, 3)
    single_px = np.logical_and(fg > 0, dist <= 1.05)
    out = fg.copy()
    out[single_px] = 0
    return out


def _cuda_available() -> bool:
    if not hasattr(cv2, "cuda"):
        return False
    try:
        return int(cv2.cuda.getCudaEnabledDeviceCount()) > 0
    except Exception:  # noqa: BLE001
        return False


def _opencl_available() -> bool:
    try:
        return bool(cv2.ocl.haveOpenCL())
    except Exception:  # noqa: BLE001
        return False


def _cuda_upload(image: np.ndarray) -> cv2.cuda.GpuMat | None:
    try:
        gpu = cv2.cuda_GpuMat()
        gpu.upload(image)
        return gpu
    except Exception:  # noqa: BLE001
        return None


def _cuda_cvt_color(frame: np.ndarray, code: int) -> np.ndarray | None:
    gpu = _cuda_upload(frame)
    if gpu is None:
        return None
    try:
        return cv2.cuda.cvtColor(gpu, code).download()
    except Exception:  # noqa: BLE001
        return None


def _cuda_gaussian(gray: np.ndarray, sigma: float) -> np.ndarray | None:
    gpu = _cuda_upload(gray)
    if gpu is None:
        return None
    try:
        f = cv2.cuda.createGaussianFilter(gpu.type(), gpu.type(), (0, 0), sigma)
        return f.apply(gpu).download()
    except Exception:  # noqa: BLE001
        return None


def _cuda_log(gray: np.ndarray, sigma: float, ksize: int) -> np.ndarray | None:
    gpu = _cuda_upload(gray)
    if gpu is None:
        return None
    try:
        blur = cv2.cuda.createGaussianFilter(gpu.type(), gpu.type(), (0, 0), sigma).apply(gpu)
        lap = cv2.cuda.createLaplacianFilter(blur.type(), cv2.CV_32F, ksize).apply(blur)
        return lap.download()
    except Exception:  # noqa: BLE001
        return None


def _cuda_fast_nlmeans(gray: np.ndarray, denoise_h: float) -> np.ndarray | None:
    gpu = _cuda_upload(gray)
    if gpu is None:
        return None
    fn = getattr(cv2.cuda, "fastNlMeansDenoising", None)
    if fn is None:
        return None
    try:
        # Python binding places `dst` before window args, so use keywords.
        out = fn(gpu, float(denoise_h), search_window=21, block_size=7)
        return out.download()
    except Exception:  # noqa: BLE001
        return None


def _cuda_close(mask: np.ndarray, kernel_np: np.ndarray, iterations: int) -> np.ndarray | None:
    gpu = _cuda_upload(mask)
    if gpu is None:
        return None
    try:
        op = cv2.cuda.createMorphologyFilter(cv2.MORPH_CLOSE, gpu.type(), kernel_np)
        out = gpu
        for _ in range(iterations):
            out = op.apply(out)
        return out.download()
    except Exception:  # noqa: BLE001
        return None


def _cuda_remove_single_pixel(mask_u8: np.ndarray) -> np.ndarray | None:
    gpu = _cuda_upload(mask_u8)
    if gpu is None:
        return None
    try:
        kernel = np.ones((3, 3), dtype=np.uint8)
        erode = cv2.cuda.createMorphologyFilter(cv2.MORPH_ERODE, gpu.type(), kernel)
        core = erode.apply(gpu)
        return core.download()
    except Exception:  # noqa: BLE001
        return None
