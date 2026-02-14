"""Sparse-to-dense helpers for depth estimation."""

from __future__ import annotations

from typing import Tuple

import cv2  # type: ignore
import numpy as np


def sparse_to_dense(
    width: int,
    height: int,
    points: np.ndarray,
    inv_depth: np.ndarray,
    sigma: float,
    use_umat: bool = False,
) -> Tuple[np.ndarray, bool]:
    """Diffuse sparse inverse depth seeds into a dense map."""
    sparse, mask = _rasterize_sparse(width, height, points, inv_depth)
    if np.count_nonzero(mask) < 8:
        return np.zeros((height, width), dtype=np.float32), False
    kernel = _gaussian_kernel_size(sigma)
    blur_values = _gaussian_blur(sparse, kernel, sigma, use_umat)
    blur_weights = _gaussian_blur(mask, kernel, sigma, use_umat)
    dense = blur_values / np.maximum(blur_weights, 1e-6)
    dense[blur_weights < 1e-4] = 0.0
    normalized = normalize_relative_depth(dense)
    if np.count_nonzero(normalized) < 16:
        return normalized, False
    return normalized, True


def temporal_smooth(current_depth: np.ndarray, previous_depth: np.ndarray, alpha: float) -> np.ndarray:
    """Smooth depth with simple EMA."""
    if current_depth.shape != previous_depth.shape:
        return current_depth
    return (alpha * current_depth + (1.0 - alpha) * previous_depth).astype(np.float32)


def normalize_relative_depth(depth: np.ndarray) -> np.ndarray:
    """Normalize depth to [0, 1] with robust quantile clipping."""
    valid = depth > 0
    if np.count_nonzero(valid) < 16:
        return np.zeros_like(depth, dtype=np.float32)
    values = depth[valid]
    low, high = np.percentile(values, [5, 95])
    if high <= low:
        return np.zeros_like(depth, dtype=np.float32)
    normalized = (depth - low) / (high - low)
    normalized = np.clip(normalized, 0.0, 1.0)
    normalized[~valid] = 0.0
    return normalized.astype(np.float32)


def _rasterize_sparse(
    width: int,
    height: int,
    points: np.ndarray,
    inv_depth: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Rasterize sparse points to pixel grids."""
    sparse = np.zeros((height, width), dtype=np.float32)
    mask = np.zeros((height, width), dtype=np.float32)
    if len(points) == 0 or len(inv_depth) == 0:
        return sparse, mask
    x = np.rint(points[:, 0]).astype(np.int32)
    y = np.rint(points[:, 1]).astype(np.int32)
    valid = (x >= 0) & (x < width) & (y >= 0) & (y < height)
    if not np.any(valid):
        return sparse, mask
    xv = x[valid]
    yv = y[valid]
    values = inv_depth[valid]
    np.add.at(sparse, (yv, xv), values)
    np.add.at(mask, (yv, xv), 1.0)
    dense_mask = mask > 0
    sparse[dense_mask] = sparse[dense_mask] / mask[dense_mask]
    mask[dense_mask] = 1.0
    return sparse, mask


def _gaussian_kernel_size(sigma: float) -> int:
    size = int(round(sigma * 6))
    size = max(size, 3)
    if size % 2 == 0:
        size += 1
    return size


def _gaussian_blur(image: np.ndarray, kernel: int, sigma: float, use_umat: bool) -> np.ndarray:
    if not use_umat:
        return cv2.GaussianBlur(image, (kernel, kernel), sigmaX=sigma, sigmaY=sigma)
    try:
        umat = cv2.UMat(image)
        blurred = cv2.GaussianBlur(umat, (kernel, kernel), sigmaX=sigma, sigmaY=sigma)
        return blurred.get()
    except Exception:  # noqa: BLE001
        return cv2.GaussianBlur(image, (kernel, kernel), sigmaX=sigma, sigmaY=sigma)
