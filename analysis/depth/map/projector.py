"""Inverse-depth to point-cloud projection."""

from __future__ import annotations

import math

import numpy as np

_INV_DEPTH_EPS = 1e-6


def inverse_depth_to_xyz(relative_inv_depth: np.ndarray, stride: int = 4) -> np.ndarray:
    """Project relative inverse depth map to XYZ points in camera coordinates."""
    if relative_inv_depth.ndim != 2 or relative_inv_depth.size == 0:
        return _empty_points()
    y_index, x_index = _sample_indices(relative_inv_depth.shape, stride)
    inv_depth = relative_inv_depth[y_index, x_index].astype(np.float32, copy=False)
    valid = inv_depth > 0.0
    if not np.any(valid):
        return _empty_points()
    return _reproject_valid(inv_depth, x_index, y_index, valid, relative_inv_depth.shape)


def camera_to_world_xyz(
    camera_points: np.ndarray,
    orient_deg: tuple[float, float, float],
    world_pos: tuple[float, float, float],
) -> np.ndarray:
    """Transform camera coordinates into rough world coordinates from VIO pose."""
    if camera_points.size == 0:
        return _empty_points()
    rotation = _rotation_from_euler_deg(orient_deg)
    translation = np.asarray(world_pos, dtype=np.float32).reshape(1, 3)
    world = camera_points.astype(np.float32, copy=False) @ rotation.T + translation
    return world.astype(np.float32, copy=False)


def _sample_indices(shape: tuple[int, int], stride: int) -> tuple[np.ndarray, np.ndarray]:
    height, width = shape
    step = max(int(stride), 1)
    ys = np.arange(0, height, step, dtype=np.int32)
    xs = np.arange(0, width, step, dtype=np.int32)
    return np.meshgrid(ys, xs, indexing="ij")


def _reproject_valid(
    inv_depth: np.ndarray,
    x_index: np.ndarray,
    y_index: np.ndarray,
    valid: np.ndarray,
    shape: tuple[int, int],
) -> np.ndarray:
    height, width = shape
    fx, fy, cx, cy = _camera_intrinsics(width, height)
    x_pixels = x_index[valid].astype(np.float32)
    y_pixels = y_index[valid].astype(np.float32)
    z = 1.0 / np.maximum(inv_depth[valid], _INV_DEPTH_EPS)
    x = ((x_pixels - cx) * z) / fx
    y = ((y_pixels - cy) * z) / fy
    return np.column_stack((x, y, z)).astype(np.float32, copy=False)


def _camera_intrinsics(width: int, height: int) -> tuple[float, float, float, float]:
    focal = float(max(width, height))
    return focal, focal, width * 0.5, height * 0.5


def _empty_points() -> np.ndarray:
    return np.empty((0, 3), dtype=np.float32)


def _rotation_from_euler_deg(euler_deg: tuple[float, float, float]) -> np.ndarray:
    alpha = math.radians(float(euler_deg[0]))
    beta = math.radians(float(euler_deg[1]))
    gamma = math.radians(float(euler_deg[2]))
    cz, sz = math.cos(alpha), math.sin(alpha)
    cx, sx = math.cos(beta), math.sin(beta)
    cy, sy = math.cos(gamma), math.sin(gamma)
    rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float32)
    ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float32)
    return rz @ rx @ ry
