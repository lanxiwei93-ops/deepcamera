"""Geometry helpers for realtime depth from motion."""

from __future__ import annotations

from typing import Tuple

import cv2  # type: ignore
import numpy as np


def resize_gray(gray: np.ndarray, process_width: int) -> Tuple[np.ndarray, float]:
    """Resize gray image to a target width and return scale."""
    height, width = gray.shape[:2]
    if width <= process_width:
        return gray, 1.0
    scale = process_width / float(width)
    target_h = max(1, int(round(height * scale)))
    resized = cv2.resize(gray, (process_width, target_h), interpolation=cv2.INTER_AREA)
    return resized, scale


def camera_matrix(width: int, height: int) -> np.ndarray:
    """Build a simple pinhole camera matrix."""
    focal = float(max(width, height))
    return np.array(
        [[focal, 0.0, width * 0.5], [0.0, focal, height * 0.5], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def track_features(prev_gray: np.ndarray, curr_gray: np.ndarray, max_features: int) -> Tuple[np.ndarray, np.ndarray]:
    """Detect and track sparse points using GFTT + LK."""
    points = cv2.goodFeaturesToTrack(
        prev_gray,
        maxCorners=max_features,
        qualityLevel=0.01,
        minDistance=7,
        blockSize=7,
    )
    if points is None or len(points) < 8:
        return _empty_points(), _empty_points()
    curr_points, status, _ = cv2.calcOpticalFlowPyrLK(
        prev_gray,
        curr_gray,
        points,
        None,
        winSize=(21, 21),
        maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
    )
    if curr_points is None or status is None:
        return _empty_points(), _empty_points()
    mask = status.reshape(-1).astype(bool)
    prev_valid = points.reshape(-1, 2)[mask]
    curr_valid = curr_points.reshape(-1, 2)[mask]
    if len(prev_valid) < 8:
        return _empty_points(), _empty_points()
    return _filter_forward_backward(prev_gray, curr_gray, prev_valid, curr_valid)


def recover_relative_pose(
    prev_points: np.ndarray,
    curr_points: np.ndarray,
    camera_k: np.ndarray,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray, np.ndarray, int]:
    """Estimate essential matrix and relative pose."""
    if len(prev_points) < 8 or len(curr_points) < 8:
        return None, None, _empty_points(), _empty_points(), 0
    essential, inlier_mask = cv2.findEssentialMat(
        prev_points,
        curr_points,
        camera_k,
        method=cv2.RANSAC,
        prob=0.999,
        threshold=1.0,
    )
    if essential is None or inlier_mask is None:
        return None, None, _empty_points(), _empty_points(), 0
    mask = inlier_mask.reshape(-1).astype(bool)
    prev_inliers = prev_points[mask]
    curr_inliers = curr_points[mask]
    if len(prev_inliers) < 8:
        return None, None, _empty_points(), _empty_points(), 0
    _, rotation, translation, pose_mask = cv2.recoverPose(
        essential,
        prev_inliers,
        curr_inliers,
        camera_k,
    )
    if pose_mask is None:
        return None, None, _empty_points(), _empty_points(), 0
    pose_ok = pose_mask.reshape(-1).astype(bool)
    prev_pose = prev_inliers[pose_ok]
    curr_pose = curr_inliers[pose_ok]
    inliers = int(len(prev_pose))
    if inliers < 8:
        return None, None, _empty_points(), _empty_points(), 0
    return rotation, translation, prev_pose, curr_pose, inliers


def triangulate_inverse_depth(
    prev_points: np.ndarray,
    curr_points: np.ndarray,
    camera_k: np.ndarray,
    rotation: np.ndarray,
    translation: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Triangulate sparse points and return inverse depth at current frame pixels."""
    if len(prev_points) < 2 or len(curr_points) < 2:
        return _empty_points(), np.empty((0,), dtype=np.float32)
    proj_prev = camera_k @ np.hstack([np.eye(3), np.zeros((3, 1))])
    proj_curr = camera_k @ np.hstack([rotation, translation])
    points_4d = cv2.triangulatePoints(
        proj_prev,
        proj_curr,
        prev_points.T.astype(np.float64),
        curr_points.T.astype(np.float64),
    )
    denom = points_4d[3:]
    safe_denom = np.where(np.abs(denom) < 1e-6, np.sign(denom) * 1e-6 + (denom == 0) * 1e-6, denom)
    xyz = points_4d[:3] / safe_denom
    xyz_curr = rotation @ xyz + translation
    depth = xyz_curr[2]
    valid = depth > 1e-4
    if not np.any(valid):
        return _empty_points(), np.empty((0,), dtype=np.float32)
    curr_valid = curr_points[valid]
    inverse_depth = (1.0 / depth[valid]).astype(np.float32)
    return _clip_inverse_depth(curr_valid, inverse_depth)


def median_parallax(prev_points: np.ndarray, curr_points: np.ndarray) -> float:
    """Return median displacement in pixels."""
    if len(prev_points) == 0 or len(curr_points) == 0:
        return 0.0
    deltas = np.linalg.norm(curr_points - prev_points, axis=1)
    return float(np.median(deltas)) if len(deltas) else 0.0


def _filter_forward_backward(
    prev_gray: np.ndarray,
    curr_gray: np.ndarray,
    prev_points: np.ndarray,
    curr_points: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Remove unstable tracks with forward-backward consistency check."""
    back_points, status, _ = cv2.calcOpticalFlowPyrLK(
        curr_gray,
        prev_gray,
        curr_points.reshape(-1, 1, 2),
        None,
        winSize=(21, 21),
        maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
    )
    if back_points is None or status is None:
        return _empty_points(), _empty_points()
    ok = status.reshape(-1).astype(bool)
    back = back_points.reshape(-1, 2)
    errors = np.linalg.norm(prev_points - back, axis=1)
    stable = ok & (errors < 1.5)
    if np.count_nonzero(stable) < 8:
        return _empty_points(), _empty_points()
    return prev_points[stable], curr_points[stable]


def _clip_inverse_depth(points: np.ndarray, inv_depth: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Remove extreme inverse-depth outliers."""
    if len(inv_depth) < 16:
        return points, inv_depth
    low, high = np.percentile(inv_depth, [5, 95])
    valid = (inv_depth >= low) & (inv_depth <= high)
    if np.count_nonzero(valid) < 8:
        return _empty_points(), np.empty((0,), dtype=np.float32)
    return points[valid], inv_depth[valid]


def _empty_points() -> np.ndarray:
    return np.empty((0, 2), dtype=np.float32)
