"""Shared types for depth-from-motion pipeline."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class FramePacket:
    """Decoded frame payload passed from decoder to DfM."""

    frame_id: int
    timestamp: float
    jpeg_bytes: bytes
    vio_age_ms: float = -1.0
    vio_gyro: tuple[float, float, float] = (0.0, 0.0, 0.0)
    vio_accel: tuple[float, float, float] = (0.0, 0.0, 0.0)
    vio_orient: tuple[float, float, float] = (0.0, 0.0, 0.0)
    vio_world_pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
    vio_world_vel: tuple[float, float, float] = (0.0, 0.0, 0.0)
    vio_pose_valid: bool = False
    vio_pose_source: str = "none"


@dataclass(frozen=True)
class DepthArtifacts:
    """Raw depth products for post-processing (point cloud, mapping)."""

    relative_inv_depth: np.ndarray
    process_width: int
    process_height: int
    vio_orient: tuple[float, float, float] = (0.0, 0.0, 0.0)
    vio_world_pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
    vio_world_vel: tuple[float, float, float] = (0.0, 0.0, 0.0)
    vio_pose_valid: bool = False
    vio_pose_source: str = "none"


@dataclass(frozen=True)
class DepthFrame:
    """Rendered depth output and metrics for a single frame."""

    frame_id: int
    timestamp: float
    image_bytes: bytes
    confidence: float
    degraded: bool
    degrade_reason: str
    tracks: int
    inliers: int
    parallax_px: float
    dfm_fps: float
    process_ms: float
    e2e_ms: float
    artifacts: DepthArtifacts | None = None
