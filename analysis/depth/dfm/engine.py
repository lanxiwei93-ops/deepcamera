"""Realtime dense DfM engine."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import time

import cv2  # type: ignore
import numpy as np

from analysis.depth.dfm.accel import configure_runtime, use_umat
from analysis.depth.dfm.config import DepthConfig
from analysis.depth.dfm.densify import sparse_to_dense, temporal_smooth
from analysis.depth.dfm.geometry import (
    camera_matrix,
    median_parallax,
    recover_relative_pose,
    resize_gray,
    track_features,
    triangulate_inverse_depth,
)
from analysis.depth.dfm.render import render_depth_image, resolve_colormap
from analysis.depth.dfm.types import DepthArtifacts, DepthFrame, FramePacket


@dataclass
class _ReferenceFrame:
    gray: np.ndarray


class DfmEngine:
    """Estimate relative depth and render colorized result."""

    def __init__(self, config: DepthConfig, colormap: str = "turbo", overlay: bool = True) -> None:
        self.config = config.normalized()
        self.overlay = overlay
        self._colormap = resolve_colormap(colormap.strip().lower())
        self._accel = configure_runtime(self.config.hwaccel)
        self._use_umat = use_umat(self._accel)
        self._references: deque[_ReferenceFrame] = deque(maxlen=self.config.max_refs)
        self._last_depth: np.ndarray | None = None
        self._last_stable_depth: np.ndarray | None = None
        self._frame_count = 0
        self._first_at = 0.0
        self._last_at = 0.0

    def accel_status(self) -> dict[str, object]:
        """Return hardware acceleration runtime status."""
        return dict(self._accel)

    def process(self, packet: FramePacket) -> DepthFrame:
        """Process one input frame and return colorized depth output."""
        started_at = time.perf_counter()
        decoded = _decode_jpeg(packet.jpeg_bytes)
        if decoded is None:
            return self._fallback_output(packet, "decode_failed", started_at)
        gray = cv2.cvtColor(decoded, cv2.COLOR_BGR2GRAY)
        proc_gray, _ = resize_gray(gray, self.config.process_width)
        depth, tracks, inliers, parallax, degraded, reason = self._estimate_depth(proc_gray)
        depth = self._update_temporal_state(depth, degraded)
        self._references.append(_ReferenceFrame(gray=proc_gray))
        self._touch_fps()
        frame = self._build_output(
            packet=packet,
            depth=depth,
            original_shape=gray.shape,
            tracks=tracks,
            inliers=inliers,
            parallax=parallax,
            degraded=degraded,
            reason=reason,
            started_at=started_at,
        )
        return frame

    def _estimate_depth(
        self,
        current_gray: np.ndarray,
    ) -> tuple[np.ndarray, int, int, float, bool, str]:
        if not self._references:
            return self._fallback_depth(current_gray.shape, "bootstrap")
        camera_k = camera_matrix(current_gray.shape[1], current_gray.shape[0])
        all_points: list[np.ndarray] = []
        all_inv_depth: list[np.ndarray] = []
        tracks_sum = 0
        inliers_sum = 0
        parallax_values: list[float] = []
        for reference in self._references:
            prev_pts, curr_pts = track_features(reference.gray, current_gray, self.config.max_features)
            tracks_sum += int(len(curr_pts))
            if len(curr_pts) < 8:
                continue
            pose = recover_relative_pose(prev_pts, curr_pts, camera_k)
            rotation, translation, prev_inliers, curr_inliers, inliers = pose
            if rotation is None or translation is None:
                continue
            points, inv_depth = triangulate_inverse_depth(
                prev_inliers,
                curr_inliers,
                camera_k,
                rotation,
                translation,
            )
            if len(points) < 8:
                continue
            inliers_sum += int(inliers)
            parallax_values.append(median_parallax(prev_inliers, curr_inliers))
            all_points.append(points)
            all_inv_depth.append(inv_depth)
        parallax = float(np.median(parallax_values)) if parallax_values else 0.0
        degrade_reason = self._degenerate_reason(tracks_sum, inliers_sum, parallax)
        points = np.vstack(all_points) if all_points else np.empty((0, 2), dtype=np.float32)
        inv_depth = np.concatenate(all_inv_depth) if all_inv_depth else np.empty((0,), dtype=np.float32)
        if len(points) < 8 or len(inv_depth) < 8:
            reason = degrade_reason or "insufficient_points"
            return self._fallback_depth(current_gray.shape, reason, tracks_sum, inliers_sum, parallax)
        dense, ok = sparse_to_dense(
            width=current_gray.shape[1],
            height=current_gray.shape[0],
            points=points,
            inv_depth=inv_depth,
            sigma=self.config.gaussian_sigma,
            use_umat=self._use_umat,
        )
        if not ok:
            return self._fallback_depth(current_gray.shape, "densify_failed", tracks_sum, inliers_sum, parallax)
        degraded = bool(degrade_reason)
        return dense, tracks_sum, inliers_sum, parallax, degraded, degrade_reason

    def _degenerate_reason(self, tracks: int, inliers: int, parallax: float) -> str:
        if tracks < self.config.min_tracks:
            return "low_texture"
        if inliers < self.config.min_inliers:
            return "pose_unstable"
        if parallax < self.config.min_parallax_px:
            return "low_parallax"
        return ""

    def _fallback_depth(
        self,
        shape: tuple[int, int],
        reason: str,
        tracks: int = 0,
        inliers: int = 0,
        parallax: float = 0.0,
    ) -> tuple[np.ndarray, int, int, float, bool, str]:
        if self._last_stable_depth is not None and self._last_stable_depth.shape == shape:
            return self._last_stable_depth.copy(), tracks, inliers, parallax, True, reason
        blank = np.zeros(shape, dtype=np.float32)
        return blank, tracks, inliers, parallax, True, reason

    def _update_temporal_state(self, depth: np.ndarray, degraded: bool) -> np.ndarray:
        if self._last_depth is not None:
            depth = temporal_smooth(depth, self._last_depth, self.config.smooth_alpha)
        self._last_depth = depth.copy()
        if not degraded:
            self._last_stable_depth = depth.copy()
        return depth

    def _build_output(
        self,
        packet: FramePacket,
        depth: np.ndarray,
        original_shape: tuple[int, int],
        tracks: int,
        inliers: int,
        parallax: float,
        degraded: bool,
        reason: str,
        started_at: float,
    ) -> DepthFrame:
        artifacts = _depth_artifacts(depth, packet)
        confidence = _confidence_score(
            tracks=tracks,
            inliers=inliers,
            parallax=parallax,
            min_tracks=self.config.min_tracks,
            min_inliers=self.config.min_inliers,
            min_parallax=self.config.min_parallax_px,
            degraded=degraded,
        )
        render = render_depth_image(
            depth=depth,
            output_shape=original_shape,
            colormap=self._colormap,
            overlay=self.overlay,
            packet=packet,
            confidence=confidence,
            parallax=parallax,
            dfm_fps=self._fps(),
            degraded=degraded,
            reason=reason,
        )
        process_ms = (time.perf_counter() - started_at) * 1000.0
        e2e_ms = max(0.0, (time.time() - packet.timestamp) * 1000.0)
        return DepthFrame(
            frame_id=packet.frame_id,
            timestamp=packet.timestamp,
            image_bytes=render,
            confidence=confidence,
            degraded=degraded,
            degrade_reason=reason,
            tracks=tracks,
            inliers=inliers,
            parallax_px=parallax,
            dfm_fps=self._fps(),
            process_ms=process_ms,
            e2e_ms=e2e_ms,
            artifacts=artifacts,
        )

    def _fallback_output(self, packet: FramePacket, reason: str, started_at: float) -> DepthFrame:
        blank = np.zeros((240, 320), dtype=np.float32)
        image = render_depth_image(
            depth=blank,
            output_shape=blank.shape,
            colormap=self._colormap,
            overlay=self.overlay,
            packet=packet,
            confidence=0.0,
            parallax=0.0,
            dfm_fps=self._fps(),
            degraded=True,
            reason=reason,
        )
        process_ms = (time.perf_counter() - started_at) * 1000.0
        e2e_ms = max(0.0, (time.time() - packet.timestamp) * 1000.0)
        return DepthFrame(
            frame_id=packet.frame_id,
            timestamp=packet.timestamp,
            image_bytes=image,
            confidence=0.0,
            degraded=True,
            degrade_reason=reason,
            tracks=0,
            inliers=0,
            parallax_px=0.0,
            dfm_fps=self._fps(),
            process_ms=process_ms,
            e2e_ms=e2e_ms,
            artifacts=_depth_artifacts(blank, packet),
        )

    def _touch_fps(self) -> None:
        now = time.time()
        if self._frame_count == 0:
            self._first_at = now
        self._frame_count += 1
        self._last_at = now

    def _fps(self) -> float:
        if self._frame_count <= 1:
            return 0.0
        elapsed = max(self._last_at - self._first_at, 1e-6)
        return self._frame_count / elapsed


def _decode_jpeg(payload: bytes) -> np.ndarray | None:
    if not payload:
        return None
    arr = np.frombuffer(payload, dtype=np.uint8)
    if arr.size == 0:
        return None
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def _confidence_score(
    tracks: int,
    inliers: int,
    parallax: float,
    min_tracks: int,
    min_inliers: int,
    min_parallax: float,
    degraded: bool,
) -> float:
    track_score = min(1.0, tracks / float(max(min_tracks, 1)))
    inlier_score = min(1.0, inliers / float(max(min_inliers, 1)))
    motion_score = min(1.0, parallax / float(max(min_parallax, 1e-6)))
    score = 0.2 * track_score + 0.5 * inlier_score + 0.3 * motion_score
    if degraded:
        score *= 0.5
    return float(max(0.0, min(score, 1.0)))


def _depth_artifacts(relative_inv_depth: np.ndarray, packet: FramePacket) -> DepthArtifacts:
    height, width = relative_inv_depth.shape
    return DepthArtifacts(
        relative_inv_depth=relative_inv_depth.astype(np.float32, copy=True),
        process_width=int(width),
        process_height=int(height),
        vio_orient=packet.vio_orient,
        vio_world_pos=packet.vio_world_pos,
        vio_world_vel=packet.vio_world_vel,
        vio_pose_valid=packet.vio_pose_valid,
        vio_pose_source=packet.vio_pose_source,
    )
