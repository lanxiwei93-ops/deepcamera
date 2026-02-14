"""Realtime Monodepth2 inference engine."""

from __future__ import annotations

import time
from pathlib import Path

import cv2  # type: ignore
import numpy as np

from analysis.depth.dfm.config import DepthConfig
from analysis.depth.dfm.render import render_depth_image, resolve_colormap
from analysis.depth.dfm.types import DepthArtifacts, DepthFrame, FramePacket
from analysis.depth.monodepth2.runtime import Monodepth2Runtime


class Monodepth2Engine:
    """Estimate dense relative inverse depth per frame with Monodepth2."""

    def __init__(self, config: DepthConfig, colormap: str = "turbo", overlay: bool = True) -> None:
        self.config = config.normalized()
        self.overlay = bool(overlay)
        self._colormap = resolve_colormap((colormap or "turbo").strip().lower())
        self._frame_count = 0
        self._first_at = 0.0
        self._last_at = 0.0
        self._runtime = Monodepth2Runtime(
            model_name=self.config.mono_model_name,
            models_dir=Path(self.config.mono_models_dir),
            force_cpu=self.config.mono_force_cpu,
        )

    def accel_status(self) -> dict[str, object]:
        """Return runtime/device status."""
        status = self._runtime.status()
        status["backend"] = "monodepth2_torch"
        return status

    def process(self, packet: FramePacket) -> DepthFrame:
        """Run Monodepth2 on a frame and return rendered outputs."""
        started_at = time.perf_counter()
        image = _decode_jpeg(packet.jpeg_bytes)
        if image is None:
            return self._fallback(packet, "decode_failed", started_at)
        try:
            inv_depth = self._runtime.infer_inverse_depth(image)
        except Exception as exc:  # noqa: BLE001
            return self._fallback(packet, f"infer_failed:{exc}", started_at)
        if inv_depth.size == 0:
            return self._fallback(packet, "empty_depth", started_at)
        self._touch_fps()
        confidence = _confidence_from_depth(inv_depth)
        rendered = render_depth_image(
            depth=inv_depth,
            output_shape=image.shape[:2],
            colormap=self._colormap,
            overlay=self.overlay,
            packet=packet,
            confidence=confidence,
            parallax=0.0,
            dfm_fps=self._fps(),
            degraded=False,
            reason="",
        )
        process_ms = (time.perf_counter() - started_at) * 1000.0
        e2e_ms = max(0.0, (time.time() - packet.timestamp) * 1000.0)
        return DepthFrame(
            frame_id=packet.frame_id,
            timestamp=packet.timestamp,
            image_bytes=rendered,
            confidence=confidence,
            degraded=False,
            degrade_reason="",
            tracks=0,
            inliers=0,
            parallax_px=0.0,
            dfm_fps=self._fps(),
            process_ms=process_ms,
            e2e_ms=e2e_ms,
            artifacts=_depth_artifacts(inv_depth, packet),
        )

    def _fallback(self, packet: FramePacket, reason: str, started_at: float) -> DepthFrame:
        blank = np.zeros((240, 320), dtype=np.float32)
        rendered = render_depth_image(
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
            image_bytes=rendered,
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
    array = np.frombuffer(payload, dtype=np.uint8)
    if array.size == 0:
        return None
    return cv2.imdecode(array, cv2.IMREAD_COLOR)


def _confidence_from_depth(inv_depth: np.ndarray) -> float:
    valid = inv_depth[inv_depth > 0.0]
    if valid.size < 16:
        return 0.0
    spread = float(np.std(valid))
    occupancy = min(1.0, valid.size / float(inv_depth.size))
    return float(max(0.0, min(0.5 * occupancy + 0.5 * min(spread * 3.0, 1.0), 1.0)))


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
