"""Depth render helpers for acceptance output."""

from __future__ import annotations

import cv2  # type: ignore
import numpy as np

from analysis.depth.dfm.types import FramePacket


def resolve_colormap(name: str) -> int:
    mapping = {
        "turbo": cv2.COLORMAP_TURBO,
        "inferno": cv2.COLORMAP_INFERNO,
        "jet": cv2.COLORMAP_JET,
        "viridis": cv2.COLORMAP_VIRIDIS,
    }
    return mapping.get(name, cv2.COLORMAP_TURBO)


def render_depth_image(
    depth: np.ndarray,
    output_shape: tuple[int, int],
    colormap: int,
    overlay: bool,
    packet: FramePacket,
    confidence: float,
    parallax: float,
    dfm_fps: float,
    degraded: bool,
    reason: str,
) -> bytes:
    output_h, output_w = output_shape
    resized = cv2.resize(depth, (output_w, output_h), interpolation=cv2.INTER_LINEAR)
    gray = np.clip(resized * 255.0, 0, 255).astype(np.uint8)
    color = cv2.applyColorMap(gray, colormap)
    if overlay:
        draw_overlay(color, packet, confidence, parallax, dfm_fps, degraded, reason)
    ok, encoded = cv2.imencode(".jpg", color, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if not ok:
        return b""
    return encoded.tobytes()


def draw_overlay(
    image: np.ndarray,
    packet: FramePacket,
    confidence: float,
    parallax: float,
    dfm_fps: float,
    degraded: bool,
    reason: str,
) -> None:
    state = "DEGRADED" if degraded else "STABLE"
    if degraded and reason:
        state = f"{state}:{reason}"
    lines = [
        f"conf {confidence:.2f}  parallax {parallax:.2f}px",
        f"dfm_fps {dfm_fps:.1f}  {state}",
        f"vio_age {packet.vio_age_ms:.1f}ms",
        f"gyro {_fmt_vec3(packet.vio_gyro)}",
        f"acc  {_fmt_vec3(packet.vio_accel)}",
        f"rot  {_fmt_vec3(packet.vio_orient)}",
    ]
    for idx, line in enumerate(lines):
        y = 28 + idx * 28
        cv2.putText(image, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (8, 8, 8), 3, cv2.LINE_AA)
        cv2.putText(image, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (245, 245, 245), 1, cv2.LINE_AA)


def _fmt_vec3(value: tuple[float, float, float]) -> str:
    return f"[{value[0]:.2f},{value[1]:.2f},{value[2]:.2f}]"
