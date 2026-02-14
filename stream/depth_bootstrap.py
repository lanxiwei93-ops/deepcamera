"""Depth service wiring helpers."""

from __future__ import annotations

import argparse
from pathlib import Path

from analysis.depth.dfm.config import DepthConfig
from analysis.depth.map.config import PointCloudConfig
from analysis.depth.map.writer import PointCloudWriter
from stream.source import StreamState


def build_depth_service(args: argparse.Namespace, runtime_dir: Path) -> object | None:
    """Build depth service with point-cloud persistence."""
    if not args.depth_enable:
        return None
    try:
        from analysis.depth.service import DepthService
    except ModuleNotFoundError as exc:
        missing = exc.name or "dependency"
        package = _install_hint_for_module(missing)
        print(f"DEPTH SERVICE DISABLED: missing dependency '{missing}' (pip install {package})")
        return None
    depth_config = DepthConfig(
        target_fps=args.depth_target_fps,
        process_width=args.depth_process_width,
        queue_size=64,
        hwaccel=args.depth_hwaccel,
        mono_model_name=args.depth_mono_model_name,
        mono_models_dir=str((runtime_dir / "models" / "monodepth2").resolve()),
        mono_force_cpu=bool(args.depth_mono_force_cpu),
    )
    pointcloud_config = PointCloudConfig(output_dir=runtime_dir / "pointcloud")
    writer = PointCloudWriter(pointcloud_config)
    return DepthService(
        config=depth_config,
        colormap=args.depth_colormap,
        overlay=bool(args.depth_overlay),
        pointcloud_writer=writer,
    )


def bind_depth_callback(state: StreamState, depth_service: object):
    """Build decoder callback for depth enqueueing."""

    def _callback(frame_id: int, timestamp: float, jpeg_bytes: bytes) -> None:
        sample = state.nearest_vio(timestamp, max_delta_s=0.12)
        if hasattr(depth_service, "push_frame_with_vio"):
            depth_service.push_frame_with_vio(frame_id, timestamp, jpeg_bytes, sample)

    return _callback


def _install_hint_for_module(module_name: str) -> str:
    if module_name == "cv2":
        return "opencv-python"
    return module_name
