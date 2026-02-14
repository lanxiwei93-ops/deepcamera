"""Offline video-to-depth MP4 export via DfM."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any

import cv2  # type: ignore

from analysis.depth.dfm.config import DepthConfig
from analysis.depth.dfm.engine import DfmEngine
from analysis.depth.dfm.video_transcode import transcode_depth_video
from analysis.depth.dfm.video_writer import FfmpegPipeWriter, WriterConfig
from analysis.depth.monodepth2.runtime import Monodepth2Runtime


@dataclass(frozen=True)
class VideoDepthSummary:
    """Batch DfM export summary."""

    input_path: Path
    output_path: Path
    frames_total: int
    frames_written: int
    degraded_frames: int
    source_fps: float
    output_fps: float
    elapsed_s: float
    backend: str
    accel_device: str


class VideoDepthExportError(RuntimeError):
    """Raised when video depth export cannot continue."""

def export_video_depth_mp4(
    input_path: Path,
    output_path: Path,
    backend: str,
    config: DepthConfig,
    colormap: str,
    overlay: bool,
    fallback_fps: float,
    enforce_cuda: bool,
    show_progress: bool,
    ffmpeg_bin: str,
    infer_workers: int,
    infer_chunk: int,
    max_frames: int,
) -> VideoDepthSummary:
    """Run DfM depth inference for all frames and save an MP4 depth video."""
    started = time.perf_counter()
    source = _open_capture(input_path)
    try:
        source_fps = _capture_fps(source, fallback_fps)
        width, height = _capture_size(source)
        total = _effective_total_frames(_capture_frame_count(source), max_frames)
        writer = _open_writer(output_path, width, height, source_fps, ffmpeg_bin)
        main_error: Exception | None = None
        try:
            engine = _build_engine(backend, config, colormap, overlay)
            written, degraded, accel_device = transcode_depth_video(
                capture=source,
                writer=writer,
                engine=engine,
                total_frames=total,
                backend=backend,
                enforce_cuda=enforce_cuda,
                show_progress=show_progress,
                infer_workers=infer_workers,
                infer_chunk=infer_chunk,
                max_frames=max_frames,
                engine_device=_engine_device,
                assert_cuda=_assert_cuda_if_required,
            )
        except RuntimeError as exc:
            main_error = exc
            raise VideoDepthExportError(str(exc)) from exc
        finally:
            try:
                writer.close()
            except RuntimeError as exc:
                if main_error is None:
                    raise VideoDepthExportError(str(exc)) from exc
    finally:
        source.release()
    elapsed = time.perf_counter() - started
    return VideoDepthSummary(
        input_path=input_path,
        output_path=output_path,
        frames_total=total,
        frames_written=written,
        degraded_frames=degraded,
        source_fps=source_fps,
        output_fps=source_fps,
        elapsed_s=elapsed,
        backend=backend,
        accel_device=accel_device,
    )


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for DfM video export."""
    parser = argparse.ArgumentParser(description="Export MP4 depth video from input video using DfM")
    parser.add_argument("--input", required=True, help="Input video path")
    parser.add_argument("--output", required=True, help="Output .mp4 path")
    parser.add_argument("--backend", choices=["dfm", "monodepth2"], default="dfm", help="Depth inference backend")
    parser.add_argument("--fallback-fps", type=float, default=30.0, help="FPS used when source FPS is missing")
    parser.add_argument("--target-fps", type=float, default=15.0, help="DfM target FPS config value")
    parser.add_argument("--process-width", type=int, default=640, help="DfM process width")
    parser.add_argument("--colormap", choices=["turbo", "inferno", "jet", "viridis"], default="turbo")
    parser.add_argument(
        "--overlay",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Overlay runtime metrics on output depth frames",
    )
    parser.add_argument(
        "--hwaccel",
        choices=["auto", "none", "cuda", "ocl", "opencl"],
        default="auto",
        help="Acceleration preference for selected backend",
    )
    parser.add_argument(
        "--mono-model-name",
        default="mono+stereo_640x192",
        choices=[
            "mono_640x192",
            "stereo_640x192",
            "mono+stereo_640x192",
            "mono_no_pt_640x192",
            "stereo_no_pt_640x192",
            "mono+stereo_no_pt_640x192",
            "mono_1024x320",
            "stereo_1024x320",
            "mono+stereo_1024x320",
        ],
        help="Monodepth2 model preset (used when backend=monodepth2)",
    )
    parser.add_argument(
        "--mono-models-dir",
        default="stream_runtime/models/monodepth2",
        help="Monodepth2 model cache directory (used when backend=monodepth2)",
    )
    parser.add_argument(
        "--mono-force-cpu",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Force Monodepth2 CPU inference (used when backend=monodepth2)",
    )
    parser.add_argument(
        "--progress",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Show inference progress while processing frames",
    )
    parser.add_argument("--ffmpeg-bin", default="ffmpeg", help="FFmpeg binary path or command name")
    parser.add_argument("--infer-workers", type=int, default=6, help="Monodepth2 inference worker threads")
    parser.add_argument("--infer-chunk", type=int, default=16, help="Frames per chunk for threaded inference")
    parser.add_argument(
        "--full",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Encode all frames (default: process up to 1000 frames)",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint."""
    args = parse_args()
    input_path = Path(args.input).resolve()
    output_path = Path(args.output).resolve()
    _validate_paths(input_path, output_path)
    config = DepthConfig(
        target_fps=args.target_fps,
        process_width=args.process_width,
        hwaccel=args.hwaccel,
        mono_model_name=args.mono_model_name,
        mono_models_dir=str(Path(args.mono_models_dir).resolve()),
        mono_force_cpu=bool(args.mono_force_cpu),
    )
    summary = export_video_depth_mp4(
        input_path=input_path,
        output_path=output_path,
        backend=args.backend,
        config=config,
        colormap=args.colormap,
        overlay=bool(args.overlay),
        fallback_fps=args.fallback_fps,
        enforce_cuda=(args.hwaccel == "cuda"),
        show_progress=bool(args.progress),
        ffmpeg_bin=args.ffmpeg_bin,
        infer_workers=max(1, int(args.infer_workers)),
        infer_chunk=max(1, int(args.infer_chunk)),
        max_frames=0 if bool(args.full) else 1000,
    )
    print(_summary_text(summary))


def _validate_paths(input_path: Path, output_path: Path) -> None:
    if not input_path.exists() or not input_path.is_file():
        raise VideoDepthExportError(f"Input video not found: {input_path}")
    if output_path.suffix.lower() != ".mp4":
        raise VideoDepthExportError(f"Output must be .mp4: {output_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)


def _open_capture(input_path: Path) -> cv2.VideoCapture:
    capture = cv2.VideoCapture(str(input_path))
    if not capture.isOpened():
        raise VideoDepthExportError(f"Cannot open input video: {input_path}")
    return capture


def _open_writer(output_path: Path, width: int, height: int, fps: float, ffmpeg_bin: str) -> FfmpegPipeWriter:
    config = WriterConfig(ffmpeg_bin=ffmpeg_bin, prefer_nvenc=True)
    try:
        return FfmpegPipeWriter(output_path=output_path, width=width, height=height, fps=fps, config=config)
    except RuntimeError as exc:
        raise VideoDepthExportError(f"Cannot create ffmpeg writer: {exc}") from exc


def _capture_fps(capture: cv2.VideoCapture, fallback_fps: float) -> float:
    source_fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    if source_fps <= 1e-3:
        return max(float(fallback_fps), 1.0)
    return source_fps


def _capture_size(capture: cv2.VideoCapture) -> tuple[int, int]:
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    if width <= 0 or height <= 0:
        raise VideoDepthExportError("Input video has invalid frame size")
    return width, height


def _capture_frame_count(capture: cv2.VideoCapture) -> int:
    return max(int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0), 0)


def _effective_total_frames(source_total: int, max_frames: int) -> int:
    if max_frames > 0 and source_total > 0:
        return min(source_total, max_frames)
    if max_frames > 0:
        return max_frames
    return source_total


def _build_engine(backend: str, config: DepthConfig, colormap: str, overlay: bool) -> Any:
    if backend == "monodepth2":
        return _build_monodepth2_runtime(config)
    return DfmEngine(config=config, colormap=colormap, overlay=overlay)


def _engine_device(engine: Any) -> str:
    status = _read_engine_status(engine)
    if status is None:
        return "cpu"
    if not isinstance(status, dict):
        return "cpu"
    device = str(status.get("device", "")).strip().lower()
    if device:
        return device
    return str(status.get("effective", "cpu")).strip().lower() or "cpu"


def _read_engine_status(engine: Any) -> dict[str, Any] | None:
    if hasattr(engine, "accel_status"):
        try:
            value = engine.accel_status()
            if isinstance(value, dict):
                return value
        except Exception:  # noqa: BLE001
            return None
    if hasattr(engine, "status"):
        try:
            value = engine.status()
            if isinstance(value, dict):
                return value
        except Exception:  # noqa: BLE001
            return None
    return None


def _build_monodepth2_runtime(config: DepthConfig) -> Monodepth2Runtime:
    runtime = Monodepth2Runtime(
        model_name=config.mono_model_name,
        models_dir=Path(config.mono_models_dir),
        force_cpu=bool(config.mono_force_cpu),
    )
    if not runtime.initialize():
        raise VideoDepthExportError(f"monodepth2_init_failed:{runtime.reason}")
    return runtime


def _assert_cuda_if_required(enforce_cuda: bool, accel_device: str, backend: str) -> None:
    if not enforce_cuda:
        return
    if "cuda" in accel_device:
        return
    raise VideoDepthExportError(
        f"CUDA requested but not active for backend={backend}; effective_device={accel_device}. "
        "For CUDA inference, use --backend monodepth2 and a CUDA-enabled torch runtime."
    )


def _summary_text(summary: VideoDepthSummary) -> str:
    degraded_ratio = summary.degraded_frames / float(summary.frames_written) if summary.frames_written > 0 else 0.0
    lines = [
        "[dfm-video] export finished",
        f"input: {summary.input_path}",
        f"output: {summary.output_path}",
        f"backend: {summary.backend}",
        f"device: {summary.accel_device}",
        f"frames: {summary.frames_written}/{summary.frames_total}",
        f"fps: src={summary.source_fps:.3f}, out={summary.output_fps:.3f}",
        f"degraded: {summary.degraded_frames} ({degraded_ratio:.2%})",
        f"elapsed: {summary.elapsed_s:.3f}s",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
