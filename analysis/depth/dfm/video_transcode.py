"""Video transcode loops for depth export."""

from __future__ import annotations

import time
import sys
from typing import Any, Callable

import cv2  # type: ignore
import numpy as np

from analysis.depth.dfm.types import FramePacket
from analysis.depth.dfm.video_monodepth2_parallel import transcode_monodepth2_video

EngineDeviceFn = Callable[[Any], str]
AssertCudaFn = Callable[[bool, str, str], None]


def transcode_depth_video(
    capture: cv2.VideoCapture,
    writer: Any,
    engine: Any,
    total_frames: int,
    backend: str,
    enforce_cuda: bool,
    show_progress: bool,
    infer_workers: int,
    infer_chunk: int,
    max_frames: int,
    engine_device: EngineDeviceFn,
    assert_cuda: AssertCudaFn,
) -> tuple[int, int, str]:
    if backend == "monodepth2":
        return transcode_monodepth2_video(
            capture,
            writer,
            engine,
            total_frames,
            enforce_cuda,
            show_progress,
            infer_workers,
            infer_chunk,
            max_frames,
            engine_device,
            assert_cuda,
            _ProgressPrinter,
            _inverse_depth_to_bgr,
        )
    return _transcode_dfm_video(
        capture,
        writer,
        engine,
        total_frames,
        backend,
        enforce_cuda,
        show_progress,
        max_frames,
        engine_device,
        assert_cuda,
    )


def _transcode_dfm_video(
    capture: cv2.VideoCapture,
    writer: Any,
    engine: Any,
    total_frames: int,
    backend: str,
    enforce_cuda: bool,
    show_progress: bool,
    max_frames: int,
    engine_device: EngineDeviceFn,
    assert_cuda: AssertCudaFn,
) -> tuple[int, int, str]:
    frame_id = 0
    degraded = 0
    accel_device = "cpu"
    cuda_checked = False
    progress = _ProgressPrinter(total_frames, show_progress)
    while max_frames <= 0 or frame_id < max_frames:
        ok, frame = capture.read()
        if not ok:
            break
        packet = _frame_packet_from_bgr(frame_id, frame)
        depth = engine.process(packet)
        accel_device = engine_device(engine)
        if enforce_cuda and not cuda_checked:
            assert_cuda(True, accel_device, backend)
            cuda_checked = True
        writer.write(_decode_jpeg_to_bgr(depth.image_bytes, frame.shape))
        degraded += int(depth.degraded)
        frame_id += 1
        progress.update(frame_id, accel_device)
    progress.finish(frame_id, accel_device)
    if frame_id == 0:
        raise RuntimeError("Input video has no readable frames")
    return frame_id, degraded, accel_device


class _ProgressPrinter:
    """Lightweight CLI progress printer."""

    def __init__(self, total: int, enabled: bool) -> None:
        self.total = max(int(total), 0)
        self.enabled = bool(enabled)
        self._last_emit_at = 0.0
        self._use_carriage = bool(getattr(sys.stdout, "isatty", lambda: False)())

    def update(self, done: int, device: str) -> None:
        if not self.enabled:
            return
        now = time.perf_counter()
        if done > 0 and now - self._last_emit_at < 0.2:
            return
        self._last_emit_at = now
        self._safe_print(_progress_text(done, self.total, device), carriage=self._use_carriage)

    def finish(self, done: int, device: str) -> None:
        if self.enabled:
            self._safe_print(_progress_text(done, self.total, device), carriage=False)

    def _safe_print(self, text: str, carriage: bool) -> None:
        try:
            if carriage:
                print(text, end="\r", flush=True)
            else:
                print(text, flush=True)
        except OSError:
            self.enabled = False


def _progress_text(done: int, total: int, device: str) -> str:
    if total > 0:
        pct = (done / float(total)) * 100.0
        return f"[dfm-video] progress {done}/{total} ({pct:.1f}%) device={device}"
    return f"[dfm-video] progress {done} frames device={device}"


def _inverse_depth_to_bgr(inv_depth: np.ndarray, output_shape: tuple[int, int]) -> np.ndarray:
    if inv_depth.ndim != 2 or inv_depth.size == 0:
        return np.zeros((output_shape[0], output_shape[1], 3), dtype=np.uint8)
    resized = cv2.resize(inv_depth, (output_shape[1], output_shape[0]), interpolation=cv2.INTER_LINEAR)
    gray = np.clip(resized * 255.0, 0, 255).astype(np.uint8)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def _frame_packet_from_bgr(frame_id: int, frame: np.ndarray) -> FramePacket:
    ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    if not ok:
        raise RuntimeError(f"JPEG encode failed at frame {frame_id}")
    return FramePacket(frame_id=frame_id, timestamp=time.time(), jpeg_bytes=encoded.tobytes())


def _decode_jpeg_to_bgr(payload: bytes, source_shape: tuple[int, ...]) -> np.ndarray:
    if payload:
        data = np.frombuffer(payload, dtype=np.uint8)
        if data.size > 0:
            frame = cv2.imdecode(data, cv2.IMREAD_COLOR)
            if frame is not None:
                return frame
    return np.zeros((source_shape[0], source_shape[1], 3), dtype=np.uint8)
