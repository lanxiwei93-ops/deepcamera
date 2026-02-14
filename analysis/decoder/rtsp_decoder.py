"""Decode RTSP stream into latest JPEG frame."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

try:
    import cv2  # type: ignore
except ImportError:  # pragma: no cover
    cv2 = None


class RtspFrameDecoder:
    """Read frames from RTSP and keep latest decoded image."""

    def __init__(
        self,
        rtsp_url: str,
        output_dir: Path,
        output_fps: float = 10.0,
        jpeg_quality: int = 80,
    ) -> None:
        self.rtsp_url = rtsp_url
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.output_path = self.output_dir / "latest_0.jpg"
        self.output_fps = max(output_fps, 0.1)
        self.jpeg_quality = max(10, min(jpeg_quality, 100))
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._running = False
        self._frame_count = 0
        self._first_at = 0.0
        self._last_at = 0.0
        self._last_emit_at = 0.0
        self._last_error = ""

    def start(self) -> None:
        """Start decoder thread."""
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Stop decoder thread."""
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2)

    def status(self) -> dict[str, Any]:
        """Return decoder state and metrics."""
        with self._lock:
            return {
                "running": self._running,
                "rtsp_url": self.rtsp_url,
                "frame_count": self._frame_count,
                "fps": round(self._fps(), 2),
                "latest_frame_path": str(self.output_path),
                "last_frame_at": self._last_at,
                "last_error": self._last_error,
                "cv2_ready": cv2 is not None,
            }

    def _run(self) -> None:
        if cv2 is None:
            self._set_error("opencv-python not installed")
            return
        self._set_running(True)
        try:
            self._loop_capture()
        finally:
            self._set_running(False)

    def _loop_capture(self) -> None:
        retry_delay = 1.0
        while not self._stop_event.is_set():
            capture = cv2.VideoCapture(self.rtsp_url, cv2.CAP_FFMPEG)
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if not capture.isOpened():
                self._set_error(f"cannot open rtsp: {self.rtsp_url}")
                time.sleep(retry_delay)
                retry_delay = min(retry_delay * 1.5, 5.0)
                continue
            retry_delay = 1.0
            self._read_until_disconnect(capture)
            capture.release()
            time.sleep(retry_delay)
            retry_delay = min(retry_delay * 1.5, 5.0)

    def _read_until_disconnect(self, capture: Any) -> None:
        while not self._stop_event.is_set():
            ok, frame = capture.read()
            if not ok or frame is None:
                self._set_error("stream read failed")
                return
            if not self._should_emit():
                continue
            ok, encoded = cv2.imencode(
                ".jpg",
                frame,
                [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality],
            )
            if not ok:
                self._set_error("jpeg encode failed")
                continue
            try:
                self.output_path.write_bytes(encoded.tobytes())
            except OSError as exc:
                self._set_error(f"write failed: {exc}")
                continue
            self._touch_frame()

    def _should_emit(self) -> bool:
        now = time.time()
        interval = 1.0 / self.output_fps
        if now - self._last_emit_at < interval:
            return False
        self._last_emit_at = now
        return True

    def _touch_frame(self) -> None:
        now = time.time()
        with self._lock:
            if self._frame_count == 0:
                self._first_at = now
            self._frame_count += 1
            self._last_at = now
            self._last_error = ""

    def _set_error(self, message: str) -> None:
        with self._lock:
            self._last_error = message

    def _set_running(self, running: bool) -> None:
        with self._lock:
            self._running = running

    def _fps(self) -> float:
        if self._frame_count <= 1:
            return 0.0
        elapsed = max(self._last_at - self._first_at, 1e-6)
        return self._frame_count / elapsed
