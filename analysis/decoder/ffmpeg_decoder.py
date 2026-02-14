"""Decode RTSP stream into latest JPEG frames with ffmpeg."""

from __future__ import annotations

import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Callable

FrameCallback = Callable[[int, float, bytes], None]


class FfmpegFrameDecoder:
    """Use ffmpeg mjpeg pipe and keep latest frame in memory + disk slots."""

    def __init__(
        self,
        rtsp_url: str,
        output_dir: Path,
        ffmpeg_bin: str = "ffmpeg",
        jpeg_quality: int = 4,
        hwaccel: str = "auto",
    ) -> None:
        self.rtsp_url = rtsp_url
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._slots = [self.output_dir / "latest_0.jpg", self.output_dir / "latest_1.jpg"]
        self.output_path = self._slots[0]
        self.ffmpeg_bin = ffmpeg_bin
        self.jpeg_quality = max(2, min(jpeg_quality, 31))
        self.hwaccel = hwaccel.strip().lower()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._running = False
        self._frame_count = 0
        self._first_at = 0.0
        self._last_at = 0.0
        self._last_error = ""
        self._slot_index = 0
        self._latest_frame_bytes = b""
        self._latest_frame_id = -1
        self._frame_callback: FrameCallback | None = None
        self._available_hwaccels: set[str] | None = None
        self._effective_hwaccel = "none"

    def register_frame_callback(self, callback: FrameCallback | None) -> None:
        """Register callback for each decoded frame."""
        with self._lock:
            self._frame_callback = callback

    def latest_jpeg_snapshot(self) -> bytes:
        """Return latest frame bytes from memory."""
        with self._lock:
            return self._latest_frame_bytes

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2)

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "running": self._running,
                "rtsp_url": self.rtsp_url,
                "frame_count": self._frame_count,
                "fps": round(self._fps(), 2),
                "latest_frame_path": str(self.output_path),
                "latest_frame_id": self._latest_frame_id,
                "last_frame_at": self._last_at,
                "last_error": self._last_error,
                "backend": "ffmpeg",
                "ffmpeg": self._resolve_ffmpeg() is not None,
                "hwaccel": self.hwaccel,
                "hwaccel_effective": self._effective_hwaccel,
            }

    def _run(self) -> None:
        ffmpeg = self._resolve_ffmpeg()
        if ffmpeg is None:
            self._set_error(f"ffmpeg not found: {self.ffmpeg_bin}")
            return
        self._set_running(True)
        try:
            self._supervise_loop(ffmpeg)
        finally:
            self._set_running(False)

    def _supervise_loop(self, ffmpeg: str) -> None:
        retry_delay = 1.0
        while not self._stop_event.is_set():
            command = self._build_cmd(ffmpeg)
            try:
                proc = subprocess.Popen(
                    command,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                )
            except OSError as exc:
                self._set_error(f"ffmpeg start failed: {exc}")
                time.sleep(retry_delay)
                retry_delay = min(retry_delay * 1.5, 5.0)
                continue
            retry_delay = 1.0
            self._consume_pipe(proc)
            if self._stop_event.is_set():
                break
            time.sleep(retry_delay)
            retry_delay = min(retry_delay * 1.5, 5.0)

    def _consume_pipe(self, proc: subprocess.Popen[bytes]) -> None:
        if proc.stdout is None:
            self._set_error("ffmpeg stdout unavailable")
            return
        buffer = bytearray()
        while not self._stop_event.is_set():
            chunk = proc.stdout.read(65536)
            if not chunk:
                break
            buffer.extend(chunk)
            self._extract_frames(buffer)
        if self._stop_event.is_set() and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2)
            return
        stderr = b""
        if proc.stderr:
            stderr = proc.stderr.read().strip()
        if stderr:
            self._set_error(stderr.decode("utf-8", errors="ignore").splitlines()[-1])
        else:
            self._set_error(f"ffmpeg exited with code {proc.returncode}")

    def _extract_frames(self, buffer: bytearray) -> None:
        start_marker = b"\xff\xd8"
        end_marker = b"\xff\xd9"
        while True:
            start = buffer.find(start_marker)
            if start < 0:
                if len(buffer) > 1:
                    del buffer[:-1]
                return
            end = buffer.find(end_marker, start + 2)
            if end < 0:
                if start > 0:
                    del buffer[:start]
                return
            frame = bytes(buffer[start : end + 2])
            del buffer[: end + 2]
            self._write_slot(frame)

    def _write_slot(self, frame: bytes) -> None:
        slot = self._slots[self._slot_index]
        try:
            slot.write_bytes(frame)
        except OSError as exc:
            self._set_error(f"write failed: {exc}")
            return
        callback = self._touch_frame(slot, frame)
        if callback:
            self._emit_callback(callback, frame)

    def _touch_frame(self, slot: Path, frame: bytes) -> FrameCallback | None:
        now = time.time()
        with self._lock:
            if self._frame_count == 0:
                self._first_at = now
            self._frame_count += 1
            self._last_at = now
            self.output_path = slot
            self._slot_index = (self._slot_index + 1) % len(self._slots)
            self._last_error = ""
            self._latest_frame_bytes = frame
            self._latest_frame_id = self._frame_count
            return self._frame_callback

    def _emit_callback(self, callback: FrameCallback, frame: bytes) -> None:
        with self._lock:
            frame_id = self._latest_frame_id
            frame_time = self._last_at
        try:
            callback(frame_id, frame_time, frame)
        except Exception as exc:  # noqa: BLE001
            self._set_error(f"frame callback failed: {exc}")

    def _build_cmd(self, ffmpeg: str) -> list[str]:
        cmd = [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-rtsp_transport",
            "tcp",
            "-fflags",
            "nobuffer",
            "-flags",
            "low_delay",
        ]
        hwaccel = self._resolve_hwaccel(ffmpeg)
        if hwaccel:
            cmd.extend(["-hwaccel", hwaccel])
        cmd.extend(
            [
                "-i",
                self.rtsp_url,
                "-an",
                "-q:v",
                str(self.jpeg_quality),
                "-f",
                "mjpeg",
                "-",
            ]
        )
        return cmd

    def _resolve_hwaccel(self, ffmpeg: str) -> str:
        if not self.hwaccel or self.hwaccel == "none":
            self._effective_hwaccel = "none"
            return ""
        if self.hwaccel != "auto":
            self._effective_hwaccel = self.hwaccel
            return self.hwaccel
        available = self._query_hwaccels(ffmpeg)
        for name in ("cuda", "d3d11va", "qsv", "dxva2"):
            if name in available:
                self._effective_hwaccel = name
                return name
        self._effective_hwaccel = "none"
        return ""

    def _query_hwaccels(self, ffmpeg: str) -> set[str]:
        if self._available_hwaccels is not None:
            return self._available_hwaccels
        try:
            output = subprocess.check_output(
                [ffmpeg, "-hide_banner", "-hwaccels"],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=3,
            )
        except (OSError, subprocess.SubprocessError):
            self._available_hwaccels = set()
            return self._available_hwaccels
        values = {
            line.strip().lower()
            for line in output.splitlines()
            if line.strip() and not line.lower().startswith("hardware")
        }
        self._available_hwaccels = values
        return values

    def _resolve_ffmpeg(self) -> str | None:
        path = Path(self.ffmpeg_bin)
        if path.is_file():
            return str(path)
        return shutil.which(self.ffmpeg_bin)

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
