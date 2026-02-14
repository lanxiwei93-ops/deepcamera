"""FFmpeg-backed video frame writer."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import shutil
import subprocess
from typing import IO

import numpy as np

_PROBE_SIZE = "1920x1080"


@dataclass(frozen=True)
class WriterConfig:
    """Runtime options for FFmpeg video output."""

    ffmpeg_bin: str = "ffmpeg"
    prefer_nvenc: bool = True
    prefer_qsv: bool = True
    prefer_amf: bool = True
    quality_crf: int = 20


class FfmpegPipeWriter:
    """Write BGR frames to MP4 through FFmpeg stdin."""

    def __init__(
        self,
        output_path: Path,
        width: int,
        height: int,
        fps: float,
        config: WriterConfig | None = None,
    ) -> None:
        cfg = config or WriterConfig()
        self._output_path = Path(output_path)
        self._width = int(width)
        self._height = int(height)
        self._fps = float(max(fps, 1.0))
        self._ffmpeg_bin = _resolve_ffmpeg_bin(cfg.ffmpeg_bin)
        self._encoder = _select_encoder(
            ffmpeg_bin=self._ffmpeg_bin,
            prefer_nvenc=cfg.prefer_nvenc,
            prefer_qsv=cfg.prefer_qsv,
            prefer_amf=cfg.prefer_amf,
        )
        self._process = _spawn_ffmpeg(
            ffmpeg_bin=self._ffmpeg_bin,
            encoder=self._encoder,
            output_path=self._output_path,
            width=self._width,
            height=self._height,
            fps=self._fps,
            quality_crf=int(cfg.quality_crf),
        )
        self._stdin = self._process.stdin
        if self._stdin is None:
            raise RuntimeError("ffmpeg stdin is unavailable")
        self._closed = False

    def write(self, frame: np.ndarray) -> None:
        """Write one BGR frame."""
        if self._closed:
            raise RuntimeError("ffmpeg writer already closed")
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise RuntimeError("expected BGR frame with 3 channels")
        if frame.shape[0] != self._height or frame.shape[1] != self._width:
            raise RuntimeError(f"frame size mismatch: expected {self._width}x{self._height}")
        try:
            self._stdin.write(frame.tobytes())
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"ffmpeg pipe write failed: {exc}") from exc

    def close(self) -> None:
        """Flush and terminate FFmpeg."""
        if self._closed:
            return
        self._closed = True
        err_text = ""
        try:
            self._stdin.close()
            _, stderr = self._process.communicate(timeout=120)
            err_text = (stderr or b"").decode("utf-8", errors="ignore").strip()
        except subprocess.TimeoutExpired:
            self._process.kill()
            _, stderr = self._process.communicate()
            err_text = (stderr or b"").decode("utf-8", errors="ignore").strip()
        if self._process.returncode not in (0, None):
            tail = _tail(err_text, 400)
            raise RuntimeError(f"ffmpeg exited with code {self._process.returncode}: {tail}")


def _resolve_ffmpeg_bin(candidate: str) -> str:
    raw = (candidate or "ffmpeg").strip()
    if Path(raw).exists():
        return raw
    found = shutil.which(raw)
    if found:
        return found
    raise RuntimeError(f"ffmpeg binary not found: {raw}")


def _select_encoder(
    ffmpeg_bin: str,
    prefer_nvenc: bool,
    prefer_qsv: bool,
    prefer_amf: bool,
) -> str:
    if prefer_nvenc and _has_encoder(ffmpeg_bin, "h264_nvenc") and _nvenc_runtime_ready(ffmpeg_bin):
        return "h264_nvenc"
    if prefer_qsv and _has_encoder(ffmpeg_bin, "h264_qsv") and _qsv_runtime_ready(ffmpeg_bin):
        return "h264_qsv"
    if prefer_amf and _has_encoder(ffmpeg_bin, "h264_amf") and _amf_runtime_ready(ffmpeg_bin):
        return "h264_amf"
    return "libx264"


def _has_encoder(ffmpeg_bin: str, encoder_name: str) -> bool:
    cmd = [ffmpeg_bin, "-hide_banner", "-loglevel", "error", "-encoders"]
    try:
        result = subprocess.run(cmd, check=True, capture_output=True, timeout=15)
    except Exception:  # noqa: BLE001
        return False
    text = (result.stdout or b"").decode("utf-8", errors="ignore")
    return encoder_name in text


def _nvenc_runtime_ready(ffmpeg_bin: str) -> bool:
    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"color=size={_PROBE_SIZE}:rate=1:color=black",
        "-frames:v",
        "1",
        "-c:v",
        "h264_nvenc",
        "-f",
        "null",
        "-",
    ]
    try:
        result = subprocess.run(cmd, check=False, capture_output=True, timeout=20)
    except Exception:  # noqa: BLE001
        return False
    return result.returncode == 0


def _qsv_runtime_ready(ffmpeg_bin: str) -> bool:
    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"color=size={_PROBE_SIZE}:rate=1:color=black",
        "-frames:v",
        "1",
        "-c:v",
        "h264_qsv",
        "-f",
        "null",
        "-",
    ]
    try:
        result = subprocess.run(cmd, check=False, capture_output=True, timeout=20)
    except Exception:  # noqa: BLE001
        return False
    return result.returncode == 0


def _amf_runtime_ready(ffmpeg_bin: str) -> bool:
    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"color=size={_PROBE_SIZE}:rate=1:color=black",
        "-frames:v",
        "1",
        "-c:v",
        "h264_amf",
        "-f",
        "null",
        "-",
    ]
    try:
        result = subprocess.run(cmd, check=False, capture_output=True, timeout=20)
    except Exception:  # noqa: BLE001
        return False
    return result.returncode == 0


def _spawn_ffmpeg(
    ffmpeg_bin: str,
    encoder: str,
    output_path: Path,
    width: int,
    height: int,
    fps: float,
    quality_crf: int,
) -> subprocess.Popen[bytes]:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    common = [
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{width}x{height}",
        "-r",
        f"{fps:.6f}",
        "-i",
        "-",
        "-an",
        "-pix_fmt",
        "yuv420p",
    ]
    if encoder == "h264_nvenc":
        codec = ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "23", "-rc", "vbr_hq", "-b:v", "0"]
    elif encoder == "h264_qsv":
        codec = ["-c:v", "h264_qsv", "-global_quality", "24", "-look_ahead", "0"]
    elif encoder == "h264_amf":
        codec = ["-c:v", "h264_amf", "-quality", "balanced", "-rc", "cqp", "-qp_i", "23", "-qp_p", "23"]
    else:
        codec = ["-c:v", "libx264", "-preset", "veryfast", "-crf", str(max(quality_crf, 0))]
    cmd = [*common, *codec, str(output_path)]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def _tail(text: str, max_len: int) -> str:
    if len(text) <= max_len:
        return text
    return text[-max_len:]
