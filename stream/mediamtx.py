"""MediaMTX process management."""

from __future__ import annotations

import re
import socket
import shutil
import subprocess
import time
from pathlib import Path


DEFAULT_CONFIG = """logLevel: info
rtsp: yes
rtspTransports: [tcp]
rtspAddress: :8554
rtspsAddress: :8322
rtpAddress: :10000
rtcpAddress: :10001
rtmp: yes
hls: yes
webrtc: yes
webrtcAddress: :8889
webrtcLocalUDPAddress: :8189
pathDefaults:
  source: publisher
paths:
  all_others:
    source: publisher
"""


class MediaMTXRunner:
    """Start/stop local MediaMTX server when available."""

    def __init__(
        self,
        runtime_dir: Path,
        binary: str = "mediamtx",
        stream_name: str = "deepcamera",
    ) -> None:
        self.runtime_dir = runtime_dir
        self.binary = binary
        self.stream_name = stream_name
        self.process: subprocess.Popen[str] | None = None
        self.config_path = self.runtime_dir / "mediamtx.yml"
        self._resolved_binary: str | None = None

    def start(self) -> tuple[bool, str]:
        self.runtime_dir.mkdir(parents=True, exist_ok=True)
        resolved_binary = self._resolve_binary_path()
        if not resolved_binary:
            return False, f"MediaMTX not found: {self.binary}"
        self._ensure_config()
        rtsp_port = self._configured_tcp_port("rtspAddress", 8554)
        if self._is_local_rtsp_ready(rtsp_port):
            return True, f"MediaMTX reused existing RTSP listener on 127.0.0.1:{rtsp_port}"
        cmd = [resolved_binary, str(self.config_path)]
        self.process = subprocess.Popen(cmd)
        time.sleep(0.6)
        if self.process.poll() is not None:
            return (
                False,
                "MediaMTX exited during startup; check port conflicts/logs "
                f"(binary: {resolved_binary}, config: {self.config_path})",
            )
        return True, f"MediaMTX started: {resolved_binary} (config: {self.config_path})"

    def stop(self) -> None:
        if self.process and self.process.poll() is None:
            self.process.terminate()
            self.process.wait(timeout=5)

    def _resolve_binary_path(self) -> str | None:
        if self._resolved_binary:
            return self._resolved_binary
        candidates = self._candidate_binaries()
        for candidate in candidates:
            path = Path(candidate)
            if path.is_file():
                self._resolved_binary = str(path)
                return self._resolved_binary
            found = shutil.which(candidate)
            if found:
                self._resolved_binary = found
                return self._resolved_binary
        return None

    def _candidate_binaries(self) -> list[str]:
        local_dir = Path(__file__).resolve().parent
        project_root = local_dir.parent
        values = [self.binary]
        if self.binary == "mediamtx":
            values.extend(
                [
                    str(local_dir / "mediamtx" / "mediamtx.exe"),
                    str(local_dir / "mediamtx" / "mediamtx"),
                    str(project_root / "mediamtx.exe"),
                    str(project_root / "mediamtx"),
                ]
            )
        return values

    def _ensure_config(self) -> None:
        desired = self._build_default_config()
        if not self.config_path.exists():
            self.config_path.write_text(desired, encoding="utf-8")
            return
        existing = self.config_path.read_text(encoding="utf-8", errors="ignore")
        if self._is_legacy_generated_config(existing):
            self.config_path.write_text(desired, encoding="utf-8")
            return
        if "paths:" in existing and self.stream_name in existing:
            return
        if "paths:" in existing and "all_others:" in existing:
            return
        self.config_path.write_text(desired, encoding="utf-8")

    def _build_default_config(self) -> str:
        return (
            DEFAULT_CONFIG
            + f"  {self.stream_name}:\n"
            + "    source: publisher\n"
        )

    def _is_legacy_generated_config(self, content: str) -> bool:
        if "rtspTransports: [tcp]" in content:
            return False
        keys = [
            "logLevel: info",
            "rtsp: yes",
            "rtmp: yes",
            "hls: yes",
            "webrtc: yes",
            "pathDefaults:",
            "paths:",
            "all_others:",
        ]
        return all(key in content for key in keys)

    def _configured_tcp_port(self, key: str, fallback: int) -> int:
        text = self.config_path.read_text(encoding="utf-8", errors="ignore")
        match = re.search(rf"^{re.escape(key)}:\s*:(\d+)\s*$", text, flags=re.MULTILINE)
        if not match:
            return fallback
        return int(match.group(1))

    def _is_local_rtsp_ready(self, port: int) -> bool:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(0.5)
        try:
            sock.connect(("127.0.0.1", port))
            request = (
                f"OPTIONS rtsp://127.0.0.1:{port}/ RTSP/1.0\r\n"
                "CSeq: 1\r\n"
                "User-Agent: deepcamera-probe\r\n\r\n"
            ).encode("ascii")
            sock.sendall(request)
            response = sock.recv(64)
        except OSError:
            return False
        finally:
            sock.close()
        return b"RTSP/" in response
