"""Shared stream state."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

from stream.processor import FrameProcessor
from stream.vio import VioBuffer, VioSample


class StreamState:
    """Thread-safe shared state for HTTP handlers."""

    def __init__(self, runtime_dir: Path) -> None:
        self._lock = threading.Lock()
        self._consent = False
        self._consent_user_agent = ""
        self.processor = FrameProcessor(runtime_dir)
        self._decoder: Any = None
        self._decoder_started = False
        self._depth: Any = None
        self._depth_started = False
        self._vio = VioBuffer()
        self._vio_server: Any = None

    def set_consent(self, consent: bool, user_agent: str) -> None:
        with self._lock:
            self._consent = consent
            self._consent_user_agent = user_agent

    def has_consent(self) -> bool:
        with self._lock:
            return self._consent

    def ingest_frame(self, frame: bytes) -> dict[str, Any]:
        with self._lock:
            return self.processor.process_frame(frame)

    def set_decoder(self, decoder: Any) -> None:
        with self._lock:
            self._decoder = decoder
            self._decoder_started = False

    def set_depth_service(self, depth_service: Any) -> None:
        with self._lock:
            self._depth = depth_service
            self._depth_started = False

    def set_vio_server(self, vio_server: Any) -> None:
        with self._lock:
            self._vio_server = vio_server

    def ingest_vio_sample(self, sample: VioSample) -> None:
        self._vio.append(sample)

    def nearest_vio(self, timestamp: float, max_delta_s: float = 0.1) -> VioSample | None:
        return self._vio.nearest(timestamp, max_delta_s=max_delta_s)

    def ensure_decoder_started(self) -> bool:
        decoder = None
        depth = None
        with self._lock:
            if self._decoder is None:
                return False
            if self._decoder_started:
                decoder = None
            else:
                decoder = self._decoder
                self._decoder_started = True
            if self._depth and not self._depth_started:
                depth = self._depth
                self._depth_started = True
        if decoder:
            decoder.start()
        if depth:
            depth.start()
        return True

    def latest_decoder_frame_bytes(self) -> bytes:
        with self._lock:
            decoder = self._decoder
        if not decoder or not hasattr(decoder, "latest_jpeg_snapshot"):
            return b""
        try:
            return decoder.latest_jpeg_snapshot()
        except Exception:  # noqa: BLE001
            return b""

    def latest_depth_frame_bytes(self) -> bytes:
        with self._lock:
            depth = self._depth
        if not depth or not hasattr(depth, "latest_image_bytes"):
            return b""
        try:
            return depth.latest_image_bytes()
        except Exception:  # noqa: BLE001
            return b""

    def status(self) -> dict[str, Any]:
        with self._lock:
            consent = self._consent
            user_agent = self._consent_user_agent
            decoder = self._decoder
            depth = self._depth
            vio_server = self._vio_server
        decoder_status = decoder.status() if decoder else None
        depth_status = depth.status() if depth else None
        vio_server_status = vio_server.status() if vio_server else None
        return {
            "consent": consent,
            "consent_user_agent": user_agent,
            "processor": self.processor.status(),
            "decoder": decoder_status,
            "depth": depth_status,
            "vio": self._vio.status(),
            "vio_ws": vio_server_status,
        }
