"""Background depth service driven by decoder frame callbacks."""

from __future__ import annotations

from collections import deque
import queue
import threading
import time
from typing import Any

from analysis.depth.dfm.config import DepthConfig
from analysis.depth.dfm.types import DepthFrame, FramePacket
from analysis.depth.monodepth2.engine import Monodepth2Engine
from analysis.depth.map.writer import PointCloudWriter
from stream.vio import VioSample


class DepthService:
    """Realtime depth service with every-frame processing policy."""

    def __init__(
        self,
        config: DepthConfig,
        colormap: str = "turbo",
        overlay: bool = True,
        pointcloud_writer: PointCloudWriter | None = None,
    ) -> None:
        self.config = config.normalized()
        self._engine = Monodepth2Engine(self.config, colormap=colormap, overlay=overlay)
        self._queue: queue.Queue[FramePacket] = queue.Queue(maxsize=self.config.queue_size)
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._running = False
        self._frame_count = 0
        self._first_at = 0.0
        self._last_at = 0.0
        self._queue_drop = 0
        self._degraded_count = 0
        self._latest: DepthFrame | None = None
        self._proc_samples: deque[float] = deque(maxlen=256)
        self._latency_samples: deque[float] = deque(maxlen=256)
        self._vio_attached = 0
        self._last_vio_age_ms = -1.0
        self._last_motion_score = 0.0
        self._pointcloud_writer = pointcloud_writer

    def start(self) -> None:
        if self._pointcloud_writer:
            self._pointcloud_writer.start()
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2)
        if self._pointcloud_writer:
            self._pointcloud_writer.stop()

    def push_frame(self, frame_id: int, timestamp: float, jpeg_bytes: bytes) -> None:
        """Push a frame to depth queue, dropping stale frames when full."""
        packet = FramePacket(frame_id=frame_id, timestamp=timestamp, jpeg_bytes=jpeg_bytes)
        self._push_packet(packet)

    def push_frame_with_vio(
        self,
        frame_id: int,
        timestamp: float,
        jpeg_bytes: bytes,
        vio_sample: VioSample | None,
    ) -> None:
        """Push frame packet with nearest VIO attachment."""
        packet = _packet_from_vio(frame_id, timestamp, jpeg_bytes, vio_sample)
        self._push_packet(packet)

    def _push_packet(self, packet: FramePacket) -> None:
        while not self._stop_event.is_set():
            try:
                self._queue.put(packet, timeout=0.2)
                return
            except queue.Full:
                continue

    def latest_image_bytes(self) -> bytes:
        """Return latest rendered depth image from memory."""
        with self._lock:
            if not self._latest:
                return b""
            return self._latest.image_bytes

    def status(self) -> dict[str, Any]:
        """Return service status and performance metrics."""
        with self._lock:
            latest = self._latest
            frame_count = self._frame_count
            degraded_ratio = (self._degraded_count / frame_count) if frame_count else 0.0
            return {
                "running": self._running,
                "frame_count": frame_count,
                "dfm_fps": round(self._fps(), 2),
                "hwaccel": self._engine.accel_status(),
                "queue_drop": self._queue_drop,
                "process_ms_p95": round(_p95(self._proc_samples), 2),
                "e2e_ms_p95": round(_p95(self._latency_samples), 2),
                "degraded_ratio": round(degraded_ratio, 3),
                "vio_attached": self._vio_attached,
                "vio_last_age_ms": round(self._last_vio_age_ms, 2),
                "vio_motion_score": round(self._last_motion_score, 3),
                "confidence": round(latest.confidence, 3) if latest else 0.0,
                "degraded": bool(latest.degraded) if latest else True,
                "degrade_reason": latest.degrade_reason if latest else "no_frame",
                "parallax_px": round(latest.parallax_px, 3) if latest else 0.0,
                "inliers": latest.inliers if latest else 0,
                "tracks": latest.tracks if latest else 0,
                "pointcloud": self._pointcloud_status(),
            }

    def _run(self) -> None:
        self._set_running(True)
        try:
            while not self._stop_event.is_set():
                packet = self._poll_next_frame(timeout=0.2)
                if packet is None:
                    continue
                motion_score = _motion_score(packet)
                result = self._engine.process(packet)
                self._record_result(result, packet, motion_score)
        finally:
            self._set_running(False)

    def _poll_next_frame(self, timeout: float) -> FramePacket | None:
        try:
            return self._queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def _record_result(self, result: DepthFrame, packet: FramePacket, motion_score: float) -> None:
        now = time.time()
        with self._lock:
            if self._frame_count == 0:
                self._first_at = now
            self._frame_count += 1
            self._last_at = now
            self._latest = result
            if result.degraded:
                self._degraded_count += 1
            self._proc_samples.append(result.process_ms)
            self._latency_samples.append(result.e2e_ms)
            self._last_motion_score = motion_score
            if 0.0 <= packet.vio_age_ms <= 5000.0:
                self._vio_attached += 1
                self._last_vio_age_ms = packet.vio_age_ms
        self._maybe_enqueue_pointcloud(result)

    def _set_running(self, running: bool) -> None:
        with self._lock:
            self._running = running

    def _fps(self) -> float:
        if self._frame_count <= 1:
            return 0.0
        elapsed = max(self._last_at - self._first_at, 1e-6)
        return self._frame_count / elapsed

    def _maybe_enqueue_pointcloud(self, result: DepthFrame) -> None:
        writer = self._pointcloud_writer
        enabled = bool(getattr(writer.config, "enabled", True)) if writer else False
        if writer is None or not enabled or result.artifacts is None:
            return
        writer.enqueue(result)

    def _pointcloud_status(self) -> dict[str, Any]:
        writer = self._pointcloud_writer
        if writer is None:
            return {
                "enabled": False,
                "running": False,
                "saved_count": 0,
                "dropped_count": 0,
                "blocked_count": 0,
                "queue_size": 0,
                "last_saved_path": "",
                "last_error": "",
            }
        return writer.status()


def _p95(values: deque[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = int(round(0.95 * (len(ordered) - 1)))
    return ordered[index]


def _packet_from_vio(
    frame_id: int,
    timestamp: float,
    jpeg_bytes: bytes,
    sample: VioSample | None,
) -> FramePacket:
    if sample is None:
        return FramePacket(frame_id=frame_id, timestamp=timestamp, jpeg_bytes=jpeg_bytes)
    age_ms = max(0.0, (timestamp - sample.timestamp) * 1000.0)
    return FramePacket(
        frame_id=frame_id,
        timestamp=timestamp,
        jpeg_bytes=jpeg_bytes,
        vio_age_ms=age_ms,
        vio_gyro=sample.gyro,
        vio_accel=sample.accel,
        vio_orient=sample.orient,
        vio_world_pos=sample.world_pos,
        vio_world_vel=sample.world_vel,
        vio_pose_valid=sample.pose_valid,
        vio_pose_source=sample.pose_source,
    )


def _motion_score(packet: FramePacket) -> float:
    gyro = packet.vio_gyro
    acc = packet.vio_accel
    gyro_norm = (gyro[0] ** 2 + gyro[1] ** 2 + gyro[2] ** 2) ** 0.5
    acc_norm = (acc[0] ** 2 + acc[1] ** 2 + acc[2] ** 2) ** 0.5
    gravity_delta = abs(acc_norm - 9.81)
    raw = (0.7 * min(gyro_norm / 25.0, 1.0)) + (0.3 * min(gravity_delta / 3.0, 1.0))
    freshness = 1.0 if 0.0 <= packet.vio_age_ms <= 120.0 else 0.0
    return float(raw * freshness)
