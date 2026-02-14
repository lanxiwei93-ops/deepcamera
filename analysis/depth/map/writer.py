"""Asynchronous point-cloud writer."""

from __future__ import annotations

from dataclasses import dataclass
import queue
import threading
from pathlib import Path
from typing import Any

import numpy as np

from analysis.depth.dfm.types import DepthFrame
from analysis.depth.map.config import PointCloudConfig
from analysis.depth.map.projector import camera_to_world_xyz, inverse_depth_to_xyz
from analysis.depth.map.retention import clear_all_pointclouds, trim_pointcloud_outputs
from analysis.depth.map.serializer import frame_output_paths, write_pointcloud_bundle


@dataclass(frozen=True)
class PointCloudTask:
    """Single write task payload."""

    frame_id: int
    timestamp: float
    confidence: float
    degrade_reason: str
    tracks: int
    inliers: int
    parallax_px: float
    relative_inv_depth: np.ndarray
    process_width: int
    process_height: int
    vio_orient: tuple[float, float, float]
    vio_world_pos: tuple[float, float, float]
    vio_world_vel: tuple[float, float, float]
    vio_pose_valid: bool
    vio_pose_source: str


class PointCloudWriter:
    """Persist point clouds in a dedicated background thread."""

    def __init__(self, config: PointCloudConfig) -> None:
        self.config = config.normalized()
        self._queue: queue.Queue[PointCloudTask] = queue.Queue(maxsize=self.config.queue_size)
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._running = False
        self._saved_count = 0
        self._dropped_count = 0
        self._blocked_count = 0
        self._last_saved_path = ""
        self._last_error = ""

    def start(self) -> None:
        if not self.config.enabled:
            return
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2)

    def enqueue(self, frame: DepthFrame) -> bool:
        """Queue one frame for persistence. Returns True when accepted."""
        if not self.config.enabled:
            return False
        task = _task_from_frame(frame)
        if task is None:
            return False
        if not self._is_running():
            return self._enqueue_before_start(task)
        while not self._stop_event.is_set():
            try:
                self._queue.put(task, timeout=0.2)
                return True
            except queue.Full:
                self._mark_blocked()
        return False

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "enabled": bool(self.config.enabled),
                "running": self._running,
                "saved_count": self._saved_count,
                "dropped_count": self._dropped_count,
                "blocked_count": self._blocked_count,
                "queue_size": self._queue.qsize(),
                "last_saved_path": self._last_saved_path,
                "last_error": self._last_error,
            }

    def _run(self) -> None:
        self.config.output_dir.mkdir(parents=True, exist_ok=True)
        clear_all_pointclouds(self.config.output_dir)
        self._set_running(True)
        try:
            while not self._stop_event.is_set():
                task = self._poll_task(timeout=0.2)
                if task is None:
                    continue
                self._write_task(task)
        finally:
            self._set_running(False)

    def _poll_task(self, timeout: float) -> PointCloudTask | None:
        try:
            return self._queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def _write_task(self, task: PointCloudTask) -> None:
        try:
            camera_points = inverse_depth_to_xyz(task.relative_inv_depth, stride=self.config.sample_stride)
            points = _to_world_or_camera(task, camera_points)
            ply_path, json_path = frame_output_paths(self.config.output_dir, task.frame_id, task.timestamp)
            payload = _metadata_payload(task, points.shape[0], self.config.sample_stride)
            write_pointcloud_bundle(points, ply_path, json_path, payload)
            trim_pointcloud_outputs(self.config.output_dir, self.config.max_files)
            self._mark_saved(ply_path)
        except Exception as exc:  # noqa: BLE001
            self._set_error(str(exc))

    def _enqueue_before_start(self, task: PointCloudTask) -> bool:
        try:
            self._queue.put_nowait(task)
            return True
        except queue.Full:
            self._set_error("writer queue full before start")
            return False

    def _mark_blocked(self) -> None:
        with self._lock:
            self._blocked_count += 1

    def _mark_saved(self, path: Path) -> None:
        with self._lock:
            self._saved_count += 1
            self._last_saved_path = str(path)
            self._last_error = ""

    def _set_error(self, message: str) -> None:
        with self._lock:
            self._last_error = message

    def _set_running(self, running: bool) -> None:
        with self._lock:
            self._running = running

    def _is_running(self) -> bool:
        with self._lock:
            return self._running


def _task_from_frame(frame: DepthFrame) -> PointCloudTask | None:
    artifacts = frame.artifacts
    if artifacts is None:
        return None
    return PointCloudTask(
        frame_id=frame.frame_id,
        timestamp=frame.timestamp,
        confidence=frame.confidence,
        degrade_reason=frame.degrade_reason,
        tracks=frame.tracks,
        inliers=frame.inliers,
        parallax_px=frame.parallax_px,
        relative_inv_depth=artifacts.relative_inv_depth.astype(np.float32, copy=True),
        process_width=artifacts.process_width,
        process_height=artifacts.process_height,
        vio_orient=artifacts.vio_orient,
        vio_world_pos=artifacts.vio_world_pos,
        vio_world_vel=artifacts.vio_world_vel,
        vio_pose_valid=artifacts.vio_pose_valid,
        vio_pose_source=artifacts.vio_pose_source,
    )


def _metadata_payload(task: PointCloudTask, point_count: int, sample_stride: int) -> dict[str, Any]:
    coord_name = (
        "vio_world_x_right_y_down_z_forward_approx"
        if task.vio_pose_valid
        else "opencv_camera_x_right_y_down_z_forward"
    )
    return {
        "frame_id": task.frame_id,
        "timestamp": task.timestamp,
        "confidence": round(task.confidence, 6),
        "degrade_reason": task.degrade_reason,
        "tracks": task.tracks,
        "inliers": task.inliers,
        "parallax_px": round(task.parallax_px, 6),
        "point_count": int(point_count),
        "sample_stride": int(sample_stride),
        "scale_semantics": "relative_scale_from_normalized_inverse_depth",
        "coordinate_system": coord_name,
        "process_width": task.process_width,
        "process_height": task.process_height,
        "vio_pose_valid": bool(task.vio_pose_valid),
        "vio_pose_source": task.vio_pose_source,
        "vio_orient_deg": [float(task.vio_orient[0]), float(task.vio_orient[1]), float(task.vio_orient[2])],
        "vio_world_pos": [float(task.vio_world_pos[0]), float(task.vio_world_pos[1]), float(task.vio_world_pos[2])],
        "vio_world_vel": [float(task.vio_world_vel[0]), float(task.vio_world_vel[1]), float(task.vio_world_vel[2])],
        "storage": "xyz_only",
    }


def _to_world_or_camera(task: PointCloudTask, camera_points: np.ndarray) -> np.ndarray:
    if not task.vio_pose_valid:
        return camera_points
    return camera_to_world_xyz(camera_points, task.vio_orient, task.vio_world_pos)
