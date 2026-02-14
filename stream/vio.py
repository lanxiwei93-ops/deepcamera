"""VIO sample models and ring buffer."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
import math
import threading
import time
from typing import Any

import numpy as np


@dataclass(frozen=True)
class VioSample:
    """Single VIO sample from mobile sensors."""

    timestamp: float
    gyro: tuple[float, float, float]
    accel: tuple[float, float, float]
    orient: tuple[float, float, float]
    world_pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
    world_vel: tuple[float, float, float] = (0.0, 0.0, 0.0)
    pose_valid: bool = False
    pose_source: str = "none"


class VioBuffer:
    """Thread-safe ring buffer for VIO samples."""

    def __init__(self, maxlen: int = 2048) -> None:
        self._lock = threading.Lock()
        self._samples: deque[VioSample] = deque(maxlen=max(64, maxlen))
        self._first_at = 0.0
        self._last_at = 0.0
        self._integrator = _PoseIntegrator()

    def append(self, sample: VioSample) -> None:
        """Append one sample to ring buffer."""
        merged = self._integrator.update(sample)
        now = time.time()
        with self._lock:
            if not self._samples:
                self._first_at = now
            self._samples.append(merged)
            self._last_at = now

    def nearest(self, timestamp: float, max_delta_s: float = 0.1) -> VioSample | None:
        """Return nearest sample by timestamp within max delta."""
        with self._lock:
            samples = list(self._samples)
        if not samples:
            return None
        best = min(samples, key=lambda item: abs(item.timestamp - timestamp))
        if abs(best.timestamp - timestamp) > max_delta_s:
            return None
        return best

    def status(self) -> dict[str, Any]:
        """Return VIO buffer health metrics."""
        now = time.time()
        with self._lock:
            count = len(self._samples)
            if count == 0:
                return {
                    "samples": 0,
                    "rate_hz": 0.0,
                    "last_age_ms": -1.0,
                    "last_sample_ts": 0.0,
                }
            last = self._samples[-1]
            elapsed = max(self._last_at - self._first_at, 1e-6)
            rate_hz = count / elapsed if count > 1 else 0.0
            age_ms = max(0.0, (now - self._last_at) * 1000.0)
            return {
                "samples": count,
                "rate_hz": round(rate_hz, 2),
                "last_age_ms": round(age_ms, 2),
                "last_sample_ts": last.timestamp,
                "gyro": list(last.gyro),
                "accel": list(last.accel),
                "orient": list(last.orient),
                "world_pos": list(last.world_pos),
                "world_vel": list(last.world_vel),
                "pose_valid": bool(last.pose_valid),
                "pose_source": last.pose_source,
            }


def coerce_sample(payload: dict[str, Any]) -> VioSample | None:
    """Parse JSON payload to typed VIO sample."""
    ts = _coerce_server_aligned_ts(payload.get("t"))
    gyro = _vec3(payload.get("gyro"))
    accel = _vec3(payload.get("acc"))
    orient = _vec3(payload.get("rot"))
    world_pos = _vec3(payload.get("pos")) or _vec3(payload.get("position"))
    if gyro is None and accel is None and orient is None:
        return None
    return VioSample(
        timestamp=ts,
        gyro=gyro or (0.0, 0.0, 0.0),
        accel=accel or (0.0, 0.0, 0.0),
        orient=orient or (0.0, 0.0, 0.0),
        world_pos=world_pos or (0.0, 0.0, 0.0),
        pose_valid=world_pos is not None,
        pose_source="external" if world_pos is not None else "imu_integrated",
    )


def _coerce_server_aligned_ts(raw_ts: Any) -> float:
    """Prefer server clock to avoid phone/PC clock skew breaking sync."""
    now = time.time()
    remote_ts = _to_float(raw_ts, 0.0)
    if remote_ts <= 0:
        return now
    if abs(remote_ts - now) <= 5.0:
        return remote_ts
    return now


def _vec3(value: Any) -> tuple[float, float, float] | None:
    if not isinstance(value, list) or len(value) < 3:
        return None
    return (_to_float(value[0], 0.0), _to_float(value[1], 0.0), _to_float(value[2], 0.0))


def _to_float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


class _PoseIntegrator:
    """Very light IMU pose integrator for rough world translation."""

    def __init__(self) -> None:
        self._last_ts = -1.0
        self._position = np.zeros(3, dtype=np.float64)
        self._velocity = np.zeros(3, dtype=np.float64)
        self._gravity = np.array([0.0, 0.0, 9.81], dtype=np.float64)

    def update(self, sample: VioSample) -> VioSample:
        if sample.pose_valid and sample.pose_source == "external":
            return self._use_external_pose(sample)
        dt = self._step_dt(sample.timestamp)
        rotation = _rotation_from_euler_deg(sample.orient)
        accel_world = rotation @ np.asarray(sample.accel, dtype=np.float64)
        linear_world = accel_world - self._gravity
        if np.linalg.norm(linear_world) < 0.2:
            linear_world *= 0.0
        self._velocity = self._velocity * 0.985 + linear_world * dt
        if np.linalg.norm(self._velocity) < 0.01:
            self._velocity *= 0.0
        self._position += self._velocity * dt
        return replace(
            sample,
            world_pos=(float(self._position[0]), float(self._position[1]), float(self._position[2])),
            world_vel=(float(self._velocity[0]), float(self._velocity[1]), float(self._velocity[2])),
            pose_valid=True,
            pose_source="imu_integrated",
        )

    def _use_external_pose(self, sample: VioSample) -> VioSample:
        pos = np.asarray(sample.world_pos, dtype=np.float64)
        dt = self._step_dt(sample.timestamp)
        if dt > 1e-6:
            self._velocity = (pos - self._position) / dt
        self._position = pos.copy()
        return replace(
            sample,
            world_vel=(float(self._velocity[0]), float(self._velocity[1]), float(self._velocity[2])),
            pose_valid=True,
            pose_source="external",
        )

    def _step_dt(self, ts: float) -> float:
        if self._last_ts <= 0.0:
            self._last_ts = ts
            return 1.0 / 60.0
        dt = max(1e-4, min(ts - self._last_ts, 0.2))
        self._last_ts = ts
        return dt


def _rotation_from_euler_deg(euler_deg: tuple[float, float, float]) -> np.ndarray:
    alpha = math.radians(float(euler_deg[0]))
    beta = math.radians(float(euler_deg[1]))
    gamma = math.radians(float(euler_deg[2]))
    cz, sz = math.cos(alpha), math.sin(alpha)
    cx, sx = math.cos(beta), math.sin(beta)
    cy, sy = math.cos(gamma), math.sin(gamma)
    rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    return rz @ rx @ ry
