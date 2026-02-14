"""Point-cloud frame indexing and loading."""

from __future__ import annotations

import base64
from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Any

import numpy as np
from plyfile import PlyData

_FRAME_RE = re.compile(r"^frame_(\d+)_(\d+)\.ply$")


@dataclass(frozen=True)
class FrameRecord:
    """Frame metadata for one persisted point cloud."""

    file_name: str
    frame_id: int
    epoch_ms: int
    path: Path
    point_count: int
    confidence: float


def list_frames(pointcloud_dir: Path) -> list[FrameRecord]:
    """Return frame records sorted by epoch time."""
    root = pointcloud_dir.resolve()
    items: list[FrameRecord] = []
    for path in root.glob("frame_*_*.ply"):
        parsed = _parse_frame_name(path.name)
        if parsed is None:
            continue
        frame_id, epoch_ms = parsed
        sidecar = _load_json_sidecar(path.with_suffix(".json"))
        items.append(
            FrameRecord(
                file_name=path.name,
                frame_id=frame_id,
                epoch_ms=epoch_ms,
                path=path,
                point_count=int(sidecar.get("point_count", 0)),
                confidence=float(sidecar.get("confidence", 0.0)),
            )
        )
    items.sort(key=lambda it: (it.epoch_ms, it.frame_id))
    return items


def build_payload(
    pointcloud_dir: Path,
    frame: str,
    stride: int,
    max_points: int,
) -> dict[str, Any]:
    """Build API payload for frame/all point queries."""
    records = list_frames(pointcloud_dir)
    if not records:
        return _empty_payload(frame, stride, max_points, 0)
    points, source_files = _resolve_points(records, frame, stride)
    points = _limit_points(points, max_points)
    return {
        "frame": frame,
        "stride": stride,
        "max_points": max_points,
        "source_frames": len(source_files),
        "source_files": source_files,
        "point_count": int(points.shape[0]),
        "bounds": _bounds(points),
        "dtype": "float32",
        "shape": [int(points.shape[0]), 3],
        "points_b64": _encode_points(points),
    }


def _resolve_points(
    records: list[FrameRecord],
    frame: str,
    stride: int,
) -> tuple[np.ndarray, list[str]]:
    if frame == "all":
        return _load_all(records, stride)
    one = next((item for item in records if item.file_name == frame), None)
    if one is None:
        return np.empty((0, 3), dtype=np.float32), []
    return _load_one(one.path, stride), [one.file_name]


def _load_all(records: list[FrameRecord], stride: int) -> tuple[np.ndarray, list[str]]:
    batches: list[np.ndarray] = []
    files: list[str] = []
    for record in records:
        points = _load_one(record.path, stride)
        if points.size == 0:
            continue
        batches.append(points)
        files.append(record.file_name)
    if not batches:
        return np.empty((0, 3), dtype=np.float32), files
    return np.concatenate(batches, axis=0), files


def _load_one(path: Path, stride: int) -> np.ndarray:
    try:
        ply = PlyData.read(str(path))
    except Exception:  # noqa: BLE001
        return np.empty((0, 3), dtype=np.float32)
    if "vertex" not in ply:
        return np.empty((0, 3), dtype=np.float32)
    vertex = ply["vertex"].data
    names = set(vertex.dtype.names or ())
    if not {"x", "y", "z"}.issubset(names):
        return np.empty((0, 3), dtype=np.float32)
    points = np.column_stack([vertex["x"], vertex["y"], vertex["z"]]).astype(np.float32, copy=False)
    step = max(int(stride), 1)
    if step > 1:
        points = points[::step]
    return points


def _parse_frame_name(file_name: str) -> tuple[int, int] | None:
    match = _FRAME_RE.match(file_name)
    if match is None:
        return None
    return int(match.group(1)), int(match.group(2))


def _load_json_sidecar(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _limit_points(points: np.ndarray, max_points: int) -> np.ndarray:
    limit = max(int(max_points), 1)
    if points.shape[0] <= limit:
        return points
    step = max(points.shape[0] // limit, 1)
    reduced = points[::step]
    return reduced[:limit]


def _bounds(points: np.ndarray) -> dict[str, list[float]]:
    if points.size == 0:
        return {"min": [0.0, 0.0, 0.0], "max": [0.0, 0.0, 0.0]}
    mins = points.min(axis=0)
    maxs = points.max(axis=0)
    return {
        "min": [float(mins[0]), float(mins[1]), float(mins[2])],
        "max": [float(maxs[0]), float(maxs[1]), float(maxs[2])],
    }


def _encode_points(points: np.ndarray) -> str:
    if points.size == 0:
        return ""
    payload = points.astype(np.float32, copy=False).tobytes(order="C")
    return base64.b64encode(payload).decode("ascii")


def _empty_payload(frame: str, stride: int, max_points: int, source_frames: int) -> dict[str, Any]:
    return {
        "frame": frame,
        "stride": stride,
        "max_points": max_points,
        "source_frames": source_frames,
        "source_files": [],
        "point_count": 0,
        "bounds": {"min": [0.0, 0.0, 0.0], "max": [0.0, 0.0, 0.0]},
        "dtype": "float32",
        "shape": [0, 3],
        "points_b64": "",
    }
