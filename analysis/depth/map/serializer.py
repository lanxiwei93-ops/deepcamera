"""Binary PLY + JSON persistence helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
# NOTE: plyfile is GPLv3; keep license implications documented in project.md.
from plyfile import PlyData, PlyElement


def frame_output_paths(output_dir: Path, frame_id: int, timestamp: float) -> tuple[Path, Path]:
    """Return deterministic output paths for one frame."""
    epoch_ms = int(max(timestamp, 0.0) * 1000.0)
    stem = f"frame_{frame_id}_{epoch_ms}"
    return output_dir / f"{stem}.ply", output_dir / f"{stem}.json"


def write_pointcloud_bundle(
    points_xyz: np.ndarray,
    ply_path: Path,
    json_path: Path,
    metadata: dict[str, Any],
) -> None:
    """Write one point-cloud file and its metadata sidecar."""
    ply_path.parent.mkdir(parents=True, exist_ok=True)
    _write_binary_ply(points_xyz, ply_path)
    _write_metadata_json(metadata, json_path)


def _write_binary_ply(points_xyz: np.ndarray, path: Path) -> None:
    vertices = _to_vertices(points_xyz)
    ply = PlyData(
        [PlyElement.describe(vertices, "vertex")],
        text=False,
        byte_order="<",
    )
    tmp_path = path.with_suffix(".tmp.ply")
    ply.write(str(tmp_path))
    tmp_path.replace(path)


def _write_metadata_json(payload: dict[str, Any], path: Path) -> None:
    tmp_path = path.with_suffix(".tmp.json")
    tmp_path.write_text(
        json.dumps(payload, ensure_ascii=True, separators=(",", ":"), sort_keys=True),
        encoding="utf-8",
    )
    tmp_path.replace(path)


def _to_vertices(points_xyz: np.ndarray) -> np.ndarray:
    points = np.asarray(points_xyz, dtype=np.float32)
    vertices = np.empty(points.shape[0], dtype=[("x", "f4"), ("y", "f4"), ("z", "f4")])
    if points.size == 0:
        return vertices
    vertices["x"] = points[:, 0]
    vertices["y"] = points[:, 1]
    vertices["z"] = points[:, 2]
    return vertices
