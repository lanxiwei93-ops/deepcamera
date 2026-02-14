"""Retention policy for persisted point clouds."""

from __future__ import annotations

import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def trim_pointcloud_outputs(output_dir: Path, max_files: int) -> int:
    """Keep only newest max_files PLY files and matching JSON sidecars."""
    limit = max(int(max_files), 1)
    ply_files = sorted(output_dir.glob("frame_*_*.ply"), key=_frame_sort_key)
    overflow = len(ply_files) - limit
    if overflow <= 0:
        return 0
    removed = 0
    for path in ply_files[:overflow]:
        _unlink_if_exists(path)
        _unlink_if_exists(path.with_suffix(".json"))
        removed += 1
    return removed


def _frame_sort_key(path: Path) -> tuple[int, int]:
    stem = path.stem
    parts = stem.split("_")
    if len(parts) < 3:
        return 0, 0
    frame_id = _parse_int(parts[-2])
    epoch_ms = _parse_int(parts[-1])
    return epoch_ms, frame_id


def _parse_int(value: str) -> int:
    try:
        return int(value)
    except ValueError:
        return 0


def _unlink_if_exists(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        return


def clear_all_pointclouds(output_dir: Path) -> int:
    """Remove all frame_* point-cloud files in output_dir. Call at startup."""
    removed = 0
    for path in output_dir.glob("frame_*_*.ply"):
        _unlink_if_exists(path)
        removed += 1
    for path in output_dir.glob("frame_*_*.json"):
        _unlink_if_exists(path)
        removed += 1
    if removed:
        logger.info("cleared %d old pointcloud files from %s", removed, output_dir)
    return removed


def keep_only_file_pair(output_dir: Path, keep_ply: Path) -> int:
    """Remove all frame_* point-cloud files except keep_ply and its JSON."""
    keep_stem = keep_ply.stem
    removed = 0
    for path in output_dir.glob("frame_*_*.ply"):
        if path.stem == keep_stem:
            continue
        _unlink_if_exists(path)
        _unlink_if_exists(path.with_suffix(".json"))
        removed += 1
    for path in output_dir.glob("frame_*_*.json"):
        if path.stem == keep_stem:
            continue
        _unlink_if_exists(path)
    return removed
