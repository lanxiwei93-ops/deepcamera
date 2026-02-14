"""Preview DEEPCAMERA PLY point-cloud files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2  # type: ignore
import numpy as np
from plyfile import PlyData


def main() -> None:
    args = _parse_args()
    ply_path = _resolve_ply_path(args.input, args.latest_dir)
    points = _load_points(ply_path)
    metadata = _load_metadata(ply_path)
    output_path = _resolve_output_path(args.output, ply_path)
    image = render_preview_image(points, size=args.size, title=ply_path.name, metadata=metadata)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(output_path), image)
    if not ok:
        raise RuntimeError(f"failed to write preview image: {output_path}")
    _print_summary(ply_path, output_path, points, metadata)


def render_preview_image(
    points: np.ndarray,
    size: int,
    title: str,
    metadata: dict[str, Any],
) -> np.ndarray:
    """Render front/side/top orthographic previews into one image."""
    canvas = np.full((size, size, 3), (19, 24, 33), dtype=np.uint8)
    panel = (size - 64) // 3
    offsets = [24, 32 + panel, 40 + panel * 2]
    views = (
        ("Front X-Y", 0, 1, "x", "y"),
        ("Side Z-Y", 2, 1, "z", "y"),
        ("Top X-Z", 0, 2, "x", "z"),
    )
    for left, view in zip(offsets, views):
        _draw_panel(canvas, left, 44, panel, panel, points, view)
    _draw_header(canvas, title, metadata)
    return canvas


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preview PLY point cloud as image")
    parser.add_argument(
        "--input",
        default="",
        help="Input PLY path. Leave empty to use latest from --latest-dir.",
    )
    parser.add_argument(
        "--latest-dir",
        default="stream_runtime/pointcloud",
        help="Directory used when --input is empty.",
    )
    parser.add_argument(
        "--output",
        default="",
        help="Output JPG path. Default: <input>.preview.jpg",
    )
    parser.add_argument(
        "--size",
        type=int,
        default=1200,
        help="Output image square size in pixels.",
    )
    return parser.parse_args()


def _resolve_ply_path(input_path: str, latest_dir: str) -> Path:
    if input_path:
        path = Path(input_path).resolve()
        if not path.exists():
            raise FileNotFoundError(path)
        return path
    root = Path(latest_dir).resolve()
    candidates = sorted(root.glob("frame_*_*.ply"), key=lambda p: p.name)
    if not candidates:
        raise FileNotFoundError(f"no ply files found under {root}")
    return candidates[-1]


def _resolve_output_path(output_path: str, input_path: Path) -> Path:
    if output_path:
        return Path(output_path).resolve()
    return input_path.with_suffix(".preview.jpg")


def _load_points(path: Path) -> np.ndarray:
    ply = PlyData.read(str(path))
    if "vertex" not in ply:
        return np.empty((0, 3), dtype=np.float32)
    vertex = ply["vertex"].data
    names = set(vertex.dtype.names or ())
    required = {"x", "y", "z"}
    if not required.issubset(names):
        return np.empty((0, 3), dtype=np.float32)
    points = np.column_stack([vertex["x"], vertex["y"], vertex["z"]])
    return np.asarray(points, dtype=np.float32)


def _load_metadata(ply_path: Path) -> dict[str, Any]:
    json_path = ply_path.with_suffix(".json")
    if not json_path.exists():
        return {}
    try:
        return json.loads(json_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _draw_panel(
    image: np.ndarray,
    left: int,
    top: int,
    width: int,
    height: int,
    points: np.ndarray,
    view: tuple[str, int, int, str, str],
) -> None:
    title, x_axis, y_axis, x_label, y_label = view
    panel = np.full((height, width, 3), (30, 38, 52), dtype=np.uint8)
    _draw_grid(panel)
    px, py = _project(points, x_axis, y_axis, width, height)
    if px.size:
        panel[py, px] = (246, 203, 40)
    _draw_panel_labels(panel, title, x_label, y_label)
    image[top : top + height, left : left + width] = panel


def _draw_grid(panel: np.ndarray) -> None:
    h, w = panel.shape[:2]
    for i in range(1, 5):
        y = int(i * h / 5)
        x = int(i * w / 5)
        cv2.line(panel, (0, y), (w - 1, y), (48, 58, 77), 1, cv2.LINE_AA)
        cv2.line(panel, (x, 0), (x, h - 1), (48, 58, 77), 1, cv2.LINE_AA)


def _draw_panel_labels(panel: np.ndarray, title: str, x_label: str, y_label: str) -> None:
    h, _ = panel.shape[:2]
    cv2.putText(panel, title, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (236, 241, 245), 2, cv2.LINE_AA)
    cv2.putText(panel, f"x:{x_label}", (12, h - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (183, 193, 209), 1, cv2.LINE_AA)
    cv2.putText(panel, f"y:{y_label}", (120, h - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (183, 193, 209), 1, cv2.LINE_AA)


def _project(points: np.ndarray, x_axis: int, y_axis: int, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    if points.size == 0:
        return np.empty((0,), dtype=np.int32), np.empty((0,), dtype=np.int32)
    pad = 10.0
    x = points[:, x_axis]
    y = points[:, y_axis]
    x0, x1 = _axis_limits(x)
    y0, y1 = _axis_limits(y)
    u = (x - x0) / max(x1 - x0, 1e-6)
    v = (y - y0) / max(y1 - y0, 1e-6)
    px = (pad + u * (width - 1 - 2 * pad)).astype(np.int32)
    py = (pad + v * (height - 1 - 2 * pad)).astype(np.int32)
    px = np.clip(px, 0, width - 1)
    py = np.clip(py, 0, height - 1)
    return px, py


def _axis_limits(values: np.ndarray) -> tuple[float, float]:
    if values.size == 0:
        return -1.0, 1.0
    lo = float(np.percentile(values, 1))
    hi = float(np.percentile(values, 99))
    if hi <= lo:
        center = float(values.mean()) if values.size else 0.0
        return center - 1.0, center + 1.0
    return lo, hi


def _draw_header(image: np.ndarray, title: str, metadata: dict[str, Any]) -> None:
    cv2.putText(image, "PLY Preview", (24, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (233, 242, 255), 2, cv2.LINE_AA)
    cv2.putText(image, title, (220, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 195, 216), 1, cv2.LINE_AA)
    if not metadata:
        return
    frame_id = metadata.get("frame_id", "-")
    count = metadata.get("point_count", "-")
    confidence = metadata.get("confidence", "-")
    text = f"frame={frame_id} points={count} conf={confidence}"
    cv2.putText(image, text, (24, image.shape[0] - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (214, 224, 239), 1, cv2.LINE_AA)


def _print_summary(
    ply_path: Path,
    output_path: Path,
    points: np.ndarray,
    metadata: dict[str, Any],
) -> None:
    print(f"input_ply: {ply_path}")
    print(f"output_preview: {output_path}")
    print(f"point_count: {points.shape[0]}")
    if points.size:
        mins = points.min(axis=0)
        maxs = points.max(axis=0)
        means = points.mean(axis=0)
        print(f"x_range: [{mins[0]:.5f}, {maxs[0]:.5f}] mean={means[0]:.5f}")
        print(f"y_range: [{mins[1]:.5f}, {maxs[1]:.5f}] mean={means[1]:.5f}")
        print(f"z_range: [{mins[2]:.5f}, {maxs[2]:.5f}] mean={means[2]:.5f}")
        sample = points[:5]
        print("sample_xyz_first5:")
        for row in sample:
            print(f"  {row[0]:.6f}, {row[1]:.6f}, {row[2]:.6f}")
    if metadata:
        print("metadata:")
        print(json.dumps(metadata, ensure_ascii=True, sort_keys=True))


if __name__ == "__main__":
    main()
