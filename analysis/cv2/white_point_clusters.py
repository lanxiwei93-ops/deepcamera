"""Group white points by 3x3 neighborhood and colorize connected clusters."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2  # type: ignore
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Cluster white points with 3x3-neighborhood connectivity")
    parser.add_argument("--input", required=True, help="Input image path")
    parser.add_argument("--output", required=True, help="Output colorized cluster image path")
    parser.add_argument("--threshold", type=int, default=200, help="White-point threshold in [0,255]")
    parser.add_argument("--min-area", type=int, default=1, help="Minimum cluster area to keep")
    parser.add_argument(
        "--drop-closed-clusters",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Drop closed clusters and keep non-closed line-like clusters",
    )
    parser.add_argument(
        "--background",
        choices=["black", "source"],
        default="black",
        help="Background style for output image",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    gray, src_bgr = _read_image(Path(args.input))
    mask = _white_mask(gray, int(args.threshold))
    labels, stats = _connected_components(mask)
    colored, kept_count = _colorize_clusters(
        labels=labels,
        stats=stats,
        min_area=int(args.min_area),
        drop_closed_clusters=bool(args.drop_closed_clusters),
        src_bgr=src_bgr,
        background=args.background,
    )
    _save_image(Path(args.output), colored)
    print(f"input={Path(args.input).resolve()}")
    print(f"output={Path(args.output).resolve()}")
    print(f"cluster_count={kept_count}")


def _read_image(path: Path) -> tuple[np.ndarray, np.ndarray]:
    if not path.exists():
        raise FileNotFoundError(f"image not found: {path}")
    src = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if src is None:
        raise RuntimeError(f"failed to load image: {path}")
    gray = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)
    return gray, src


def _white_mask(gray: np.ndarray, threshold: int) -> np.ndarray:
    thr = int(np.clip(threshold, 0, 255))
    _, mask = cv2.threshold(gray, thr, 255, cv2.THRESH_BINARY)
    return mask


def _connected_components(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # 8-connectivity equals "3x3 neighborhood has adjacent white points".
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    return labels, stats


def _colorize_clusters(
    labels: np.ndarray,
    stats: np.ndarray,
    min_area: int,
    drop_closed_clusters: bool,
    src_bgr: np.ndarray,
    background: str,
) -> tuple[np.ndarray, int]:
    if background == "source":
        canvas = src_bgr.copy()
    else:
        canvas = np.zeros_like(src_bgr)
    min_pixels = max(int(min_area), 1)
    keep_labels: list[int] = []
    for label in range(1, int(stats.shape[0])):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < min_pixels:
            continue
        if drop_closed_clusters and _is_closed_component(labels == label):
            continue
        keep_labels.append(label)
    palette = _build_palette(len(keep_labels))
    for idx, label in enumerate(keep_labels):
        cluster_mask = labels == label
        canvas[cluster_mask] = palette[idx]
    return canvas, len(keep_labels)


def _build_palette(count: int) -> np.ndarray:
    if count <= 0:
        return np.zeros((0, 3), dtype=np.uint8)
    hsv = np.zeros((count, 1, 3), dtype=np.uint8)
    hsv[:, 0, 0] = np.linspace(0, 179, num=count, endpoint=False, dtype=np.uint8)
    hsv[:, 0, 1] = 220
    hsv[:, 0, 2] = 255
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR).reshape(count, 3)
    return bgr


def _is_closed_component(component: np.ndarray) -> bool:
    binary = (component.astype(np.uint8) * 255)
    skeleton = _morphological_skeleton(binary)
    endpoints = _count_skeleton_endpoints(skeleton)
    return endpoints < 2


def _morphological_skeleton(binary: np.ndarray) -> np.ndarray:
    img = binary.copy()
    skel = np.zeros_like(img, dtype=np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    while True:
        eroded = cv2.erode(img, kernel)
        opened = cv2.dilate(eroded, kernel)
        residue = cv2.subtract(img, opened)
        skel = cv2.bitwise_or(skel, residue)
        img = eroded
        if cv2.countNonZero(img) == 0:
            break
    return (skel > 0).astype(np.uint8)


def _count_skeleton_endpoints(skeleton: np.ndarray) -> int:
    if not np.any(skeleton):
        return 0
    kernel = np.array([[1, 1, 1], [1, 10, 1], [1, 1, 1]], dtype=np.uint8)
    score = cv2.filter2D(skeleton, ddepth=cv2.CV_16U, kernel=kernel, borderType=cv2.BORDER_CONSTANT)
    endpoints = np.logical_and(skeleton == 1, score == 11)
    return int(np.count_nonzero(endpoints))


def _save_image(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise RuntimeError(f"failed to save image: {path}")


if __name__ == "__main__":
    main()
