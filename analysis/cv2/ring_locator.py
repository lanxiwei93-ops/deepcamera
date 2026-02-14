"""Locate ring targets by contour hierarchy and label each ring."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2  # type: ignore
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Detect and label rings using contour hierarchy")
    parser.add_argument("--input", required=True, help="Input mask/image path")
    parser.add_argument("--output", required=True, help="Output annotated image path")
    parser.add_argument("--threshold", type=int, default=127, help="Binarization threshold [0,255]")
    parser.add_argument("--min-outer-area", type=float, default=10.0, help="Minimum outer contour area")
    parser.add_argument("--min-hole-area", type=float, default=3.0, help="Minimum child(hole) contour area")
    parser.add_argument(
        "--center",
        choices=["moments", "enclose"],
        default="moments",
        help="Center estimation method",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    bgr = _read_bgr(Path(args.input))
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    mask = _to_binary(gray, int(args.threshold))
    rings = _detect_rings(
        mask=mask,
        min_outer_area=float(args.min_outer_area),
        min_hole_area=float(args.min_hole_area),
        center_mode=str(args.center),
    )
    annotated = _draw_labels(bgr, rings)
    _save_image(Path(args.output), annotated)
    print(f"input={Path(args.input).resolve()}")
    print(f"output={Path(args.output).resolve()}")
    print(f"ring_count={len(rings)}")
    for idx, ring in enumerate(rings, start=1):
        cx, cy = ring["center"]
        oa = ring["outer_area"]
        ha = ring["hole_area_max"]
        print(f"ring[{idx}] center=({cx},{cy}) outer_area={oa:.1f} max_hole_area={ha:.1f}")


def _read_bgr(path: Path) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"image not found: {path}")
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"failed to load image: {path}")
    return image


def _to_binary(gray: np.ndarray, threshold: int) -> np.ndarray:
    thr = int(np.clip(threshold, 0, 255))
    _, mask = cv2.threshold(gray, thr, 255, cv2.THRESH_BINARY)
    return mask


def _detect_rings(
    mask: np.ndarray,
    min_outer_area: float,
    min_hole_area: float,
    center_mode: str,
) -> list[dict[str, object]]:
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None or len(contours) == 0:
        return []
    h = hierarchy[0]
    rings: list[dict[str, object]] = []
    for idx, contour in enumerate(contours):
        parent = int(h[idx][3])
        first_child = int(h[idx][2])
        if parent != -1 or first_child == -1:
            continue
        outer_area = abs(float(cv2.contourArea(contour)))
        if outer_area < min_outer_area:
            continue
        max_hole_area = _max_child_hole_area(idx, contours, h)
        if max_hole_area < min_hole_area:
            continue
        center = _contour_center(contour, center_mode)
        rings.append(
            {
                "contour": contour,
                "center": center,
                "outer_area": outer_area,
                "hole_area_max": max_hole_area,
            }
        )
    rings.sort(key=lambda r: (r["center"][1], r["center"][0]))  # top->down, left->right
    return rings


def _max_child_hole_area(
    parent_idx: int,
    contours: tuple[np.ndarray, ...] | list[np.ndarray],
    hierarchy: np.ndarray,
) -> float:
    child_idx = int(hierarchy[parent_idx][2])
    max_area = 0.0
    while child_idx != -1:
        area = abs(float(cv2.contourArea(contours[child_idx])))
        if area > max_area:
            max_area = area
        child_idx = int(hierarchy[child_idx][0])  # next sibling
    return max_area


def _contour_center(contour: np.ndarray, mode: str) -> tuple[int, int]:
    if mode == "enclose":
        (x, y), _ = cv2.minEnclosingCircle(contour)
        return int(round(x)), int(round(y))
    m = cv2.moments(contour)
    if abs(m["m00"]) < 1e-6:
        (x, y), _ = cv2.minEnclosingCircle(contour)
        return int(round(x)), int(round(y))
    cx = int(round(m["m10"] / m["m00"]))
    cy = int(round(m["m01"] / m["m00"]))
    return cx, cy


def _draw_labels(image: np.ndarray, rings: list[dict[str, object]]) -> np.ndarray:
    canvas = image.copy()
    for idx, ring in enumerate(rings, start=1):
        contour = ring["contour"]
        cx, cy = ring["center"]
        cv2.drawContours(canvas, [contour], -1, (0, 255, 255), 1, cv2.LINE_AA)
        cv2.circle(canvas, (cx, cy), 2, (0, 0, 255), -1, cv2.LINE_AA)
        cv2.putText(
            canvas,
            str(idx),
            (cx + 3, cy - 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (0, 255, 0),
            1,
            cv2.LINE_AA,
        )
    return canvas


def _save_image(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise RuntimeError(f"failed to save image: {path}")


if __name__ == "__main__":
    main()
