"""Remove ring-like connected components from a binary mask."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2  # type: ignore
import numpy as np

from .native_ring_filter import filter_by_ring_components_native


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Filter components by contour-hole (ring) analysis")
    parser.add_argument("--input", required=True, help="Input mask/image path")
    parser.add_argument("--output", required=True, help="Output mask path after filtering")
    parser.add_argument(
        "--mode",
        choices=["remove-rings", "remove-non-rings"],
        default="remove-rings",
        help="remove-rings: drop ring components; remove-non-rings: keep only ring components",
    )
    parser.add_argument("--threshold", type=int, default=127, help="Foreground threshold [0,255]")
    parser.add_argument("--min-area", type=int, default=8, help="Minimum component area to inspect")
    parser.add_argument("--min-hole-area", type=int, default=6, help="Minimum hole area for ring decision")
    parser.add_argument(
        "--save-overlay",
        default="",
        help="Optional overlay path (red removed rings, green kept foreground)",
    )
    parser.add_argument(
        "--source",
        default="",
        help="Optional source image for overlay background (default: input)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    gray = _read_gray(Path(args.input))
    mask = _to_binary(gray, int(args.threshold))
    filtered, removed, removed_components = _filter_by_ring_components(
        mask=mask,
        mode=str(args.mode),
        min_area=int(args.min_area),
        min_hole_area=int(args.min_hole_area),
    )
    _save_image(Path(args.output), filtered)
    print(f"input={Path(args.input).resolve()}")
    print(f"output={Path(args.output).resolve()}")
    print(f"mode={args.mode}")
    print(f"removed_components={removed_components}")
    print(f"nonzero_before={int(np.count_nonzero(mask))}")
    print(f"nonzero_after={int(np.count_nonzero(filtered))}")
    if args.save_overlay:
        bg = _read_bgr(Path(args.source)) if args.source else _read_bgr(Path(args.input))
        if bg.shape[:2] != mask.shape[:2]:
            bg = cv2.resize(bg, (mask.shape[1], mask.shape[0]), interpolation=cv2.INTER_LINEAR)
        overlay = _draw_overlay(bg, removed, filtered > 0)
        _save_image(Path(args.save_overlay), overlay)
        print(f"overlay={Path(args.save_overlay).resolve()}")


def _read_gray(path: Path) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"image not found: {path}")
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise RuntimeError(f"failed to load image: {path}")
    return image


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


def _filter_by_ring_components(
    mask: np.ndarray,
    mode: str,
    min_area: int,
    min_hole_area: int,
) -> tuple[np.ndarray, np.ndarray, int]:
    native = filter_by_ring_components_native(mask, mode, min_area, min_hole_area)
    if native is not None:
        return native
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep_only_rings = mode == "remove-non-rings"
    out = np.zeros_like(mask, dtype=np.uint8) if keep_only_rings else mask.copy()
    removed = np.zeros_like(mask, dtype=np.uint8)
    removed_components = 0
    area_thr = max(int(min_area), 1)
    hole_thr = max(int(min_hole_area), 1)
    for label in range(1, n_labels):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < area_thr:
            if keep_only_rings:
                comp_small = labels == label
                removed[comp_small] = 255
                removed_components += 1
            continue
        comp = labels == label
        is_ring = _component_has_hole(comp, hole_thr)
        should_remove = is_ring if not keep_only_rings else (not is_ring)
        if should_remove:
            out[comp] = 0
            removed[comp] = 255
            removed_components += 1
        elif keep_only_rings:
            out[comp] = 255
    return out, removed, removed_components


def _component_has_hole(component: np.ndarray, min_hole_area: int) -> bool:
    comp_u8 = (component.astype(np.uint8) * 255)
    contours, hierarchy = cv2.findContours(comp_u8, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None or len(contours) == 0:
        return False
    # hierarchy shape: (1, N, 4) => [next, prev, first_child, parent]
    h = hierarchy[0]
    for idx in range(len(contours)):
        parent = int(h[idx][3])
        if parent >= 0:
            hole_area = abs(float(cv2.contourArea(contours[idx])))
            if hole_area >= float(min_hole_area):
                return True
    return False


def _draw_overlay(base_bgr: np.ndarray, removed: np.ndarray, kept: np.ndarray) -> np.ndarray:
    out = base_bgr.copy()
    red = np.zeros_like(out)
    red[..., 2] = 255
    green = np.zeros_like(out)
    green[..., 1] = 255
    rm = removed > 0
    kp = kept
    if np.any(rm):
        out[rm] = cv2.addWeighted(out[rm], 0.4, red[rm], 0.6, 0)
    if np.any(kp):
        out[kp] = cv2.addWeighted(out[kp], 0.6, green[kp], 0.4, 0)
    return out


def _save_image(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise RuntimeError(f"failed to save image: {path}")


if __name__ == "__main__":
    main()
