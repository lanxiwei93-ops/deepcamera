"""Remove single-pixel-width parts (optionally with graph-based component filters)."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2  # type: ignore
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Filter mask by single-pixel parts and graph features")
    parser.add_argument("--input", required=True, help="Input mask path")
    parser.add_argument("--output", required=True, help="Output filtered mask path")
    parser.add_argument("--threshold", type=int, default=127, help="Foreground threshold")
    parser.add_argument("--min-area", type=int, default=3, help="Skip tiny components below this area")
    parser.add_argument(
        "--area-open-min",
        type=int,
        default=0,
        help="Remove connected components with area < this value before graph checks (0 to disable)",
    )
    parser.add_argument(
        "--delete-cycles",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Delete closed-cycle components",
    )
    parser.add_argument(
        "--delete-simple-lines",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Delete components whose skeleton looks like simple line segments",
    )
    parser.add_argument(
        "--single-pixel-only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Only delete components that are ~1-pixel wide",
    )
    parser.add_argument(
        "--single-pixel-ratio",
        type=float,
        default=0.7,
        help="Delete if single-pixel-width area ratio is >= this value",
    )
    parser.add_argument(
        "--remove-single-pixel-parts",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Remove all single-pixel-width foreground pixels (pixel-level removal)",
    )
    parser.add_argument(
        "--line-min-skel-pixels",
        type=int,
        default=8,
        help="Minimum skeleton pixels to treat as a removable line segment",
    )
    parser.add_argument(
        "--keep-only-cycles",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Keep only cycle components and remove all non-cycle components",
    )
    parser.add_argument(
        "--save-overlay",
        default="",
        help="Optional output overlay path (red=removed, green=kept)",
    )
    parser.add_argument(
        "--source",
        default="",
        help="Optional source image path for overlay background (defaults to input mask)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    gray = _read_gray(Path(args.input))
    mask = _to_binary(gray, int(args.threshold))
    filtered, removed_mask = _remove_single_pixel_parts(mask, bool(args.remove_single_pixel_parts))
    filtered, removed_mask_area = _remove_small_components(filtered, int(args.area_open_min))
    removed_mask = np.maximum(removed_mask, removed_mask_area)
    filtered, removed_mask_2, kept_count, removed_count = _filter_components(
        prefiltered=filtered,
        removed_mask=removed_mask,
        min_area=int(args.min_area),
        delete_cycles=bool(args.delete_cycles),
        delete_simple_lines=bool(args.delete_simple_lines),
        line_min_skel_pixels=int(args.line_min_skel_pixels),
        single_pixel_only=bool(args.single_pixel_only),
        single_pixel_ratio=float(args.single_pixel_ratio),
        keep_only_cycles=bool(args.keep_only_cycles),
    )
    removed_mask = np.maximum(removed_mask, removed_mask_2)
    _save_image(Path(args.output), filtered)
    print(f"input={Path(args.input).resolve()}")
    print(f"output={Path(args.output).resolve()}")
    print(f"kept_components={kept_count}")
    print(f"removed_components={removed_count}")
    print(f"nonzero_before={int(np.count_nonzero(mask))}")
    print(f"nonzero_after={int(np.count_nonzero(filtered))}")
    if args.save_overlay:
        bg_path = Path(args.source) if args.source else Path(args.input)
        overlay_base = _read_bgr(bg_path)
        if overlay_base.shape[:2] != mask.shape[:2]:
            overlay_base = cv2.resize(
                overlay_base,
                (mask.shape[1], mask.shape[0]),
                interpolation=cv2.INTER_LINEAR,
            )
        overlay = _draw_overlay(overlay_base, removed_mask, filtered > 0)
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


def _filter_components(
    prefiltered: np.ndarray,
    removed_mask: np.ndarray,
    min_area: int,
    delete_cycles: bool,
    delete_simple_lines: bool,
    line_min_skel_pixels: int,
    single_pixel_only: bool,
    single_pixel_ratio: float,
    keep_only_cycles: bool,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(prefiltered, connectivity=8)
    out = prefiltered.copy()
    removed_components_mask = removed_mask.copy()
    kept = 0
    removed = 0
    area_min = max(int(min_area), 1)
    line_min = max(int(line_min_skel_pixels), 2)
    ratio_thr = float(np.clip(single_pixel_ratio, 0.0, 1.0))
    for label in range(1, n_labels):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < area_min:
            continue
        comp = labels == label
        skel = _morphological_skeleton(comp.astype(np.uint8) * 255)
        cycle_core = _cycle_core_mask(skel)
        has_cycle = bool(np.any(cycle_core))
        if keep_only_cycles:
            if not has_cycle:
                out[comp] = 0
                removed_components_mask[comp] = 255
                removed += 1
            else:
                # Strict cycle-only keep: remove all non-cycle pixels regardless of width.
                non_cycle_pixels = np.logical_and(comp, cycle_core == 0)
                out[non_cycle_pixels] = 0
                removed_components_mask[non_cycle_pixels] = 255
                out[cycle_core == 1] = 255
                kept += 1
            continue
        nodes, edges, endpoints, branches = _skeleton_graph_features(skel)
        has_cycle = edges >= nodes and nodes > 0
        is_simple_line = endpoints in (1, 2) and branches == 0 and nodes >= line_min
        single_pixel_ratio_val = _single_pixel_ratio(comp)
        is_single_pixel_wide = single_pixel_ratio_val >= ratio_thr
        delete_non_cycle = keep_only_cycles and (not has_cycle)
        delete_line = delete_simple_lines and is_simple_line
        if delete_line and single_pixel_only:
            delete_line = is_single_pixel_wide
        delete_cycle = delete_cycles and has_cycle
        if delete_cycle and single_pixel_only:
            delete_cycle = is_single_pixel_wide
        should_delete = delete_non_cycle or delete_cycle or delete_line
        if should_delete:
            out[comp] = 0
            removed_components_mask[comp] = 255
            removed += 1
        else:
            kept += 1
    return out, removed_components_mask, kept, removed


def _remove_single_pixel_parts(mask: np.ndarray, enabled: bool) -> tuple[np.ndarray, np.ndarray]:
    if not enabled:
        return mask.copy(), np.zeros_like(mask, dtype=np.uint8)
    fg = (mask > 0).astype(np.uint8)
    dist = cv2.distanceTransform(fg, cv2.DIST_L2, 3)
    single_px = np.logical_and(fg == 1, dist <= 1.05)
    out = mask.copy()
    out[single_px] = 0
    removed = np.zeros_like(mask, dtype=np.uint8)
    removed[single_px] = 255
    return out, removed


def _remove_small_components(mask: np.ndarray, area_min: int) -> tuple[np.ndarray, np.ndarray]:
    thr = max(int(area_min), 0)
    if thr <= 0:
        return mask.copy(), np.zeros_like(mask, dtype=np.uint8)
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    out = mask.copy()
    removed = np.zeros_like(mask, dtype=np.uint8)
    for label in range(1, n_labels):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < thr:
            comp = labels == label
            out[comp] = 0
            removed[comp] = 255
    return out, removed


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


def _cycle_core_mask(skeleton: np.ndarray) -> np.ndarray:
    nodes = skeleton.copy().astype(np.uint8)
    if not np.any(nodes):
        return nodes
    neighbor_kernel = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8)
    while True:
        degrees = cv2.filter2D(nodes, ddepth=cv2.CV_16U, kernel=neighbor_kernel, borderType=cv2.BORDER_CONSTANT)
        leaves = np.logical_and(nodes == 1, degrees <= 1)
        if not np.any(leaves):
            break
        nodes[leaves] = 0
    return nodes


def _skeleton_graph_features(skeleton: np.ndarray) -> tuple[int, int, int, int]:
    if not np.any(skeleton):
        return 0, 0, 0, 0
    neighbor_kernel = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8)
    degrees = cv2.filter2D(skeleton, ddepth=cv2.CV_16U, kernel=neighbor_kernel, borderType=cv2.BORDER_CONSTANT)
    deg_vals = degrees[skeleton == 1]
    nodes = int(deg_vals.size)
    edges = int(np.sum(deg_vals) // 2)
    endpoints = int(np.count_nonzero(deg_vals == 1))
    branches = int(np.count_nonzero(deg_vals >= 3))
    return nodes, edges, endpoints, branches


def _single_pixel_ratio(component: np.ndarray) -> float:
    comp_u8 = component.astype(np.uint8)
    if not np.any(comp_u8):
        return 0.0
    dist = cv2.distanceTransform(comp_u8, cv2.DIST_L2, 3)
    fg = comp_u8 > 0
    single_px = np.logical_and(fg, dist <= 1.05)
    return float(np.count_nonzero(single_px)) / float(np.count_nonzero(fg))


def _draw_overlay(base_bgr: np.ndarray, removed: np.ndarray, kept: np.ndarray) -> np.ndarray:
    out = base_bgr.copy()
    red = np.zeros_like(out)
    red[..., 2] = 255
    green = np.zeros_like(out)
    green[..., 1] = 255
    rm = removed > 0
    kp = kept
    if np.any(rm):
        out[rm] = cv2.addWeighted(out[rm], 0.45, red[rm], 0.55, 0)
    if np.any(kp):
        out[kp] = cv2.addWeighted(out[kp], 0.55, green[kp], 0.45, 0)
    return out


def _save_image(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise RuntimeError(f"failed to save image: {path}")


if __name__ == "__main__":
    main()
