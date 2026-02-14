"""Count connected bright/dark regions with optional player-UI suppression."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2  # type: ignore
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Count connected regions in grayscale image")
    parser.add_argument("--input", required=True, help="Input image path")
    parser.add_argument("--detector", choices=["threshold", "log"], default="threshold", help="Region detector")
    parser.add_argument("--mode", choices=["dark", "bright"], default="dark", help="Target polarity")
    parser.add_argument("--threshold", type=int, default=85, help="Binary threshold (0-255)")
    parser.add_argument("--min-area", type=int, default=3, help="Minimum connected area")
    parser.add_argument("--max-area", type=int, default=1200, help="Maximum connected area")
    parser.add_argument("--max-aspect", type=float, default=4.0, help="Max bbox aspect ratio to suppress UI strips")
    parser.add_argument("--dilate-kernel", type=int, default=0, help="Dilate kernel size (0 to disable)")
    parser.add_argument("--open-kernel", type=int, default=0, help="Open kernel size (0 to disable)")
    parser.add_argument("--denoise-h", type=float, default=8.0, help="fastNlMeansDenoising h (0 to disable)")
    parser.add_argument(
        "--sharpen",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Apply unsharp mask before denoising",
    )
    parser.add_argument("--sharpen-sigma", type=float, default=1.2, help="Gaussian sigma for unsharp mask")
    parser.add_argument("--sharpen-amount", type=float, default=1.8, help="Unsharp strength (>1 means stronger)")
    parser.add_argument(
        "--strip-player",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Mask top/bottom player UI bars",
    )
    parser.add_argument("--top-ratio", type=float, default=0.07, help="Top UI strip ratio when strip-player enabled")
    parser.add_argument("--bottom-ratio", type=float, default=0.13, help="Bottom UI strip ratio when strip-player enabled")
    parser.add_argument("--max-corners", type=int, default=2000, help="Max Shi-Tomasi feature points")
    parser.add_argument("--quality-level", type=float, default=0.01, help="Shi-Tomasi quality level")
    parser.add_argument("--min-distance", type=float, default=3.0, help="Minimum distance between feature points")
    parser.add_argument("--save-mask", default="", help="Optional output path for binary mask")
    parser.add_argument("--save-annotated", default="", help="Optional output path for annotated image")
    parser.add_argument("--log-sigma", type=float, default=1.6, help="LoG gaussian sigma")
    parser.add_argument("--log-ksize", type=int, default=3, help="LoG Laplacian kernel size (1/3/5/7)")
    parser.add_argument("--log-threshold", type=int, default=10, help="LoG response threshold (0-255)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    gray = _read_gray_image(Path(args.input))
    if args.sharpen:
        gray = _unsharp(gray, sigma=float(args.sharpen_sigma), amount=float(args.sharpen_amount))
    if args.denoise_h > 0:
        gray = cv2.fastNlMeansDenoising(gray, None, h=float(args.denoise_h), templateWindowSize=7, searchWindowSize=21)
    feature_count = _count_feature_points(gray, args.max_corners, args.quality_level, args.min_distance)
    roi, y_offset = _roi_for_player(gray, bool(args.strip_player), float(args.top_ratio), float(args.bottom_ratio))
    if args.detector == "log":
        mask = _log_mask(roi, args.mode, args.log_sigma, args.log_ksize, args.log_threshold)
    else:
        mask = _target_mask(roi, args.mode, args.threshold, args.open_kernel, args.dilate_kernel)
    count, stats = _count_regions(mask, args.min_area, args.max_area, args.max_aspect, y_offset)
    print(f"feature_point_count={feature_count}")
    print(f"connected_region_count={count}")
    for idx, (left, top, width, height, area) in enumerate(stats, start=1):
        print(f"region[{idx}] bbox=({left},{top},{width},{height}) area={area}")
    if args.save_mask:
        full_mask = np.zeros_like(gray, dtype=np.uint8)
        full_mask[y_offset : y_offset + roi.shape[0], :] = mask
        _save_image(Path(args.save_mask), full_mask)
        print(f"mask_saved={Path(args.save_mask).resolve()}")
    if args.save_annotated:
        annotated = _draw_region_boxes(gray, stats)
        _save_image(Path(args.save_annotated), annotated)
        print(f"annotated_saved={Path(args.save_annotated).resolve()}")


def _read_gray_image(path: Path) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"image not found: {path}")
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise RuntimeError(f"failed to load image: {path}")
    return image


def _count_feature_points(gray: np.ndarray, max_corners: int, quality_level: float, min_distance: float) -> int:
    points = cv2.goodFeaturesToTrack(
        gray,
        maxCorners=max(1, int(max_corners)),
        qualityLevel=max(float(quality_level), 1e-6),
        minDistance=max(float(min_distance), 0.1),
        blockSize=3,
        useHarrisDetector=False,
    )
    return 0 if points is None else int(len(points))


def _unsharp(gray: np.ndarray, sigma: float, amount: float) -> np.ndarray:
    safe_sigma = max(float(sigma), 0.1)
    safe_amount = max(float(amount), 0.0)
    blurred = cv2.GaussianBlur(gray, (0, 0), sigmaX=safe_sigma, sigmaY=safe_sigma)
    sharpened = cv2.addWeighted(gray, safe_amount, blurred, -(safe_amount - 1.0), 0)
    return np.clip(sharpened, 0, 255).astype(np.uint8)


def _roi_for_player(gray: np.ndarray, strip_player: bool, top_ratio: float, bottom_ratio: float) -> tuple[np.ndarray, int]:
    if not strip_player:
        return gray, 0
    h = gray.shape[0]
    top = int(np.clip(round(h * top_ratio), 0, h - 1))
    bottom = int(np.clip(round(h * bottom_ratio), 0, h - top - 1))
    y0 = top
    y1 = h - bottom
    return gray[y0:y1, :], y0


def _target_mask(gray: np.ndarray, mode: str, threshold: int, open_kernel: int, dilate_kernel: int) -> np.ndarray:
    thr = int(np.clip(threshold, 0, 255))
    invert = cv2.THRESH_BINARY_INV if mode == "dark" else cv2.THRESH_BINARY
    _, mask = cv2.threshold(gray, thr, 255, invert)
    if open_kernel > 1:
        kernel = np.ones((open_kernel, open_kernel), dtype=np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    if dilate_kernel > 1:
        kernel = np.ones((dilate_kernel, dilate_kernel), dtype=np.uint8)
        mask = cv2.dilate(mask, kernel, iterations=1)
    return mask


def _log_mask(
    gray: np.ndarray,
    mode: str,
    sigma: float,
    ksize: int,
    threshold: int,
) -> np.ndarray:
    blur = cv2.GaussianBlur(gray, (0, 0), sigmaX=max(float(sigma), 0.1), sigmaY=max(float(sigma), 0.1))
    lap = cv2.Laplacian(blur, cv2.CV_32F, ksize=max(1, int(ksize) | 1))
    response = -lap if mode == "dark" else lap
    response = np.maximum(response, 0.0)
    response_u8 = np.clip(response * 255.0 / (float(response.max()) + 1e-6), 0, 255).astype(np.uint8)
    thr = int(np.clip(threshold, 0, 255))
    _, mask = cv2.threshold(response_u8, thr, 255, cv2.THRESH_BINARY)
    return mask


def _count_regions(
    mask: np.ndarray,
    min_area: int,
    max_area: int,
    max_aspect: float,
    y_offset: int,
) -> tuple[int, list[tuple[int, int, int, int, int]]]:
    n_labels, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    min_pixels = max(int(min_area), 1)
    max_pixels = max(int(max_area), min_pixels)
    aspect_limit = max(float(max_aspect), 1.0)
    regions: list[tuple[int, int, int, int, int]] = []
    for label in range(1, n_labels):
        left = int(stats[label, cv2.CC_STAT_LEFT])
        top = int(stats[label, cv2.CC_STAT_TOP]) + y_offset
        width = int(stats[label, cv2.CC_STAT_WIDTH])
        height = int(stats[label, cv2.CC_STAT_HEIGHT])
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < min_pixels or area > max_pixels or width == 0 or height == 0:
            continue
        aspect = max(width / float(height), height / float(width))
        if aspect > aspect_limit:
            continue
        regions.append((left, top, width, height, area))
    return len(regions), regions


def _draw_region_boxes(gray: np.ndarray, stats: list[tuple[int, int, int, int, int]]) -> np.ndarray:
    canvas = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    for idx, (left, top, width, height, area) in enumerate(stats, start=1):
        cv2.rectangle(canvas, (left, top), (left + width - 1, top + height - 1), (0, 0, 255), 1, cv2.LINE_AA)
        cv2.putText(
            canvas,
            f"{idx}:{area}",
            (left, max(12, top - 3)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (0, 255, 255),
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

