"""RTV-style mask smoothing via rolling guidance filtering."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2  # type: ignore
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Apply RTV-style smoothing to a mask image")
    parser.add_argument("--input", required=True, help="Input mask path")
    parser.add_argument("--output", required=True, help="Output mask path")
    parser.add_argument("--sigma-space", type=float, default=7.0, help="Bilateral sigmaSpace")
    parser.add_argument("--sigma-color", type=float, default=0.08, help="Bilateral sigmaColor in [0,1]")
    parser.add_argument("--iters", type=int, default=4, help="Rolling guidance iterations")
    parser.add_argument("--threshold", type=int, default=24, help="Binarization threshold after RTV")
    parser.add_argument("--open-kernel", type=int, default=0, help="Morph open kernel (0/1 to disable)")
    parser.add_argument("--close-kernel", type=int, default=0, help="Morph close kernel (0/1 to disable)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    gray = _read_gray(Path(args.input))
    smoothed = _rtv_like_smooth(
        gray=gray,
        sigma_space=float(args.sigma_space),
        sigma_color=float(args.sigma_color),
        iterations=int(args.iters),
    )
    mask = _to_binary(smoothed, int(args.threshold))
    mask = _morph_clean(mask, int(args.open_kernel), int(args.close_kernel))
    _save_image(Path(args.output), mask)
    print(f"input={Path(args.input).resolve()}")
    print(f"output={Path(args.output).resolve()}")
    print(f"nonzero_pixels={int(np.count_nonzero(mask))}")


def _read_gray(path: Path) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"image not found: {path}")
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise RuntimeError(f"failed to load image: {path}")
    return image


def _rtv_like_smooth(
    gray: np.ndarray,
    sigma_space: float,
    sigma_color: float,
    iterations: int,
) -> np.ndarray:
    structure = gray.astype(np.float32) / 255.0
    space = max(float(sigma_space), 0.1)
    color = np.clip(float(sigma_color), 1e-4, 1.0) * 255.0
    steps = max(int(iterations), 1)
    for _ in range(steps):
        structure = cv2.bilateralFilter(structure, d=0, sigmaColor=color, sigmaSpace=space)
    out = np.clip(structure * 255.0, 0, 255).astype(np.uint8)
    return out


def _to_binary(image: np.ndarray, threshold: int) -> np.ndarray:
    thr = int(np.clip(threshold, 0, 255))
    _, mask = cv2.threshold(image, thr, 255, cv2.THRESH_BINARY)
    return mask


def _morph_clean(mask: np.ndarray, open_kernel: int, close_kernel: int) -> np.ndarray:
    out = mask
    if open_kernel > 1:
        k = np.ones((open_kernel, open_kernel), dtype=np.uint8)
        out = cv2.morphologyEx(out, cv2.MORPH_OPEN, k, iterations=1)
    if close_kernel > 1:
        k = np.ones((close_kernel, close_kernel), dtype=np.uint8)
        out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, k, iterations=1)
    return out


def _save_image(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise RuntimeError(f"failed to save image: {path}")


if __name__ == "__main__":
    main()
