"""Unified CV2 workflow for image/video with built-in MP4 export."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np

from .gpu_ops import (
    ComputeBackend,
    bgr_to_gray,
    close_mask,
    denoise,
    log_mask,
    remove_single_pixel_parts,
    resolve_backend,
    unsharp,
)
from .high_gray_regions import _roi_for_player
from .opencv_bootstrap import cv2
from .remove_rings import _filter_by_ring_components
from .ring_locator import _detect_rings, _draw_labels


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run full ring-target extraction workflow")
    parser.add_argument("--input", required=True, help="Input image/video path")
    parser.add_argument("--out-dir", default="stream_runtime", help="Output directory")
    parser.add_argument("--prefix", default="", help="Output filename prefix")
    parser.add_argument("--log-sigma", type=float, default=5, help="LoG sigma")
    parser.add_argument("--log-ksize", type=int, default=3, help="LoG laplacian ksize")
    parser.add_argument("--log-threshold", type=int, default=10, help="LoG threshold")
    parser.add_argument("--close-kernel", type=int, default=3, help="Close kernel size")
    parser.add_argument("--close-iters", type=int, default=1, help="Close iterations")
    parser.add_argument(
        "--remove-single-pixel",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Remove single-pixel-width texture before ring filtering",
    )
    parser.add_argument("--ring-min-area", type=int, default=8, help="Min component area for ring decision")
    parser.add_argument("--ring-min-hole-area", type=int, default=6, help="Min hole area for ring decision")
    parser.add_argument(
        "--strip-player",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Mask top/bottom player UI bars before LoG (disabled by default)",
    )
    parser.add_argument("--top-ratio", type=float, default=0.07, help="Top strip ratio")
    parser.add_argument("--bottom-ratio", type=float, default=0.13, help="Bottom strip ratio")
    parser.add_argument(
        "--sharpen",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Apply unsharp mask before LoG",
    )
    parser.add_argument("--sharpen-sigma", type=float, default=1.2, help="Unsharp sigma")
    parser.add_argument("--sharpen-amount", type=float, default=1.8, help="Unsharp amount")
    parser.add_argument("--denoise-h", type=float, default=8.0, help="fastNlMeans h (0 disables)")
    parser.add_argument(
        "--compute-backend",
        choices=["auto", "cuda", "opencl", "cpu"],
        default="auto",
        help="Compute backend for CV2 ops",
    )
    parser.add_argument("--max-frames", type=int, default=0, help="Max frames for video (0=all)")
    parser.add_argument("--save-steps", action=argparse.BooleanOptionalAction, default=False, help="Save step images")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    src_path = Path(args.input)
    if not src_path.exists():
        raise FileNotFoundError(f"input not found: {src_path}")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = src_path.stem
    prefix = f"{args.prefix}_" if args.prefix else ""
    base = f"{prefix}{stem}"
    if _is_video(src_path):
        _run_video(src_path, out_dir, base, args)
    else:
        _run_image(src_path, out_dir, base, args)


def _run_image(src_path: Path, out_dir: Path, base: str, args: argparse.Namespace) -> None:
    backend = resolve_backend(str(args.compute_backend))
    bgr = cv2.imread(str(src_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(f"failed to load color image: {src_path}")
    gray = bgr_to_gray(bgr, backend)
    result = _process_frame(gray, bgr, args, backend)
    _save(out_dir / f"{base}_final_mask.png", result["final_mask"])
    _save(out_dir / f"{base}_final_labeled.png", result["labeled"])
    if args.save_steps:
        _save(out_dir / f"{base}_step1_log_mask.png", result["log_mask"])
        _save(out_dir / f"{base}_step2_close.png", result["close_mask"])
        _save(out_dir / f"{base}_step3_remove_singlepx.png", result["single_removed"])
    print(f"input={src_path.resolve()}")
    print(f"final_mask={(out_dir / f'{base}_final_mask.png').resolve()}")
    print(f"final_labeled={(out_dir / f'{base}_final_labeled.png').resolve()}")
    print(f"compute_backend={backend.name} ({backend.detail})")
    print(f"ring_count={result['ring_count']}")


def _run_video(src_path: Path, out_dir: Path, base: str, args: argparse.Namespace) -> None:
    backend = resolve_backend(str(args.compute_backend))
    cap = cv2.VideoCapture(str(src_path))
    if not cap.isOpened():
        raise RuntimeError(f"failed to open video: {src_path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = 25.0 if fps <= 0 else fps
    total_raw = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    writer_mask: cv2.VideoWriter | None = None
    writer_label: cv2.VideoWriter | None = None
    count = 0
    ring_sum = 0
    max_frames = max(int(args.max_frames), 0)
    total_frames = total_raw if max_frames == 0 else min(total_raw, max_frames) if total_raw > 0 else max_frames
    p_mask = out_dir / f"{base}_final_mask.mp4"
    p_label = out_dir / f"{base}_final_labeled.mp4"
    step_dir = out_dir / f"{base}_steps" if args.save_steps else None
    if step_dir is not None:
        step_dir.mkdir(parents=True, exist_ok=True)
    print(f"processing_backend={backend.name} ({backend.detail})")
    started = time.perf_counter()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if max_frames > 0 and count >= max_frames:
                break
            gray = bgr_to_gray(frame, backend)
            result = _process_frame(gray, frame, args, backend)
            if writer_mask is None or writer_label is None:
                h, w = gray.shape[:2]
                writer_mask = _make_writer(p_mask, fps, (w, h), is_color=False)
                writer_label = _make_writer(p_label, fps, (w, h), is_color=True)
            writer_mask.write(result["final_mask"])
            writer_label.write(result["labeled"])
            count += 1
            ring_sum += int(result["ring_count"])
            _print_video_progress(count, total_frames, started, backend.name)
            if step_dir is not None:
                idx = f"{count:04d}"
                _save(step_dir / f"frame_{idx}_step1_log_mask.png", result["log_mask"])
                _save(step_dir / f"frame_{idx}_step2_close.png", result["close_mask"])
                _save(step_dir / f"frame_{idx}_step3_remove_singlepx.png", result["single_removed"])
                _save(step_dir / f"frame_{idx}_final_mask.png", result["final_mask"])
                _save(step_dir / f"frame_{idx}_final_labeled.png", result["labeled"])
    finally:
        if count > 0:
            print()
        cap.release()
        if writer_mask is not None:
            writer_mask.release()
        if writer_label is not None:
            writer_label.release()
    print(f"input={src_path.resolve()}")
    print(f"frames={count}")
    print(f"final_mask_mp4={p_mask.resolve()}")
    print(f"final_labeled_mp4={p_label.resolve()}")
    print(f"compute_backend={backend.name} ({backend.detail})")
    avg = 0.0 if count == 0 else (ring_sum / float(count))
    print(f"ring_count_avg={avg:.2f}")


def _process_frame(
    gray: np.ndarray,
    bgr: np.ndarray,
    args: argparse.Namespace,
    backend: ComputeBackend,
) -> dict[str, np.ndarray | int]:
    pre = _preprocess_gray(
        gray=gray,
        sharpen=bool(args.sharpen),
        sharpen_sigma=float(args.sharpen_sigma),
        sharpen_amount=float(args.sharpen_amount),
        denoise_h=float(args.denoise_h),
        backend=backend,
    )
    roi, y_offset = _roi_for_player(pre, bool(args.strip_player), float(args.top_ratio), float(args.bottom_ratio))
    log_mask_roi = log_mask(roi, "dark", float(args.log_sigma), int(args.log_ksize), int(args.log_threshold), backend)
    full_log_mask = np.zeros_like(gray, dtype=np.uint8)
    full_log_mask[y_offset : y_offset + roi.shape[0], :] = log_mask_roi
    close_out = close_mask(full_log_mask, int(args.close_kernel), int(args.close_iters), backend)
    single_removed = remove_single_pixel_parts(close_out, backend) if args.remove_single_pixel else close_out
    final_mask, _, _ = _filter_by_ring_components(
        single_removed,
        mode="remove-non-rings",
        min_area=int(args.ring_min_area),
        min_hole_area=int(args.ring_min_hole_area),
    )
    rings = _detect_rings(
        final_mask,
        min_outer_area=float(max(args.ring_min_area, 1)),
        min_hole_area=float(max(args.ring_min_hole_area, 1)),
        center_mode="moments",
    )
    labeled = _draw_labels(bgr, rings)
    return {
        "log_mask": full_log_mask,
        "close_mask": close_out,
        "single_removed": single_removed,
        "final_mask": final_mask,
        "labeled": labeled,
        "ring_count": len(rings),
    }


def _is_video(path: Path) -> bool:
    return path.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv", ".wmv", ".m4v", ".webm"}


def _preprocess_gray(
    gray: np.ndarray,
    sharpen: bool,
    sharpen_sigma: float,
    sharpen_amount: float,
    denoise_h: float,
    backend: ComputeBackend,
) -> np.ndarray:
    out = gray
    if sharpen:
        out = unsharp(out, sharpen_sigma, sharpen_amount, backend)
    if denoise_h > 0:
        out = denoise(out, float(denoise_h), backend)
    return out


def _save(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise RuntimeError(f"failed to save image: {path}")


def _print_video_progress(done: int, total: int, started: float, backend_name: str) -> None:
    elapsed = max(time.perf_counter() - started, 1e-6)
    fps = done / elapsed
    if total > 0:
        pct = min(100.0, done * 100.0 / total)
        width = 26
        filled = int(width * pct / 100.0)
        bar = "#" * filled + "-" * (width - filled)
        msg = f"\r[{bar}] {done}/{total} {pct:5.1f}% {fps:5.2f} fps backend={backend_name}"
    else:
        msg = f"\r[frames={done}] {fps:5.2f} fps backend={backend_name}"
    print(msg, end="", flush=True)


def _make_writer(path: Path, fps: float, size: tuple[int, int], is_color: bool) -> cv2.VideoWriter:
    path.parent.mkdir(parents=True, exist_ok=True)
    for code in ("mp4v", "avc1"):
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*code), fps, size, is_color)
        if writer.isOpened():
            return writer
        writer.release()
    raise RuntimeError(f"failed to create mp4 writer: {path}")


if __name__ == "__main__":
    main()
