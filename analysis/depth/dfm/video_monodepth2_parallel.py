"""Monodepth2 video transcode execution (single and parallel workers)."""

from __future__ import annotations

import queue
import threading
from typing import Any, Callable

import cv2  # type: ignore
import numpy as np

from analysis.depth.monodepth2.runtime import Monodepth2Runtime

EngineDeviceFn = Callable[[Any], str]
AssertCudaFn = Callable[[bool, str, str], None]
ProgressFactory = Callable[[int, bool], Any]


def transcode_monodepth2_video(
    capture: cv2.VideoCapture,
    writer: Any,
    runtime: Monodepth2Runtime,
    total_frames: int,
    enforce_cuda: bool,
    show_progress: bool,
    infer_workers: int,
    infer_chunk: int,
    max_frames: int,
    engine_device: EngineDeviceFn,
    assert_cuda: AssertCudaFn,
    progress_factory: ProgressFactory,
    to_bgr: Callable[[np.ndarray, tuple[int, int]], np.ndarray],
) -> tuple[int, int, str]:
    workers = max(1, int(infer_workers))
    chunk = max(1, int(infer_chunk))
    if workers <= 1:
        return _single(
            capture,
            writer,
            runtime,
            total_frames,
            enforce_cuda,
            show_progress,
            max_frames,
            engine_device,
            assert_cuda,
            progress_factory,
            to_bgr,
        )
    return _parallel(
        capture,
        writer,
        runtime,
        total_frames,
        enforce_cuda,
        show_progress,
        workers,
        chunk,
        max_frames,
        engine_device,
        assert_cuda,
        progress_factory,
        to_bgr,
    )


def _single(
    capture: cv2.VideoCapture,
    writer: Any,
    runtime: Monodepth2Runtime,
    total_frames: int,
    enforce_cuda: bool,
    show_progress: bool,
    max_frames: int,
    engine_device: EngineDeviceFn,
    assert_cuda: AssertCudaFn,
    progress_factory: ProgressFactory,
    to_bgr: Callable[[np.ndarray, tuple[int, int]], np.ndarray],
) -> tuple[int, int, str]:
    frame_id = 0
    checked = False
    accel_device = engine_device(runtime)
    progress = progress_factory(total_frames, show_progress)
    while max_frames <= 0 or frame_id < max_frames:
        ok, frame = capture.read()
        if not ok:
            break
        inv_depth = runtime.infer_inverse_depth(frame)
        accel_device = engine_device(runtime)
        if enforce_cuda and not checked:
            assert_cuda(True, accel_device, "monodepth2")
            checked = True
        writer.write(to_bgr(inv_depth, frame.shape[:2]))
        frame_id += 1
        progress.update(frame_id, accel_device)
    progress.finish(frame_id, accel_device)
    if frame_id == 0:
        raise RuntimeError("Input video has no readable frames")
    return frame_id, 0, accel_device


def _parallel(
    capture: cv2.VideoCapture,
    writer: Any,
    runtime: Monodepth2Runtime,
    total_frames: int,
    enforce_cuda: bool,
    show_progress: bool,
    infer_workers: int,
    infer_chunk: int,
    max_frames: int,
    engine_device: EngineDeviceFn,
    assert_cuda: AssertCudaFn,
    progress_factory: ProgressFactory,
    to_bgr: Callable[[np.ndarray, tuple[int, int]], np.ndarray],
) -> tuple[int, int, str]:
    workers = _build_worker_runtimes(runtime, infer_workers)
    q_in: queue.Queue[tuple[int, list[np.ndarray]] | None] = queue.Queue(maxsize=infer_workers * 2)
    q_out: queue.Queue[tuple[int, list[np.ndarray], str] | None] = queue.Queue(maxsize=infer_workers * 2)
    errors: list[Exception] = []
    reader = threading.Thread(
        target=_read_chunks,
        args=(capture, q_in, infer_chunk, infer_workers, max_frames, errors),
        daemon=True,
    )
    infer_threads = [
        threading.Thread(target=_worker_loop, args=(r, q_in, q_out, engine_device, errors, to_bgr), daemon=True)
        for r in workers
    ]
    reader.start()
    for t in infer_threads:
        t.start()
    progress = progress_factory(total_frames, show_progress)
    frame_written = 0
    next_chunk = 0
    checked = False
    accel_device = "cpu"
    cache: dict[int, tuple[list[np.ndarray], str]] = {}
    ended = 0
    while ended < infer_workers:
        if errors:
            raise RuntimeError(str(errors[0]))
        item = q_out.get()
        if item is None:
            ended += 1
            continue
        chunk_id, frames, chunk_device = item
        cache[chunk_id] = (frames, chunk_device)
        while next_chunk in cache:
            ready_frames, accel_device = cache.pop(next_chunk)
            if enforce_cuda and not checked:
                assert_cuda(True, accel_device, "monodepth2")
                checked = True
            for bgr in ready_frames:
                writer.write(bgr)
                frame_written += 1
                progress.update(frame_written, accel_device)
            next_chunk += 1
    progress.finish(frame_written, accel_device)
    if errors:
        raise RuntimeError(str(errors[0]))
    if frame_written == 0:
        raise RuntimeError("Input video has no readable frames")
    return frame_written, 0, accel_device


def _build_worker_runtimes(base: Monodepth2Runtime, count: int) -> list[Monodepth2Runtime]:
    runtimes: list[Monodepth2Runtime] = [base]
    for _ in range(1, count):
        runtime = Monodepth2Runtime(base.model_name, base.models_dir, force_cpu=base.force_cpu)
        if not runtime.initialize():
            raise RuntimeError(f"monodepth2_init_failed:{runtime.reason}")
        runtimes.append(runtime)
    return runtimes


def _read_chunks(
    capture: cv2.VideoCapture,
    q_in: queue.Queue[tuple[int, list[np.ndarray]] | None],
    infer_chunk: int,
    workers: int,
    max_frames: int,
    errors: list[Exception],
) -> None:
    try:
        chunk_id = 0
        read_count = 0
        while max_frames <= 0 or read_count < max_frames:
            frames: list[np.ndarray] = []
            for _ in range(infer_chunk):
                if max_frames > 0 and read_count >= max_frames:
                    break
                ok, frame = capture.read()
                if not ok:
                    break
                frames.append(frame)
                read_count += 1
            if not frames:
                break
            q_in.put((chunk_id, frames))
            chunk_id += 1
    except Exception as exc:  # noqa: BLE001
        errors.append(exc)
    finally:
        for _ in range(workers):
            q_in.put(None)


def _worker_loop(
    runtime: Monodepth2Runtime,
    q_in: queue.Queue[tuple[int, list[np.ndarray]] | None],
    q_out: queue.Queue[tuple[int, list[np.ndarray], str] | None],
    engine_device: EngineDeviceFn,
    errors: list[Exception],
    to_bgr: Callable[[np.ndarray, tuple[int, int]], np.ndarray],
) -> None:
    try:
        while True:
            item = q_in.get()
            if item is None:
                break
            chunk_id, frames = item
            out_frames: list[np.ndarray] = []
            for frame in frames:
                inv_depth = runtime.infer_inverse_depth(frame)
                out_frames.append(to_bgr(inv_depth, frame.shape[:2]))
            q_out.put((chunk_id, out_frames, engine_device(runtime)))
    except Exception as exc:  # noqa: BLE001
        errors.append(exc)
    finally:
        q_out.put(None)
