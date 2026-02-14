"""Lazy Monodepth2 runtime wrapper."""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

import cv2  # type: ignore
import numpy as np

from analysis.depth.monodepth2.model_store import ensure_model, resolve_weight_paths


class Monodepth2Runtime:
    """Load Monodepth2 model and run disparity inference."""

    def __init__(
        self,
        model_name: str,
        models_dir: Path,
        force_cpu: bool = False,
    ) -> None:
        self.model_name = (model_name or "mono+stereo_640x192").strip()
        self.models_dir = Path(models_dir)
        self.force_cpu = bool(force_cpu)
        self.ready = False
        self.reason = "not_initialized"
        self.feed_width = 640
        self.feed_height = 192
        self.device_name = "cpu"
        self._init_attempted = False
        self._torch: Any = None
        self._f_interpolate: Any = None
        self._encoder: Any = None
        self._depth_decoder: Any = None

    def initialize(self) -> bool:
        """Initialize dependencies and load model weights once."""
        if self.ready:
            return True
        if self._init_attempted:
            return False
        self._init_attempted = True
        ok, message = _import_deps()
        if not ok:
            self.reason = message
            return False
        try:
            self._load_model()
        except Exception as exc:  # noqa: BLE001
            self.reason = str(exc)
            self.ready = False
            return False
        self.ready = True
        self.reason = ""
        return True

    def infer_inverse_depth(self, bgr: np.ndarray) -> np.ndarray:
        """Predict normalized inverse depth map from BGR image."""
        if not self.ready and not self.initialize():
            raise RuntimeError(self.reason or "runtime_init_failed")
        if bgr.ndim != 3 or bgr.shape[2] != 3:
            raise ValueError("Expected BGR uint8 image")
        tensor, out_h, out_w, restore = self._preprocess(bgr)
        with self._torch.no_grad():
            features = self._encoder(tensor)
            outputs = self._depth_decoder(features)
            disp = outputs[("disp", 0)].squeeze().detach().cpu().numpy().astype(np.float32, copy=False)
        inv_depth = _restore_disparity(disp, restore, out_h, out_w)
        return _normalize_disparity(inv_depth)

    def status(self) -> dict[str, object]:
        return {
            "ready": self.ready,
            "reason": self.reason,
            "device": self.device_name,
            "model_name": self.model_name,
            "feed_width": self.feed_width,
            "feed_height": self.feed_height,
        }

    def _load_model(self) -> None:
        torch = importlib.import_module("torch")
        functional = importlib.import_module("torch.nn.functional")
        networks = importlib.import_module("analysis.depth.monodepth2.networks")
        device = "cpu"
        if torch.cuda.is_available() and not self.force_cpu:
            device = "cuda"
        self._torch = torch
        self._f_interpolate = functional.interpolate
        self.device_name = device
        model_dir = ensure_model(self.model_name, self.models_dir)
        encoder_path, depth_path = resolve_weight_paths(model_dir)
        encoder = networks.ResnetEncoder(18, False)
        loaded_dict_enc = torch.load(str(encoder_path), map_location=device)
        self.feed_height = int(loaded_dict_enc.get("height", 192))
        self.feed_width = int(loaded_dict_enc.get("width", 640))
        filtered = {k: v for k, v in loaded_dict_enc.items() if k in encoder.state_dict()}
        encoder.load_state_dict(filtered)
        depth_decoder = networks.DepthDecoder(num_ch_enc=encoder.num_ch_enc, scales=range(4))
        depth_decoder.load_state_dict(torch.load(str(depth_path), map_location=device))
        self._encoder = encoder.to(device).eval()
        self._depth_decoder = depth_decoder.to(device).eval()

    def _preprocess(self, bgr: np.ndarray) -> tuple[Any, int, int, tuple[int, int, int, int]]:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        out_h, out_w = rgb.shape[:2]
        resized, restore = _letterbox_rgb(rgb, self.feed_width, self.feed_height)
        array = resized.astype(np.float32) / 255.0
        chw = np.transpose(array, (2, 0, 1))
        tensor = self._torch.from_numpy(chw).unsqueeze(0).to(self.device_name)
        return tensor, out_h, out_w, restore


def _import_deps() -> tuple[bool, str]:
    try:
        importlib.import_module("torch")
    except Exception as exc:  # noqa: BLE001
        return False, f"torch_unavailable:{exc}"
    try:
        importlib.import_module("torchvision")
    except Exception as exc:  # noqa: BLE001
        return False, f"torchvision_unavailable:{exc}"
    return True, ""


def _normalize_disparity(disp: np.ndarray) -> np.ndarray:
    if disp.size == 0:
        return np.empty((0, 0), dtype=np.float32)
    valid = np.isfinite(disp) & (disp > 0.0)
    if np.count_nonzero(valid) < 16:
        return np.zeros_like(disp, dtype=np.float32)
    values = disp[valid]
    low = float(np.percentile(values, 2))
    high = float(np.percentile(values, 98))
    if high <= low:
        return np.zeros_like(disp, dtype=np.float32)
    normalized = (disp - low) / (high - low)
    normalized = np.clip(normalized, 0.0, 1.0)
    normalized[~valid] = 0.0
    normalized[normalized < 0.02] = 0.0
    return normalized.astype(np.float32, copy=False)


def _letterbox_rgb(rgb: np.ndarray, dst_w: int, dst_h: int) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    src_h, src_w = rgb.shape[:2]
    if src_h <= 0 or src_w <= 0:
        blank = np.zeros((dst_h, dst_w, 3), dtype=np.uint8)
        return blank, (0, 0, dst_h, dst_w)
    scale = min(dst_w / float(src_w), dst_h / float(src_h))
    scaled_w = max(1, int(round(src_w * scale)))
    scaled_h = max(1, int(round(src_h * scale)))
    resized = cv2.resize(rgb, (scaled_w, scaled_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.zeros((dst_h, dst_w, 3), dtype=np.uint8)
    y0 = (dst_h - scaled_h) // 2
    x0 = (dst_w - scaled_w) // 2
    canvas[y0 : y0 + scaled_h, x0 : x0 + scaled_w] = resized
    return canvas, (y0, x0, scaled_h, scaled_w)


def _restore_disparity(
    disp: np.ndarray,
    restore: tuple[int, int, int, int],
    out_h: int,
    out_w: int,
) -> np.ndarray:
    y0, x0, scaled_h, scaled_w = restore
    cropped = disp[y0 : y0 + scaled_h, x0 : x0 + scaled_w]
    if cropped.size == 0:
        return np.zeros((out_h, out_w), dtype=np.float32)
    restored = cv2.resize(cropped, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
    return restored.astype(np.float32, copy=False)
