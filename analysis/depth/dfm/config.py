"""Configuration for realtime DfM."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DepthConfig:
    """Runtime knobs for depth estimation."""

    target_fps: float = 15.0
    process_width: int = 640
    max_refs: int = 2
    max_features: int = 1200
    min_tracks: int = 150
    min_inliers: int = 80
    min_parallax_px: float = 0.8
    smooth_alpha: float = 0.7
    gaussian_sigma: float = 1
    queue_size: int = 2
    hwaccel: str = "auto"
    mono_model_name: str = "mono+stereo_640x192"
    mono_models_dir: str = "stream_runtime/models/monodepth2"
    mono_force_cpu: bool = False

    def normalized(self) -> "DepthConfig":
        """Return a safe config with clamped values."""
        return DepthConfig(
            target_fps=max(self.target_fps, 1.0),
            process_width=max(self.process_width, 160),
            max_refs=max(self.max_refs, 1),
            max_features=max(self.max_features, 200),
            min_tracks=max(self.min_tracks, 8),
            min_inliers=max(self.min_inliers, 8),
            min_parallax_px=max(self.min_parallax_px, 0.01),
            smooth_alpha=min(max(self.smooth_alpha, 0.0), 1.0),
            gaussian_sigma=max(self.gaussian_sigma, 1.0),
            queue_size=max(self.queue_size, 1),
            hwaccel=(self.hwaccel or "auto").strip().lower(),
            mono_model_name=(self.mono_model_name or "mono+stereo_640x192").strip(),
            mono_models_dir=(self.mono_models_dir or "stream_runtime/models/monodepth2").strip(),
            mono_force_cpu=bool(self.mono_force_cpu),
        )
