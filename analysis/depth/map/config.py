"""Configuration for point-cloud persistence."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class PointCloudConfig:
    """Runtime knobs for point-cloud output."""

    enabled: bool = True
    output_dir: Path = Path("stream_runtime/pointcloud")
    save_hz: float = 5.0
    sample_stride: int = 4
    max_files: int = 1000
    queue_size: int = 32

    def normalized(self) -> "PointCloudConfig":
        """Return safe config values with clamped ranges."""
        return PointCloudConfig(
            enabled=bool(self.enabled),
            output_dir=Path(self.output_dir),
            save_hz=max(float(self.save_hz), 0.1),
            sample_stride=max(int(self.sample_stride), 1),
            max_files=max(int(self.max_files), 1),
            queue_size=max(int(self.queue_size), 1),
        )
