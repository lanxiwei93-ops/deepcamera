"""Frame processing logic."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any


class FrameProcessor:
    """Process frame bytes and expose simple metrics."""

    def __init__(self, output_dir: Path) -> None:
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.buffer_size = 1
        self.latest_slot = -1
        self.frame_count = 0
        self.total_bytes = 0
        self.first_frame_at = 0.0
        self.last_frame_at = 0.0

    def process_frame(self, frame: bytes) -> dict[str, Any]:
        """Save latest frame and update stats."""
        now = time.time()
        if self.frame_count == 0:
            self.first_frame_at = now
        slot = 0
        frame_path = self._slot_path(slot)
        frame_path.write_bytes(frame)
        self.latest_slot = slot
        self.frame_count += 1
        self.total_bytes += len(frame)
        self.last_frame_at = now
        return {
            "frame_count": self.frame_count,
            "size_bytes": len(frame),
            "fps": round(self._fps(), 2),
            "latest_slot": self.latest_slot,
            "latest_frame_path": str(frame_path),
        }

    def status(self) -> dict[str, Any]:
        """Return processing summary."""
        latest_path = self._slot_path(self.latest_slot) if self.latest_slot >= 0 else None
        return {
            "frame_count": self.frame_count,
            "total_bytes": self.total_bytes,
            "fps": round(self._fps(), 2),
            "latest_frame_path": str(latest_path) if latest_path else None,
            "latest_slot": self.latest_slot,
            "buffer_size": self.buffer_size,
            "last_frame_at": self.last_frame_at,
        }

    def _fps(self) -> float:
        if self.frame_count <= 1:
            return 0.0
        elapsed = max(self.last_frame_at - self.first_frame_at, 1e-6)
        return self.frame_count / elapsed

    def _slot_path(self, slot: int) -> Path:
        return self.output_dir / f"latest_{slot}.jpg"
