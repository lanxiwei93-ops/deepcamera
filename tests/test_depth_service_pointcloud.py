from __future__ import annotations

from dataclasses import dataclass
import unittest

import numpy as np

from analysis.depth.dfm.config import DepthConfig
from analysis.depth.dfm.types import DepthArtifacts, DepthFrame
from analysis.depth.service import DepthService


@dataclass(frozen=True)
class _WriterConfig:
    save_hz: float = 5.0


class _WriterStub:
    def __init__(self) -> None:
        self.config = _WriterConfig()
        self.enqueued = 0

    def start(self) -> None:
        return

    def stop(self) -> None:
        return

    def enqueue(self, _frame: DepthFrame) -> bool:
        self.enqueued += 1
        return True

    def status(self) -> dict[str, object]:
        return {
            "enabled": True,
            "running": False,
            "saved_count": 0,
            "dropped_count": 0,
            "queue_size": 0,
            "last_saved_path": "",
            "last_error": "",
        }


def _frame(degraded: bool) -> DepthFrame:
    artifacts = DepthArtifacts(
        relative_inv_depth=np.ones((8, 8), dtype=np.float32),
        process_width=8,
        process_height=8,
    )
    return DepthFrame(
        frame_id=1,
        timestamp=1.0,
        image_bytes=b"",
        confidence=0.8,
        degraded=degraded,
        degrade_reason="low_parallax" if degraded else "",
        tracks=100,
        inliers=80,
        parallax_px=1.1,
        dfm_fps=10.0,
        process_ms=5.0,
        e2e_ms=10.0,
        artifacts=artifacts,
    )


class DepthServicePointCloudTests(unittest.TestCase):
    def test_enqueue_every_frame_without_filter(self) -> None:
        stub = _WriterStub()
        service = DepthService(DepthConfig(), pointcloud_writer=stub)  # type: ignore[arg-type]
        service._maybe_enqueue_pointcloud(_frame(False))
        service._maybe_enqueue_pointcloud(_frame(False))
        service._maybe_enqueue_pointcloud(_frame(True))
        service._maybe_enqueue_pointcloud(_frame(False))
        self.assertEqual(stub.enqueued, 4)

    def test_status_exposes_pointcloud_block(self) -> None:
        stub = _WriterStub()
        service = DepthService(DepthConfig(), pointcloud_writer=stub)  # type: ignore[arg-type]
        status = service.status()
        pointcloud = status["pointcloud"]
        self.assertTrue(pointcloud["enabled"])
        self.assertIn("saved_count", pointcloud)


if __name__ == "__main__":
    unittest.main()
