from __future__ import annotations

import json
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

from analysis.depth.dfm.types import DepthArtifacts, DepthFrame
from analysis.depth.map.config import PointCloudConfig
from analysis.depth.map.writer import PointCloudWriter


def _depth_frame(frame_id: int, timestamp: float) -> DepthFrame:
    artifacts = DepthArtifacts(
        relative_inv_depth=np.ones((8, 8), dtype=np.float32),
        process_width=8,
        process_height=8,
    )
    return DepthFrame(
        frame_id=frame_id,
        timestamp=timestamp,
        image_bytes=b"",
        confidence=0.9,
        degraded=False,
        degrade_reason="",
        tracks=120,
        inliers=80,
        parallax_px=1.2,
        dfm_fps=15.0,
        process_ms=10.0,
        e2e_ms=20.0,
        artifacts=artifacts,
    )


class PointCloudWriterTests(unittest.TestCase):
    def test_writes_ply_and_json(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            config = PointCloudConfig(output_dir=Path(temp_dir), sample_stride=2, max_files=10)
            writer = PointCloudWriter(config)
            writer.start()
            self.assertTrue(writer.enqueue(_depth_frame(7, 10.5)))
            time.sleep(0.3)
            writer.stop()
            status = writer.status()
            self.assertGreaterEqual(status["saved_count"], 1)
            ply_path = Path(status["last_saved_path"])
            self.assertTrue(ply_path.exists())
            meta_path = ply_path.with_suffix(".json")
            self.assertTrue(meta_path.exists())
            payload = json.loads(meta_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["frame_id"], 7)
            self.assertEqual(payload["sample_stride"], 2)
            self.assertEqual(payload["coordinate_system"], "opencv_camera_x_right_y_down_z_forward")

    def test_queue_overflow_before_start_returns_false(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            config = PointCloudConfig(output_dir=Path(temp_dir), queue_size=1, max_files=10)
            writer = PointCloudWriter(config)
            first_ok = writer.enqueue(_depth_frame(1, 1.0))
            second_ok = writer.enqueue(_depth_frame(2, 2.0))
            self.assertTrue(first_ok)
            self.assertFalse(second_ok)
            status = writer.status()
            self.assertEqual(status["queue_size"], 1)
            self.assertEqual(status["dropped_count"], 0)

    def test_session_keeps_all_frames(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            config = PointCloudConfig(output_dir=Path(temp_dir), sample_stride=2, max_files=10)
            writer = PointCloudWriter(config)
            writer.start()
            self.assertTrue(writer.enqueue(_depth_frame(7, 10.5)))
            time.sleep(0.2)
            self.assertTrue(writer.enqueue(_depth_frame(8, 10.8)))
            time.sleep(0.3)
            writer.stop()
            ply_files = sorted(Path(temp_dir).glob("*.ply"))
            json_files = sorted(Path(temp_dir).glob("*.json"))
            self.assertEqual(len(ply_files), 2)
            self.assertEqual(len(json_files), 2)


if __name__ == "__main__":
    unittest.main()
