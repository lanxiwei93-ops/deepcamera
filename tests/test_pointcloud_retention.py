from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from analysis.depth.map.retention import (
    clear_all_pointclouds,
    keep_only_file_pair,
    trim_pointcloud_outputs,
)


class PointCloudRetentionTests(unittest.TestCase):
    def test_trim_keeps_latest_pairs(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            for idx in range(1, 6):
                stem = root / f"frame_{idx}_{idx * 1000}"
                stem.with_suffix(".ply").write_bytes(b"ply")
                stem.with_suffix(".json").write_text("{}", encoding="utf-8")
            removed = trim_pointcloud_outputs(root, max_files=3)
            self.assertEqual(removed, 2)
            ply_names = sorted(path.name for path in root.glob("*.ply"))
            json_names = sorted(path.name for path in root.glob("*.json"))
            self.assertEqual(
                ply_names,
                ["frame_3_3000.ply", "frame_4_4000.ply", "frame_5_5000.ply"],
            )
            self.assertEqual(
                json_names,
                ["frame_3_3000.json", "frame_4_4000.json", "frame_5_5000.json"],
            )

    def test_keep_only_file_pair(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            keep = root / "frame_9_9000.ply"
            keep.write_bytes(b"ply")
            keep.with_suffix(".json").write_text("{}", encoding="utf-8")
            for idx in range(1, 4):
                stem = root / f"frame_{idx}_{idx * 1000}"
                stem.with_suffix(".ply").write_bytes(b"ply")
                stem.with_suffix(".json").write_text("{}", encoding="utf-8")
            removed = keep_only_file_pair(root, keep)
            self.assertEqual(removed, 3)
            self.assertEqual(sorted(path.name for path in root.glob("*.ply")), ["frame_9_9000.ply"])
            self.assertEqual(sorted(path.name for path in root.glob("*.json")), ["frame_9_9000.json"])

    def test_clear_all_pointclouds(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            for idx in range(1, 6):
                stem = root / f"frame_{idx}_{idx * 1000}"
                stem.with_suffix(".ply").write_bytes(b"ply")
                stem.with_suffix(".json").write_text("{}", encoding="utf-8")
            removed = clear_all_pointclouds(root)
            self.assertEqual(removed, 10)  # 5 ply + 5 json
            self.assertEqual(list(root.glob("frame_*")), [])


if __name__ == "__main__":
    unittest.main()
