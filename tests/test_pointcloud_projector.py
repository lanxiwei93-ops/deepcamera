from __future__ import annotations

import unittest

import numpy as np

from analysis.depth.map.projector import camera_to_world_xyz, inverse_depth_to_xyz


class PointCloudProjectorTests(unittest.TestCase):
    def test_stride_sampling_count(self) -> None:
        inv_depth = np.ones((16, 16), dtype=np.float32)
        points = inverse_depth_to_xyz(inv_depth, stride=4)
        self.assertEqual(points.shape, (16, 3))

    def test_coordinate_axes_and_monotonic_depth(self) -> None:
        row = np.linspace(0.1, 1.0, 12, dtype=np.float32)
        inv_depth = np.tile(row, (8, 1))
        points = inverse_depth_to_xyz(inv_depth, stride=1)
        self.assertGreater(points.shape[0], 0)
        first = points[0]
        self.assertLess(first[0], 0.0)
        self.assertLess(first[1], 0.0)
        self.assertGreater(first[2], 0.0)
        z_values = points[:12, 2]
        self.assertGreater(z_values[0], z_values[-1])

    def test_world_transform_with_translation(self) -> None:
        points = np.array([[1.0, 2.0, 3.0]], dtype=np.float32)
        world = camera_to_world_xyz(points, orient_deg=(0.0, 0.0, 0.0), world_pos=(5.0, -1.0, 2.0))
        self.assertEqual(world.shape, (1, 3))
        self.assertAlmostEqual(float(world[0, 0]), 6.0, places=5)
        self.assertAlmostEqual(float(world[0, 1]), 1.0, places=5)
        self.assertAlmostEqual(float(world[0, 2]), 5.0, places=5)


if __name__ == "__main__":
    unittest.main()
