from collections import Counter
import unittest

import numpy as np

from sandbox.volume_flow import Point, advance, assisted, midpoint, motion, score


class VolumeFlowTests(unittest.TestCase):
    def setUp(self):
        # The marker lies inside the four surrounding voxels, at no voxel center.
        self.point = Point(np.zeros(3), np.zeros(3), np.full(3, 100))
        self.start = np.array([
            [1, -.04, -.04, -.04, 100, 100, 100],
            [2, -.04,  .04,  .04, 100, 100, 100],
            [3,  .04,  .04, -.04, 100, 100, 100],
            [4,  .04, -.04,  .04, 100, 100, 100],
        ])
        self.shift = np.array([.03, .01, -.01])
        self.end = self.start.copy()
        self.end[:, 0] += 10
        self.end[:, 1:4] += self.shift

    def test_complete_replacement_transports_interior_point(self):
        self.assertIsNone(motion(self.point, self.start, self.end, "retained"))
        match = motion(self.point, self.start, self.end, "replacement")
        self.assertEqual(match[1:], (4, 4))
        np.testing.assert_allclose(advance(self.point, match).xyz, self.shift)
        np.testing.assert_array_equal(self.point.xyz, np.zeros(3))

    def test_reused_ids_are_not_new_voxels(self):
        self.end[:, 0] = np.roll(self.start[:, 0], 1)
        match = motion(self.point, self.start, self.end, "rematch")
        self.assertEqual(match[2], 0)
        np.testing.assert_allclose(match[0], self.shift)
        self.assertIsNone(motion(self.point, self.start, self.end, "replacement"))

    def test_midpoint_uses_geometry_without_ids(self):
        self.end[:, 0] = self.start[::-1, 0]
        xyz, ok = midpoint(self.point, self.start, self.end)
        self.assertTrue(ok)
        np.testing.assert_allclose(xyz, self.shift / 2)

    def test_missing_support_keeps_prediction_separate(self):
        self.point.step = self.shift
        xyz, ok = midpoint(self.point, self.start, self.end[:2])
        self.assertFalse(ok)
        np.testing.assert_allclose(xyz, self.shift)
        counts = Counter()
        score(counts, None, xyz)
        score(counts, xyz, None)
        self.assertEqual(counts["samples"], 2)
        self.assertEqual(counts["within10"], 0)

    def test_incompatible_arrivals_do_not_move_point(self):
        self.end[:, 4:] = 255
        self.assertIsNone(motion(self.point, self.start, self.end, "replacement"))

    def test_assistance_preserves_loss_and_rejects_large_disagreement(self):
        m = dict(position=[0., 0., 0.], velocity=[0., 0., 0.], state="tracking",
                 rgb=[100, 100, 100])
        xyz, count = assisted(m, m, self.start, self.end)
        self.assertEqual(count, 4)
        np.testing.assert_allclose(xyz, self.shift / 2)
        self.assertEqual(assisted(m, dict(state="lost"), self.start, self.end), (None, 0))
        far = dict(m, position=[0.1, 0.1, 0.1])
        xyz, count = assisted(m, far, self.start, self.end)
        self.assertEqual(count, 0)
        np.testing.assert_array_equal(xyz, far["position"])
