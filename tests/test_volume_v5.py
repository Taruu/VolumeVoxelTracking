import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from sandbox.volume_confidence import calibration_subject, errors, features, fit
from sandbox.volume_neighbors import soft_limits, proposals
from sandbox.volume_matrix import compared_modes, GUARDED, MEMORY, MODES


class VolumeMemory(unittest.TestCase):
    def test_confidence_split_respects_subject(self):
        for recording in ("05_02", "05_07", "139_32"):
            self.assertTrue(calibration_subject(recording))
        for recording in ("38_03", "60_10", "swivel", "push"):
            self.assertFalse(calibration_subject(recording))

    def test_calibration_binning_and_constraints(self):
        p = np.array([0.0, 0.5, 0.5, 1.0])
        y = np.array([0.0, 1.0, 0.0, 1.0])
        summary = errors(y, p)
        self.assertAlmostEqual(summary["ece_pct"], 0.0)
        self.assertAlmostEqual(summary["brier"], 0.125)
        z = np.zeros(4)
        matrix = features(p, p, p, 4 * p, y, y, 6 * y, p, 4 * y)
        self.assertTrue(np.all(matrix[:, 7] <= 4))
        self.assertTrue(np.all(matrix[:, 9] <= 2))
        weights = fit(matrix, y)
        self.assertTrue(np.isfinite(weights).all())
        self.assertTrue(np.all(weights[[5, 6, 7, 9]] <= z))
        self.assertGreater(weights[1], 0)

    def test_video_modes_stay_compatible(self):
        for suite in ("original", "placed"):
            with TemporaryDirectory() as name:
                root = Path(name)
                self.assertEqual(compared_modes(root), MODES)
                for mode, expected in (("v4", GUARDED), ("v5", MEMORY)):
                    path = root / suite / mode
                    path.mkdir(parents=True)
                    (path / "manifest.json").touch()
                    self.assertEqual(compared_modes(root), expected)

    def test_distance_links_are_conditional_and_causal(self):
        points = np.zeros((6, 2, 3))
        points[:, 1, 0] = 0.4
        points[3, 1, 0] = 0.55
        observed = np.ones((6, 2), dtype=bool)
        confidence = np.ones((6, 2))
        confidence[3, 1] = 0.4
        safe = observed.copy()
        ((t, i, guess, n),) = soft_limits(points, observed, confidence, safe)
        self.assertEqual((t, i, n), (3, 1, 1))
        np.testing.assert_allclose(guess, [0.51, 0, 0])
        points[4:] = 100
        np.testing.assert_allclose(next(soft_limits(points, observed, confidence, safe))[2], guess)
        safe[3, 0] = False
        self.assertFalse(list(soft_limits(points, observed, confidence, safe)))
        safe[3, 0] = True
        observed[3, 1] = False
        self.assertFalse(list(soft_limits(points, observed, confidence, safe)))

    def test_no_shared_motion_from_an_untrusted_source(self):
        points = np.zeros((4, 2, 3))
        points[:, 1, 0] = 0.4
        points[3, 0, 0] = 0.03
        observed = np.ones((4, 2), dtype=bool)
        confidence = np.ones((4, 2))
        confidence[3, 1] = 0.4
        safe = observed.copy()
        ((i, guess, n),) = proposals(points, observed, confidence, safe)
        self.assertEqual((i, n), (1, 1))
        np.testing.assert_allclose(guess, [0.43, 0, 0])
        safe[2, 0] = False
        self.assertFalse(list(proposals(points, observed, confidence, safe)))
