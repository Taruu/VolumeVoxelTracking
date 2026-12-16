"""Geometry, dataset and performance invariants independent of speed on the test host."""

import unittest

import numpy as np

from sandbox.challenges import exercise
from sandbox.kinematics import audit
from sandbox.mocap import ASSETS, CLIPS, world
from sandbox.performance import core_limits
from sandbox.renderer import render_frame, room
from sandbox.scene import cameras, truth
from sandbox.sphere_bench import EXTENDED, LOWER, calibration, reference
from sandbox.sphere_cases import SETTINGS, simulation


class MotionProfiles(unittest.TestCase):
    def test_limit_inclusivity(self):
        score = core_limits([15] * 18 + [50, 60])
        self.assertEqual(score["core_target_pct"], 90)
        self.assertEqual(score["core_poor_pct"], 10)
        self.assertEqual(score["core_p95_band"], "poor")
        self.assertEqual(core_limits([15])["core_p95_band"], "target")
        self.assertEqual(core_limits([20])["core_p95_band"], "within budget")
        self.assertTrue(core_limits([20])["core_in_budget"])
        self.assertFalse(core_limits([20.01])["core_in_budget"])
        self.assertEqual(core_limits([15, 20, 21, 60])["core_budget_pct"], 50)
        self.assertTrue(core_limits([60] * 99 + [80])["core_pass"])
        self.assertFalse(core_limits([60.01] * 99 + [70])["core_pass"])
        self.assertFalse(core_limits([15] * 99 + [80.01])["core_pass"])
        for t in ([], [np.nan], [-1]):
            with self.assertRaises(ValueError):
                core_limits(t)

    def test_graph_selection(self):
        for name in ("bed", "blanket", "supine", "turn"):
            g = calibration(name, True)
            self.assertEqual(tuple(n[0] for n in g["nodes"]), LOWER)
            self.assertEqual(len(g["links"]), 4)
            self.assertIn("exclude_direction", g)
            self.assertNotIn("exclude_direction", calibration(name))
            sim = simulation("side-90", name)
            self.assertEqual(
                reference({"objects": truth(sim, 1.0)}, EXTENDED).shape, (11, 3)
            )

    def test_script_geometry(self):
        for name, seconds in SETTINGS["motions"].items():
            if name not in CLIPS:
                with self.subTest(scene=name):
                    self.assertTrue(audit(name, seconds, 10)["passed"])

    def test_quilt_occludes_the_same_body(self):
        rng = np.random.default_rng(42)
        tex = rng.uniform(-50, 50, (18, 3, 24, 24))
        views = []
        for name in ("supine", "blanket"):
            c = simulation("corners-90", name, 30)
            v = cameras(c)[0]
            im, _, labels, _ = render_frame(c, v, 2.4, room(c, v), tex, rng, 0)
            self.assertEqual(im.shape, (384, 512, 3))
            self.assertLessEqual(labels.max(), 17)
            views.append(
                (np.count_nonzero(labels), [p for p, r in exercise(c["scene"], 2.4, 6)])
            )
        np.testing.assert_allclose(views[0][1], views[1][1])
        self.assertLess(views[1][0], views[0][0] / 2)

    @unittest.skipUnless(
        all((ASSETS / n).is_file() for n, _ in CLIPS.values()),
        "Fetch the optional CMU recordings first",
    )
    def test_measured_positions(self):
        for clip in CLIPS:
            fps, joints = world(clip)
            self.assertIn(fps, (60, 120))
            c = simulation("near-45", clip, 30)
            frame = {"objects": truth(c, 0.9)}
            np.testing.assert_allclose(
                reference(frame, EXTENDED)[4], joints["ltibia"][fps // 2], atol=1.0e-8
            )
            self.assertTrue(audit(clip, c["seconds"], 10)["passed"])
