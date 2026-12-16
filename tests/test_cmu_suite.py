"""Offline checks for trial selection, room geometry and moving-object labels."""

import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from sandbox import cmu_suite as suite, mocap
from sandbox.common import DEFAULT
from sandbox.human import NAMES
from sandbox.renderer import render_frame, room
from sandbox.room_motion import displacement, props
from sandbox.scene import cameras, truth


class SuiteTests(unittest.TestCase):
    def test_plan_and_camera_coverage(self):
        cases = list(suite.plan())
        self.assertEqual(len(suite.INDEX), 96)
        self.assertEqual(len(cases), 122)
        self.assertEqual(len(set(cases)), len(cases))
        for clip, (filename, sha) in suite.INDEX.items():
            self.assertIn((suite.BASE, clip), cases)
            self.assertTrue(filename.startswith(clip + "__"))
            self.assertEqual(len(sha), 64)
        for side in suite.ROOMS:
            for angle in suite.ANGLES:
                layout = f"{side}m-{angle}"
                for key in ("ride", "strike", "turn"):
                    self.assertIn((layout, key), cases)
                c = DEFAULT["simulation"] | suite.rig(layout)
                origins = np.array([v["origin"] for v in cameras(c)])
                self.assertLess(np.abs(origins[:, [0, 2]]).max(), side / 2)
                a, b = origins.reshape(2, 2, 3).mean(axis=1)[:, [0, 2]]
                self.assertAlmostEqual(a @ b / (a @ a), np.cos(np.radians(angle)))

    def test_busiest_window_uses_only_recorded_motion(self):
        xyz = np.zeros((300, 3))
        xyz[150:, 0] = np.arange(150)
        joints = dict.fromkeys(
            ["lfoot", "rfoot", "ltibia", "rtibia", "lhand", "rhand", "head"], xyz
        )
        with patch.object(mocap, "recording", return_value=(60, joints)):
            self.assertEqual(suite.window("clip"), 2.5)

    def test_rider_knees_body_and_seat_translate_together(self):
        c = dict(
            DEFAULT["simulation"],
            props="ride",
            seconds=8.6,
            offset=[0.0, 0.0, 0.0],
            count=1,
            scene="human_lab_test",
        )

        def seat(t):
            parts = []
            props(c, None, None, t, lambda *args: parts.append(args[2]), None)
            return np.array(parts[0])

        shift = seat(5) - seat(3)
        np.testing.assert_allclose(shift, [0.92, 0, 0])
        np.testing.assert_allclose(seat(7), seat(3))
        fake = (np.zeros(3), Rotation.identity())
        with (
            patch.dict(mocap.CLIPS, test=("sample", "")),
            patch("sandbox.scene.exercise", return_value=[fake]),
            patch.object(mocap, "pose", return_value=(None, {"left_knee": [0, 0, 0]})),
        ):
            ref = truth(c, 5)[0]
            np.testing.assert_allclose(ref["position"], shift)
            np.testing.assert_allclose(ref["joints"]["left_knee"], shift)

    def test_independent_props_occlude_without_body_ids(self):
        c = dict(
            DEFAULT["simulation"] | suite.rig(suite.BASE),
            scene="human_lab_test",
            width=320,
            height=240,
            rgb=True,
            seconds=4,
            props="box",
            offset=[0.0, 0.0, 0.0],
        )
        v = cameras(c)[0]
        bg = room(c, v)
        rng = np.random.default_rng(42)
        tex = rng.uniform(-45, 45, (len(NAMES) + 1, 3, 24, 24))
        for kind in ("box", "chair"):
            c["props"] = kind
            np.testing.assert_array_equal(displacement(c, 2), [0, 0, 0])
            with patch("sandbox.renderer.objects", return_value=[]):
                frames = [render_frame(c, v, t, bg, tex, rng, 0) for t in (0, 2.1)]
            for _, depth, labels, _ in frames:
                self.assertTrue(np.any(depth < bg[1]))
                self.assertFalse(labels.any())
            self.assertFalse(np.array_equal(frames[0][0], frames[1][0]))
