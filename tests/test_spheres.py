import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from sandbox.challenges import exercise
from sandbox.common import save
from sandbox.human import NAMES
from sandbox.scene import cameras
from sandbox.sphere_bench import ROLES, analyze, reference
from sandbox.sphere_cases import cases, simulation


class SphereTests(unittest.TestCase):
    def test_rectified_pairs_in_every_trial(self):
        self.assertEqual(len(list(cases())), 24)
        for layout, motion in cases():
            rig = cameras(simulation(layout, motion))
            self.assertEqual(len(rig), 4)
            for i in [0, 2]:
                a, b = rig[i : i + 2]
                np.testing.assert_allclose(a["rows"], b["rows"])
                np.testing.assert_allclose(
                    np.array(b["origin"]) - a["origin"],
                    0.2 * np.array(a["rows"][0]),
                    atol=1.0e-10,
                )
            self.assertFalse(np.allclose(rig[0]["rows"], rig[2]["rows"]))

    def test_bed_and_high_knees(self):
        def height(motion, u, name):
            sim = simulation("side-90", motion)
            duration = sim["seconds"]
            return exercise(sim["scene"], 0.7 + u * (duration - 1), duration)[
                NAMES.index(name)
            ][0][1]

        self.assertGreater(height("bed", 0, "head"), 1.6)
        self.assertLess(height("bed", 0.5, "head"), 0.7)
        self.assertLess(height("bed", 0.29, "pelvis"), 0.65)
        self.assertGreater(
            height("sport", 0.16, "right_thigh") - height("sport", 0.16, "left_thigh"),
            0.18,
        )

    def test_fixed_identity_and_visibility(self):
        parts = exercise("human_lab_sport", 0.5, 5.4)
        objects = [
            dict(part=name, position=p.tolist(), rotation=r.as_quat().tolist())
            for name, (p, r) in zip(NAMES, parts, strict=True)
        ]
        xyz = reference(dict(objects=objects))
        self.assertAlmostEqual(xyz[4, 1], parts[NAMES.index("left_shin")][0][1] + 0.215)
        truth = []
        rows = []
        for i in range(3):
            t = 0.5 + i / 18
            truth.append(
                dict(
                    frame=i,
                    t=t,
                    objects=objects,
                    views=[dict(present=True, pixels=[50 if i != 1 else 0])] * 4,
                )
            )
            roles = {
                key: dict(
                    state="tracking" if i != 1 else "predicted", position=p.tolist()
                )
                for key, p in zip(ROLES, xyz, strict=True)
            }
            if i == 0:
                roles["left_foot"], roles["right_foot"] = (
                    roles["right_foot"],
                    roles["left_foot"],
                )
            rows.append(
                dict(
                    frame=i,
                    t=t,
                    spheres=roles,
                    sphere_ms=0.5,
                    algorithm_ms=4,
                    total_ms=7,
                )
            )
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "truth").mkdir()
            save(folder / "truth/frames.json", truth)
            (folder / "predictions.jsonl").write_text(
                "".join(json.dumps(r) + "\n" for r in rows)
            )
            result, _ = analyze(folder, folder, "unit", "test")
        self.assertEqual(result["swapped_pair_frames"], 1)
        self.assertEqual(result["hidden_predicted"], 8)
        self.assertEqual(result["hidden_measured"], 0)
        self.assertAlmostEqual(result["within10_pct"], 100 * 14 / 24)
        self.assertEqual(result["recovery_s"], 0)


class MotionTimingTests(unittest.TestCase):
    def test_queue_and_frame_phase(self):
        from sandbox.sphere_motion import delivery, first_cross

        rows = [
            dict(frame=i, total_ms=d, algorithm_ms=d - 4, sphere_ms=1)
            for i, d in enumerate([45, 12, 10])
        ]
        np.testing.assert_allclose(
            delivery(rows, 30), [[44, 45], [56, 57], [1000 / 15 + 9, 1000 / 15 + 10]]
        )
        np.testing.assert_allclose(delivery(rows, 30, False)[1], [48, 49])
        t = np.arange(4) / 30
        values = np.array([0.02, np.nan, 0.16, 0.19])
        self.assertEqual(first_cross(t, values, 0.1, 0, 0.1, 1), 2)
        self.assertIsNone(first_cross(t, values, 0.1, 0, 0.1, -1))
        self.assertIsNone(first_cross(t, values, 0.1, 0.06, 0.1, 1))

    def test_latency_excludes_unmeasured_output(self):
        from sandbox.sphere_compute import profile

        def row(ms, state):
            record = {
                k + "_ms": ms
                for k in (
                    "decode",
                    "filter",
                    "stereo",
                    "voxel",
                    "association",
                    "sphere",
                    "algorithm",
                    "total",
                    "cpu",
                )
            }
            record.update(spheres={k: dict(state=state) for k in ROLES}, rss_mb=15)
            return record

        d = profile([row(40, "tracking"), row(5, "lost"), row(4, "predicted")], 30)
        self.assertEqual(d["latency"]["all_measured"]["frames"], 1)
        self.assertEqual(
            d["latency"]["any_measured"]["images_to_spheres"]["mean_ms"], 40
        )
        self.assertEqual(d["late"], 1)
        self.assertAlmostEqual(d["stages"]["cpu"]["budget_pct"], 49)
