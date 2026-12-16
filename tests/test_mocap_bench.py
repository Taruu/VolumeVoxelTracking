"""Tests for the five-marker motion benchmark without downloading assets."""

import unittest

from sandbox.mocap_bench import (
    DURATIONS,
    precision,
    queue_model,
    samples,
    simulation,
    timing,
)
from sandbox.sphere_bench import LOWER, calibration


class MocapBenchTests(unittest.TestCase):
    def test_graph_and_rig(self):
        for motion in DURATIONS:
            sim = simulation("near-45", motion)
            self.assertEqual(
                (sim["width"], sim["height"], sim["fps"], sim["pairs"]),
                (1280, 720, 30, 2),
            )
            self.assertTrue(sim["rgb"])
            self.assertEqual(sim["scene"], "human_lab_" + motion)
            self.assertEqual(
                tuple(n[0] for n in calibration(motion, True)["nodes"]), LOWER
            )

    def test_precision_includes_misses_and_breaks_at_gaps(self):
        rows = []
        frames = []
        for i, state in enumerate(
            ("discovered", "tracking", "predicted", "lost", "discovered")
        ):
            spheres = {
                role: dict(position=[i * 0.01, 0, 0], state=state) for role in LOWER
            }
            rows.append(dict(t=i / 30, spheres=spheres))
            frames.append(
                dict(
                    frame=i,
                    reference=[[0, 0, 0]] * 5,
                    error_cm=[None if i in (2, 3) else i] * 5,
                )
            )
        entries = list(samples(rows, frames, "jumps", "near-45"))
        result = precision(entries)
        self.assertEqual(result["measured_pct"], 60)
        self.assertEqual(result["within10_pct"], 60)
        self.assertEqual(result["lost_pct"], 20)
        self.assertEqual(result["predicted_pct"], 20)
        self.assertEqual(result["median_cm"], 1)
        self.assertAlmostEqual(result["step_rms_cm"], 1)
        self.assertIsNone(precision(entries[10:20])["median_cm"])
        rows[0]["spheres"].pop("hip")
        with self.assertRaises(ValueError):
            list(samples(rows, frames, "jumps", "near-45"))

    def test_slow_files_and_latest_complete_set(self):
        rows = [
            dict(t=i / 30, algorithm_ms=10, total_ms=75, cpu_ms=80, pair_workers=2)
            for i in range(12, 22)
        ]
        result = timing(rows)
        self.assertEqual(result["late_pct"], 100)
        self.assertEqual(result["core_late_pct"], 0)
        self.assertTrue(result["core_in_budget"])
        fifo = queue_model(rows, "total_ms", False)
        latest = queue_model(rows, "total_ms", True)
        self.assertEqual(fifo["delivered"], 10)
        self.assertEqual(fifo["skipped"], 0)
        self.assertGreater(latest["skipped"], 0)
        self.assertEqual(latest["skipped"] + latest["delivered"], 10)
        self.assertLess(latest["age_p95_ms"], fifo["age_p95_ms"])
        self.assertAlmostEqual(
            queue_model(rows, "algorithm_ms", True)["age_p95_ms"], 10
        )
