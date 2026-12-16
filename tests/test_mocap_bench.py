"""Tests for the five-marker motion benchmark without downloading assets."""

import unittest

from sandbox.mocap_bench import (
    DURATIONS,
    compare_runs,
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
            low = simulation("near-45", motion, "480p")
            self.assertEqual(low, sim | dict(width=640, height=480))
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
        self.assertFalse(result["processing_in_budget"])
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

    def test_processing_budget_and_sampling(self):
        rows = [
            dict(t=i / 30, algorithm_ms=8, total_ms=t, cpu_ms=8, pair_workers=2)
            for i, t in enumerate([99, 10, 15], start=11)
        ]
        result = timing(rows)
        self.assertTrue(result["processing_in_budget"])
        self.assertEqual(result["processing_goal_pct"], 50)
        self.assertEqual(result["processing_budget_pct"], 100)
        rows[-1]["total_ms"] = 16
        self.assertFalse(timing(rows)["processing_in_budget"])
        for r in rows:
            r["total_ms"] = 20
        model = queue_model(rows, "total_ms", True)
        self.assertAlmostEqual(model["age_p95_ms"], 20)
        self.assertAlmostEqual(model["onset_to_output_mean_ms"], 20 + 1000 / 60)

    def test_skipped_set_delays_motion_response(self):
        rows = [
            dict(t=i / 30, total_ms=ms)
            for i, ms in enumerate([70, 5, 5], start=12)
        ]
        model = queue_model(rows, "total_ms", True)
        self.assertEqual(model["skipped"], 1)
        # Onset intervals end at 0, 33.33, 66.67 ms relative to first sample.
        # The first produces output at 70 ms, the next two at 75 ms.
        self.assertAlmostEqual(model["onset_to_output_mean_ms"], (70 + 75 + 75) / 3 - 1000 / 60)

    def test_engine_load_and_per_frame_stage_sums(self):
        rows = [
            dict(
                t=i / 30,
                algorithm_ms=10,
                total_ms=70,
                cpu_ms=50,
                engine_cpu_ms=12,
                pair_workers=2,
                voxel_ms=a,
                association_ms=b,
                sphere_ms=0.25,
            )
            for i, a, b in [(11, 100, 100), (12, 1, 5), (13, 5, 1)]
        ]
        result = timing(rows)
        self.assertAlmostEqual(result["engine_cpu_cores"], 0.36)
        self.assertEqual(result["map_to_trackers_p95_ms"], 6.25)
        self.assertEqual(result["sphere_p50_ms"], 0.25)
        self.assertEqual(result["core_late"], 0)
        self.assertEqual(result["late"], 2)

    def test_compare_mocap_runs(self):
        def run(binary, ms):
            quality = dict(within10_pct=90, all_within10_pct=70, lost_pct=1)
            times = dict(
                workers=2,
                core_p50_ms=6,
                core_p95_ms=ms,
                core_max_ms=14,
                core_late=0,
                total_p95_ms=ms + 5,
                late_pct=0,
                map_to_trackers_p95_ms=4,
                sphere_p95_ms=0.3,
                engine_cpu_cores=0.4,
            )
            return dict(
                complete=True,
                cpu="test",
                cpus=[0, 1],
                parallel_decode=True,
                binary=binary,
                roles=LOWER,
                workers=[2],
                tracking={},
                inputs={"near-45/dance": dict(dataset="clip")},
                cases=[dict(layout="near-45", motion="dance", **times, **quality)],
                timing=[times],
                precision=quality,
            )

        before, after = run("v1", 10), run("v2", 7)
        rows = compare_runs(before, after)
        self.assertEqual([r["core_p95_ms"] for r in rows], [-3, -3])
        self.assertEqual([r["total_p95_ms"] for r in rows], [-3, -3])
        self.assertEqual(rows[-1]["layout"], "ALL")
        for change in (
            dict(complete=False),
            dict(inputs={}),
            dict(cpus=[0]),
            dict(tracking={"voxel": 0.04}),
        ):
            with self.assertRaises(ValueError):
                compare_runs(before, after | change)
