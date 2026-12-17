import csv
from types import SimpleNamespace
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial.transform import Rotation

from sandbox.human import NAMES, PARTS, skeleton
from sandbox.volume_compare import ranking, timing, SCORES
from sandbox.volume_inputs import ACTION, CONTROLS, FPS, START, extend, names, phase
from sandbox.volume_matrix import MODES, SUITES, config
from sandbox.volume_metrics import band, track_metrics, angle, overlap, episodes
from sandbox.volume_stress import missing
from sandbox.volume_score import bind, follow, sample
from sandbox.volume_placement import pick, placement
from sandbox.volume_drift import drift
from sandbox.volume_review import stats
from sandbox.voxel_scenes import component


class Volumes(unittest.TestCase):
    def test_trial_counts_and_calibration(self):
        counts = [len(set(names(s)) - set(CONTROLS)) for s in SUITES]
        self.assertEqual(counts, [107, 101, 20])
        self.assertEqual(len(names("calibrated")), 101)
        expected = ["background"] * 12 + ["standing"] * 30 + ["transition"] * 30 + ["action"] * 2
        self.assertEqual([phase(i, ACTION) for i in range(ACTION + 2)], expected)
        for action in (START, ACTION):
            v = config({"tracking": {}}, {"family": "cmu", "action": action}, "v2")[
                "volume_markers"
            ]
            self.assertEqual(len(v["regions"]), 5)
            self.assertEqual(v["standing_frames"], 30 if action == ACTION else 0)
            self.assertEqual(v["start_frame"], 12)
            self.assertNotIn("spheres", v)

    def test_unchanged_action_and_smooth_lead_in(self):
        frames = [dict(frame=i, t=i / FPS, objects=[]) for i in range(START + 4)]
        for f in frames[START:]:
            for n, (p, r) in zip(NAMES, skeleton("human_still", 0.4, 1.4), strict=True):
                rot = Rotation.from_rotvec([0, 0.6, 0]) * r
                f["objects"].append(
                    component("body", n, p + [0, 0.25, f["t"]], PARTS[n], "sphere", rot)
                )
        seq = extend(frames)
        self.assertEqual(len(seq), len(frames) + 60)
        for i, f in enumerate(seq):
            self.assertEqual(i, f["frame"])
            self.assertAlmostEqual(i / FPS, f["t"])
        self.assertEqual(seq[START]["objects"], seq[START + 29]["objects"])
        self.assertTrue(
            np.all(
                np.diff([f["objects"][0]["position"][1] for f in seq[START + 29 : ACTION + 1]]) > 0
            )
        )
        rotations = Rotation.from_quat(
            [f["objects"][0]["rotation"] for f in seq[START + 29 : ACTION + 1]]
        )
        delta = (rotations[1:] * rotations[:-1].inv()).magnitude()
        self.assertAlmostEqual(sum(delta), 0.6)
        self.assertLess(delta.max(), 0.03)
        for j, f in enumerate(seq[ACTION:]):
            self.assertEqual(f["objects"], frames[START + j]["objects"])
            self.assertAlmostEqual(f["action_t"], j / FPS)

    def test_camera_failures_keep_all_timestamps(self):
        for fault, n in [("camera_off", 59), ("pair_off", 118), ("drop10", 24)]:
            lost = missing(fault, 72)
            self.assertEqual(lost.shape, (4, 72))
            self.assertFalse(lost[:, :13].any())
            self.assertEqual(lost.sum(), n)
            np.testing.assert_array_equal(lost, missing(fault, 72))

    def test_diagnostics(self):
        self.assertEqual(
            [band(s) for s in [0, 0.5, 1.5, 3, None]],
            ["0-0.5", "0.5-1.5", "1.5-3", "3+", "unknown"],
        )
        series = [
            dict(hit=bool(h), frame=START + i, drift_cm=i)
            for i, h in enumerate([1, 0, 0, 0, 0, 1, 1, 1])
        ]
        m = track_metrics(series)
        self.assertEqual(m["first_failure_frame"], 13)
        self.assertEqual(m["recovery_s"], 6 / FPS)
        markers = [
            dict(support_ids=ids, voxel_count=len(ids))
            for ids in ([1, 2], [2, 3], [], [], [], [1, 2])
        ]
        self.assertEqual(overlap(markers, 0), 0.5)
        turn = Rotation.from_euler("x", 30, degrees=True)
        marker = dict(rotation_valid=True, rotation=turn.as_quat())
        self.assertAlmostEqual(angle(marker, np.eye(3), turn.as_matrix()), 0)
        self.assertAlmostEqual(angle(marker, np.eye(3), np.eye(3)), 30)
        marker.update(rotation_valid=False)
        self.assertIsNone(angle(marker, np.eye(3), np.eye(3)))

    def test_promotion_gates(self):
        def scores(*pairs):
            return {k: dict(zip(SCORES, v, strict=True)) for k, v in zip(MODES, pairs, strict=True)}

        groups = {
            ("original", "cmu"): scores((60, 30), (58, 29), (60, 27.9)),
            ("calibrated", "all"): scores((45, 25), (50, 60), (70, 55)),
        }
        ranked = ranking(groups)
        self.assertEqual([r["score"] for r in ranked], [62.5, 55, 35])
        self.assertEqual([r["accuracy_gate"] for r in ranked], [False, True, False])
        groups["calibrated", "all"]["v2"][SCORES[0]] = 45
        self.assertFalse(any(r["accuracy_gate"] for r in ranking(groups)))

    def test_timing_alignment_and_worst_deadline(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "original").mkdir()
            for r, t in enumerate([40, 18, 19]):
                with (root / "original" / f"timing-{r}.csv").open("w") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(
                        "name tracker repeat frame marker_ms algorithm_ms total_ms cpu_ms rss_mb".split()
                    )
                    for mode in MODES:
                        writer.writerow(["still", mode, r, START, 1, 8, t, 12, 70])
            case = dict(name="still", active_frames=1)
            for report in timing(root, "original", [case]):
                self.assertEqual(report["total_p95_ms"], 19)
                self.assertEqual(report["worst_late"], 1)
                self.assertEqual(report["total_max_ms"], 40)
            with self.assertRaises(ValueError):
                list(timing(root, "original", [case | dict(active_frames=2)]))

    def test_drift_counts_wrong_measurements_separately(self):
        rows = []
        for i in range(ACTION - 1, ACTION + 60):
            for role in ("P1", "P2", "P3", "P4"):
                rows.append(
                    dict(
                        name="05_02",
                        role=role,
                        frame=i,
                        group="patch",
                        bound=str(role != "P2"),
                        measured=str(role != "P3"),
                        state="predicted" if role == "P3" else "tracking",
                        hit=str(role == "P1" and i < ACTION + 15),
                    )
                )
        table = {r["window"]: r for r in drift(rows, "v2", {"05_02"})}
        self.assertEqual(table["end_transition"]["outside"], 1)
        self.assertEqual(table["action"]["samples"], 240)
        self.assertEqual(table["action"]["unbound"], 60)
        self.assertEqual(table["action"]["predicted"], 60)
        self.assertEqual(table["entered_hit"]["within10_pct"], 25)
        self.assertEqual(table["last_15"]["hit"], 0)

    def test_review_includes_rejected_calibration_as_severe(self):
        trial = dict(
            patch_p95_cm=2,
            body_p95_cm=None,
            max_speed=3.1,
            calibration="rejected",
            patch_within10_pct=90,
            body_within10_pct=0,
        )
        data = stats(trial)
        self.assertEqual(data["error"], "high")
        self.assertEqual(data["speed"], "3+")
        self.assertEqual(data["scores"], ["90.0%", "0.0%"])

    def test_repeated_failures_need_full_confirmation(self):
        # A two-frame hit between two misses is not a full recovery.
        seq = [1, 0, 0, 0, 1, 1, 0, 1, 1, 1, 0, 0, 0, 1]
        rows = [dict(hit=bool(h), frame=START + i) for i, h in enumerate(seq)]
        first, second = episodes(rows)
        self.assertEqual(first["start"], 13)
        self.assertEqual(first["confirmed"], 21)
        self.assertAlmostEqual(first["elapsed_s"], 8 / FPS)
        self.assertFalse(first["missed"])
        self.assertEqual(second["start"], 22)
        self.assertIsNone(second["elapsed_s"])
        self.assertTrue(second["missed"])
        self.assertEqual(list(episodes(rows[:3])), [])

    def test_review_uses_paired_scores_in_percentage_points(self):
        old = dict(patch_within10_pct=47, body_within10_pct=35)
        new = dict(patch_within10_pct=51, body_within10_pct=33, body_false_recoveries=3)
        self.assertEqual(stats(new, old)["delta"], [4, -2])
        self.assertEqual(stats(new, old)["wrong"], 3)
        self.assertEqual(stats(dict(patch_within10_pct=54), old)["delta"], [7, None])

    def test_nearest_visible_pick_is_on_the_right_part(self):
        labels = ["left_thigh", "left_shin", "right_thigh", "chair", "pelvis"]
        cloud = SimpleNamespace(
            ids=np.arange(6),
            parts=[0, 1, 2, 3, -1, 4],
            xyz=np.array(
                [[0.09, 0, 0], [0.04, 0, 0], [0.01, 0, 0], [0.0, 0, 0], [0.002, 0, 0], [0.05, 0, 0]]
            ),
        )
        self.assertEqual(pick(cloud, labels, np.zeros(3), "left_knee"), 1)
        self.assertEqual(pick(cloud, labels, np.zeros(3), "right_knee"), 2)
        self.assertEqual(pick(cloud, labels, np.zeros(3), "hip"), 5)
        self.assertIsNone(pick(cloud, labels, np.zeros(3), "right_foot"))
        with self.assertRaises(ValueError):
            placement(dict(frame=START + 1), cloud)

    def test_surface_config_has_no_coordinates_or_later_motion(self):
        items = [
            component("body", n, p, PARTS[n], "sphere", r)
            for n, (p, r) in zip(NAMES, skeleton("human_still", 0.4, 1.4), strict=True)
        ]
        cloud = SimpleNamespace(
            ids=[17], parts=[NAMES.index("pelvis")], xyz=np.array([[0.1, 0.9, 0.0]])
        )
        cfg, audit = placement(dict(frame=START, objects=items), cloud)
        self.assertEqual(cfg["automatic"], 5)
        self.assertEqual(cfg["standing_frames"], 0)
        self.assertTrue(cfg["surface_picks"])
        self.assertEqual([r["voxel_id"] for r in cfg["regions"]], [17, None, None, None, None])
        self.assertTrue(all(set(r) == {"voxel_id", "radius"} for r in cfg["regions"]))
        self.assertEqual(len(audit), 5)

    def test_surface_reference_moves_with_the_same_material(self):
        origin = SimpleNamespace(centers=np.zeros((1, 3)), rotations=[np.eye(3)])
        point = np.array([0.1, 0, 0])
        anchors = bind(
            [dict(position=point, state="discovered"), dict(position=point, state="lost")],
            origin,
            np.array([point]),
            np.array([0]),
        )
        moved = SimpleNamespace(
            centers=np.array([[1.0, 2.0, 0.0]]),
            rotations=[Rotation.from_euler("z", 90, degrees=True).as_matrix()],
        )
        expected = follow(anchors[0], moved)
        np.testing.assert_allclose(expected, [1.0, 2.1, 0.0])
        self.assertIsNone(follow(anchors[1], moved))
        marker = dict(position=expected, state="tracking", voxel_count=5)
        self.assertTrue(sample(marker, expected, None)[0]["hit"])
        self.assertFalse(sample(marker, None, None)[0]["hit"])
        self.assertFalse(sample(marker | {"state": "predicted"}, expected, None)[0]["hit"])
