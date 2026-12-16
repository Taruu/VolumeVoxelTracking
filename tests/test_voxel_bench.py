"""Deterministic geometry, correspondence and scene checks without CMU downloads."""

import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from sandbox import cmu_suite
from sandbox.sphere_bench import LOWER
from sandbox.voxel_body import score_frame, summarize as summarize_body
from sandbox.voxel_metrics import Geometry, measure, visible_surface
from sandbox.voxel_scenes import ball_path, interaction, plan, solids, swivel
from sandbox.voxel_score import flags, summarize


def voxel(ident, point, age=0, confidence=1):
    return [ident, 1, *point, confidence, age, None]


def frame(points, ids, centers, turns=None, previous=None, extras=()):
    n = len(centers)
    geom = Geometry(
        np.array(centers, float),
        np.repeat(np.eye(3)[None], n, axis=0) if turns is None else turns,
        np.ones((n, 3)),
        ["box"] * n,
        np.array([f"object_{j}" for j in range(n)]),
    )
    snapshot = [voxel(i, point) for i, point in zip(ids, points, strict=True)]
    return measure(
        snapshot + list(extras),
        geom,
        np.array(points, float),
        np.arange(len(points)),
        0.027,
        previous,
    )


class VoxelScoring(unittest.TestCase):
    def test_exact_occupancy_is_stricter_than_surface_distance(self):
        _, _, cloud, _ = frame([[0.01, 0, 0]], [1], [[0, 0, 0]])
        points = np.array([[0.01, 0, 0], [0.012, 0, 0], [-0.01, 0, 0]])
        stats, _, _, _ = measure([voxel(1, points[0])], cloud.geom, points, np.zeros(3, int), 0.027)
        self.assertEqual(stats["visible"], 2)
        self.assertEqual(stats["coverage_pct"], 100)
        self.assertEqual(stats["iou_pct"], 50)

    def test_frontmost_geometry_and_empty_mask(self):
        camera = {"origin": [0.0, 0.0, 0.0], "rows": np.eye(3), "cx": 4, "cy": 4, "f": 60}
        labels = np.zeros((9, 9), np.uint8)
        geom = Geometry(
            np.array([[0, 0, 2.0]]), np.eye(3)[None], np.ones((1, 3)), ["box"], np.array(["object"])
        )
        self.assertEqual(len(visible_surface(camera, labels, geom)[0]), 0)
        labels[4, 4] = 1
        for shape in ("sphere", "cylinder", "box"):
            geom.shapes[0] = shape
            xyz, p = visible_surface(camera, labels, geom)
            np.testing.assert_allclose(xyz, [[0, 0, 1.5]])
            self.assertEqual(p.tolist(), [0])

    def test_rotating_and_translating_local_point(self):
        first, _, old, _ = frame([[0.5, 0, 0]], [10], [[0, 0, 0]])
        self.assertIsNone(first["motion_pct"])
        r = Rotation.from_euler("y", 90, degrees=True).as_matrix()
        stats, _, _, status = frame([[0.2, 0, -0.5]], [10], [[0.2, 0, 0]], r[None], old)
        self.assertAlmostEqual(stats["mean_error_cm"], 0)
        self.assertEqual(stats["moving_pct"], 100)
        self.assertEqual(status.tolist(), [1])

    def test_id_replacement_stale_and_wrong_object(self):
        pts = [[0.0, 0, 0], [0.2, 0, 0]]
        _, _, old, _ = frame(pts, [1, 2], pts)
        extra = [voxel(1, pts[0], age=0.1), voxel(99, pts[0], confidence=0)]
        stats, _, _, status = frame(pts, [2, 3], pts, previous=old, extras=extra)
        self.assertEqual(stats["fresh"], 2)
        self.assertEqual(stats["coverage_pct"], 100)
        self.assertEqual(stats["retention_pct"], 50)
        self.assertEqual(stats["switches"], 1)
        self.assertEqual(stats["motion_pct"], 0)
        self.assertEqual(stats["incoming"], 1)
        self.assertEqual(status.tolist(), [2, 0])
        with self.assertRaises(ValueError):
            frame(pts, [3, 3], pts)

    def test_zero_displacement_does_not_win_on_slow_motion(self):
        pt = [[0.0, 0, 0]]
        _, _, old, _ = frame(pt, [1], pt)
        stats, _, _, _ = frame(pt, [1], [[0.02, 0, 0]], previous=old)
        self.assertEqual(stats["motion_pct"], 100)
        self.assertEqual(stats["moving_pct"], 0)
        stats, _, _, _ = frame([[0.1, 0, 0]], [2], [[0.1, 0, 0]], previous=old)
        self.assertEqual(stats["moving_pct"], 0)
        self.assertIsNone(stats["mean_error_cm"])

    def test_missing_and_unobserved_frames_are_distinct(self):
        pt = [[0.0, 0, 0]]
        _, _, old, _ = frame(pt, [1], pt)
        for visible in (True, False):
            refs = np.zeros((int(visible), 3))
            stats, _, _, _ = measure([], old.geom, refs, np.zeros(len(refs), int), 0.027, old)
            stats.update(algorithm_ms=4.0, total_ms=16.0)
            self.assertEqual(stats["coverage_pct"], 0 if visible else None)
            self.assertEqual(stats["dropped"], 1)
            self.assertIn("empty_cloud" if visible else "no_visible_surface", flags(stats))
            self.assertIn("replay_over_15ms", flags(stats))
            self.assertNotIn("replay_late", flags(stats))

    def test_motion_pooling_uses_anchor_counts(self):
        pt = [[0.0, 0, 0]]
        _, _, old, _ = frame(pt, [1], pt)
        hit, _, _, _ = frame(pt, [1], pt, previous=old)
        pts = [[0.0, 0, 0], [0.2, 0, 0]]
        _, _, old, _ = frame(pts, [1, 2], pts)
        miss, _, _, _ = frame(pts, [3, 4], pts, previous=old)
        self.assertAlmostEqual(summarize([hit, miss], False)["motion_pct"], 100 / 3)


class VoxelScenes(unittest.TestCase):
    def test_plan_and_solid_shapes(self):
        self.assertEqual(len(set(plan())), 107)
        self.assertTrue(set(cmu_suite.INDEX).issubset(plan()))
        self.assertEqual(solids("cross")["count"], 2)
        self.assertEqual(
            {solids(k)["shape"] for k in ("slide", "drum", "orbit")}, {"box", "cylinder", "sphere"}
        )

    def test_seat_and_rider_turn_around_a_fixed_pedestal(self):
        sim = {"seconds": 8.6, "props": "fixed", "offset": [0.0, 0.0, 0.0]}
        body = [{"part": "pelvis", "position": [-0.4, 0.8, -0.2], "rotation": [0, 0, 0, 1]}]
        body[0]["joints"] = {"left_knee": [-0.3, 0.6, -0.2]}
        with patch("sandbox.voxel_scenes.truth", side_effect=lambda c, t: body if t >= 0.4 else []):
            frames = interaction("swivel", sim)
        self.assertFalse(frames[11]["objects"])
        start, mid, end = [frames[i]["objects"] for i in [96, 149, 201]]
        np.testing.assert_allclose(start[1]["position"], mid[1]["position"])
        np.testing.assert_allclose(start[4]["position"], mid[4]["position"])
        np.testing.assert_allclose(start[0]["position"], end[0]["position"])
        self.assertLess(mid[0]["position"][2], -0.49)
        self.assertGreater(mid[2]["position"][2], -0.14)
        pivot = np.array(mid[1]["position"])
        knee = np.array(body[0]["joints"]["left_knee"])
        np.testing.assert_allclose(
            mid[0]["joints"]["left_knee"], pivot + swivel(149 / 30).apply(knee - pivot)
        )
        np.testing.assert_allclose(end[0]["joints"]["left_knee"], knee)
        yaw = swivel(3.2).as_matrix()
        np.testing.assert_allclose(yaw, np.eye(3))

    def test_hand_driven_box_and_kick(self):
        def hands(c, t):
            return (
                [
                    {"part": side + "_hand", "position": [x, 0.55, t], "rotation": [0, 0, 0, 1]}
                    for side, x in (("left", -0.2), ("right", 0.2))
                ]
                if t >= 0.4
                else []
            )

        with patch("sandbox.voxel_scenes.truth", side_effect=hands):
            frames = interaction("push", {"seconds": 1.4})
        a, b = [np.array(frames[i]["objects"][-1]["position"]) for i in (12, 27)]
        np.testing.assert_allclose(b - a, [0, 0, 0.5])
        feet = np.zeros((30, 3))
        feet[5:, 2] = 0.25
        path = ball_path(feet)
        np.testing.assert_allclose(path[0][0], path[3][0])
        self.assertGreater(path[-1][0][2], path[0][0][2] + 1)
        np.testing.assert_allclose(path[-1][0], path[-2][0])
        self.assertTrue(all(x[0][1] == 0.11 for x in path))


class BodyDiagnostics(unittest.TestCase):
    def test_scoring_uses_exact_joints_and_only_measurements(self):
        frame = dict(
            frame=12, t=0.4, objects=[dict(part="pelvis", joints=dict.fromkeys(LOWER, [0] * 3))]
        )
        node = dict(
            state="tracking",
            position=[0.1, 0, 0],
            start=None,
            weight=1,
            residual_m=0,
            support=1,
            support_ids=[7],
        )
        nodes = {role: node.copy() for role in LOWER}
        nodes["hip"]["state"] = "predicted"
        nodes["left_foot"]["state"] = "lost"
        result = dict(frame=12, t=0.4, fit=dict(fresh=1), spheres=nodes, voxels=2)
        snapshot = [voxel(7, [0] * 3), voxel(8, [0] * 3, age=0.1)]
        row = score_frame("kick", frame, result, snapshot)
        self.assertEqual((row["correct"], row["measured"]), (3, 3))
        self.assertEqual(row["left_knee_groups"], '{"1": 1}')
        self.assertIsNone(row["hip_cm"])
        self.assertFalse(score_frame("fixed", frame, result, snapshot)["window"])
        with self.assertRaises(ValueError):
            score_frame("kick", frame, result | dict(frame=13), snapshot)
        nodes["right_knee"]["support_ids"] = [8]
        with self.assertRaises(ValueError):
            score_frame("kick", frame, result, snapshot)
        nodes["right_knee"]["support_ids"] = [7]
        frame["objects"][0]["joints"]["right_knee"] = [-0.1, 0, 0]
        nodes["left_knee"]["position"] = [-0.1, 0, 0]
        self.assertEqual(score_frame("kick", frame, result, snapshot)["swap_flags"], 1)
        del frame["objects"][0]["joints"]["left_knee"]
        with self.assertRaises(ValueError):
            score_frame("kick", frame, result, snapshot)

    def test_first_streak_and_seated_window(self):
        rows = [
            dict(trial="ride", frame=i, window=i >= 96, measured=5, correct=n, swap_flags=0)
            for i, n in enumerate([5, 4, 0, 4, 5, 4, 4, 0, 4, 4, 5], 90)
        ]
        result = summarize_body(rows)
        self.assertEqual((result["acquired_frame"], result["held_frames"]), (95, 4))
        self.assertEqual((result["points"], result["all_wrong"]), (25, 1))
