import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from sandbox.volume_diagnostic import CASES, COUNTS, pose
from sandbox.volume_conditions import context
from sandbox.voxel_metrics import Geometry
from sandbox.volume_identity import membership, material_quality
from sandbox.volume_inputs import names
from sandbox.volume_matrix import compared_modes, MATERIAL
from sandbox.volume_metrics import episodes, overlap, track_metrics
from sandbox.volume_v6_report import peer_effects
from sandbox.volume_regressions import WINDOWS, STAGES, summarize


class ProtectedVolumes(unittest.TestCase):
    def test_exact_confirmation_and_unobserved_steps(self):
        points = [
            dict(
                frame=67 + i,
                hit=i > 94,
                drift_cm=None,
                step_error_cm=None if not i or i == 6 else 3.0,
            )
            for i in range(98)
        ]
        result = track_metrics(points)
        (episode,) = episodes(points)
        self.assertEqual(episode["confirmed"], 164)
        self.assertEqual(result["recovery_s"], episode["elapsed_s"])
        self.assertEqual(result["accumulated_step_error_cm"], 288.0)
        self.assertEqual(result["measured_steps"], 96)

    def test_unknown_does_not_confirm_admissions(self):
        cloud = {1: (np.zeros(3), 1), 2: (np.zeros(3), 2), 3: (np.ones(3), 1), 4: (np.zeros(3), -1)}
        self.assertEqual(membership([1, 2, 3, 4], np.zeros(3), {1}, cloud, 0.1), (1, 2))
        self.assertEqual(membership([1, 2], None, set(), cloud, 0.1), (0, 0))
        self.assertEqual(membership([1, 2], np.zeros(3), {1, 2}, cloud, 0.1), (2, 0))

    def test_drift_excludes_unbound_and_unmeasured(self):
        base = dict(
            bound=True,
            measured=True,
            hit=False,
            drift=True,
            template_updated=False,
            material_switch=False,
            correct_support=2,
            wrong_support=1,
            unknown_support=1,
            material_purity=2 / 3,
            correct_admissions=1,
            wrong_admissions=0,
            unknown_admissions=0,
            rollback=False,
        )
        result = material_quality(
            [
                base,
                base | dict(hit=True),
                base | dict(drift=False, template_updated=True),
                base | dict(bound=False),
                base | dict(measured=False),
            ]
        )
        self.assertEqual(result["wrong_positions"], 2)
        self.assertEqual(result["wrong_updates"], 1)
        self.assertEqual(result["drift_precision_pct"], 50.0)
        self.assertEqual(result["drift_recall_pct"], 50.0)

    def test_cross_set_support(self):
        markers = [
            dict(support_ids=ids, voxel_count=len(ids))
            for ids in ([1, 2], [3], [], [], [], [1, 2, 3])
        ]
        self.assertEqual(overlap(markers, 0), 0.0)
        self.assertEqual(overlap(markers, 0, True), 1.0)

    def test_following_effect_excludes_proposal_frame(self):
        base = dict(name="ride", frame=54, phase="action", role="hip", hit="False", helpers=0)
        step = dict(
            base, helpers=1, peer_ids="1", correction_cm="0.56", before_cm="12.36", error_cm="12.42"
        )
        (result,) = peer_effects(
            [step, dict(base, frame=55)],
            [base, dict(base, frame=55, hit="True")],
            "placed",
            "v6_output",
            {"ride": 246},
        )
        self.assertEqual(result["movie_s"], 9.6)
        self.assertEqual(result["following_delta"], -1)
        self.assertEqual(result["immediate_delta"], 0)
        with self.assertRaises(ValueError):
            list(peer_effects([step], [dict(base, frame=55)], "placed", "v6", {}))

    def test_contact_and_rotation_use_offline_reference(self):
        objects = pose("contact", 1, 1)
        sim = dict(shape="box", size=[0.3, 0.3, 0.3])
        previous = Geometry.from_objects(objects, sim)
        geom = Geometry.from_objects(objects, sim)
        geom.rotations[0] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
        contact, speed = context([0, 1.1, 0], 0, geom, previous)
        self.assertEqual(contact, "near")
        self.assertAlmostEqual(speed, 2700)
        self.assertEqual(context(geom.centers[0], 0, geom, None), ("clear", None))
        self.assertEqual(context(None, None, geom, previous), ("unknown", None))

    def test_regression_window_and_modes(self):
        self.assertEqual(len(WINDOWS), 10)
        self.assertEqual(len(STAGES), 7)
        data = [
            dict(
                role="hip",
                group="body",
                frame=i,
                outcome="wrong",
                recovered=False,
                template_updated=i == 46,
            )
            for i in range(44, 51)
        ]
        (row,) = summarize(WINDOWS[0], "v6", data)
        self.assertEqual(row["samples"], 5)
        self.assertEqual(row["last"], 49)
        self.assertEqual(row["wrong"], 5)
        self.assertEqual(row["incorrect_updates"], 1)
        self.assertEqual(row["within10_pct"], 0.0)

    def test_suite_isolation(self):
        self.assertEqual(len(names("diagnostic")), 40)
        self.assertEqual(sum(COUNTS.values()), 40)
        self.assertFalse(
            set(CASES) & set(names("original") + names("stress") + names("calibrated"))
        )
        for category, n in CASES.values():
            self.assertEqual(len(pose(category, n, 0)), len(pose(category, n, 2)))
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for mode in MATERIAL:
                folder = root / "original" / mode
                folder.mkdir(parents=True)
                (folder / "manifest.json").touch()
            self.assertEqual(compared_modes(root), MATERIAL)
