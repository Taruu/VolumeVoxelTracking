import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from sandbox.volume_matrix import compared_modes, MATERIAL, PRECISION
from sandbox.volume_alarm import features
from sandbox.volume_precision import update, rates, split
from collections import Counter


class PrecisionTests(unittest.TestCase):
    def test_seed_and_unknowns_are_not_admission_evidence(self):
        counts = Counter()
        seed = dict(
            outcome="hit",
            drift="False",
            template_updated="False",
            admitted=32,
            correct_admissions=32,
            wrong_admissions=0,
            unknown_admissions=0,
        )
        update(counts, seed)
        self.assertIsNone(rates(counts)["admission_precision_pct"])
        update(
            counts,
            dict(
                seed,
                template_updated="True",
                admitted=7,
                correct_admissions=3,
                wrong_admissions=1,
                unknown_admissions=3,
            ),
        )
        result = rates(counts)
        self.assertEqual(result["seed_inserts"], 32)
        self.assertEqual(result["unknown_admissions"], 3)
        self.assertEqual(result["admission_precision_pct"], 75.0)

    def test_alarm_excludes_unbound_lost_and_predicted(self):
        counts = Counter()
        for outcome in ("hit", "wrong", "predicted", "lost", "unbound"):
            update(
                counts, dict(outcome=outcome, drift="True", template_updated="False", admitted=0)
            )
        update(counts, dict(outcome="wrong", drift="False", template_updated="False", admitted=0))
        result = rates(counts)
        self.assertEqual(result["drift_precision_pct"], 50.0)
        self.assertEqual(result["drift_recall_pct"], 50.0)
        self.assertEqual(result["samples"], 6)
        self.assertIsNone(result["wrong_update_pct"])

    def test_subject_grouping_and_live_inputs(self):
        self.assertEqual(split("05_02"), "odd_subjects")
        self.assertEqual(split("38_03"), "even_subjects")
        self.assertEqual(split("ride"), "other")
        data = dict(
            original_fit=0.6,
            agreement=0.7,
            views=2,
            extent=0.34,
            elapsed=3.0,
            raw_confidence=0.6,
            trend=0.3,
            registration_error_m=0.12,
            groups=4,
            support=24,
            centroid_shift_cm=6,
        )
        self.assertEqual(features(data), [1, 0.6, 0.7, 0.5, True, 2, 0.6, 0.3, 1, 0.5, 0.5, 0.5])
        self.assertEqual(
            features(data), features(dict(data, error_cm=88, group="patch", outcome="wrong"))
        )

    def test_high_risk_is_a_subset_of_live_alarms(self):
        counts = Counter()
        r = dict(drift="True", template_updated="False", admitted=0)
        update(counts, dict(r, outcome="wrong"))
        self.assertIsNone(rates(counts)["high_recall_pct"])
        counts.clear()
        for outcome, risk in (("hit", "0.49"), ("wrong", "0.50"), ("wrong", "0.25")):
            update(counts, dict(r, outcome=outcome, drift_risk=risk))
        result = rates(counts)
        self.assertEqual(result["high_precision_pct"], 100)
        self.assertEqual(result["high_recall_pct"], 50)
        self.assertEqual(result["alarms"], 3)
        self.assertAlmostEqual(result["drift_precision_pct"], 200 / 3)

    def test_mode_selection_retains_v6_catalog(self):
        for suite in ("original", "placed", "diagnostic"):
            with TemporaryDirectory() as tmp:
                folder = Path(tmp) / suite
                for candidate, modes in (("v6", MATERIAL), ("v7", PRECISION)):
                    (folder / candidate).mkdir(parents=True)
                    (folder / candidate / "manifest.json").touch()
                    self.assertEqual(compared_modes(folder.parent), modes)
