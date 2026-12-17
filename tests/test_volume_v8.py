from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from sandbox.volume_matrix import compared_modes, CONTINUITY
from sandbox.volume_precision import rates, update


class ContinuityTests(unittest.TestCase):
    def test_paired_modes(self):
        for suite in ("original", "placed", "diagnostic"):
            with TemporaryDirectory() as tmp:
                folder = Path(tmp) / suite
                for mode in CONTINUITY:
                    (folder / mode).mkdir(parents=True)
                    (folder / mode / "manifest.json").touch()
                self.assertEqual(compared_modes(folder.parent), ("v1", "v7", "v8"))

    def test_return_denominator_and_late_loss(self):
        c = Counter()
        self.assertIsNone(rates(c)["false_return_pct"])
        for outcome in ("hit", "wrong", "unbound", "lost"):
            update(
                c,
                dict(
                    outcome=outcome,
                    state="lost" if outcome == "lost" else "tracking",
                    drift="True",
                    template_updated="False",
                    admitted=0,
                    last_half="True",
                    recovered=str(outcome != "lost"),
                    return_rejected=str(outcome == "lost"),
                    rigid_support=str(outcome == "hit"),
                ),
            )
        r = rates(c)
        self.assertEqual(r["final_pct"], 25)
        self.assertEqual(r["lost_pct"], 25)
        self.assertEqual(r["returns"], 3)
        self.assertEqual(r["false_returns"], 2)
        self.assertEqual(r["unbound_returns"], 1)
        self.assertEqual(r["rejected_return_frames"], 1)
        self.assertEqual(r["rigid_proposals"], 1)
        self.assertEqual(r["drift_precision_pct"], 50)
