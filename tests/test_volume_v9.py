from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from sandbox.volume_matrix import TRANSPORT, compared_modes


class TransportTests(unittest.TestCase):
    def test_v9_takes_priority_over_v8_control(self):
        for suite in ("original", "placed", "diagnostic"):
            with TemporaryDirectory() as tmp:
                folder = Path(tmp) / suite
                for mode in TRANSPORT:
                    (folder / mode).mkdir(parents=True)
                    (folder / mode / "manifest.json").touch()
                self.assertEqual(compared_modes(folder.parent), ("v1", "v8", "v9"))

    def test_motion_audit_excludes_transition_and_controls(self):
        from sandbox.volume_v6_report import motion_counts

        base = dict(
            name="swivel", phase="action", group="body", retained="True", arrivals="5",
            protected_valid="True", promoted="True", agreement_count="3", conflict="False",
            outcome="wrong",
        )
        result = motion_counts([
            base, dict(base, phase="transition"), dict(base, name="clean_touch"),
            dict(base, outcome="unbound", agreement_count="2", arrivals="0"),
        ])["body"]
        self.assertEqual(result["samples"], 2)
        self.assertEqual(result["arrival_estimate"], 1)
        self.assertEqual(result["agreement"], 2)
        self.assertEqual(result["all_three"], 1)
        self.assertEqual(result["wrong_promotions"], 1)
        self.assertEqual(result["unbound_promotions"], 1)
