import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from sandbox.volume_cooperation import summarize, trajectories
from sandbox.volume_inputs import CONTROLS, START
from sandbox.volume_matrix import COOPERATIVE, LINK_TEST, compared_modes


class VolumeCooperation(unittest.TestCase):
    def test_comparison_excludes_local_ablation(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for mode in LINK_TEST:
                folder = root / "placed" / mode
                folder.mkdir(parents=True)
                (folder / "manifest.json").touch()
            self.assertEqual(compared_modes(root), COOPERATIVE)
            self.assertNotIn("v5_local", COOPERATIVE)

    def test_instantaneous_corrections_use_fixed_denominator(self):
        row = dict(
            name="05_02",
            phase="action",
            frame=START + 6,
            group="body",
            role="hip",
            confidence=".5",
            links="1",
            helpers="1",
            peer_ids="2",
            correction_cm="2",
            before_cm="12",
            error_cm="10",
            admitted="1",
            rejected_voxels="2",
            provisional="3",
        )
        samples = [
            row,
            dict(row, before_cm="10", error_cm="12"),
            dict(row, before_cm="", error_cm=""),
            dict(row, correction_cm="0", helpers="0"),
            dict(row, phase="transition"),
            dict(row, name=next(iter(CONTROLS))),
        ]
        assists = []
        patch, body = summarize(samples, "placed", {("placed", "05_02"): 30}, assists)
        self.assertEqual(patch["samples"], 0)
        self.assertEqual(body["samples"], 4)
        self.assertEqual(body["corrected"], 3)
        self.assertEqual(body["evaluated"], 2)
        self.assertEqual(body["spoiled"], 1)
        self.assertEqual(body["rescued"], 1)
        self.assertEqual(body["provisional"], 12)
        self.assertEqual(assists[0]["movie_s"], 1.2)

    def test_follow_on_misses_belong_to_the_correct_marker(self):
        row = dict(
            name="ride",
            frame=54,
            phase="action",
            role="hip",
            group="body",
            bound="True",
            hit="True",
            correction_cm="0",
        )
        first = [row, dict(row, frame=55)]
        shared = [dict(row, correction_cm=".56"), dict(row, frame=55, hit="False")]
        (result,) = trajectories(first, first, shared)
        self.assertEqual(result["first_correction"], 54)
        self.assertEqual(result["sharing_delta"], -1)
        self.assertEqual(result["admission_delta"], 0)
        with self.assertRaises(ValueError):
            trajectories(first, first, list(reversed(shared)))
