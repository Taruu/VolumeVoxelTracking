"""Check the scripted ground truth independently from C++ stereo observations."""

import os
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from sandbox.common import ROOT, read, save
from sandbox.evaluation import predictions
from sandbox.human import NAMES, SIZES, skeleton
from sandbox.optimization import signal
from sandbox.renderer import generate
from sandbox.suites import expand
from sandbox.surface import coverage


class HumanTests(unittest.TestCase):
    def test_articulation_and_ground_plane(self):
        for t in np.linspace(0.4, 16, 101):
            parts = skeleton("human_demo", t, 16)
            self.assertEqual(len(parts), len(NAMES))
            bottom = min(
                p[1] - np.linalg.norm(r.as_matrix()[1] * dims / 2)
                for (p, r), dims in zip(parts, SIZES, strict=True)
            )
            self.assertAlmostEqual(bottom, 0.004)
            for thigh in (5, 11):
                p, r = parts[thigh]
                q, s = parts[thigh + 1]
                np.testing.assert_allclose(
                    p - r.as_matrix()[:, 1] * 0.215,
                    q + s.as_matrix()[:, 1] * 0.215,
                    atol=1e-8,
                )
        head = NAMES.index("head")
        self.assertGreater(skeleton("human_demo", 1, 16)[head][0][1], 1.6)
        self.assertLess(skeleton("human_demo", 8.8, 16)[head][0][1], 0.2)
        self.assertGreater(skeleton("human_demo", 15.95, 16)[head][0][1], 1.6)

    def test_two_pairs_and_hidden_pose_data(self):
        jobs = list(expand("human"))
        self.assertTrue(all(j["simulation"]["pairs"] == 2 for j in jobs))
        cfg = jobs[0]["simulation"] | dict(width=320, height=256, seconds=1.0, fps=10)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            generate(root, cfg)
            rig = read(root / "input/rig.json")
            self.assertEqual(len(rig["cameras"]), 4)
            self.assertNotIn("objects", rig)
            save(root / "tracking.json", jobs[0]["tracking"])
            (root / "truth").rename(root / "hidden")
            subprocess.run(
                [
                    os.environ.get("VVT_REPLAY", ROOT / "build/release/replay"),
                    root / "input",
                    root / "tracking.json",
                    "persistent",
                    root / "pred.jsonl",
                    root / "cloud.jsonl",
                ],
                check=True,
            )
            rows = predictions(root / "pred.jsonl")
            self.assertTrue(all(min(r["pair_observations"]) > 0 for r in rows[4:]))
            save(
                root / "tracking.json",
                jobs[0]["tracking"] | dict(parallel_decode=True, workers=2),
            )
            subprocess.run(
                [
                    os.environ.get("VVT_REPLAY", ROOT / "build/release/replay"),
                    root / "input",
                    root / "tracking.json",
                    "persistent",
                    root / "parallel.jsonl",
                ],
                check=True,
            )
            parallel = predictions(root / "parallel.jsonl")
            self.assertEqual(list(map(signal, rows)), list(map(signal, parallel)))
            self.assertTrue(all(r["pair_workers"] == 2 for r in parallel))
            (root / "hidden").rename(root / "truth")
            m, details = coverage(root, root / "cloud.jsonl")
            self.assertEqual(len(details["parts"]), 17)
            self.assertGreater(m["surface_support_pct"], 65)
            self.assertGreater(m["voxel_agreement_pct"], 70)
            (root / "missing.jsonl").write_text("[]\n" * len(rows))
            metrics, _ = coverage(root, root / "missing.jsonl")
            self.assertEqual(metrics["surface_support_pct"], 0)
            self.assertIsNone(metrics["voxel_agreement_pct"])
