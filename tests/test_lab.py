"""Pipeline contract tests. Set VVT_REPLAY to test a different build."""

import os
import subprocess
import tempfile
import unittest
from pathlib import Path

import cv2 as cv
import numpy as np

from sandbox.common import DEFAULT, METHODS, ROOT, read, save
from sandbox.evaluation import predictions, score
from sandbox.renderer import generate
from sandbox.runner import cache_key, completed
from sandbox.scene import cameras, pose
from sandbox.suites import expand

SMALL = dict(
    DEFAULT["simulation"], width=320, height=180, seconds=1.2, fps=15, depth=True
)
BINARY = Path(os.environ.get("VVT_REPLAY", ROOT / "build/release/replay"))


class Simulation(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.data = self.base / "clip"

    def test_geometry_time_and_baseline(self):
        for angle in [15, 75, 150]:
            c = dict(SMALL, angle=angle)
            views = cameras(c)
            for left, r in zip(views[::2], views[1::2]):
                diff = np.subtract(r["origin"], left["origin"])
                np.testing.assert_allclose(
                    np.array(left["rows"]) @ diff, [0.2, 0, 0], atol=1.0e-10
                )
            p = pose(c, 0, 0.8)[0]
            np.testing.assert_equal(p, pose(dict(c, fps=60), 0, 48 / 60)[0])

    def test_deterministic_video_and_truth(self):
        other = self.base / "same"
        for path in [self.data, other]:
            generate(path, SMALL)
        self.assertEqual(
            read(self.data / "truth/frames.json"), read(other / "truth/frames.json")
        )
        for j in range(4):
            videos = [
                cv.VideoCapture(str(p / "input" / f"{j}.avi"))
                for p in (self.data, other)
            ]
            for i in range(18):
                one, two = [v.read()[1] for v in videos]
                self.assertIsNotNone(one)
                np.testing.assert_array_equal(one, two)
                mask = cv.imread(str(self.data / f"truth/{j}/{i}.png"), 0)
                z = np.load(self.data / f"truth/{j}/{i}.npy")
                self.assertTrue(np.all(z > 0))
                self.assertEqual(bool(mask.any()), i >= 6)
            for v in videos:
                v.release()

    def test_no_truth_required(self):
        generate(self.data, SMALL)
        save(self.base / "cfg.json", DEFAULT["tracking"])
        (self.data / "truth").rename(self.base / "hidden")
        for mode in METHODS:
            subprocess.run(
                [
                    BINARY,
                    self.data / "input",
                    self.base / "cfg.json",
                    mode,
                    self.base / mode,
                ],
                check=True,
            )
        (self.base / "hidden").rename(self.data / "truth")
        for mode in METHODS:
            rows = predictions(self.base / mode)
            for row in rows:
                self.assertGreaterEqual(row["engine_cpu_ms"], 0)
                self.assertLessEqual(row["engine_cpu_ms"], row["cpu_ms"])
            metrics, _ = score(self.data, rows)
            self.assertGreater(metrics["measured_pct"], 80, mode)
            self.assertLess(metrics["median_cm"], 10, mode)
            with self.assertRaises(ValueError):
                score(self.data, rows[:-1])
        # A corrupt stream must fail before emitting a successful completion.
        (self.data / "input/1.avi").write_bytes(b"bad")
        proc = subprocess.run(
            [
                BINARY,
                self.data / "input",
                self.base / "cfg.json",
                "persistent",
                self.base / "bad",
            ],
            capture_output=True,
        )
        self.assertNotEqual(proc.returncode, 0)

    def test_persistent_mixed_and_ambiguous(self):
        save(self.base / "cfg.json", DEFAULT["tracking"])
        for name, cfg in [
            ("mixed", dict(SMALL, scene="mixed", count=2, seconds=1.5)),
            (
                "ambiguous",
                dict(
                    SMALL,
                    shape="sphere",
                    size=[0.32] * 3,
                    scene="rotate_y",
                    texture="uniform",
                    width=640,
                    height=360,
                ),
            ),
        ]:
            folder = self.base / name
            generate(folder, cfg)
            subprocess.run(
                [
                    BINARY,
                    folder / "input",
                    self.base / "cfg.json",
                    "persistent",
                    folder / "estimates",
                ],
                check=True,
            )
            metrics, _ = score(folder, predictions(folder / "estimates"))
            self.assertGreater(metrics["measured_pct"], 95)
            self.assertEqual(metrics["switches"], 0)
            self.assertEqual(metrics["false_positives"], 0)
            if name == "mixed":
                self.assertLess(metrics["p95_cm"], 7)
                self.assertGreater(metrics["mean_correspondences"], 0)
            else:
                self.assertEqual(metrics["ambiguous_rotations"], 0)

    def test_disturbances(self):
        c = dict(
            SMALL,
            pairs=1,
            scene="combined",
            shape="cylinder",
            offset_ms=[0, 5],
            noise=3,
            drop=1,
            blur_ms=4,
            rolling_ms=8,
            vibration=0.001,
            distortion=0.1,
            jpeg=75,
            calibration_error=0.02,
        )
        generate(self.data, c)
        rig = read(self.data / "input/rig.json")
        self.assertFalse(rig["timing"][0][-1]["present"])
        self.assertAlmostEqual(rig["timing"][1][0]["t"], 0.005)
        self.assertNotEqual(
            rig["cameras"][0]["f"], read(self.data / "truth/cameras.json")[0]["f"]
        )

    def test_metrics_identity_offset_miss_and_predictions(self):
        generate(self.data, dict(SMALL, scene="mixed", count=2))
        rows = []
        for frame in read(self.data / "truth/frames.json"):
            i = frame["frame"]
            row = {
                name: 0
                for name in "tiles skipped cache_hits foreground_tiles total_ms algorithm_ms decode_ms cpu_ms filter_ms stereo_ms voxel_ms association_ms rss_mb samples voxels match_pixels candidates correspondences".split()
            }
            row.update(t=frame["t"], frame=i, trackers=[])
            for g in frame["objects"]:
                e = dict(g, state="tracking", rotation_valid=False)
                e["position"][1] += 0.1
                if g["id"] == 1:
                    if i == 7:
                        continue
                    if i == 8:
                        e["state"] = "predicted"
                    if i >= 9:
                        e["id"] = 3
                row["trackers"].append(e)
            rows.append(row)
        metrics, _ = score(self.data, rows)
        self.assertAlmostEqual(metrics["median_cm"], 10)
        self.assertAlmostEqual(metrics["displacement_p95_cm"], 0)
        self.assertEqual(
            [metrics[k] for k in ("missing", "predicted", "switches", "max_gap")],
            [1, 1, 1, 2],
        )
        rows[-1]["frame"] = 0
        with self.assertRaises(ValueError):
            score(self.data, rows)

    def test_suites_and_incomplete_batches(self):
        jobs = list(expand("full"))
        self.assertEqual(len(jobs), len({job["key"] for job in jobs}))
        self.assertEqual(
            {j["simulation"]["width"] for j in jobs}, {320, 640, 960, 1280, 1920}
        )
        self.assertEqual(
            len({cache_key(j["simulation"]) for j in expand("algorithm-sweep")}), 1
        )
        save(self.base / "manifest.json", dict(complete=False))
        save(self.base / "results.json", [])
        with self.assertRaises(ValueError):
            completed(self.base)


if __name__ == "__main__":
    unittest.main()
