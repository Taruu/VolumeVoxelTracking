import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from sandbox.common import save
from sandbox.volume_bench import settings
from sandbox.volume_review import review
from sandbox.volume_score import bind, follow, quality, sample


class VolumeBenchmark(unittest.TestCase):
    def test_only_volumes_pass_to_tracker(self):
        for body, count in ((True, 5), (False, 0)):
            config = settings({}, body)
            self.assertEqual(list(config), ["volume_markers"])
            volume = config["volume_markers"]
            self.assertEqual(volume["automatic"], 5)
            self.assertEqual(len(volume["regions"]), count)
            for region in volume["regions"]:
                self.assertEqual(set(region), {"offset", "radius"})

    def test_patch_rotates_with_the_original_part(self):
        geom = SimpleNamespace(centers=np.zeros((2, 3)), rotations=np.stack([np.eye(3)] * 2))
        points = np.array([[0.2, 0, 0], [0, 0.1, 0]])
        good = dict(position=[0.2, 0.01, 0], state="discovered")
        far = dict(position=[0, 0, 0.4], state="discovered")
        bound, missing = bind([good, far], geom, points, [1, 0])
        self.assertIsNone(missing)
        geom.centers[1] = [1, 2, 3]
        geom.rotations[1] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
        np.testing.assert_allclose(follow(bound, geom), [0.99, 2.2, 3])

    def test_unbound_predicted_and_lost_count_as_misses(self):
        entries = []
        prev = None
        for state, target in [
            ("tracking", 0.1),
            ("tracking", None),
            ("predicted", 0),
            ("lost", 0),
            ("tracking", 0.2),
        ]:
            marker = dict(
                position=[0, 0, 0], state=state, voxel_count=4 if state == "tracking" else 0
            )
            item, prev = sample(marker, None if target is None else np.array([0, target, 0]), prev)
            self.assertIsNone(item["step_error_cm"])
            entries.append(item)
        stats = quality(entries)
        self.assertEqual(stats["within10_pct"], 20)
        self.assertEqual(stats["unbound"], 1)
        self.assertEqual(stats["false_support"], 2)
        self.assertEqual(stats["median_cm"], 15)

    def test_trial_selector_uses_movie_time_and_escapes_titles(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "source"
            data.mkdir()
            save(data / "manifest.json", {"inputs": {"05_02": {"start_s": 4.891666}}})
            trial = dict(
                name="05_02",
                family="cmu",
                frames=60,
                model_pass=False,
                patch_within10_pct=45.0,
                body_within10_pct=29.0,
            )
            save(
                root / "manifest.json",
                dict(source=str(data), cases=[trial], chapters=[dict(name="A < B", start_s=54.6)]),
            )
            review(root)
            html = (root / "review.html").read_text()
            self.assertIn('data-start="54.6" data-end="56.600"', html)
            self.assertIn("A &lt; B", html)
            self.assertIn("source 4.89 s", html)
            self.assertIn("model warning", html)
