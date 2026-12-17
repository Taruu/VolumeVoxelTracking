"""Verify lossless action reuse, independent of benchmark scoring."""

import argparse
from pathlib import Path
import cv2 as cv
import numpy as np
from .common import read
from .sphere_cases import CACHE
from .volume_inputs import ACTION, START, FPS
from .voxel_scenes import INTERACTIONS
from .voxel_body import exact_frames
from . import cmu_suite, mocap


def verify(original, extended):
    cv.setNumThreads(1)
    mocap.CLIPS.update(cmu_suite.INDEX)
    base = read(original / "manifest.json")["inputs"]
    count = 0
    for name, r in read(extended / "manifest.json")["inputs"].items():
        old = base[name]
        truth = (
            exact_frames(name, old)
            if name in INTERACTIONS
            else read(CACHE / old["dataset"] / "truth/frames.json")
        )
        new = read(CACHE / r["dataset"] / "truth/frames.json")
        for a, b in zip(truth[START:], new[ACTION:], strict=True):
            if a["objects"] != b["objects"] or abs(a["t"] - START / FPS - b["action_t"]) > 1e-8:
                raise ValueError(f"{name} changed action geometry")
        for j in range(4):
            streams = [
                cv.VideoCapture(str(p / name / "input" / f"{j}.avi")) for p in (original, extended)
            ]
            try:
                for cap, offset in zip(streams, (START, ACTION), strict=True):
                    for _ in range(offset):
                        if not cap.grab():
                            raise ValueError("Short lead-in")
                for i in range(len(truth) - START):
                    ok, a = streams[0].read()
                    present, b = streams[1].read()
                    if not ok or not present or not np.array_equal(a, b):
                        raise ValueError(f"Changed image {name}/{j}/{i}")
                    count += 1
                if any(c.grab() for c in streams):
                    raise ValueError("Unexpected action frames")
            finally:
                for c in streams:
                    c.release()
        print(name, count, "identical action images", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("extended", type=Path)
    args = parser.parse_args()
    verify(args.original, args.extended)
