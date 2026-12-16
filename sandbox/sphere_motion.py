"""Offline motion response, including sampling phase, queueing and CPU service."""

import csv
import json
from functools import lru_cache

import numpy as np

from .challenges import exercise
from .common import ROOT, read, save
from .evaluation import predictions
from .human import NAMES
from .sphere_cases import requested_rate

# Ascending and descending windows for the two high steps and the two feet in the jump.
MOVES = (
    ("high_right", "right_foot", 0.78, 1.43, 2.1),
    ("high_left", "left_foot", 2.1, 2.65, 3.3),
    ("jump_left", "left_foot", 4.22, 4.47, 4.85),
    ("jump_right", "right_foot", 4.22, 4.47, 4.85),
)
THRESHOLD = 0.10


@lru_cache(maxsize=32)
def crossing(role, start, end, sign, seconds):
    idx = NAMES.index(role)

    def height(t):
        return exercise("human_lab_sport", t, seconds)[idx][0][1]

    level = height(0.5) + THRESHOLD
    if sign * (height(start) - level) >= 0 or sign * (height(end) - level) <= 0:
        raise ValueError("Invalid movement window")
    for _ in range(32):
        mid = (start + end) / 2
        if sign * (height(mid) - level) < 0:
            start = mid
        else:
            end = mid
    return (start + end) / 2


def delivery(rows, fps, decode=True):
    # A serial consumer with a lossless queue. Exclude telemetry and rendering time.
    free = 0.0
    times = []
    for row in rows:
        t = row["frame"] * 1000 / fps
        free = max(free, t) + (row["total_ms"] if decode else row["algorithm_ms"])
        times.append((free - row["sphere_ms"], free))
    return np.array(times)


def foot_height(cloud, side):
    # The legs stay on separate sides of the world midline in this motion.
    # A low percentile suppresses isolated stereo outliers near the floor.
    heights = [v[3] for v in cloud if v[6] == 0 and 0.04 < side * v[2] < 0.19]
    return np.percentile(heights, 3) if len(heights) >= 10 else np.nan


def first_cross(t, value, level, start, end, sign):
    previous = False
    for i in np.flatnonzero((t >= start) & (t <= end)):
        if not np.isfinite(value[i]):
            continue
        if sign * (value[i] - level) < 0:
            previous = True
        elif previous:
            return int(i)
    return None


def measure(root, layout, fps, seconds):
    path = root / layout / "sport"
    rows = predictions(path / "predictions.jsonl")
    t = np.arange(len(rows)) / fps
    decoded = delivery(rows, fps)
    raw = delivery(rows, fps, False)
    with open(path / "voxels.jsonl") as stream:
        floor = np.array(
            [
                [foot_height(cloud, s) for s in (-1, 1)]
                for cloud in map(json.loads, stream)
            ]
        )
    for name, role, a, b, c in MOVES:
        tracks = [r["spheres"][role] for r in rows]
        markers = np.array(
            [
                v["position"][1] if v["state"] in ("tracking", "discovered") else np.nan
                for v in tracks
            ]
        )
        for sign, start, end in [(1, a, b), (-1, b, c)]:
            true_t = crossing(role, start, end, sign, seconds)
            first = np.ceil(true_t * fps) / fps
            for k, values in enumerate((floor[:, int(role == "right_foot")], markers)):
                rest = values[(t >= 0.4) & (t < 0.78)]
                level = (
                    float(np.nanmedian(rest)) + THRESHOLD
                    if np.isfinite(rest).any()
                    else np.nan
                )
                i = first_cross(t, values, level, start - 0.08, end, sign)
                yield dict(
                    layout=layout,
                    fps=fps,
                    motion=name,
                    direction="up" if sign > 0 else "down",
                    output=("voxel", "sphere")[k],
                    truth_s=true_t,
                    sample_wait_ms=(first - true_t) * 1000,
                    frame=i,
                    capture_lag_ms=float(1000 * (t[i] - true_t))
                    if i is not None
                    else None,
                    raw_response_ms=float(raw[i, k] - 1000 * true_t)
                    if i is not None
                    else None,
                    replay_response_ms=float(decoded[i, k] - 1000 * true_t)
                    if i is not None
                    else None,
                )


def analyze_motion(root):
    meta = read(root / "manifest.json")
    if not meta["complete"]:
        raise ValueError("Incomplete results")
    settings = meta["settings"]
    fps = settings["simulation"]["fps"]
    events = [
        e
        for layout in settings["layouts"]
        for e in measure(root, layout, fps, settings["motions"]["sport"])
    ]
    with (root / "motion.csv").open("w", newline="") as file:
        w = csv.DictWriter(file, fieldnames=events[0])
        w.writeheader()
        w.writerows(events)
    report = dict(fps=fps, threshold_m=THRESHOLD)
    for output in ("voxel", "sphere"):
        batch = [e for e in events if e["output"] == output]
        hits = [e for e in batch if e["frame"] is not None]
        stats = dict(
            events=len(batch),
            missed=len(batch) - len(hits),
            early=sum(e["replay_response_ms"] < 0 for e in hits),
        )
        for key in (
            "sample_wait_ms",
            "capture_lag_ms",
            "raw_response_ms",
            "replay_response_ms",
        ):
            v = [e[key] for e in hits]
            stats[key] = (
                dict(
                    mean=float(np.mean(v)),
                    median=float(np.median(v)),
                    p95=float(np.percentile(v, 95)),
                    worst=float(np.max(v)),
                )
                if v
                else None
            )
        report[output] = stats
    save(root / "motion.json", report)
    return report


if __name__ == "__main__":
    fps = requested_rate()
    analyze_motion(ROOT / "runs" / ("spheres" if fps == 18 else f"spheres-{fps}"))
