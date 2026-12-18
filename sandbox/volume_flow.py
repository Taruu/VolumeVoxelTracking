"""Offline probes for transporting a virtual point with nearby fresh voxels."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from .sphere_bench import LOWER, write_table
from .volume_bench import PATCHES
from .voxel_scenes import FPS, START

ROLES = PATCHES + LOWER


@dataclass
class Point:
    xyz: np.ndarray
    step: np.ndarray
    color: np.ndarray

    @classmethod
    def from_marker(cls, marker):
        return cls(
            np.array(marker["position"]),
            np.array(marker["velocity"]) / FPS,
            np.array(marker["rgb"]),
        )


def squared(x):
    return np.einsum("...i,...i->...", x, x)


def nearby(cloud, center, color, radius, limit):
    d2 = squared(cloud[:, 1:4] - center)
    idx = np.flatnonzero(d2 <= radius**2)
    cost = d2[idx] + squared(cloud[idx, 4:7] - color) * 0.0007**2
    return cloud[idx[np.argsort(cost)[:limit]]]


def motion(point, before, after, mode):
    """Match two neighborhoods. Return displacement and support, or abstain."""
    gap = 2 if mode == "midpoint" else 1
    expected = gap * point.step
    start = nearby(before, point.xyz, point.color, 0.145, 24)
    end = nearby(after, point.xyz + expected, point.color, 0.24, 56)
    if min(len(start), len(end)) < 3:
        return None

    # Compare each point's old offset with its predicted offset in the new cloud.
    delta = end[None, :, 1:4] - start[:, None, 1:4]
    rgb2 = squared(end[None, :, 4:7] - start[:, None, 4:7])
    distance2 = squared(delta - expected)
    cost = distance2 + 0.001**2 * rgb2
    cost[(distance2 > (0.105 * gap)**2) | (rgb2 > 85**2)] = np.inf
    if mode != "midpoint":
        same = start[:, None, 0] == end[None, :, 0]
        if mode == "retained":
            cost[~same] = np.inf
        elif mode in ("replacement", "rematch"):
            if mode == "replacement":
                # Only allow same-ID pairs or arrivals absent from the entire last cloud.
                old = np.isin(end[:, 0], before[:, 0])
                cost[~same & old[None, :]] = np.inf
            cost[same] *= 0.50
        else:
            raise ValueError(mode)

    # Reciprocal assignments prevent many old voxels voting for one new point.
    j = cost.argmin(axis=1)
    i = np.arange(len(start))
    valid = (cost.argmin(axis=0)[j] == i) & np.isfinite(cost[i, j])
    i, j = i[valid], j[valid]
    if len(i) < 3:
        return None
    steps = delta[i, j]
    residual = squared(steps - np.median(steps, axis=0))
    keep = residual <= (0.045 * gap)**2
    if keep.sum() < max(3, len(i) // 2 + 1):
        return None
    i, j = i[keep], j[keep]
    weight = 1 / (1 + squared(start[i, 1:4] - point.xyz) / 0.07**2 + rgb2[i, j] / 50**2)
    shift = np.average(delta[i, j], axis=0, weights=weight)
    # A different matched ID can also be another old voxel. Count only new IDs.
    new = 0 if mode == "midpoint" else int((~np.isin(end[j, 0], before[:, 0])).sum())
    return shift, len(i), new


def advance(point, match):
    if match is None:
        return Point(point.xyz + point.step, point.step * 0.55, point.color)
    shift = match[0]
    return Point(point.xyz + shift, 0.65 * shift + 0.35 * point.step, point.color)


def midpoint(point, left, right):
    match = motion(point, left, right, "midpoint")
    if match is None:
        return point.xyz + point.step, False
    return point.xyz + 0.5 * match[0], True


def measured(m):
    return m["state"] in ("tracking", "discovered")


def assisted(previous, current, before, cloud):
    """Try one bounded correction without feeding it back into the V8 history."""
    if not measured(current):
        return None, 0
    xyz = np.array(current["position"])
    if not measured(previous):
        return xyz, 0
    p = Point.from_marker(previous)
    match = motion(p, before, cloud, "replacement")
    if match is None or not match[2]:
        return xyz, 0
    diff = p.xyz + match[0] - xyz
    if np.linalg.norm(diff) > 0.06:
        return xyz, 0
    return xyz + 0.5 * diff, match[2]


def counters():
    return Counter(samples=0, supported=0, with_new=0, scored=0,
                   error_sum=0.0, within5=0, within10=0)


def score(count, xyz, target, supported=False, new=0):
    count["samples"] += 1
    count["supported"] += int(supported)
    count["with_new"] += int(new > 0)
    if target is None or xyz is None:
        return
    cm = float(np.linalg.norm(xyz - target) * 100)
    count["scored"] += 1
    count["error_sum"] += cm
    count["within5"] += int(cm <= 5)
    count["within10"] += int(cm <= 10)


def trial(task):
    base, source, name = task
    path = base / name
    with (path / "predictions.jsonl").open() as stream:
        frames = [json.loads(line) for line in stream][START:]
    truth = json.loads((path / "display.json").read_bytes())
    totals = defaultdict(counters)
    modes = ("retained", "replacement", "rematch")
    tracks = {
        mode: [
            Point.from_marker(m) if measured(m) else None
            for m in frames[0]["volume_markers"]
        ]
        for mode in modes
    }
    with np.load(source / name / "display.npz") as archive:
        for k, (frame, ref) in enumerate(zip(frames, truth, strict=True)):
            if not frame["frame"] == ref["frame"] == START + k:
                raise ValueError(f"{name} frame mismatch at {k}")
            # Column 7 is an offline correctness label. Never pass it to the estimator.
            cloud = archive[str(START + k)][:, :7]
            if len(cloud) != ref["fresh"] or len(frame["volume_markers"]) != len(ROLES):
                raise ValueError(f"{name} replay mismatch at {k}")
            if k == 0:
                before = cloud
                continue
            left = frames[k - 2]["volume_markers"] if k % 2 == 0 else None
            observations = zip(ROLES, frame["volume_markers"], ref["targets"], strict=True)
            for j, (role, m, target) in enumerate(observations):
                # Causal rollouts start only once. V8 after placement is a comparator.
                xyz = np.array(m["position"]) if measured(m) else None
                score(totals["v8", role], xyz, target, measured(m))
                for mode in modes:
                    p = tracks[mode][j]
                    result = None if p is None else motion(p, before, cloud, mode)
                    if p is not None:
                        tracks[mode][j] = advance(p, result)
                    estimate = None if result is None else tracks[mode][j].xyz
                    score(
                        totals[mode, role], estimate, target,
                        result is not None, result[2] if result else 0,
                    )

                previous = frames[k - 1]["volume_markers"][j]
                adjusted, new = assisted(previous, m, before, cloud)
                score(totals["assisted", role], adjusted, target, measured(m), new)

                # Separate two-frame probe. No middle cloud, middle predictions or
                # persistent IDs are used to estimate the hidden midpoint.
                if left is not None and measured(left[j]):
                    p = Point.from_marker(left[j])
                    estimate, ok = midpoint(p, two_back, cloud)
                    t = truth[k - 1]["targets"][j]
                    score(totals["hold", role], p.xyz, t)
                    score(totals["velocity", role], p.xyz + p.step, t)
                    score(totals["interpolate", role], estimate, t, ok)
            two_back, before = before, cloud
    return name, totals


def report(results, out):
    counts = defaultdict(counters)
    rows = []
    for name, trial_counts in results:
        for (mode, role), c in trial_counts.items():
            group = "patch" if role in PATCHES else "body"
            counts[mode, group].update(c)
            rows.append(dict(name=name, role=role, group=group, mode=mode, **c))
    summary = []
    for (mode, group), c in sorted(counts.items()):
        n = c["samples"]
        row = dict(
            mode=mode, group=group, **c,
            within5_pct=100 * c["within5"] / n,
            within10_pct=100 * c["within10"] / n,
            mean_cm=c["error_sum"] / c["scored"] if c["scored"] else None,
        )
        summary.append(row)
        print(
            f"{mode:12} {group:6} n={n:5}  5cm={row['within5_pct']:6.2f}%"
            f"  10cm={row['within10_pct']:6.2f}%  supported={c['supported']}"
            f"  new={c['with_new']}"
        )
    out.mkdir(parents=True, exist_ok=True)
    write_table(out / "flow_trials.csv", rows)
    write_table(out / "flow_summary.csv", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path, help="Scored first-frame V8 directory")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--cases", nargs="+")
    args = parser.parse_args()
    manifest = json.loads((args.base / "manifest.json").read_bytes())
    available = {c["name"] for c in manifest["cases"]}
    names = args.cases or [c["name"] for c in manifest["cases"]]
    if len(set(names)) != len(names) or not set(names) <= available:
        parser.error("Choose unique cases from the scored manifest")
    tasks = [(args.base, Path(manifest["source"]), name) for name in names]
    with ProcessPoolExecutor(args.jobs) as pool:
        report(pool.map(trial, tasks), args.out)


if __name__ == "__main__":
    main()
