"""Offline one-to-one assignment, tracking errors and resource usage."""

import json

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation

from .common import read
from .performance import MAX_MS, P95_MS, core_limits


def predictions(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def percentile(data, q=95):
    return float(np.percentile(data, q)) if len(data) else None


def mean(data):
    return float(np.mean(data)) if len(data) else None


def score(folder, rows):
    rig = read(folder / "input/rig.json")
    gt = read(folder / "truth/frames.json")
    if len(gt) != len(rows) or len(gt) != rig["frames"]:
        raise ValueError("Incomplete replay")
    errors = []
    movement = []
    rot = []
    speed = []
    angular = []
    recovery = []
    stationary = {}
    anchors = {}
    identities = {}
    gaps = {}
    series = []
    last_delta = {}
    switches = active = measured = predicted = false = 0
    longest = within = observable = wrong_rotation = 0
    timed = []
    for i, (frame, row) in enumerate(zip(gt, rows)):
        if (
            not np.isfinite(row["t"])
            or frame["frame"] != i
            or row["frame"] != i
            or abs(row["t"] - frame["t"]) > 1e-8
        ):
            raise ValueError("Misaligned frame")
        if i < rig["background"]:
            continue
        timed.append(row)
        actual = frame["objects"]
        estimates = [e for e in row["trackers"] if e["state"] != "lost"]
        if len(set(e["id"] for e in estimates)) != len(estimates):
            raise ValueError("Duplicate track ID")
        active += len(actual)
        pairs = {}
        if actual and estimates:
            a = np.array([o["position"] for o in actual])
            b = np.array([o["position"] for o in estimates])
            dist = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)
            # A large penalty maximizes the number of admissible matches before minimizing error.
            ix, iy = linear_sum_assignment(np.where(dist > 0.5, 1e4, dist))
            pairs = {x: estimates[y] for x, y in zip(ix, iy) if dist[x, y] <= 0.5}
        false += len(estimates) - len(pairs)
        for j, g in enumerate(actual):
            k = g["id"]
            e = pairs.get(j)
            observable += int(g["observable"])
            if e is None or e["state"] == "predicted":
                predicted += int(e is not None)
                gaps[k] = gaps.get(k, 0) + 1
                longest = max(longest, gaps[k])
                continue
            if gaps.get(k):
                recovery.append(gaps.pop(k) / rig["fps"])
            measured += 1
            switches += int(k in identities and identities[k] != e["id"])
            identities[k] = e["id"]
            delta = np.array(e["position"]) - g["position"]
            if delta.shape != (3,) or not np.isfinite(delta).all():
                raise ValueError("Invalid estimate")
            err = float(np.linalg.norm(delta) * 100)
            errors.append(err)
            within += int(err <= 5)
            anchor = anchors.setdefault(k, delta)
            dr = float(np.linalg.norm(delta - anchor) * 100)
            movement.append(dr)
            last_delta[k] = dr
            if np.linalg.norm(g["velocity"]) < 1.0e-4:
                stationary.setdefault(k, []).append(delta)
            speed.append(float(np.linalg.norm(np.array(g["velocity"]) - e["velocity"])))
            q = Rotation.from_quat(g["rotation"])
            ref = anchors.setdefault((k, e["id"]), q)
            if e["rotation_valid"]:
                if g["observable"]:
                    diff = Rotation.from_quat(e["rotation"]).inv() * q * ref.inv()
                    rot.append(float(np.degrees(diff.magnitude())))
                    angular.append(
                        float(
                            np.linalg.norm(
                                np.array(g["angular_velocity"]) - e["angular_velocity"]
                            )
                        )
                    )
                else:
                    wrong_rotation += 1
            series.append(
                dict(
                    t=frame["t"],
                    id=k,
                    track=e["id"],
                    actual=g["position"],
                    estimate=e["position"],
                    error_cm=err,
                )
            )
    if not timed:
        raise ValueError("No measured frames")
    drifts = list(last_delta.values())
    jitter = []
    for data in stationary.values():
        if len(data) > 1:
            jitter.extend(
                100 * np.linalg.norm(np.asarray(data) - np.mean(data, axis=0), axis=1)
            )

    def ratio(x, y):
        return 100 * x / y if y else None

    def col(name):
        return [r[name] for r in timed]

    dual = [
        r
        for g, r in zip(gt, rows)
        if g["objects"]
        and "pair_observations" in r
        and len(rig.get("cameras", [])) == 4
    ]
    result = dict(
        dual_support_pct=ratio(
            sum(all(x > 0 for x in r["pair_observations"]) for r in dual), len(dual)
        ),
        active=active,
        measured=measured,
        predicted=predicted,
        missing=active - measured - predicted,
        measured_pct=ratio(measured, active),
        predicted_pct=ratio(predicted, active),
        loss_pct=ratio(active - measured - predicted, active),
        within5_pct=ratio(within, active),
        false_positives=false,
        switches=switches,
        max_gap=longest,
        recovery_s=mean(recovery),
        discovery_pct=mean([100 * r.get("discovery", True) for r in timed]),
        mean_cm=mean(errors),
        median_cm=percentile(errors, 50),
        p95_cm=percentile(errors),
        max_cm=percentile(errors, 100),
        displacement_p95_cm=percentile(movement),
        drift_cm=mean(drifts),
        jitter_cm=mean(jitter),
        rotation_p95_deg=percentile(rot),
        rotation_coverage_pct=ratio(len(rot), observable),
        ambiguous_rotations=wrong_rotation,
        velocity_error_m_s=mean(speed),
        angular_error_rad_s=mean(angular),
        peak_mb=max(col("rss_mb")),
        late=sum(x > 1000 / rig["fps"] for x in col("total_ms")),
        cores=mean(col("cpu_ms")) * rig["fps"] / 1000,
        skipped_pct=ratio(sum(col("skipped")), sum(col("tiles"))),
        cache_pct=ratio(sum(col("cache_hits")), sum(col("foreground_tiles"))),
    )
    for key in [
        "algorithm_ms",
        "decode_ms",
        "total_ms",
        "filter_ms",
        "association_ms",
        "voxel_ms",
        "stereo_ms",
        "cpu_ms",
    ]:
        result["p95_" + key] = percentile(col(key))
    for key in [
        "cpu_ms",
        "samples",
        "voxels",
        "match_pixels",
        "candidates",
        "correspondences",
    ]:
        result["mean_" + key] = mean(col(key))
    result.update(core_limits(col("algorithm_ms")))
    return result, series


def goals(row):
    thresholds = {
        "median_cm": 3,
        "displacement_p95_cm": 5,
        "jitter_cm": 1,
        "rotation_p95_deg": 10,
        "core_p95_ms": P95_MS,
        "core_max_ms": MAX_MS,
        "p95_total_ms": 1000 / row["fps"],
        "peak_mb": 256,
        "cores": 1,
    }
    failed = [
        k
        for k, v in thresholds.items()
        if row[k] is not None
        and (
            row[k] > v if k in ("cores", "core_p95_ms", "core_max_ms") else row[k] >= v
        )
    ]
    if row["active"] and row["measured_pct"] <= 99:
        failed.append("availability")
    if row["false_positives"]:
        failed.append("false_positives")
    if row["switches"]:
        failed.append("switches")
    if row["ambiguous_rotations"]:
        failed.append("ambiguous_rotations")
    if row["rotation_coverage_pct"] == 0:
        failed.append("rotation_unavailable")
    return failed
