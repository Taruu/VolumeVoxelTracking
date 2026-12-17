"""Offline diagnostic metrics for independent volume markers."""

from collections import defaultdict
import numpy as np
from scipy.spatial.transform import Rotation
from .sphere_bench import write_table, percentile
from .voxel_metrics import percent
from .voxel_scenes import FPS

BANDS = ("0-0.5", "0.5-1.5", "1.5-3", "3+")


def band(speed):
    if speed is None:
        return "unknown"
    return BANDS[sum(speed >= x for x in (0.5, 1.5, 3))]


def overlap(markers, i, cross=False):
    a = set(markers[i]["support_ids"])
    return max(
        (
            len(a.intersection(m["support_ids"])) / min(len(a), m["voxel_count"])
            for j, m in enumerate(markers)
            if (j // 5 != i // 5) == cross and i != j and a and m["voxel_count"]
        ),
        default=0.0,
    )


def angle(marker, first, now):
    if not marker["rotation_valid"] or first is None:
        return None
    rotation = Rotation.from_quat(marker["rotation"]).as_matrix()
    return float(np.degrees(Rotation.from_matrix(rotation @ first @ now.T).magnitude()))


def identity(marker, targets, i):
    if marker["state"] not in ("discovered", "tracking") or targets[i] is None:
        return None
    # A proximity-based switch needs a clear 5 cm advantage over the original
    # marker and a hit on the competing reference, within the same set only.
    start = 5 * (i // 5)
    ds = [
        np.linalg.norm(t - marker["position"]) if t is not None else np.inf
        for t in targets[start : start + 5]
    ]
    best = int(np.argmin(ds))
    if ds[best] <= 0.10 and ds[best] + 0.05 < ds[i - start]:
        return best + start
    return i if ds[i - start] <= 0.10 else None


def sustained(series, hit):
    return next(
        (i for i in range(len(series) - 2) if all(s["hit"] == hit for s in series[i : i + 3])), None
    )


def track_metrics(samples):
    first = sustained(samples, False)
    recovery = sustained(samples[first + 3 :], True) if first is not None else None
    drift = [s["drift_cm"] for s in samples if s["drift_cm"] is not None]
    return dict(
        first_failure_frame=None if first is None else samples[first]["frame"],
        first_failure_s=None if first is None else first / FPS,
        recovery_s=None if recovery is None else (recovery + 5) / FPS,
        final_drift_cm=drift[-1] if drift else None,
        accumulated_step_error_cm=sum(s.get("step_error_cm") or 0 for s in samples),
        measured_steps=sum(s.get("step_error_cm") is not None for s in samples),
        max_drift_cm=max(drift, default=None),
        hits=sum(x["hit"] for x in samples),
        samples=len(samples),
    )


def episodes(series):
    """From the first of three misses through the third consecutive hit, or EOF."""
    hits = misses = 0
    start = None
    for i, sample in enumerate(series):
        hits = hits + 1 if sample["hit"] else 0
        misses = 0 if sample["hit"] else misses + 1
        if start is None and misses == 3:
            start = series[i - 2]["frame"]
        if start is not None and hits == 3:
            end = sample["frame"]
            yield dict(start=start, confirmed=end, elapsed_s=(end - start) / FPS, missed=False)
            start = None
    if start is not None:
        yield dict(start=start, confirmed=None, elapsed_s=None, missed=True)


def diagnostics(root, samples):
    by_track = defaultdict(list)
    by_speed = defaultdict(list)
    bins = defaultdict(list)
    for s in samples:
        by_track[s["name"], s["phase"], s["group"], s["role"]].append(s)
        by_speed[s["phase"], s["group"], band(s["speed_mps"])].append(s)
        if s["measured"]:
            bins[s["phase"], s["group"], min(9, int(10 * s["confidence"]))].append(s)
    recovery = []
    tracks = []
    failures = []
    for (name, phase, group, role), series in by_track.items():
        key = dict(name=name, phase=phase, group=group, role=role)
        tracks.append(key | track_metrics(series))
        recovery.extend(key | e for e in episodes(series))
        streak = []
        for s in series + [None]:
            if s and not s["hit"]:
                streak.append(s)
                continue
            if streak:
                worst = max(streak, key=lambda x: x["error_cm"] or 0)
                failures.append(
                    key
                    | dict(
                        start=streak[0]["frame"],
                        end=streak[-1]["frame"],
                        movie_s=streak[0]["movie_s"],
                        frames=len(streak),
                        worst_frame=worst["frame"],
                        worst_error_cm=worst["error_cm"],
                        lost=sum(t["state"] == "lost" for t in streak),
                        measured_wrong=sum(t["measured"] for t in streak),
                        unbound=not worst["bound"],
                    )
                )
                streak = []
    failures.sort(key=lambda f: (-f["frames"], -(f["worst_error_cm"] or 0)))
    speeds = [
        dict(
            phase=p,
            group=g,
            speed_mps=b,
            samples=len(rows),
            within10_pct=percent(sum(s["hit"] for s in rows), len(rows)),
            missing_pct=percent(sum(not s["measured"] for s in rows), len(rows)),
        )
        for (p, g, b), rows in sorted(by_speed.items())
    ]
    confidence = [
        dict(
            phase=p,
            group=g,
            lower=b / 10,
            samples=len(rows),
            mean_confidence=np.mean([s["confidence"] for s in rows]),
            accuracy=np.mean([s["hit"] for s in rows]),
        )
        for (p, g, b), rows in sorted(bins.items())
    ]
    for key, rows in [
        ("tracks", tracks),
        ("recovery", recovery),
        ("failures", failures),
        ("speeds", speeds),
        ("confidence", confidence),
    ]:
        write_table(root / f"{key}.csv", rows)


def extra(rows):
    n = len(rows)
    errors = [s["error_cm"] for s in rows if s["error_cm"] is not None]
    result = dict(
        within2_pct=percent(sum(e <= 2 for e in errors), n), max_cm=max(errors, default=None)
    )
    if "confidence" not in rows[0]:
        return result
    for label, flag in (("first", "first_half"), ("last", "last_half")):
        subset = [s for s in rows if s[flag]]
        result[label + "_pct"] = percent(sum(s["hit"] for s in subset), len(subset))
    rotations = [s["rotation_error_deg"] for s in rows if s["rotation_error_deg"] is not None]
    rec = [s for s in rows if s["recovered"]]
    jitter = [
        s["step_error_cm"]
        for s in rows
        if s["step_error_cm"] is not None and s["speed_mps"] is not None and s["speed_mps"] < 0.01
    ]
    for threshold in (0.8, 0.99):
        high = [s for s in rows if s["measured"] and s["confidence"] >= threshold]
        result[f"high{int(100 * threshold)}_samples"] = len(high)
        result[f"high{int(100 * threshold)}_wrong_pct"] = percent(
            sum(not s["hit"] for s in high), len(high)
        )
    return result | dict(
        identity_switches=sum(s["switch"] for s in rows),
        overlap_pct=percent(sum(s["overlap"] > 0.5 for s in rows), n),
        recovered=len(rec),
        false_recoveries=sum(not s["hit"] for s in rec),
        false_recovery_pct=percent(sum(not s["hit"] for s in rec), len(rec)),
        stationary_jitter_cm=float(np.sqrt(np.mean(np.square(jitter)))) if jitter else None,
        rotation_valid_pct=percent(sum(s["rotation_valid"] for s in rows), n),
        rotation_scored=len(rotations),
        rotation_p95_deg=percentile(rotations, 95),
        median_rotation_deg=percentile(rotations),
        drift_p95_cm=percentile([s["drift_cm"] for s in rows if s["drift_cm"] is not None], 95),
    )
