"""Private material annotations. None of these inputs are read during replay."""

from collections import Counter
import numpy as np
from scipy.spatial import cKDTree
from .voxel_metrics import SURFACE, reference


def annotate(data, cameras, i, geom, cloud):
    points, labels = reference(data, cameras, i, geom)
    distances, indices = cKDTree(points).query(cloud[:, 1:4], distance_upper_bound=SURFACE)
    valid = np.isfinite(distances)
    parts = np.full(len(cloud), -1)
    parts[valid] = labels[indices[valid]]
    return (
        {int(v[0]): (v[1:4], int(part)) for v, part in zip(cloud, parts, strict=True)},
        points,
        labels,
    )


def membership(ids, target, allowed, observed, radius):
    # A same-object point far away on a rotating surface is also a mismatch.
    # Unknown labels and unbound targets cannot certify a true or false admission.
    if target is None:
        return 0, 0
    known = [observed[k] for k in ids if observed[k][1] >= 0]
    good = sum(
        part in allowed and np.dot(x - target, x - target) <= radius * radius for x, part in known
    )
    return int(good), len(known) - int(good)


def annotate_marker(marker, details, observations, target, part, allowed, radius):
    observed, points, labels = observations
    learned = details["learned"]
    support = marker["support_ids"]
    if not set(learned) <= observed.keys():
        raise ValueError("Nonfresh material admission")
    good, bad = membership(support, target, allowed, observed, radius)
    correct, incorrect = membership(learned, target, allowed, observed, radius + 0.105)
    counts = Counter(observed[k][1] for k in support if observed[k][1] >= 0)
    dominant = counts.most_common(1)[0][0] if counts else None
    local = None
    if target is not None:
        local = any(
            np.any(np.sum((points[labels == j] - target) ** 2, axis=1) <= radius**2)
            for j in allowed
        )
    return dict(
        **{k: v for k, v in details.items() if k != "learned"},
        learned_ids=" ".join(map(str, learned)),
        correct_admissions=correct,
        wrong_admissions=incorrect,
        unknown_admissions=len(learned) - correct - incorrect,
        correct_support=good,
        wrong_support=bad,
        unknown_support=len(support) - good - bad,
        material_purity=good / (good + bad) if good + bad else None,
        dominant_part=dominant,
        reference_part=part,
        local_visible=local,
    )


def material_quality(samples):
    if not samples or "material_purity" not in samples[0]:
        return {}
    measured = [s for s in samples if s["bound"] and s["measured"]]
    errors = [s for s in measured if not s["hit"]]
    alerts = [s for s in measured if s["drift"]]
    detected = sum(s["drift"] for s in errors)

    def ratio(a, b):
        return 100 * a / b if b else None

    result = dict(
        wrong_positions=len(errors),
        drift_alerts=len(alerts),
        drift_detected=detected,
        drift_precision_pct=ratio(detected, len(alerts)),
        drift_recall_pct=ratio(detected, len(errors)),
        wrong_updates=sum(s["template_updated"] for s in errors),
        material_switches=sum(s["material_switch"] for s in samples),
    )
    for k in (
        "correct_admissions",
        "wrong_admissions",
        "unknown_admissions",
        "correct_support",
        "wrong_support",
        "unknown_support",
        "rollback",
    ):
        result[k] = sum(s[k] for s in samples)
    result["support_purity_pct"] = ratio(
        result["correct_support"], result["correct_support"] + result["wrong_support"]
    )
    return result
