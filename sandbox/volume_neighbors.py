"""Offline one-step neighbor experiment. Never modifies tracker results or templates."""

import argparse
import json
from pathlib import Path
from collections import defaultdict

import numpy as np
from .common import read
from .sphere_bench import write_table
from .volume_inputs import START


def proposals(positions, measured, confidence, safe):
    """Use three previous observations and the current frame. No reference inputs."""
    # A sender needs a reliable measurement on both frames. A receiver must
    # have a recent observed position. Avoid propagating a new estimate twice.
    velocity = positions[-1] - positions[-2]
    send = (measured[-2:] & safe[-2:] & (confidence[-2:] >= 0.80)).all(axis=0)
    receive = measured[-4:-1].all(axis=0) & (~measured[-1] | (confidence[-1] < 0.65))
    for i in np.flatnonzero(receive):
        candidates = np.flatnonzero(send & measured[-4:-1].all(axis=0))
        neighbors = []
        for j in candidates:
            if i == j:
                continue
            offset = positions[-4:-1, i] - positions[-4:-1, j]
            distance = np.linalg.norm(offset, axis=1)
            if distance[-1] > 0.65 or np.ptp(distance) > 0.04:
                continue
            if np.max(np.linalg.norm(np.diff(offset, axis=0), axis=1)) > 0.055:
                continue
            neighbors.append(j)
        if not neighbors:
            continue
        shift = np.median(velocity[neighbors], axis=0)
        if np.linalg.norm(shift) > 0.20:
            continue
        yield i, positions[-2, i] + shift, len(neighbors)


def soft_limits(xyz, measured, confidence, safe):
    """Learn short stable links online, using only prior high-quality measurements."""
    n = xyz.shape[1]
    reference = np.linalg.norm(xyz[0, :, None] - xyz[0], axis=2)
    enabled = measured[0, :, None] & measured[0] & (reference > 0.08) & (reference < 0.70)
    support = np.zeros((n, n))
    for t, pos in enumerate(xyz):
        trusted = measured[t] & safe[t] & (confidence[t] >= 0.8)
        offset = pos[:, None] - pos
        distance = np.linalg.norm(offset, axis=2)
        error = distance - reference
        # A constraint can reduce slow drift, never force a reset or generate
        # a measurement from a missing target. Each frame has a single read phase.
        eligible = (
            enabled
            & (support >= 3)
            & trusted[None, :]
            & (measured[t] & (confidence[t] < 0.65))[:, None]
            & (np.abs(error) > 0.04)
            & (np.abs(error) < 0.22)
            & (distance > 0.04)
        )
        for i in np.flatnonzero(eligible.any(axis=1)):
            j = np.flatnonzero(eligible[i])
            normal = offset[i, j] / distance[i, j, None]
            excess = error[i, j] - np.clip(error[i, j], -0.04, 0.04)
            correction = np.mean(normal * excess[:, None], axis=0)
            correction *= 0.04 / max(0.04, np.linalg.norm(correction))
            yield t, i, pos[i] - correction, len(j)
        # Discard links after incompatible motion and gradually age unobserved evidence.
        observed = trusted[:, None] & trusted
        support = np.where(
            observed,
            np.where(np.abs(error) < 0.05, np.minimum(8, support + 1), 0),
            np.maximum(0, support - 0.1),
        )


def inspect(root):
    folder = root / "placed/v5"
    trials = read(folder / "manifest.json")
    distances = defaultdict(list)
    estimates = defaultdict(list)
    for case in trials["cases"]:
        run = folder / case["name"]
        with (run / "predictions.jsonl").open() as stream:
            frames = [json.loads(line)["volume_markers"] for line in stream][START:]
        targets = np.array(
            [
                [p if p is not None else [np.nan] * 3 for p in d["targets"]]
                for d in read(run / "display.json")
            ]
        )
        xyz = np.array([[m["position"] for m in f] for f in frames])
        measured = np.array([[m["state"] in ("discovered", "tracking") for m in f] for f in frames])
        conf = np.array([[m["confidence"] for m in f] for f in frames])
        safe = np.array(
            [
                [
                    not (m["memory"]["drift"] or m["evidence"]["ambiguous"] or m["recovered"])
                    for m in f
                ]
                for f in frames
            ]
        )
        # Counterfactual proposals run independently on each frame before scoring.
        for t in range(3, len(frames)):
            window = slice(t - 3, t + 1)
            options = list(proposals(xyz[window], measured[window], conf[window], safe[window]))
            for i, guess, n in options:
                target = targets[t, i]
                if not np.isfinite(target).all():
                    continue
                state = "measured" if measured[t, i] else "missing"
                group = "patch" if i < 5 else "body"
                v = frames[t - 1][i]["velocity"]
                coast = xyz[t - 1, i] + np.array(v) / 30.0
                base = xyz[t, i] if measured[t, i] else coast
                blended = 0.5 * (base + guess)
                estimates["shared_motion", group, state].append(
                    [n, *[np.linalg.norm(p - target) for p in (base, guess, blended)]]
                )
        for t, i, guess, n in soft_limits(xyz, measured, conf, safe):
            target = targets[t, i]
            if not np.isfinite(target).all():
                continue
            base = xyz[t, i]
            group = "patch" if i < 5 else "body"
            estimates["soft_distance", group, "measured"].append(
                [n, *[np.linalg.norm(p - target) for p in (base, guess, 0.5 * (base + guess))]]
            )
        # How often would a fixed starting-distance rule contradict perfect tracking?
        for i, j in zip(*np.triu_indices(10, k=1)):
            d = np.linalg.norm(targets[:, i] - targets[:, j], axis=1)
            if not np.isfinite(d[0]):
                continue
            group = "automatic" if j < 5 else "mixed" if i < 5 else "named"
            delta = np.abs(d[1:] - d[0])
            distances[group].extend(delta)
            if (i, j) in ((5, 6), (5, 7)):
                distances["hip-knee"].extend(delta)
            if (i, j) in ((6, 8), (7, 9)):
                distances["knee-foot"].extend(delta)
            if (i, j) == (8, 9):
                distances["foot-foot"].extend(delta)
    write_table(
        root / "pair_distances.csv",
        [
            dict(
                pair=k,
                count=len(a),
                median_change_cm=100 * np.median(a),
                p95_change_cm=100 * np.percentile(a, 95),
                outside10_pct=100 * np.mean(np.array(a) > 0.1),
            )
            for k, a in distances.items()
        ],
    )
    output = []
    for (method, group, state), samples in sorted(estimates.items()):
        n, base, guess, blend = np.array(samples).T
        output.append(
            dict(
                method=method,
                group=group,
                state=state,
                count=len(base),
                neighbors=n.mean(),
                base10_pct=100 * np.mean(base <= 0.10),
                neighbor10_pct=100 * np.mean(guess <= 0.10),
                blend10_pct=100 * np.mean(blend <= 0.10),
                proposal_rescued=int(np.sum((base > 0.1) & (guess <= 0.1))),
                proposal_spoiled=int(np.sum((base <= 0.1) & (guess > 0.1))),
                blend_rescued=int(np.sum((base > 0.1) & (blend <= 0.1))),
                blend_spoiled=int(np.sum((base <= 0.1) & (blend > 0.1))),
            )
        )
    write_table(root / "neighbor_proposals.csv", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    inspect(parser.parse_args().root)
