"""Offline evaluation of named spherical trackers. No truth goes to replay."""

import csv
import subprocess

import numpy as np
from scipy.spatial.transform import Rotation

from .common import DEFAULT, ROOT, read, save
from .evaluation import predictions
from .performance import core_limits
from .runner import cache_key, dataset, fingerprint
from .sphere_cases import (
    CACHE,
    ROLES,
    SETTINGS,
    cases,
    requested_rate,
    settings_at,
    simulation,
)
from .sphere_compute import device, summarize
from .sphere_motion import analyze_motion

OUT = ROOT / "runs/spheres"
EXTENDED = ROLES + ("head", "left_hand", "right_hand")
LOWER = ("hip", "left_knee", "right_knee", "left_foot", "right_foot")


def calibration(motion, lower=False):
    graph = read(ROOT / "configs/standing.json")
    if motion in ("supine", "blanket"):
        for node in graph["nodes"]:
            _, x, y, z, _ = node
            node[1:4] = [x, 0.61 + z - 0.10, -1.25 - (y - 0.94)]
    if not lower:
        return graph
    nodes = sorted(
        [n for n in graph["nodes"] if n[0] in LOWER], key=lambda n: LOWER.index(n[0])
    )

    def midpoint(seeds):
        points = np.array([n[1:4] for n in seeds])
        return (points.min(0) + points.max(0)) / 2

    return dict(
        nodes=nodes,
        links=[[0, 1], [0, 2], [1, 3], [2, 4]],
        braces=[],
        exclude_direction=[0, 0, -1] if motion in ("supine", "blanket") else [0, 1, 0],
        extent_offset=(midpoint(graph["nodes"]) - midpoint(nodes)).tolist(),
    )


def reference(frame, roles=ROLES):
    # The distal end of the upper arm or thigh is the true joint centre.
    parts = {o["part"]: o for o in frame["objects"]}
    xyz = []
    joints = parts["pelvis"].get("joints", {})
    for role in roles:
        if role in joints:
            xyz.append(np.array(joints[role]))
            continue
        name = (
            role.replace("hip", "pelvis")
            .replace("knee", "thigh")
            .replace("elbow", "upper_arm")
        )
        part = parts[name]
        length = (
            0.43 if role.endswith("knee") else 0.305 if role.endswith("elbow") else 0.0
        )
        xyz.append(
            np.array(part["position"])
            + Rotation.from_quat(part["rotation"]).apply([0, -length / 2, 0])
        )
    return np.array(xyz)


def write_table(path, rows):
    with path.open("w", newline="") as file:
        w = csv.DictWriter(
            file, fieldnames=list(dict.fromkeys(k for row in rows for k in row))
        )
        w.writeheader()
        w.writerows(rows)


def percentile(vals, q=50):
    return float(np.percentile(vals, q)) if len(vals) else None


def analyze(
    data,
    folder,
    layout,
    motion,
    fps=SETTINGS["simulation"]["fps"],
    roles=ROLES,
    filename="evaluation.json",
):
    gt = read(data / "truth/frames.json")
    rows = predictions(folder / "predictions.jsonl")
    frames = []
    err = []
    states = []
    paired = []
    swaps = 0
    pairs_lr = [
        (roles.index(r), roles.index(r.replace("left", "right")))
        for r in roles
        if r.startswith("left_")
    ]
    for g, r in zip(gt, rows, strict=True):
        if g["frame"] != r["frame"] or abs(r["t"] - g["t"]) > 1.0e-6:
            raise ValueError("Frame alignment")
        if not g["objects"]:
            continue
        truth = reference(g, roles)
        tracks = [r["spheres"][role] for role in roles]
        state = [s["state"] for s in tracks]
        pos = np.array([s["position"] for s in tracks])
        measured = np.isin(state, ["tracking", "discovered"])
        distance = 100 * np.linalg.norm(pos - truth, axis=1)
        if not np.isfinite(distance).all():
            raise ValueError("Invalid positions")
        for a, b in pairs_lr:
            if (
                measured[a]
                and measured[b]
                and np.linalg.norm(pos[a] - truth[b])
                + np.linalg.norm(pos[b] - truth[a])
                + 0.05
                < (distance[a] + distance[b]) / 100
            ):
                swaps += 1
        pix = [sum(view["pixels"]) if view["present"] else 0 for view in g["views"]]
        pairs = sum(min(pix[i : i + 2]) >= 25 for i in [0, 2])
        paired.append(pairs)
        frames.append(
            dict(
                frame=g["frame"],
                t=g["t"],
                pixels=pix,
                visible_pairs=pairs,
                reference=truth.tolist(),
                error_cm=[float(e) if m else None for e, m in zip(distance, measured)],
                within10=int(sum(measured & (distance <= 10))),
            )
        )
        states.append(state)
        err.append(distance)
    if not frames:
        raise ValueError("No targets")
    states = np.array(states)
    err = np.array(err)
    measured = np.isin(states, ["tracking", "discovered"])
    correct = measured & (err <= 10)
    none = np.array([sum(f["pixels"]) == 0 for f in frames])
    recovery = None
    if none.any():
        start = np.flatnonzero(none)[-1] + 1
        if start < len(frames):
            recovery = next(
                (
                    f["t"] - frames[start]["t"]
                    for f in frames[start:]
                    if f["within10"] >= int(np.ceil(0.75 * len(roles)))
                ),
                None,
            )
    per_role = []
    for i, role in enumerate(roles):
        vals = err[measured[:, i], i]
        per_role.append(
            dict(
                layout=layout,
                motion=motion,
                role=role,
                measured_pct=100 * measured[:, i].mean(),
                within10_pct=100 * correct[:, i].mean(),
                median_cm=percentile(vals),
                p95_cm=percentile(vals, 95),
            )
        )
    live = [row for row in rows if row["t"] >= 0.4]
    summary = dict(
        layout=layout,
        motion=motion,
        frames=len(frames),
        role_count=len(roles),
        **core_limits([r["algorithm_ms"] for r in live]),
        cpu_one_core_pct=float(np.mean([r.get("cpu_ms", 0.0) for r in live]))
        * fps
        / 10,
        peak_mib=max(r.get("rss_mb", 0.0) for r in live),
        stereo_pairs=2,
        both_pairs=sum(v == 2 for v in paired),
        one_pair=sum(v == 1 for v in paired),
        no_pair=sum(v == 0 for v in paired),
        fully_hidden=int(none.sum()),
        hidden_measured=int(measured[none].sum()),
        hidden_predicted=int((states[none] == "predicted").sum()),
        hidden_lost=int((states[none] == "lost").sum()),
        recovery_s=recovery,
        measured_pct=100 * measured.mean(),
        predicted_pct=100 * (states == "predicted").mean(),
        lost_pct=100 * (states == "lost").mean(),
        within5_pct=100 * (measured & (err <= 5)).mean(),
        within10_pct=100 * correct.mean(),
        within15_pct=100 * (measured & (err <= 15)).mean(),
        all_within10_pct=100 * correct.all(axis=1).mean(),
        median_cm=percentile(err[measured]),
        mean_cm=float(err[measured].mean()) if measured.any() else None,
        p95_cm=percentile(err[measured], 95),
        swapped_pair_frames=swaps,
        sphere_p95_ms=percentile([r["sphere_ms"] for r in live], 95),
        engine_p95_ms=percentile([r["algorithm_ms"] for r in live], 95),
        total_p95_ms=percentile([r["total_ms"] for r in live], 95),
        late=sum(r["total_ms"] > 1000 / fps for r in live),
    )
    if roles == ROLES:
        summary["all8_within10_pct"] = summary["all_within10_pct"]
    if motion in ("supine", "blanket"):
        inside = np.array([1.7 <= f["t"] <= 4.9 for f in frames])
        summary["covered_window_pct"] = float(100 * correct[inside].mean())
        summary["window_measured_pct"] = float(100 * measured[inside].mean())
        summary["window_body_pixels"] = float(
            np.mean([sum(f["pixels"]) for f, on in zip(frames, inside) if on])
        )
    save(folder / filename, dict(summary=summary, roles=per_role, frames=frames))
    return summary, per_role


def run(root=OUT, fps=SETTINGS["simulation"]["fps"]):
    settings = settings_at(fps)
    root.mkdir(exist_ok=True, parents=True)
    CACHE.mkdir(exist_ok=True, parents=True)
    config = (
        DEFAULT["tracking"]
        | SETTINGS["tracking"]
        | {"spheres": read(ROOT / "configs/standing.json")}
    )
    save(root / "tracking.json", config)
    binary = ROOT / "build/release/replay"
    before = fingerprint(binary)
    save(root / "manifest.json", dict(complete=False, settings=settings))
    summaries = []
    parts = []
    for layout, motion in cases():
        folder = root / layout / motion
        folder.mkdir(parents=True, exist_ok=True)
        sim = simulation(layout, motion, fps)
        data = dataset(CACHE, sim)
        if len(read(data / "input/rig.json")["cameras"]) != 4:
            raise ValueError("Two stereo pairs required")
        save(folder / "case.json", dict(simulation=sim, dataset=cache_key(sim)))
        save(folder / "tracking.json", config | dict(spheres=calibration(motion)))
        subprocess.run(
            [
                binary,
                data / "input",
                folder / "tracking.json",
                "persistent",
                folder / "predictions.jsonl",
                folder / "voxels.jsonl",
            ],
            check=True,
        )
        row, roles = analyze(data, folder, layout, motion, fps)
        summaries.append(row)
        parts += roles
        print(
            layout,
            motion,
            round(row["within10_pct"], 1),
            row["fully_hidden"],
            flush=True,
        )
    if fingerprint(binary) != before:
        raise ValueError("Engine changed during benchmark")
    write_table(root / "results.csv", summaries)
    write_table(root / "roles.csv", parts)
    save(
        root / "manifest.json",
        dict(
            complete=True,
            cpu=device(),
            engine=before,
            settings=settings,
            results=summaries,
        ),
    )
    summarize(root)
    analyze_motion(root)


if __name__ == "__main__":
    rate = requested_rate()
    run(OUT if rate == 18 else OUT.with_name(f"spheres-{rate}"), rate)
