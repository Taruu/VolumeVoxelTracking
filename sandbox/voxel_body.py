"""Optional five-point diagnostics on the interaction inputs of a saved voxel replay."""

import argparse
import filecmp
import json
import subprocess
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2 as cv
import numpy as np

from . import cmu_suite, mocap
from .common import ROOT, read, save
from .evaluation import predictions
from .mocap_bench import precision, samples
from .runner import fingerprint
from .sphere_bench import LOWER, calibration, reference, write_table
from .sphere_cases import CACHE
from .voxel_metrics import Geometry, match, reference as surface
from .voxel_scenes import CHAIRS, INTERACTIONS, START, interaction, render_interaction


def exact_frames(name, record):
    private = CACHE / record["dataset"] / "truth"
    if record["name"] != name or read(private / "settings.json") != record["simulation"]:
        raise ValueError(f"{name}: wrong cached geometry")
    frames = read(private / "frames.json")
    if "joints" in frames[START]["objects"][0]:
        return frames
    # The original voxel-v1 cache omitted joint endpoints. Rebuild them only if
    # every rendered component and timestamp still matches, without editing the cache.
    source = INTERACTIONS[name][0]
    sim, _, _ = cmu_suite.configure(cmu_suite.BASE, source, "480p")
    if sim != record["simulation"]:
        raise ValueError(f"{name}: different motion window")
    rebuilt = interaction(name, sim)
    for old, new in zip(frames, rebuilt, strict=True):
        if new["objects"]:
            old["objects"][0]["joints"] = new["objects"][0]["joints"]
        if old != new:
            raise ValueError(f"{name}: geometry mismatch at {old['frame']}")
    return frames


def counts(values):
    return json.dumps(Counter(values), sort_keys=True)


def score_frame(name, frame, result, snapshot):
    i = frame["frame"]
    fit = result["fit"]
    fresh = {v[0]: v[1] for v in snapshot if v[5] > 0 and v[6] == 0}
    if (
        result["frame"] != i
        or not np.isclose(result["t"], frame["t"], rtol=0, atol=1e-6)
        or len(snapshot) != result["voxels"]
        or len(fresh) != fit["fresh"]
    ):
        raise ValueError(f"{name}: frame alignment failed at {i}")
    if i < START:
        return None
    if not {"left_knee", "right_knee"} <= frame["objects"][0].get("joints", {}).keys():
        raise ValueError(f"{name}: missing exact joints at {i}")
    truth = reference(frame, LOWER)
    row = dict(
        trial=name,
        frame=i,
        window=name not in (*CHAIRS, "fixed_background") or 96 <= i <= 200,
        measured=0,
        correct=0,
        groups=counts(fresh.values()),
        **fit,
    )
    for role, target in zip(LOWER, truth, strict=True):
        node = result["spheres"][role]
        ids = node["support_ids"]
        unique = set(ids)
        if len(unique) != len(ids) or len(ids) != node["support"] or not unique <= fresh.keys():
            raise ValueError(f"{name}: inconsistent {role} support at {i}")
        measured = node["state"] in ("discovered", "tracking")
        error = float(100 * np.linalg.norm(node["position"] - target))
        if not np.isfinite(error):
            raise ValueError(f"{name}: invalid {role} position at {i}")
        row["measured"] += int(measured)
        row["correct"] += int(measured and error <= 10)
        row[role + "_cm"] = error if measured else None
        row[role + "_start_cm"] = (
            float(100 * np.linalg.norm(node["start"] - target))
            if node["start"] is not None
            else None
        )
        row[role + "_groups"] = counts(fresh[k] for k in ids)
        for key in ("state", "support", "weight", "residual_m"):
            row[role + "_" + key] = node[key]
    row["swap_flags"] = 0
    for a, b in ((1, 2), (3, 4)):
        left, right = LOWER[a], LOWER[b]
        x, y = row[left + "_cm"], row[right + "_cm"]
        if x is None or y is None:
            continue
        swapped = np.linalg.norm(result["spheres"][left]["position"] - truth[b])
        swapped += np.linalg.norm(result["spheres"][right]["position"] - truth[a])
        row["swap_flags"] += int(100 * swapped + 5 < x + y)
    return row


def summarize(rows):
    window = [r for r in rows if r["window"]]
    streak = 0
    held = 0
    acquired = None
    for r in rows:
        streak = streak + 1 if r["correct"] >= 4 else 0
        if streak == 3:
            acquired = r["frame"]
        if acquired is not None and streak:
            held = streak
        elif acquired is not None:
            break
    return dict(
        trial=rows[0]["trial"],
        frames=len(window),
        points=len(window) * len(LOWER),
        measured=sum(r["measured"] for r in window),
        correct=sum(r["correct"] for r in window),
        all_correct=sum(r["correct"] == 5 for r in window),
        all_wrong=sum(r["correct"] == 0 and r["measured"] == 5 for r in window),
        swap_flags=sum(r["swap_flags"] for r in window),
        acquired_frame=acquired,
        held_frames=held,
    )


def score_trial(name, data, frames, results, baseline):
    """Join diagnostic support with private surface labels only after both replays."""
    sim = read(data / "truth/settings.json")
    cameras = read(data / "truth/cameras.json")
    trial, window = [], []
    with baseline.open() as stream:
        for i, (frame, result, line) in enumerate(zip(frames, results, stream, strict=True)):
            if frame["frame"] != i:
                raise ValueError(f"{name}: unexpected frame at {i}")
            snapshot = json.loads(line)
            row = score_frame(name, frame, result, snapshot)
            if row is None:
                continue
            geom = Geometry.from_objects(frame["objects"], sim)
            cloud = match(snapshot, geom, *surface(data, cameras, i, geom))
            labels = dict(zip(cloud.ids, cloud.entities, strict=True))
            for role in LOWER:
                ids = result["spheres"][role]["support_ids"]
                row[role + "_surfaces"] = counts(labels[k] or "unmatched" for k in ids)
            trial.append(row)
            if row["window"]:
                window.append(
                    dict(
                        frame=i,
                        reference=reference(frame, LOWER),
                        error_cm=[row[role + "_cm"] for role in LOWER],
                    )
                )
    entries = list(samples(results, window, name, cmu_suite.BASE))
    roles = [
        dict(trial=name, role=role, **precision([s for s in entries if s["role"] == role]))
        for role in LOWER
    ]
    return trial, roles


def verify_control(original, control):
    rig = read(original / "rig.json")
    if rig != read(control / "rig.json"):
        raise ValueError("Mismatched chair rigs")
    for j in range(len(rig["cameras"])):
        a, b = [cv.VideoCapture(str(p / f"{j}.avi")) for p in (original, control)]
        try:
            for i in range(rig["frames"]):
                ok, x = a.read()
                other, y = b.read()
                if not ok or not other or np.array_equal(x, y) != (i >= START):
                    raise ValueError(f"Unmatched chair control at view {j}, frame {i}")
        finally:
            a.release()
            b.release()


def run(root, out, binary, chair_background):
    manifest = read(root / "manifest.json")
    tracking = manifest["tracking"]
    if not manifest.get("replayed") or "spheres" in tracking or manifest["mode"] != "persistent":
        raise ValueError("Expected a finished voxel-only replay")
    if read(root / "tracking.json") != tracking:
        raise ValueError("Changed voxel tracking settings")
    out.mkdir(parents=True, exist_ok=False)
    config = tracking | dict(spheres=calibration("standing", lower=True), fit_diagnostics=True)
    save(out / "tracking.json", config)
    mocap.CLIPS.update(cmu_suite.INDEX)
    info = dict(binary=fingerprint(binary), source_binary=manifest["binary"], inputs={})
    rows, cases, roles = [], [], []
    names = list(INTERACTIONS)
    if chair_background:
        names.append("fixed_background")
    for name in names:
        work = out / name
        work.mkdir()
        if name == "fixed_background":
            sim, _, _ = cmu_suite.configure(cmu_suite.BASE, "fixed", "480p")
            render_interaction(work, "fixed", sim, chair_background=True)
            public = work / "input"
            data = work
            verify_control(root / "fixed/input", public)
            frames = read(work / "truth/frames.json")
            baseline = work / "voxels.jsonl"
            subprocess.run(
                [
                    binary,
                    public,
                    root / "tracking.json",
                    "persistent",
                    work / "predictions.jsonl",
                    baseline,
                ],
                check=True,
            )
        else:
            record = manifest["inputs"][name]
            data = CACHE / record["dataset"]
            public = root / name / "input"
            frames = exact_frames(name, record)
            baseline = root / name / "voxels.jsonl"
        hashes = {p.name: fingerprint(p) for p in public.iterdir()}
        if name != "fixed_background" and hashes != record["sha256_inputs"]:
            raise ValueError(f"{name}: changed camera inputs")
        info["inputs"][name] = hashes
        poses = work / "poses.jsonl"
        with TemporaryDirectory(dir=work) as tmp:
            check = Path(tmp) / "voxels.jsonl"
            subprocess.run(
                [binary, public, out / "tracking.json", "persistent", poses, check], check=True
            )
            if not filecmp.cmp(check, baseline, shallow=False):
                raise ValueError(f"{name}: voxel export differs from voxel-only run")
        if len(frames) != read(public / "rig.json")["frames"]:
            raise ValueError(f"{name}: incomplete reference")
        trial, metrics = score_trial(name, data, frames, predictions(poses), baseline)
        roles.extend(metrics)
        rows.extend(trial)
        cases.append(summarize(trial))
        print(cases[-1], flush=True)
    if fingerprint(binary) != info["binary"]:
        raise ValueError("Replay binary changed during diagnostics")
    write_table(out / "frames.csv", rows)
    write_table(out / "cases.csv", cases)
    write_table(out / "roles.csv", roles)
    save(out / "manifest.json", info | dict(cases=cases, identical_voxels=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--binary", type=Path, default=ROOT / "build/release/replay")
    parser.add_argument("--chair-background", action="store_true")
    args = parser.parse_args()
    run(args.run, args.out, args.binary, args.chair_background)
