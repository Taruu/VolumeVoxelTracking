"""Score marker identity against fixed material points and lower-body references offline."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2 as cv
import numpy as np
from scipy.spatial import cKDTree

from . import cmu_suite, mocap
from .common import read, save
from .evaluation import predictions
from .mocap_bench import precision, timing
from .runner import fingerprint
from .sphere_bench import LOWER, percentile, reference, write_table
from .sphere_cases import CACHE
from .volume_bench import PATCHES
from .voxel_body import exact_frames
from .voxel_metrics import Geometry, SURFACE, percent, reference as surface
from .voxel_scenes import FPS, INTERACTIONS, SOLIDS, START, plan

STAGES = (
    "cpu",
    "engine_cpu",
    "algorithm",
    "marker",
    "stereo",
    "voxel",
    "association",
    "decode",
    "total",
)


def bind(markers, geom, points, parts):
    """Freeze each initial patch in one primitive's local frame. Never snap it again."""
    tree = cKDTree(points)
    anchors = []
    for marker in markers:
        p = np.asarray(marker["position"])
        distance, idx = tree.query(p, distance_upper_bound=SURFACE)
        if marker["state"] != "discovered" or not np.isfinite(distance):
            anchors.append(None)
            continue
        part = int(parts[idx])
        anchors.append((part, (p - geom.centers[part]) @ geom.rotations[part]))
    return anchors


def follow(anchor, geom):
    if anchor is None:
        return None
    part, offset = anchor
    return geom.centers[part] + geom.rotations[part] @ offset


def sample(marker, target, previous):
    measured = marker["state"] in ("discovered", "tracking")
    position = np.array(marker["position"])
    if not np.isfinite(position).all():
        raise ValueError("Nonfinite volume marker")
    delta = position - target if measured and target is not None else None
    step = (
        None if previous is None or delta is None else float(100 * np.linalg.norm(delta - previous))
    )
    error = None if delta is None else float(100 * np.linalg.norm(delta))
    return dict(
        state=marker["state"],
        support=marker["voxel_count"],
        error_cm=error,
        step_error_cm=step,
        bound=target is not None,
        measured=measured,
        hit=error is not None and error <= 10,
    ), delta


def score_case(task):
    root, source, record, hashes, start = task
    name = record["name"]
    data = CACHE / record["dataset"]
    work = root / name
    sim = record["simulation"]
    cv.setNumThreads(1)
    if read(data / "truth/settings.json") != sim:
        raise ValueError(f"{name}: mismatched private geometry")
    if name in INTERACTIONS:
        mocap.CLIPS.update(cmu_suite.INDEX)
        truth = exact_frames(name, record)
    else:
        truth = read(data / "truth/frames.json")
    cameras = read(data / "truth/cameras.json")
    for path, key in [
        (work / "predictions.jsonl", "predictions"),
        (source / name / "frames.json", "frames"),
        (source / name / "display.npz", "display"),
    ]:
        if fingerprint(path) != hashes[key]:
            raise ValueError(f"Changed replay input {path}")
    pred = predictions(work / "predictions.jsonl")
    volume = read(source / name / "frames.json")
    roles = PATCHES if name in SOLIDS else PATCHES + LOWER
    if len(pred) != len(truth) or len(pred) != len(volume) + START:
        raise ValueError(f"{name}: incomplete replay")
    frames, samples, overlay = [], [], []
    previous = [None] * len(roles)
    with np.load(source / name / "display.npz") as archive:
        for i, (r, f, v) in enumerate(zip(pred[START:], truth[START:], volume, strict=True), START):
            markers = r["volume_markers"]
            if (
                not i == r["frame"] == f["frame"] == v["frame"]
                or v["name"] != name
                or abs(r["t"] - f["t"]) > 1.0e-6
                or abs(r["t"] - i / FPS) > 1.0e-6
                or [p["id"] for p in markers] != list(range(1, len(roles) + 1))
            ):
                raise ValueError(f"{name}: misaligned frame {i}")
            geom = Geometry.from_objects(f["objects"], sim)
            if i == START:
                anchors = bind(markers[: len(PATCHES)], geom, *surface(data, cameras, i, geom))
            targets = [follow(a, geom) for a in anchors]
            if name not in SOLIDS:
                targets.extend(reference(f, LOWER))
            fresh = set(archive[str(i)][:, 0])
            if len(fresh) != v["fresh"]:
                raise ValueError(f"{name}: changed cloud at {i}")
            common = dict(name=name, frame=i, movie_s=round((start + i - START) / FPS, 3))
            details = []
            for j, (role, marker, target) in enumerate(zip(roles, markers, targets, strict=True)):
                ids = marker["support_ids"]
                if (
                    len(ids) != marker["voxel_count"]
                    or len(set(ids)) != len(ids)
                    or not set(ids) <= fresh
                ):
                    raise ValueError(f"{name}: inconsistent marker support at {i}")
                stats, previous[j] = sample(marker, target, previous[j])
                group = "patch" if role in PATCHES else "body"
                entry = common | dict(group=group, role=role, **stats)
                if group != "patch" or i != START:
                    samples.append(entry)
                details.append(stats)
            row = common | {k + "_ms": r[k + "_ms"] for k in STAGES}
            row.update(
                t=r["t"],
                pair_workers=r["pair_workers"],
                rss_mb=r["rss_mb"],
                fresh=v["fresh"],
                covered=v["covered"],
                visible=v["visible"],
                retained=v["retained"],
                prior=v["prior"],
                moving=v["moving"],
                moving_correct=v["moving_correct"],
                switches=v["switches"],
                coverage_pct=v["coverage_pct"],
                retention_pct=v["retention_pct"],
                moving_pct=v["moving_pct"],
                patch_hits=None if i == START else sum(d["hit"] for d in details[:5]),
                body_hits=None if name in SOLIDS else sum(d["hit"] for d in details[5:]),
            )
            frames.append(row)
            overlay.append(
                dict(
                    frame=i,
                    targets=[p.tolist() if p is not None else None for p in targets],
                    errors=[d["error_cm"] for d in details],
                    **{
                        k: row[k]
                        for k in (
                            "coverage_pct",
                            "retention_pct",
                            "moving_pct",
                            "patch_hits",
                            "body_hits",
                            "fresh",
                        )
                    },
                )
            )
    save(work / "display.json", overlay)
    return frames, samples


def quality(samples):
    if not samples:
        return {}
    # Unbound auto markers count as misses, including when the engine reports support.
    result = precision(samples)
    measured = sum(s["measured"] for s in samples)
    return result | dict(
        hits=sum(s["hit"] for s in samples),
        unbound=sum(not s["bound"] for s in samples),
        measured_pct=percent(measured, len(samples)),
        false_support=sum(s["measured"] and not s["hit"] for s in samples),
    )


def summary(frames, samples):
    out = timing(frames)
    out.update(
        marker_p95_ms=percentile([f["marker_ms"] for f in frames], 95),
        peak_mib=max(f["rss_mb"] for f in frames),
        switches=sum(f["switches"] for f in frames),
    )
    for k, num, den in (
        ("coverage", "covered", "visible"),
        ("retention", "retained", "prior"),
        ("moving", "moving_correct", "moving"),
    ):
        out[k + "_pct"] = percent(sum(r[num] for r in frames), sum(r[den] for r in frames))
    for mode in ("patch", "body"):
        subset = [s for s in samples if s["group"] == mode]
        if subset:
            data = quality(subset)
            data["all_five_pct"] = percent(
                sum(f[mode + "_hits"] == 5 for f in frames), len(subset) // 5
            )
            out.update({mode + "_" + k: v for k, v in data.items()})
    return out


def evaluate(root, jobs):
    manifest = read(root / "manifest.json")
    source = Path(manifest["source"])
    if (
        not manifest.get("replayed")
        or fingerprint(source / "manifest.json") != manifest["source_hash"]
    ):
        raise ValueError("Missing or incompatible voxel run")
    original = read(source / "manifest.json")
    manifest["complete"] = False
    save(root / "manifest.json", manifest)
    tasks, chapters = [], []
    cursor = 0
    for name in plan():
        record = original["inputs"][name]
        tasks.append((root, source, record, manifest["trials"][name], cursor))
        chapters.append(dict(start_s=round(cursor / FPS, 3), trial=name, name=record["title"]))
        cursor += read(source / name / "input/rig.json")["frames"] - START
    cases, frames, samples, groups = [], [], [], []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for task, (rows, points) in zip(tasks, pool.map(score_case, tasks), strict=True):
            record = task[2]
            manifest["trials"][record["name"]]["overlay"] = fingerprint(
                root / record["name"] / "display.json"
            )
            cases.append(
                dict(
                    name=record["name"],
                    family=record["family"],
                    model_pass=record.get("kinematics", {}).get("passed"),
                    **summary(rows, points),
                )
            )
            frames.extend(rows)
            samples.extend(points)
            print("Scored", record["name"], flush=True)
    for label in ("all", "solid", "chair", "prop", "cmu", "cmu_pass", "cmu_warning"):
        names = {
            c["name"]
            for c in cases
            if label in ("all", c["family"])
            or (label == "cmu_pass" and c["model_pass"] is True)
            or (label == "cmu_warning" and c["model_pass"] is False)
        }
        rows = [f for f in frames if f["name"] in names]
        subset = [s for s in samples if s["name"] in names]
        groups.append(dict(group=label, trials=len(names), **summary(rows, subset)))
    roles = [
        dict(
            role=role,
            **quality([s for s in samples if s["role"] == role and s["name"] in cmu_suite.INDEX]),
        )
        for role in PATCHES + LOWER
    ]
    for key, rows in [
        ("cases", cases),
        ("frames", frames),
        ("samples", samples),
        ("groups", groups),
        ("roles", roles),
        ("chapters", chapters),
    ]:
        write_table(root / f"{key}.csv", rows)
    save(
        root / "manifest.json",
        manifest
        | dict(complete=True, groups=groups, cases=cases, chapters=chapters, frames=cursor),
    )
