"""Controlled movement test. Pick visible voxels once on the first action frame."""

import argparse
import csv
from pathlib import Path
from itertools import islice
import json
import numpy as np
from .voxel_metrics import Geometry, match, reference as surface
from .sphere_bench import write_table

from . import cmu_suite, mocap
from .common import ROOT, read
from .sphere_bench import LOWER, reference
from .sphere_cases import CACHE
from .volume_bench import settings
from .volume_inputs import START, names
from .volume_matrix import (
    replay,
    GUARDED,
    STAGES,
    MEMORY,
    LINK_TEST,
    MATERIAL,
    PRECISION,
    CONTINUITY,
    TRANSPORT,
    compared_modes,
)
from .volume_score import evaluate
from .voxel_body import exact_frames
from .voxel_scenes import INTERACTIONS


def pick(cloud, labels, center, role):
    # The knee is the boundary between two material volumes. Both faces can
    # carry the marker. Never take the opposite leg, furniture or a hidden face.
    parts = (
        {"pelvis"}
        if role == "hip"
        else {role.replace("knee", "thigh"), role.replace("knee", "shin")}
    )
    valid = [j for j, part in enumerate(cloud.parts) if part >= 0 and labels[part] in parts]
    if not valid:
        return None
    return min(valid, key=lambda j: (np.linalg.norm(cloud.xyz[j] - center), int(cloud.ids[j])))


def placement(frame, cloud):
    if frame["frame"] != START:
        raise ValueError("Place markers on the first active frame only")
    labels = [o["part"] for o in frame["objects"]]
    cfg = settings({}, True)["volume_markers"]
    regions = []
    audit = []
    for role, center, r in zip(LOWER, reference(frame, LOWER), cfg["regions"], strict=True):
        j = pick(cloud, labels, center, role)
        ident = int(cloud.ids[j]) if j is not None else None
        regions.append(dict(voxel_id=ident, radius=r["radius"]))
        audit.append(
            dict(
                role=role,
                frame=START,
                voxel_id=ident,
                part=labels[cloud.parts[j]] if j is not None else None,
                distance_cm=100 * np.linalg.norm(cloud.xyz[j] - center) if j is not None else None,
            )
        )
    # No reference coordinates, semantic labels or future motion go to replay.
    return dict(
        automatic=cfg["automatic"],
        regions=regions,
        surface_picks=True,
        start_frame=START,
        standing_frames=0,
    ), audit


def initial_selections(source, root):
    inputs = read(source / "manifest.json")["inputs"]
    mocap.CLIPS.update(cmu_suite.INDEX)
    seeds = {}
    audit = []
    for name in names("calibrated"):
        r = inputs[name]
        frames = (
            exact_frames(name, r)
            if name in INTERACTIONS
            else read(CACHE / r["dataset"] / "truth/frames.json")
        )
        with (source / name / "voxels.jsonl").open() as stream:
            snapshot = json.loads(next(islice(stream, START, None)))
        data = CACHE / r["dataset"]
        geom = Geometry.from_objects(frames[START]["objects"], r["simulation"])
        cloud = match(
            snapshot, geom, *surface(data, read(data / "truth/cameras.json"), START, geom)
        )
        seeds[name], entries = placement(frames[START], cloud)
        audit.extend(dict(name=name, **entry) for entry in entries)
    root.mkdir(exist_ok=True, parents=True)
    write_table(root / "picks.csv", audit)
    return seeds


def automatic_markers(line):
    markers = json.loads(line)["volume_markers"][:5]
    for m in markers:
        if "material" in m:
            # Measured wall time varies even for identical marker states.
            m["material"] = {k: v for k, v in m["material"].items() if not k.endswith("_ms")}
    return markers


def check(root, baseline=None):
    # The placement frame has no scoring credit, even when it has perfect support.
    with (root / "picks.csv").open(newline="") as stream:
        audit = {(p["name"], p["role"]): p for p in csv.DictReader(stream)}
    if set(audit) != {(name, role) for name in names("calibrated") for role in LOWER}:
        raise ValueError("Incomplete surface pick audit")
    placements = []
    modes = compared_modes(root)
    if (root / "placed/v5_1/manifest.json").exists():
        modes = STAGES
    if (root / "placed/v5_local/manifest.json").exists():
        modes = LINK_TEST
    for mode in modes:
        run = root / "placed" / mode
        m = read(run / "manifest.json")
        for c in m["cases"]:
            if (
                c["body_samples"] != 5 * (c["frames"] - 1)
                or c["patch_samples"] != c["body_samples"]
            ):
                raise ValueError("Unexpected placement denominator")
            name = c["name"]
            cfg = read(run.parent / m["trials"][name]["config"])["volume_markers"]
            with (run / name / "predictions.jsonl").open() as stream:
                markers = json.loads(next(islice(stream, START, None)))["volume_markers"][5:]
            if baseline and mode in (*MEMORY, *GUARDED, "v5_6", "v6", "v7", "v8", "v9"):
                # Cross-set links can change automatic trajectories after placement.
                with (
                    (run / name / "predictions.jsonl").open() as placed,
                    (baseline / "original" / mode / name / "predictions.jsonl").open() as original,
                ):
                    for i, (a, b) in enumerate(zip(placed, original, strict=True)):
                        if (
                            i >= START
                            and (mode not in ("v5_6", "v6", "v7", "v8", "v9") or i == START)
                            and automatic_markers(a) != automatic_markers(b)
                        ):
                            raise ValueError(f"{mode}/{name}: automatic patches changed at {i}")
            with np.load(Path(m["source"]) / c["name"] / "display.npz") as archive:
                points = {int(r[0]): r[1:4] for r in archive[str(START)]}
            targets = read(run / c["name"] / "display.json")[0]["targets"][5:]
            for role, region, marker, target in zip(
                LOWER, cfg["regions"], markers, targets, strict=True
            ):
                pick_id = region["voxel_id"]
                record = audit[name, role]
                ident = int(record["voxel_id"]) if record["voxel_id"] else None
                if ident != pick_id or int(record["frame"]) != START:
                    raise ValueError(f"{name}/{role}: incorrect starting voxel")
                if marker["state"] == "discovered" and pick_id not in marker["support_ids"]:
                    raise ValueError(f"{name}/{role}: selected voxel missing from initial support")
                placements.append(
                    dict(
                        tracker=mode, **record, state=marker["state"], support=marker["voxel_count"]
                    )
                )
                if (pick_id is None) != (target is None) or (
                    target is not None and not np.allclose(points[pick_id], target)
                ):
                    raise ValueError(f"{c['name']}: placement mismatch")
    write_table(root / "placements.csv", placements)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "runs/voxel-v1")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--binary", type=Path, default=ROOT / "build/release/replay")
    parser.add_argument("--stage", choices=("all", "replay", "score"), default="all")
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument(
        "--baseline", type=Path, help="Verify automatic patches against the standard matrix"
    )
    parser.add_argument(
        "--candidate", choices=("v4", "v5", "stages", "v5_6", "v6", "v7", "v8", "v9"), default="v4"
    )
    args = parser.parse_args()
    modes = {
        "v4": GUARDED,
        "v5": MEMORY,
        "stages": STAGES,
        "v5_6": LINK_TEST,
        "v6": MATERIAL,
        "v7": PRECISION,
        "v8": CONTINUITY,
        "v9": TRANSPORT,
    }[args.candidate]
    if args.stage in ("replay", "all"):
        replay(
            args.source,
            args.out / "placed",
            args.binary,
            "original",
            {
                "v4": "compare",
                "v5": "memory",
                "stages": "stages",
                "v5_6": "links",
                "v6": "material",
                "v7": "precision",
                "v8": "continuity",
                "v9": "transport",
            }[args.candidate],
            placements=initial_selections(args.source, args.out),
        )
    if args.stage in ("score", "all"):
        for mode in modes:
            evaluate(args.out / "placed" / mode, args.jobs)
        check(args.out, args.baseline)
