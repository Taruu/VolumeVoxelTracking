"""Matched volume trials with shared reconstruction and rotating measurement order."""

import argparse
import filecmp
import json
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from .common import ROOT, read, save, digest
from .runner import fingerprint
from .sphere_compute import device
from .sphere_bench import write_table
from .volume_bench import settings
from .volume_inputs import names, START, STAND

MODES = ("v1", "v2", "v3")
GUARDED = ("v1", "v2", "v4")
MEMORY = ("v1", "v4", "v5")
COOPERATIVE = ("v1", "v5", "v5_6")
MATERIAL = ("v1", "v5_6", "v6")
PRECISION = ("v1", "v6", "v7")
CONTINUITY = ("v1", "v7", "v8")
TRANSPORT = ("v1", "v8", "v9")
POLICIES = ("v6_independent", "v6", "v6_output", "v6_persistent")
LINK_TEST = COOPERATIVE + ("v5_local",)
STAGES = MEMORY + ("v5_1", "v5_2", "v5_3", "v5_4")
SUITES = ("original", "calibrated", "stress")


def compared_modes(root):
    if any((root / s / "v9/manifest.json").is_file() for s in ("original", "placed", "diagnostic")):
        return TRANSPORT
    if any((root / s / "v8/manifest.json").is_file() for s in ("original", "placed", "diagnostic")):
        return CONTINUITY
    if any((root / s / "v7/manifest.json").is_file() for s in ("original", "placed", "diagnostic")):
        return PRECISION
    if any((root / s / "v6/manifest.json").is_file() for s in ("original", "placed", "diagnostic")):
        return MATERIAL
    if any((root / s / "v5_6/manifest.json").is_file() for s in ("original", "placed")):
        return COOPERATIVE
    if any((root / s / "v5/manifest.json").is_file() for s in ("original", "placed")):
        return MEMORY
    return (
        GUARDED
        if any((root / s / "v4/manifest.json").is_file() for s in ("original", "placed"))
        else MODES
    )


def config(original, record, mode):
    config = settings(original["tracking"], record["family"] != "solid")
    config["volume_markers"].update(
        mode=mode,
        start_frame=START,
        standing_frames=STAND if record.get("action", START) > START else 0,
    )
    return config


def describe(source, binary, suite, mode):
    original = read(source / "manifest.json")
    if (
        not original["complete"]
        or set(original["inputs"]) != set(names(suite))
        or original.get("suite", "original") != suite
        or original["mode"] != "persistent"
        or "spheres" in original["tracking"]
    ):
        raise ValueError(f"Require completed {suite} voxel benchmark")
    return original, dict(
        binary=fingerprint(binary),
        cpu=device(),
        cpus=sorted(os.sched_getaffinity(0)),
        suite=suite,
        tracker=mode,
        source=str(source.resolve()),
        source_hash=fingerprint(source / "manifest.json"),
        trials={},
        complete=False,
    )


def replay(source, root, binary, suite, mode, repeat=0, recovery=True, placements=None):
    original, info = describe(source, binary, suite, mode)
    if placements is not None:
        if suite != "original" or set(placements) != set(names("calibrated")):
            raise ValueError("Placement requires all 101 original human recordings")
        info["suite"] = "placed"
    info["recovery"] = recovery
    comparisons = {
        "all": MODES,
        "compare": GUARDED,
        "memory": MEMORY,
        "stages": STAGES,
        "cooperative": COOPERATIVE,
        "links": LINK_TEST,
        "material": MATERIAL,
        "precision": PRECISION,
        "continuity": CONTINUITY,
        "transport": TRANSPORT,
        "policies": POLICIES,
    }
    shared = mode in comparisons
    modes = comparisons.get(mode, (mode,))
    ablation = mode == "compare" and suite == "calibrated" and repeat == 0
    if ablation:
        modes += ("v4_raw",)
    dirs = {k: root / k if shared else root for k in modes}
    report = root / f"timing-{repeat}.csv"
    root.mkdir(exist_ok=True, parents=True)
    records = {k: info | dict(tracker=k, trials={}, shared=shared) for k in modes}
    for k, out in dirs.items():
        out.mkdir(exist_ok=True)
        if k == "v4_raw":
            records[k].update(tracker="v4", recovery=False)
        if repeat:
            before = read(out / "manifest.json")
            for key in ["binary", "cpus", "source_hash", "tracker", "shared"]:
                if before[key] != records[k][key]:
                    raise ValueError(f"Different {key} for timing repeat")
        elif (out / "manifest.json").exists():
            raise ValueError(f"Choose fresh output {out}")
    checkpoints = root / ".checkpoints"
    checkpoints.mkdir(exist_ok=True)
    times = []
    with TemporaryDirectory(dir=root) as tmp:
        tmp = Path(tmp)
        for idx, name in enumerate(names(suite) if placements is None else placements, 1):
            work = source / name
            public = work / "input"
            record = original["inputs"][name]
            if {p.name: fingerprint(p) for p in public.iterdir()} != record["sha256_inputs"]:
                raise ValueError(f"{name} changed input")
            cfg = config(original, record, mode) | dict(
                measurement_order=repeat, timing_only=bool(repeat)
            )
            cfg["volume_markers"]["recovery"] = recovery
            if ablation:
                cfg["volume_markers"]["ablation"] = True
            key = f"{record['family']}-{cfg['volume_markers']['standing_frames']}-{repeat}.json"
            if placements is not None:
                cfg["volume_markers"] = placements[name] | dict(mode=mode, recovery=recovery)
                key = f"{name}-initial-{repeat}.json" if repeat else f"{name}-initial.json"
            if record.get("perturbation"):
                cfg["voxel_perturbation"] = record["perturbation"]
                key = f"{name}-{repeat}.json"
            save(root / key, cfg)
            identity = digest([info, cfg, name, repeat])
            checkpoint = checkpoints / f"{identity}.json"
            if checkpoint.exists():
                saved = read(checkpoint)
                for k, trial in saved["trials"].items():
                    if fingerprint(dirs[k] / name / "predictions.jsonl") != trial["predictions"]:
                        raise ValueError(f"{name} changed checkpoint")
                    records[k]["trials"][name] = trial
                times.extend(saved["times"])
                continue
            offset = len(times)
            log = tmp / "predictions.jsonl"
            cmd = [binary, public, root / key, "persistent", log]
            if not repeat:
                cmd.append(tmp / "voxels.jsonl")
            subprocess.run(cmd, check=True)
            if not repeat and not filecmp.cmp(
                tmp / "voxels.jsonl", work / "voxels.jsonl", shallow=False
            ):
                raise ValueError(f"{name}: voxel export changed")
            rows = [json.loads(line) for line in log.open()]
            if len(rows) != read(public / "rig.json")["frames"]:
                raise ValueError("Missing frames")
            for k, out in dirs.items():
                frames = []
                for raw in rows:
                    if shared:
                        row = {key: v for key, v in raw.items() if key != "variants"} | raw[
                            "variants"
                        ][k]
                    else:
                        row = raw
                    frames.append(row)
                    if row["frame"] >= START and k != "v4_raw":
                        times.append(
                            dict(
                                name=name,
                                tracker=k,
                                repeat=repeat,
                                frame=row["frame"],
                                **{
                                    field: row[field]
                                    for field in (
                                        "marker_ms",
                                        "algorithm_ms",
                                        "total_ms",
                                        "cpu_ms",
                                        "engine_cpu_ms",
                                        "rss_mb",
                                    )
                                },
                            )
                        )
                if not repeat:
                    trial = out / name
                    trial.mkdir(exist_ok=True)
                    path = trial / "predictions.jsonl"
                    with path.open("w") as stream:
                        for f in frames:
                            stream.write(json.dumps(f, separators=(",", ":")) + "\n")
                    records[k]["trials"][name] = dict(
                        predictions=fingerprint(path),
                        placed=placements is not None,
                        config=key,
                        display=fingerprint(work / "display.npz"),
                        frames=fingerprint(work / "frames.json"),
                    )
            partial = checkpoint.with_suffix(".partial")
            snapshot = {} if repeat else {k: rec["trials"][name] for k, rec in records.items()}
            save(partial, dict(times=times[offset:], trials=snapshot))
            partial.replace(checkpoint)
            print(suite, repeat, idx, name, flush=True)
    if fingerprint(binary) != info["binary"]:
        raise ValueError("Build changed")
    if not repeat:
        for k, out in dirs.items():
            save(out / "manifest.json", records[k] | dict(replayed=True))
    partial = report.with_suffix(".partial")
    write_table(partial, times)
    partial.replace(report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--candidate", choices=("v3", "v4", "v5", "v5_6", "v6", "v7", "v8", "v9"), default="v3"
    )
    parser.add_argument("--passes", type=int, choices=(1, 3), default=3)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--original", type=Path, default=ROOT / "runs/voxel-v1")
    parser.add_argument("--calibrated", type=Path, required=True)
    parser.add_argument("--stress", type=Path, required=True)
    parser.add_argument("--binary", type=Path, default=ROOT / "build/release/replay")
    args = parser.parse_args()
    for repeat in range(args.passes):
        for suite in SUITES:
            root = args.out / suite
            if (root / f"timing-{repeat}.csv").exists():
                # Never silently reuse an earlier matrix with a different
                # candidate, processor allocation, executable or input catalog.
                expected = describe(getattr(args, suite), args.binary, suite, args.candidate)[1]
                prior = read(root / args.candidate / "manifest.json")
                if not prior.get("shared") or any(
                    prior[k] != expected[k] for k in ("source_hash", "binary", "cpus", "tracker")
                ):
                    raise ValueError(f"{suite}: incompatible cached comparison")
                continue
            mode = {
                "v3": "all",
                "v4": "compare",
                "v5": "memory",
                "v5_6": "cooperative",
                "v6": "material",
                "v7": "precision",
                "v8": "continuity",
                "v9": "transport",
            }[args.candidate]
            replay(getattr(args, suite), root, args.binary, suite, mode, repeat)


if __name__ == "__main__":
    main()
