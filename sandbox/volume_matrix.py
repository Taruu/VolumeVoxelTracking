"""Matched V1/V2/V3 trials with shared reconstruction and rotating measurement order."""

import argparse
import filecmp
import json
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from .common import ROOT, read, save
from .runner import fingerprint
from .sphere_compute import device
from .sphere_bench import write_table
from .volume_bench import settings
from .volume_inputs import names, START, STAND

MODES = ("v1", "v2", "v3")
SUITES = ("original", "calibrated", "stress")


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


def replay(source, root, binary, suite, mode, repeat=0, recovery=True):
    original, info = describe(source, binary, suite, mode)
    info["recovery"] = recovery
    modes = MODES if mode == "all" else (mode,)
    dirs = {k: root / k if mode == "all" else root for k in modes}
    report = root / f"timing-{repeat}.csv"
    root.mkdir(exist_ok=True, parents=True)
    records = {k: info | dict(tracker=k, trials={}, shared=mode == "all") for k in modes}
    for k, out in dirs.items():
        out.mkdir(exist_ok=True)
        if repeat:
            before = read(out / "manifest.json")
            for key in ["binary", "cpus", "source_hash", "tracker", "shared"]:
                if before[key] != records[k][key]:
                    raise ValueError(f"Different {key} for timing repeat")
        elif (out / "manifest.json").exists():
            raise ValueError(f"Choose fresh output {out}")
    times = []
    with TemporaryDirectory(dir=root) as tmp:
        tmp = Path(tmp)
        for idx, name in enumerate(names(suite), 1):
            work = source / name
            public = work / "input"
            record = original["inputs"][name]
            if {p.name: fingerprint(p) for p in public.iterdir()} != record["sha256_inputs"]:
                raise ValueError(f"{name} changed input")
            cfg = config(original, record, mode) | dict(
                measurement_order=repeat, timing_only=bool(repeat)
            )
            cfg["volume_markers"]["recovery"] = recovery
            key = f"{record['family']}-{cfg['volume_markers']['standing_frames']}-{repeat}.json"
            save(root / key, cfg)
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
                    if mode == "all":
                        row = {key: v for key, v in raw.items() if key != "variants"} | raw[
                            "variants"
                        ][k]
                    else:
                        row = raw
                    frames.append(row)
                    if row["frame"] >= START:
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
                        config=key,
                        display=fingerprint(work / "display.npz"),
                        frames=fingerprint(work / "frames.json"),
                    )
            print(suite, repeat, idx, name, flush=True)
    if fingerprint(binary) != info["binary"]:
        raise ValueError("Build changed")
    if not repeat:
        for k, out in dirs.items():
            save(out / "manifest.json", records[k] | dict(replayed=True))
    write_table(report, times)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--original", type=Path, default=ROOT / "runs/voxel-v1")
    parser.add_argument("--calibrated", type=Path, required=True)
    parser.add_argument("--stress", type=Path, required=True)
    parser.add_argument("--binary", type=Path, default=ROOT / "build/release/replay")
    args = parser.parse_args()
    for repeat in range(3):
        for suite in SUITES:
            root = args.out / suite
            if (root / f"timing-{repeat}.csv").exists():
                continue
            replay(getattr(args, suite), root, args.binary, suite, "all", repeat)


if __name__ == "__main__":
    main()
