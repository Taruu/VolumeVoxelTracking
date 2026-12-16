"""Resumable runner. A job is complete only after metrics and predictions are committed."""

import csv
import hashlib
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2 as cv
import numpy as np

from .common import ROOT, digest, read, save
from .evaluation import goals, predictions, score
from .renderer import generate
from .suites import expand
from .surface import coverage


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cache_key(sim):
    return digest(
        [
            sim,
            cv.__version__,
            np.__version__,
            *[
                fingerprint(ROOT / "sandbox" / name)
                for name in (
                    "renderer.py",
                    "scene.py",
                    "human.py",
                    "challenges.py",
                    "mocap.py",
                    "materials.py",
                    *(("room_motion.py",) if "props" in sim else ()),
                )
            ],
        ]
    )


def size(folder):
    return sum(p.stat().st_size for p in folder.rglob("*") if p.is_file())


def trim(cache, limit):
    entries = [
        p
        for p in cache.iterdir()
        if len(p.name) == 16
        and all(ch in "0123456789abcdef" for ch in p.name)
        and (p / ".vvt-cache").exists()
        and not p.is_symlink()
        and (p / ".complete").is_file()
    ]
    entries.sort(key=lambda p: p.stat().st_mtime)
    total = sum(int((p / ".complete").read_text()) for p in entries)
    for p in entries:
        if total <= limit:
            break
        total -= int((p / ".complete").read_text())
        shutil.rmtree(p)


def dataset(cache, sim):
    dest = cache / cache_key(sim)
    if not (dest / ".complete").exists():
        stage = cache / (dest.name + ".partial")
        if stage.exists():
            if not (stage / ".vvt-cache").is_file():
                raise ValueError("Unrecognized partial dataset")
            shutil.rmtree(stage)
        stage.mkdir()
        (stage / ".vvt-cache").touch()
        generate(stage, sim)
        (stage / ".complete").write_text(str(size(stage)))
        stage.rename(dest)
    os.utime(dest, None)
    return dest


def table(folder, rows):
    save(folder / "results.json", rows)
    with (folder / "results.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def run(args):
    from .report import graphs, video

    if args.cache_gb < 0:
        raise ValueError("Negative cache budget")
    jobs = list(
        expand(args.suite, read(args.config) if args.config else {}, args.modes)
    )
    if args.cases:
        jobs = [j for j in jobs if j["case"] in args.cases]
    if not jobs:
        raise ValueError("No matching cases")
    if args.list:
        for j in jobs:
            print(j["case"], j["mode"], j["key"])
        return
    binary = args.binary.resolve()
    folder = args.out or ROOT / "runs" / args.suite
    cache = args.cache
    cache.mkdir(parents=True, exist_ok=True)
    identity = digest(
        [
            fingerprint(binary),
            [fingerprint(p) for p in sorted((ROOT / "sandbox").glob("*.py"))],
            jobs,
        ]
    )
    manifest = folder / "manifest.json"
    if folder.exists() and any(folder.iterdir()):
        if not (
            args.resume and manifest.exists() and read(manifest)["identity"] == identity
        ):
            raise ValueError(
                f"Existing output {folder} requires matching --resume or a new --out"
            )
    folder.mkdir(parents=True, exist_ok=True)
    cpu = next(
        (
            x.split(":")[-1].strip()
            for x in Path("/proc/cpuinfo").read_text().splitlines()
            if x.startswith("model name")
        ),
        "unknown",
    )
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True
    ).stdout.strip()
    info = dict(
        identity=identity,
        revision=revision,
        cpu=cpu,
        platform=platform.platform(),
        python=sys.version,
        opencv_python=cv.__version__,
        numpy=np.__version__,
        binary=str(binary),
        binary_hash=fingerprint(binary),
        jobs=jobs,
        complete=False,
        threads=1,
    )
    build = binary.parent / "CMakeCache.txt"
    if build.exists():
        info["build"] = [
            line
            for line in build.read_text().splitlines()
            if line.startswith(
                ("CMAKE_BUILD_TYPE:", "CMAKE_CXX_FLAGS", "CMAKE_CXX_COMPILER:")
            )
        ]
    save(manifest, info)
    rows = []
    for i, job in enumerate(jobs, 1):
        sim = job["simulation"]
        out = folder / job["key"]
        out.mkdir(exist_ok=True)
        surface = (
            sim["scene"].startswith("human_")
            and job["mode"] in ("persistent", "hybrid")
            and not (sim["distortion"] or sim["rolling_ms"])
        )
        record = out / "metrics.json"
        pred = out / "predictions.jsonl"
        print(f"{i}/{len(jobs)} {job['case']} {job['mode']}", flush=True)
        if (
            args.resume
            and (
                not surface
                or all(
                    (out / name).exists() for name in ("surface.json", "voxels.jsonl")
                )
            )
            and (not args.video or (out / "comparison.mp4").exists())
            and all(p.exists() for p in (record, pred, out / "trajectory.json"))
            and fingerprint(pred) == read(record)["prediction_hash"]
        ):
            rows.append(read(record))
            continue
        save(out / "tracking.json", job["tracking"])
        save(
            out / "reproduce.json",
            dict(
                simulation=sim,
                tracking=job["tracking"],
                cases={job["case"]: {}},
                modes=[job["mode"]],
            ),
        )
        data = dataset(cache, sim)
        tmp = out / "predictions.partial"
        command = [binary, data / "input", out / "tracking.json", job["mode"], tmp]
        cloud = out / "voxels.jsonl"
        if surface:
            command.append(cloud)
        subprocess.run(command, check=True)
        samples = predictions(tmp)
        metrics, series = score(data, samples)
        metrics.update(surface_support_pct=None, voxel_agreement_pct=None)
        if surface:
            surface_metrics, details = coverage(data, cloud)
            metrics.update(surface_metrics)
            save(out / "surface.json", details)
        tmp.replace(pred)
        row = dict(
            key=job["key"],
            case=job["case"],
            mode=job["mode"],
            camera_count=2 * sim["pairs"],
            stereo_pairs=sim["pairs"],
            width=sim["width"],
            height=sim["height"],
            fps=sim["fps"],
            seed=sim["seed"],
            dataset=data.name,
            prediction_hash=fingerprint(pred),
            **metrics,
        )
        row["failed_goals"] = " ".join(goals(row))
        save(out / "trajectory.json", series)
        if args.video or (
            args.suite == "smoke"
            and job["mode"] == "persistent"
            and job["case"] == "linear"
        ):
            video(data, samples, out / "comparison.mp4")
        save(record, row)
        rows.append(row)
        trim(cache, int(args.cache_gb * 1024**3))
    table(folder, rows)
    graphs(folder, rows)
    info.update(complete=True, finished=time.time())
    save(manifest, info)
    print(folder / "results.csv")
    print(f"Core timing failures: {sum(not r['core_pass'] for r in rows)}/{len(rows)}")
    if getattr(args, "strict_core", False) and any(not r["core_pass"] for r in rows):
        raise SystemExit(2)
    if args.strict and any(r["failed_goals"] for r in rows):
        raise SystemExit(2)


def completed(path):
    m = read(path / "manifest.json")
    rows = read(path / "results.json")
    if not m["complete"] or [j["key"] for j in m["jobs"]] != [r["key"] for r in rows]:
        raise ValueError("Incomplete benchmark")
    return {r["key"]: r for r in rows}


def compare(args):
    before, after = completed(args.before), completed(args.after)
    if before.keys() != after.keys():
        raise ValueError("Comparison requires matching cases and algorithms")
    rows = []
    for key, b in before.items():
        a = after[key]
        if b["dataset"] != a["dataset"]:
            raise ValueError("Comparison requires identical datasets")
        changes = {
            "delta_" + k: a[k] - v
            for k, v in b.items()
            if isinstance(v, (float, int)) and isinstance(a[k], (float, int))
        }
        rows.append(dict(case=b["case"], mode=b["mode"], **changes))
    fields = sorted({k for r in rows for k in r})
    writer = csv.DictWriter(sys.stdout, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
