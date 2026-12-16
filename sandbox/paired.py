"""Matched grayscale and color replays of the very same color camera files."""

import argparse
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .common import DEFAULT, ROOT, read, save
from .runner import cache_key, dataset, fingerprint
from .sphere_bench import EXTENDED, LOWER, ROLES, analyze, calibration, write_table
from .sphere_cases import CACHE, SETTINGS, cases, simulation
from .sphere_compute import device

BINARY = ROOT / "build/release/replay"
VIDEO = {
    "dance": "corners-90",
    "stool": "side-90",
    "jumps": "opposite-180",
    "supine": "corners-90",
    "blanket": "corners-90",
    "sport": "opposite-180",
    "wall": "side-90",
    "bed": "corners-90",
    "floor": "side-90",
    "turn": "near-45",
    "exit": "side-90",
}


def replay(job):
    index, root, layout, motion, fps, engine, refresh, focused, binary = job
    sim = simulation(layout, motion, fps)
    data = dataset(CACHE, sim)
    rig = read(data / "input/rig.json")
    if len(rig["cameras"]) != 4 or rig["fps"] != fps:
        raise ValueError("Invalid input")
    results = []
    per_role = []
    modes = ["gray", "color"]
    if index % 2:
        modes.reverse()
    if layout == "corners-90":
        modes.append("lower")
    if focused:
        modes = ["lower"]
    for mode in modes:
        lower = mode == "lower"
        path = root / mode / layout / motion
        path.mkdir(parents=True, exist_ok=True)
        setup = (
            DEFAULT["tracking"]
            | SETTINGS["tracking"]
            | dict(use_color=mode != "gray", spheres=calibration(motion, lower))
        )
        if lower and not focused:
            setup["spheres"].pop("exclude_direction", None)
        record = dict(
            engine=engine, dataset=cache_key(sim), simulation=sim, config=setup
        )
        key = path / "case.json"
        pred = path / "predictions.jsonl"
        cloud = path / "voxels.jsonl"
        export = (mode == "color" and layout == VIDEO[motion]) or (
            not lower and motion == "sport"
        )
        if (
            refresh
            or not key.exists()
            or read(key) != record
            or not pred.exists()
            or (export and not cloud.exists())
        ):
            save(path / "tracking.json", setup)
            tmp = path / "predictions.partial"
            args = [binary, data / "input", path / "tracking.json", "persistent", tmp]
            if export:
                args.append(cloud.with_suffix(".partial"))
            subprocess.run(args, check=True)
            tmp.replace(pred)
            if export:
                cloud.with_suffix(".partial").replace(cloud)
            save(key, record)
        for roles in [LOWER] if lower else [ROLES, EXTENDED]:
            summary, parts = analyze(
                data,
                path,
                layout,
                motion,
                fps,
                roles,
                "evaluation.json" if roles != EXTENDED else "extended.json",
            )
            meta = dict(mode=mode, fps=fps, role_count=len(roles))
            results.append(meta | summary)
            per_role.extend(meta | r for r in parts)
        print(
            f"{mode} {layout} {motion}  {results[-1]['within10_pct']:.1f}%  P95 {summary['core_p95_ms']:.1f} max {summary['core_max_ms']:.1f}",
            flush=True,
        )
    return results, per_role


def run(root, fps, workers=1, refresh=False, focused=False, binary=BINARY):
    root.mkdir(exist_ok=True, parents=True)
    CACHE.mkdir(exist_ok=True, parents=True)
    engine = fingerprint(binary)
    manifest = dict(
        engine=engine, cpu=device(), fps=fps, workers=workers, complete=False
    )
    save(root / "manifest.json", manifest)
    rows = []
    roles = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for a, b in pool.map(
            replay,
            [
                (i, root, layout, motion, fps, engine, refresh, focused, binary)
                for i, (layout, motion) in enumerate(cases())
                if not focused or layout == "corners-90"
            ],
        ):
            rows += a
            roles += b
            write_table(root / "performance.csv", rows)
    if fingerprint(binary) != engine:
        raise ValueError("Engine changed during benchmark")
    write_table(root / "roles.csv", roles)
    save(root / "manifest.json", manifest | dict(complete=True, results=rows))
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fps", type=int, choices=[18, 30], default=30)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--refresh", action="store_true")
    p.add_argument("--strict-core", action="store_true")
    p.add_argument("--binary", type=Path, default=BINARY)
    p.add_argument("--focus-only", action="store_true")
    args = p.parse_args()
    name = "focused" if args.focus_only else "paired"
    rows = run(
        ROOT / f"runs/{name}-{args.fps}",
        args.fps,
        args.workers,
        args.refresh,
        args.focus_only,
        args.binary,
    )
    if args.strict_core and not all(r["core_pass"] for r in rows):
        raise SystemExit(2)
