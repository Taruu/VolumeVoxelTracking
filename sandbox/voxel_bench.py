"""One persistent voxel benchmark. Rendering, timed replay, scoring and movie are separate."""

import argparse
import os
import shutil
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from . import cmu_suite, mocap
from .common import DEFAULT, ROOT, save
from .mocap_bench import validate_rig
from .runner import fingerprint
from .sphere_cases import CACHE, SETTINGS
from .sphere_compute import device
from .voxel_scenes import plan, prepare


def tracking_settings():
    return DEFAULT["tracking"] | SETTINGS["tracking"] | {"workers": 2, "parallel_decode": True}


def replay(root, binary, jobs):
    root.mkdir(parents=True, exist_ok=False)
    CACHE.mkdir(parents=True, exist_ok=True)
    mocap.CLIPS.update(cmu_suite.INDEX)
    mocap.fetch()
    names = plan()
    tracking = tracking_settings()
    save(root / "tracking.json", tracking)
    manifest = {
        "binary": fingerprint(binary),
        "cpu": device(),
        "cpus": sorted(os.sched_getaffinity(0)),
        "mode": "persistent",
        "tracking": tracking,
        "inputs": {},
        "complete": False,
    }
    save(root / "manifest.json", manifest)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for i, record in enumerate(pool.map(prepare, names), 1):
            name = record["name"]
            data = CACHE / record["dataset"]
            validate_rig(data, record["simulation"])
            # Preserve the exact public camera files even if the simulator cache is evicted.
            public = root / name / "input"
            shutil.copytree(data / "input", public)
            record["sha256_inputs"] = {p.name: fingerprint(p) for p in public.iterdir()}
            manifest["inputs"][name] = record
            print(f"Inputs {i}/{len(names)} {name}", flush=True)
    save(root / "manifest.json", manifest)
    for i, name in enumerate(names, 1):
        work = root / name
        subprocess.run(
            [
                binary,
                work / "input",
                root / "tracking.json",
                "persistent",
                work / "predictions.jsonl",
                work / "voxels.jsonl",
            ],
            check=True,
        )
        print(f"Replay {i}/{len(names)} {name}", flush=True)
    if manifest["binary"] != fingerprint(binary):
        raise ValueError("Replay binary changed during benchmark")
    manifest["replayed"] = True
    save(root / "manifest.json", manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--binary", type=Path, default=ROOT / "build/release/replay")
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--stage", choices=("all", "replay", "score", "video"), default="all")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("Use at least one worker")
    if args.stage in ("replay", "all"):
        replay(args.out, args.binary, args.jobs)
    if args.stage in ("score", "all"):
        from .voxel_score import evaluate

        evaluate(args.out, args.jobs)
    if args.stage in ("video", "all"):
        from .voxel_video import movie

        movie(args.out, args.jobs)


if __name__ == "__main__":
    main()
