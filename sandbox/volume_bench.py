"""Benchmark independent virtual markers on the public voxel suite inputs."""

import argparse
import filecmp
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from .common import ROOT, read, save
from .runner import fingerprint
from .sphere_bench import LOWER, calibration
from .sphere_compute import device
from .voxel_scenes import SOLIDS, plan

PATCHES = tuple(f"P{k}" for k in range(1, 6))


def settings(tracking, body):
    # Reuse only the neutral placement. No links, braces, joint constraints or hip plane.
    regions = []
    if body:
        graph = calibration("standing", lower=True)
        # The two forward stereo pairs see the front of the upper band.
        # Seed the volume 8 cm behind that observed surface.
        for _, x, y, z, radius in graph["nodes"]:
            regions.append(dict(offset=[x, y - 0.865, z - 0.18], radius=radius))
        if tuple(r[0] for r in graph["nodes"]) != LOWER:
            raise ValueError("Unexpected calibration order")
    return tracking | dict(volume_markers=dict(automatic=len(PATCHES), regions=regions))


def replay(source, root, binary):
    original = read(source / "manifest.json")
    if (
        not original["complete"]
        or set(original["inputs"]) != set(plan())
        or original["mode"] != "persistent"
        or "spheres" in original["tracking"]
    ):
        raise ValueError("A complete voxel-only benchmark is required")
    root.mkdir(parents=True, exist_ok=False)
    info = dict(
        binary=fingerprint(binary),
        cpu=device(),
        cpus=sorted(os.sched_getaffinity(0)),
        source=str(source.resolve()),
        source_hash=fingerprint(source / "manifest.json"),
        trials={},
        complete=False,
    )
    for body in (False, True):
        save(root / ("both.json" if body else "patches.json"), settings(original["tracking"], body))
    save(root / "manifest.json", info)
    with TemporaryDirectory(dir=root) as tmp:
        check = Path(tmp) / "voxels.jsonl"
        for index, name in enumerate(plan(), 1):
            work = source / name
            public = work / "input"
            record = original["inputs"][name]
            if {p.name: fingerprint(p) for p in public.iterdir()} != record["sha256_inputs"]:
                raise ValueError(f"{name}: input hash mismatch")
            config = root / ("patches.json" if name in SOLIDS else "both.json")
            trial = root / name
            trial.mkdir()
            output = trial / "predictions.jsonl"
            subprocess.run([binary, public, config, "persistent", output, check], check=True)
            if not filecmp.cmp(check, work / "voxels.jsonl", shallow=False):
                raise ValueError(f"{name}: voxel export changed, rerun voxel benchmark")
            info["trials"][name] = dict(
                predictions=fingerprint(output),
                config=config.name,
                display=fingerprint(work / "display.npz"),
                frames=fingerprint(work / "frames.json"),
            )
            print(f"Verified {index}/{len(plan())} {name}", flush=True)
    if info["binary"] != fingerprint(binary):
        raise ValueError("Build changed during replay")
    save(root / "manifest.json", info | dict(replayed=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "runs/voxel-v1")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--binary", type=Path, default=ROOT / "build/release/replay")
    parser.add_argument("--stage", choices=("all", "replay", "score", "video"), default="all")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("Use at least one worker")
    if args.stage in ("all", "replay"):
        replay(args.source, args.out, args.binary)
    if args.stage in ("all", "score"):
        from .volume_score import evaluate

        evaluate(args.out, args.jobs)
    if args.stage in ("all", "video"):
        from .volume_review import review
        from .volume_video import movie

        movie(args.out, args.jobs)
        review(args.out)


if __name__ == "__main__":
    main()
