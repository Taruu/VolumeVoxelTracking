"""Isolated association and peer-policy experiments on the original camera inputs."""

import argparse
import json
from collections import Counter
from pathlib import Path
import subprocess

from .common import read, save
from .sphere_bench import write_table
from .volume_placement import initial_selections
from .volume_score import evaluate
from .volume_compare import rows
from .volume_matrix import replay, POLICIES
from .volume_v6_report import peer_effects
from .volume_inputs import FPS
from .voxel_score import score_case, summarize


def association(source, root, binary):
    root.mkdir(exist_ok=True, parents=True)
    original = read(source / "manifest.json")
    config = original["tracking"] | dict(local_association=True)
    save(root / "association.json", config)
    records = []
    for name in (
        "slide",
        "tumble",
        "drum",
        "cross",
        "kick",
        "ride",
        "fixed",
        "swivel",
        "push",
        "104_10",
        "87_05",
    ):
        work = root / name
        work.mkdir(exist_ok=True)
        public = work / "input"
        if not public.exists():
            public.symlink_to((source / name / "input").resolve(), target_is_directory=True)
        log = work / "predictions.jsonl"
        subprocess.run(
            [binary, public, root / "association.json", "persistent", log, work / "voxels.jsonl"],
            check=True,
        )
        frames, entities = score_case((root, original["inputs"][name], config["voxel"], 0))
        counts = Counter()
        with log.open() as stream:
            for line in stream:
                counts.update(json.loads(line)["association"])
        for method, samples in (
            ("original", read(source / name / "frames.json")),
            ("mutual", frames),
        ):
            records.append(
                dict(
                    name=name,
                    method=method,
                    **summarize(samples),
                    **(counts if method == "mutual" else {}),
                )
            )
        print("Association", name, flush=True)
    write_table(root / "comparison.csv", records)


def policies(source, root, binary, jobs):
    directory = root / "placed"
    if not (directory / "timing-0.csv").exists():
        replay(
            source,
            directory,
            binary,
            "original",
            "policies",
            placements=initial_selections(source, root),
        )
    comparisons = []
    events = []
    for mode in POLICIES:
        work = directory / mode
        m = read(work / "manifest.json")
        if not m.get("complete"):
            evaluate(work, jobs)
            m = read(work / "manifest.json")
        comparisons.extend(dict(tracker=mode, **g) for g in m["groups"])
        if mode != "v6_independent":
            offsets = {c["trial"]: round(c["start_s"] * FPS) for c in m["chapters"]}
            events.extend(
                peer_effects(
                    rows(work / "samples.csv"),
                    rows(directory / "v6_independent/samples.csv"),
                    "placed",
                    mode,
                    offsets,
                )
            )
    write_table(root / "policies.csv", comparisons)
    write_table(root / "effects.csv", events)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--source", type=Path, default=Path("runs/voxel-v1"))
    parser.add_argument("--binary", type=Path, default=Path("build/release/replay"))
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--only", choices=("association", "policies", "both"), default="both")
    args = parser.parse_args()
    if args.only != "policies":
        association(args.source, args.root / "association", args.binary)
    if args.only != "association":
        policies(args.source, args.root / "peers", args.binary, args.jobs)
