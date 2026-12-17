"""Run each V6 stage on the ten preselected failure cases outside the ranking."""

import argparse
import filecmp
import subprocess
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from .common import read, save
from .runner import fingerprint
from .sphere_bench import write_table
from .volume_compare import rows
from .volume_score import score_case

# Frame indices include the initial 12 background frames.
WINDOWS = (
    ("original", "kick", 45, 49),
    ("placed", "ride", 54, None),
    ("placed", "fixed", 54, 78),
    ("placed", "swivel", 37, 257),
    ("calibrated", "38_03", 12, 41),
    ("original", "104_10", 62, 70),
    ("stress", "long_87_05", 72, 251),
    ("stress", "spin_texture", 12, None),
    ("stress", "hidden_300", 12, None),
    ("placed", "19_12", 21, None),
)
STAGES = (*(f"v6_{i}" for i in range(1, 7)), "v6_no_camera_recovery")


def summarize(case, mode, samples):
    suite, name, first, last = case
    totals = {}
    for sample in samples:
        frame = int(sample["frame"])
        if frame < first or (last is not None and frame > last):
            continue
        key = sample["group"], sample["role"]
        c = totals.setdefault(key, Counter())
        c["samples"] += 1
        c["last"] = frame
        c[sample["outcome"]] += 1
        c["incorrect_updates"] += (
            sample["outcome"] == "wrong" and str(sample["template_updated"]) == "True"
        )
        c["returns"] += str(sample["recovered"]) == "True"
    return [
        dict(
            suite=suite,
            name=name,
            tracker=mode,
            group=group,
            role=role,
            first=first,
            within10_pct=100 * c["hit"] / c["samples"],
            **{
                k: c[k]
                for k in (
                    "last",
                    "samples",
                    "hit",
                    "wrong",
                    "lost",
                    "predicted",
                    "unbound",
                    "incorrect_updates",
                    "returns",
                )
            },
        )
        for (group, role), c in totals.items()
    ]


def replay(task):
    case, mode, directory, binary = task
    suite, name, _, _ = case
    prior = read(directory / "v6/manifest.json")
    if prior["binary"] != fingerprint(binary):
        raise ValueError("Ablation binary differs from comparison")
    source = Path(prior["source"])
    record = read(source / "manifest.json")["inputs"][name]
    hashes = prior["trials"][name].copy()
    cfg = read(directory / hashes["config"])
    cfg.update(measurement_order=0, timing_only=False)
    cfg["volume_markers"].update(
        mode=mode if mode in STAGES[:-1] else "v6", camera_recovery=mode != "v6_no_camera_recovery"
    )
    with TemporaryDirectory(dir=directory) as tmp:
        folder = Path(tmp)
        trial = folder / mode / name
        trial.mkdir(parents=True)
        hashes["config"] = "config.json"
        save(folder / "config.json", cfg)
        log = trial / "predictions.jsonl"
        voxel = folder / "voxels.jsonl"
        subprocess.run(
            [binary, source / name / "input", folder / "config.json", "persistent", log, voxel],
            check=True,
        )
        if not filecmp.cmp(voxel, source / name / "voxels.jsonl", shallow=False):
            raise ValueError(f"{name} reconstruction changed")
        hashes["predictions"] = fingerprint(log)
        _, samples = score_case((trial.parent, source, record, hashes, 0))
        return summarize(case, mode, samples)


def compare(root, binary, jobs):
    tasks = []
    output = []
    controls = {}
    for case in WINDOWS:
        suite, name, _, _ = case
        directory = root / ("surface" if suite == "placed" else "results") / suite
        for mode in ("v5_6", "v6"):
            data = (r for r in rows(directory / mode / "samples.csv") if r["name"] == name)
            records = summarize(case, mode, data)
            if not records:
                raise ValueError(f"Missing control for {case}")
            output.extend(records)
            if mode == "v6":
                controls[name] = {r["role"]: r for r in records}
        tasks.extend((case, m, directory, binary) for m in STAGES)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for records in pool.map(replay, tasks):
            for r in records:
                baseline = controls[r["name"]][r["role"]]
                if r["samples"] != baseline["samples"] or (
                    r["tracker"] == "v6_6" and (r | dict(tracker="v6")) != baseline
                ):
                    raise ValueError(f"Unmatched regression replay {r}")
            print(records[0]["name"], records[0]["tracker"], flush=True)
            output.extend(records)
    write_table(root / "regressions.csv", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--binary", type=Path, default=Path("build/release/replay"))
    parser.add_argument("--jobs", type=int, default=3)
    compare(**vars(parser.parse_args()))
