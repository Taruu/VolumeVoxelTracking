"""Time sequential four-camera replays and verify predictions against saved trials."""

import argparse
import os
import subprocess
from pathlib import Path

import numpy as np

from .common import ROOT, read, save
from .evaluation import predictions
from .performance import BUDGET_MS, core_limits
from .runner import fingerprint
from .sphere_bench import write_table
from .sphere_cases import CACHE
from .sphere_compute import device


def signal(row):
    return {
        k: v
        for k, v in row.items()
        if not k.endswith("_ms") and k not in ("rss_mb", "pair_workers")
    }


def stats(rows):
    result = core_limits([r["algorithm_ms"] for r in rows])
    result.update(
        frames=len(rows),
        parallel_frames=sum(r["pair_workers"] == 2 for r in rows),
        over20=sum(r["algorithm_ms"] > BUDGET_MS for r in rows),
        late=sum(r["total_ms"] > 1000 / r["fps"] for r in rows),
        cpu_cores=sum(r["cpu_ms"] for r in rows) / sum(1000 / r["fps"] for r in rows),
    )
    for k in ("filter", "stereo", "voxel", "association", "sphere", "decode", "total"):
        vals = [r[k + "_ms"] for r in rows if k + "_ms" in r]
        if vals:
            result[k + "_mean_ms"] = float(np.mean(vals))
            result[k + "_p95_ms"] = float(np.percentile(vals, 95))
    return result


def trials(args):
    if args.legacy:
        for suite in ("human", "quick-robustness"):
            path = args.legacy / suite
            for record in read(path / "results.json"):
                if suite == "quick-robustness" and record["case"] != "noise-9":
                    continue
                work = path / record["key"]
                yield (
                    suite + "/" + record["case"],
                    work,
                    record["dataset"],
                    record["mode"],
                    read(work / "tracking.json"),
                )
    else:
        source = ROOT / f"runs/paired-{args.fps}" / "color"
        for case in sorted(source.glob("*/*/case.json")):
            d = read(case)
            yield (
                str(case.parent.relative_to(source)),
                case.parent,
                d["dataset"],
                "persistent",
                d["config"],
            )


def run(args):
    output = args.out
    cases = {name: trial for name, *trial in trials(args)}
    if args.cases:
        cases = {name: cases[name] for name in args.cases}
    if not cases:
        raise ValueError("Run paired color benchmark first")
    if any(
        (output / name).resolve() == trial.resolve()
        for name, (trial, *_) in cases.items()
    ):
        raise ValueError("Output would overwrite reference predictions")
    output.mkdir(exist_ok=True, parents=True)
    version = fingerprint(args.binary)
    config = dict(
        binary=version,
        workers=args.workers,
        cpu=device(),
        cpus=sorted(os.sched_getaffinity(0)),
        fps=None if args.legacy else args.fps,
    )
    save(output / "manifest.json", dict(**config, complete=False))
    combined = []
    summary = []
    for name, (trial, dataset, algorithm, tracking) in cases.items():
        data = CACHE / dataset / "input"
        rig = read(data / "rig.json")
        fps = rig["fps"]
        if len(rig["cameras"]) != 4 or (not args.legacy and fps != args.fps):
            raise ValueError("Unexpected camera count or frame rate")
        work = output / name
        work.mkdir(parents=True, exist_ok=True)
        save(work / "tracking.json", tracking | dict(workers=args.workers))
        pred = work / "predictions.jsonl"
        subprocess.run(
            [args.binary, data, work / "tracking.json", algorithm, pred], check=True
        )
        rows = predictions(pred)
        if len(rows) != rig["frames"]:
            raise ValueError(f"{name} incomplete replay")
        for actual, ref in zip(
            rows, predictions(trial / "predictions.jsonl"), strict=True
        ):
            if signal(actual) != signal(ref):
                raise ValueError(
                    f"{name} frame {actual['frame']}: changed tracking output"
                )
        active = (
            rows[rig["background"] :]
            if args.legacy
            else [r for r in rows if r["t"] >= 0.4]
        )
        live = [
            dict(
                fps=fps,
                pair_workers=r.get("pair_workers", 1),
                **{k: v for k, v in r.items() if k.endswith("_ms")},
            )
            for r in active
        ]
        metrics = stats(live)
        summary.append(dict(case=name, dataset=dataset, fps=fps, **metrics))
        combined.extend(live)
        print(
            name,
            *(
                round(metrics[k], 2)
                for k in (
                    "core_mean_ms",
                    "core_p95_ms",
                    "core_max_ms",
                    "stereo_p95_ms",
                    "association_p95_ms",
                )
            ),
            flush=True,
        )
        write_table(output / "timings.csv", summary)
    if version != fingerprint(args.binary):
        raise ValueError("Build changed")
    result = dict(
        **config,
        complete=True,
        exact=True,
        trials=len(summary),
        trials_over20=sum(not r["core_in_budget"] for r in summary),
        **stats(combined),
    )
    save(output / "manifest.json", result)
    print(result, flush=True)
    if args.strict_budget and result["trials_over20"]:
        raise SystemExit(2)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--binary", type=Path, default=ROOT / "build/release/replay")
    p.add_argument("--out", type=Path, required=True)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--fps", type=int, choices=[18, 30], default=30)
    source.add_argument(
        "--legacy", type=Path, help="Directory with human and quick-robustness results"
    )
    p.add_argument(
        "--workers",
        type=int,
        choices=[0, 1, 2],
        default=0,
        help="Engine workers per frame including caller, 0 for automatic",
    )
    p.add_argument("--cases", nargs="+")
    p.add_argument(
        "--strict-budget",
        action="store_true",
        help="Exit 2 if any trial exceeds the 20 ms core P95 budget",
    )
    run(p.parse_args())
