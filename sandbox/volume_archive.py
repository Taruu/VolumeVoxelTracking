"""Export a compact text snapshot of a completed three-pass comparison."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .common import ROOT, read
from .sphere_bench import write_table
from .volume_compare import rows
from .volume_inputs import CONTROLS, FPS
from .volume_matrix import SUITES, compared_modes


def outcomes(folder, suite, tracker):
    counts = defaultdict(Counter)
    for r in rows(folder / tracker / "samples.csv"):
        if r["phase"] == "action" and r["name"] not in CONTROLS:
            counts[r["group"]][r["outcome"]] += 1
    fields = ("hit", "wrong", "lost", "predicted", "unbound")
    for group, c in counts.items():
        if set(c) - set(fields):
            raise ValueError(f"{suite}/{tracker} unexpected marker outcome")
        yield dict(suite=suite, tracker=tracker, group=group, samples=sum(c.values()),
                   **{k: c[k] for k in fields})


def trial_timings(folder, suite, repeat, summaries, expected):
    batches = defaultdict(list)
    for r in rows(folder / f"timing-{repeat}.csv"):
        if int(r["repeat"]) != repeat:
            raise ValueError("Unexpected pass")
        batches[r["tracker"], r["name"]].append(
            [float(r[k]) for k in ("marker_ms", "algorithm_ms", "total_ms", "rss_mb")]
        )
    for tracker, trials in expected.items():
        if {name for mode, name in batches if mode == tracker} != trials:
            raise ValueError(f"{suite}/{tracker} timing trial mismatch")
        frames = late = 0
        for name in sorted(trials):
            data = np.asarray(batches[tracker, name])
            control = name in CONTROLS
            missed = int((data[:, 2] > 1000 / FPS).sum())
            if not control:
                frames += len(data)
                late += missed
            marker, engine, total = np.percentile(data[:, :3], 95, axis=0)
            yield dict(
                suite=suite, name=name, tracker=tracker, repeat=repeat, control=control,
                frames=len(data), marker_p95_ms=marker, algorithm_p95_ms=engine,
                total_p95_ms=total, total_max_ms=data[:, 2].max(), late=missed,
                peak_mib=data[:, 3].max(),
            )
        summary = summaries[suite, tracker]
        if frames != int(summary["frames_per_run"]) or late != int(summary[f"late_run_{repeat}"]):
            raise ValueError(f"{suite}/{tracker} timing totals changed")


def export(root, out):
    modes = compared_modes(root / "results")
    summary = {(r["suite"], r["tracker"]): r for r in rows(root / "timing.csv")}
    scores, times = [], []
    for suite in (*SUITES, "placed", "diagnostic"):
        folder = root / ("surface" if suite == "placed" else "results") / suite
        expected = {}
        for mode in modes:
            meta = read(folder / mode / "manifest.json")
            if not meta["complete"] or int(summary[suite, mode]["passes"]) != 3:
                raise ValueError("Require completed comparison and three timing passes")
            expected[mode] = {c["name"] for c in meta["cases"]}
            scores.extend(outcomes(folder, suite, mode))
        for repeat in range(3):
            times.extend(trial_timings(folder, suite, repeat, summary, expected))
    if sum(not r["control"] for r in times) != 369 * 3 * len(modes):
        raise ValueError("Incomplete trial matrix")

    out.mkdir(parents=True, exist_ok=False)
    write_table(out / "outcomes.csv", scores)
    write_table(out / "timing_by_trial.csv", times)
    if "v9" in modes:
        # Match the V8 failure window while retaining the additional V9 evidence.
        fields = (
            "name frame movie_s role outcome error_cm support correct_support wrong_support "
            "unknown_support reference_part dominant_part drift template_updated mode retained "
            "arrivals protected_valid agreement_count conflict promoted trusted_age"
        ).split()
        trajectory = [
            {key: r[key] for key in fields}
            for r in rows(root / "surface/placed/v9/samples.csv")
            if r["name"] == "swivel" and r["role"] == "left_knee"
        ]
        write_table(out / "swivel_left_knee.csv", trajectory)
    # Copy only text from the report directories. No per-frame streams, source
    # recordings, HTML, movie segments or credentials from the environment.
    for directory in ("", "results", "surface", "results/extra"):
        source = root / directory
        paths = list(source.glob("*.csv"))
        if not directory:
            paths.extend(source.glob("*.log"))
        for path in paths:
            if path.name in ("trial_detail.csv", "conditions.csv"):
                continue
            if directory and path.name == "timing.csv":
                continue
            dest = out / directory / path.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            data = path.read_text().replace(str(ROOT), ".")
            dest.write_text("\n".join(line.rstrip() for line in data.splitlines()).rstrip() + "\n")
    for path in out.glob("*.csv"):
        if b"\r" in path.read_bytes():
            path.write_text(path.read_text())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    export(args.root, args.out)
