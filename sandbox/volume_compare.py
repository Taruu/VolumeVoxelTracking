"""Audit matched runs, export comparisons and assemble the chaptered review."""

import argparse
import csv
from itertools import repeat
from pathlib import Path

import cv2 as cv
import numpy as np

from .cmu_video import concatenate, encode, table
from .human_demo import title, MINT, GRAY
from .common import read
from .cmu_suite import INDEX
from .volume_metrics import band
from .runner import fingerprint
from .sphere_bench import write_table
from .volume_compare_video import part, sequence
from .volume_drift import drift
from .volume_inputs import START, FPS, CONTROLS, names
from .volume_matrix import MODES, SUITES
from .volume_review import review

SETS = ("patch", "body")
SCORES = tuple(k + "_within10_pct" for k in SETS)
STAGES = ("marker", "algorithm", "total")


def rows(path):
    with path.open(newline="") as stream:
        yield from csv.DictReader(stream)


def timing(root, suite, cases):
    expected = [(c["name"], i + START) for c in cases for i in range(c["active_frames"])]
    runs = {mode: [] for mode in MODES}
    for r in range(3):
        data = {mode: [] for mode in MODES}
        for row in rows(root / suite / f"timing-{r}.csv"):
            if int(row["repeat"]) != r:
                raise ValueError("Unexpected timing repeat")
            if row["name"] not in CONTROLS:
                data[row["tracker"]].append(row)
        for mode, samples in data.items():
            if [(s["name"], int(s["frame"])) for s in samples] != expected:
                raise ValueError(f"{suite}/{mode}/{r}: missing or misordered timing samples")
            runs[mode].append(samples)
    for mode, runs3 in runs.items():
        out = dict(suite=suite, tracker=mode, frames_per_run=len(expected))
        for key in (*STAGES, "cpu"):
            values = np.array([[float(s[key + "_ms"]) for s in samples] for samples in runs3])
            out[key + "_max_ms"] = values.max()
            out[key + "_p95_ms"] = np.median(np.percentile(values, 95, axis=1))
            if key == "total":
                counts = (values > 1000 / FPS).sum(axis=1)
                out.update(worst_late=counts.max(), late_total=counts.sum())
                for i, count in enumerate(counts):
                    out[f"late_run_{i}"] = count
            if key == "cpu":
                out["cpu_pct_core"] = values.mean() * FPS / 10
        out["peak_mib"] = max(float(s["rss_mb"]) for samples in runs3 for s in samples)
        yield out


def ranking(groups):
    cal = groups["calibrated", "all"]
    original = groups["original", "cmu"]
    ranked = []
    for mode, row in cal.items():
        score = sum(row[k] for k in SCORES) / 2
        passed = all(
            row[k] > cal["v1"][k] and original[mode][k] >= original["v1"][k] - 2 for k in SCORES
        )
        ranked.append(
            dict(tracker=mode, score=score, accuracy_gate=passed, **{k: row[k] for k in SCORES})
        )
    return sorted(ranked, key=lambda r: -r["score"])


def write_summary(root, groups, cases, trials, times, failures, ranked, machine, ablation):
    text = [
        "# Virtual volume tracking comparison",
        "",
        f"{machine[0]} on logical CPUs {machine[1]}. All three modes used the same input hashes, voxel stream and binary.",
        "",
        "## Measured within 10 cm",
        "",
        "| Suite | Mode | Trials | Patches | Body regions | Last ½ s patches | Last ½ s regions |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for suite, group in (
        ("original", "all"),
        ("original", "cmu"),
        ("calibrated", "all"),
        ("stress", "all"),
    ):
        for mode, g in groups[suite, group].items():
            points = " | ".join(
                f"{g[k]:.2f}%" for k in (*SCORES, "patch_last_pct", "body_last_pct")
            )
            text.append(f"| {suite} / {group} | {mode} | {g['trials']} | {points} |")
    text.extend(
        [
            "",
            "The CMU row is a subset of the 107 original trials. Predictions, losses and unbound samples count as misses. Rigid trials have no body markers.",
            "",
            "## Calibrated ranking",
            "",
            "| Mode | Equal-weight mean | Accuracy gate | Standing accepted | Action recoveries, A / B | Wrong recoveries, A / B |",
            "| --- | ---: | --- | ---: | ---: | ---: |",
        ]
    )
    for row in ranked:
        mode = row["tracker"]
        g = groups["calibrated", "all"][mode]
        accepted = sum(
            c["calibration"] == "accepted"
            for c in trials
            if c["suite"] == "calibrated" and c["tracker"] == mode
        )
        wrong = " / ".join(
            "—" if g[k + "_false_recovery_pct"] is None else f"{g[k + '_false_recovery_pct']:.1f}%"
            for k in SETS
        )
        gate = "baseline" if mode == "v1" else "pass" if row["accuracy_gate"] else "fail"
        text.append(
            f"| {mode} | {row['score']:.2f}% | {gate} | {accepted}/101 | {g['patch_recovered']} / {g['body_recovered']} | {wrong} |"
        )
    text.extend(
        [
            "",
            "A = free patches. B = body regions. The accuracy gate requires both calibrated scores to improve over V1 and neither original CMU score to fall by more than two points. V1 standing acceptance is diagnostic only.",
            "",
            "## Calibration and transition",
            "",
            "| Mode | Phase | Patches | Body regions |",
            "| --- | --- | ---: | ---: |",
        ]
    )
    for mode in MODES:
        for row in rows(root / "calibrated" / mode / "phases.csv"):
            if row["name"] == "all":
                text.append(
                    f"| {mode} | {row['phase']} | {float(row[SCORES[0]]):.2f}% | {float(row[SCORES[1]]):.2f}% |"
                )
    if ablation:
        control = read(ablation / "manifest.json")
        matched = read(root / "calibrated/v2/manifest.json")
        if (
            not control["complete"]
            or control["recovery"]
            or any(control[k] != matched[k] for k in ("source_hash", "binary", "suite", "tracker"))
        ):
            raise ValueError("Ablation does not match calibrated V2 inputs")
        result = next(g for g in control["groups"] if g["group"] == "all")
        text.extend(
            [
                "",
                f"With expanded recovery and confirmation disabled, V2 measured {result[SCORES[0]]:.2f}% of patches and {result[SCORES[1]]:.2f}% of regions within 10 cm. This standalone run contributes accuracy only.",
            ]
        )
    text.extend(
        [
            "",
            "## Three timing passes",
            "",
            "| Suite | Mode | Frames per run | Markers P95 | Engine P95 | Total P95 | Max total | Late by run | CPU | Peak MiB |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |",
        ]
    )
    for t in times:
        latency = " | ".join(f"{t[k + '_p95_ms']:.2f}" for k in STAGES)
        missed = " / ".join(str(t[f"late_run_{i}"]) for i in range(3))
        text.append(
            f"| {t['suite']} | {t['tracker']} | {t['frames_per_run']} | {latency} | {t['total_max_ms']:.2f} | {missed} | {t['cpu_pct_core']:.1f}% | {t['peak_mib']:.1f} |"
        )
    text.extend(
        [
            "",
            "Times in ms. P95 columns use the median of three per-run percentiles. Late frames exceeded 33.33 ms. The total includes shared decode and reconstruction plus the selected update. CPU is normalized to one logical core at 30 Hz. Peak RSS includes all three modes.",
            "",
            "## Longest action misses",
            "",
            "| Suite | Mode | Trial | Marker | Frames (inclusive) | Movie start (s) |",
            "| --- | --- | --- | --- | --- | ---: |",
        ]
    )
    for f in [item for item in failures if item["phase"] == "action"][:12]:
        text.append(
            f"| {f['suite']} | {f['tracker']} | {f['name']} | {f['role']} | {f['start']}–{f['end']} | {f['movie_s']:.3f} |"
        )
    text.extend(
        [
            "",
            "[Full failure list](failures.csv) · [Trial selector](review.html) · [Matched stress pairs](controls.csv)",
            "",
            "V3 rotation validity is an experimental estimate. The uniform cylinder has no observable axial reference. Its reported valid fraction is "
            + f"{cases['stress', 'v3', 'spin_uniform']['patch_rotation_valid_pct']:.2f}%.",
        ]
    )
    (root / "results.md").write_text("\n".join(text) + "\n")


def speed_report(path, suite, mode, cmu):
    # Unbound references have no speed. Preserve them in a separate bin.
    bins = {}
    for row in rows(path / "samples.csv"):
        if row["name"] not in cmu or row["phase"] != "action":
            continue
        key = (row["group"], band(float(row["speed_mps"]) if row["speed_mps"] else None))
        stats = bins.setdefault(key, [0, 0])
        stats[0] += 1
        stats[1] += row["hit"] == "True"
    for (group, speed), (samples, hits) in sorted(bins.items()):
        yield dict(
            suite=suite,
            tracker=mode,
            group=group,
            speed_mps=speed,
            samples=samples,
            hits=hits,
            within10_pct=100 * hits / samples,
        )


def reports(root, ablation=None):
    meta, groups, cases, trials, failures, paired, times = {}, {}, {}, [], [], [], []
    chapters, offsets, cursor = [], {}, 0
    machine = None
    speeds = []
    drift_rows = []
    for suite in SUITES:
        meta[suite] = {}
        for mode in MODES:
            path = root / suite / mode
            m = read(path / "manifest.json")
            meta[suite][mode] = m
            if not (m["complete"] and m["shared"] and m["tracker"] == mode and m["suite"] == suite):
                raise ValueError(f"Expected scored matrix output at {path}")
            if machine is None:
                machine = (m["cpu"], m["cpus"], m["binary"])
            baseline = meta[suite]["v1"]
            if (
                (m["cpu"], m["cpus"], m["binary"]) != machine
                or m["source_hash"] != baseline["source_hash"]
                or fingerprint(Path(m["source"]) / "manifest.json") != m["source_hash"]
                or m["chapters"] != baseline["chapters"]
                or [c["name"] for c in m["cases"]] != names(suite)
            ):
                raise ValueError(f"Mismatched benchmark at {path}")
            inputs = read(Path(m["source"]) / "manifest.json")["inputs"]
            cmu = {name for name, record in inputs.items() if record["family"] == "cmu"}
            speeds.extend(speed_report(path, suite, mode, cmu))
            if suite == "calibrated":
                drift_rows.extend(drift(rows(path / "samples.csv"), mode, cmu))
            for g in m["groups"]:
                groups.setdefault((suite, g["group"]), {})[mode] = g
            for c, base, ch in zip(m["cases"], baseline["cases"], m["chapters"], strict=True):
                name = c["name"]
                cases[suite, mode, name] = c
                if name in CONTROLS:
                    continue
                if any(
                    c.get(k) != base.get(k)
                    for k in ("active_frames", "frames", "patch_samples", "body_samples")
                ):
                    raise ValueError(f"Different denominators for {suite}/{name}")
                if mode == "v1":
                    offsets[suite, name] = cursor
                    chapters.append(
                        dict(
                            start_s=round(cursor / FPS, 3),
                            trial=suite + " / " + name,
                            name=ch["name"],
                        )
                    )
                    cursor += c["active_frames"]
                trials.append(
                    dict(
                        suite=suite, tracker=mode, start_s=round(offsets[suite, name] / FPS, 3), **c
                    )
                )
            for f in rows(path / "failures.csv"):
                at = offsets[suite, f["name"]] + int(f["start"]) - START
                record = inputs[f["name"]]
                file = record.get("source_file", INDEX.get(record.get("source"), [""])[0])
                failures.append(
                    dict(suite=suite, tracker=mode, recording=file, **f)
                    | dict(movie_s=round(at / FPS, 3))
                )
        times.extend(
            timing(root, suite, [c for c in baseline["cases"] if c["name"] not in CONTROLS])
        )
    if len(chapters) != 228:
        raise ValueError("Incomplete trial catalog")
    for c in trials:
        if c["control"]:
            source, _, name = c["control"].rpartition("/")
            ref = cases[source or "stress", c["tracker"], name]
            for k in SCORES:
                if k in c:
                    paired.append(
                        dict(
                            name=c["name"],
                            tracker=c["tracker"],
                            metric=k,
                            control=c["control"],
                            clean=ref[k],
                            stress=c[k],
                            delta_pp=c[k] - ref[k],
                        )
                    )
    ranked = ranking(groups)
    failures.sort(key=lambda f: (-int(f["frames"]), -float(f["worst_error_cm"] or 0)))
    comparisons = [
        dict(suite=suite, tracker=mode, **g)
        for (suite, _), modes in groups.items()
        for mode, g in modes.items()
    ]
    for label, stats in [
        ("comparison", comparisons),
        ("cmu_speeds", speeds),
        ("cmu_drift", drift_rows),
        ("trials", trials),
        ("ranking", ranked),
        ("timing", times),
        ("controls", paired),
        ("failures", failures),
    ]:
        write_table(root / (label + ".csv"), stats)
    write_summary(root, groups, cases, trials, times, failures, ranked, machine, ablation)
    return meta, groups, times, chapters, cursor


def cards(groups, times, drift_rows):
    def quality(suite, group):
        for mode, g in groups[suite, group].items():
            yield [
                suite.title() + "    /    " + mode.upper(),
                *(f"{g[k]:.1f}%" for k in (*SCORES, "patch_last_pct", "body_last_pct")),
            ]

    header = ("SUITE    /    MODE", "PATCHES", "REGIONS", "LAST ½ s    A", "LAST ½ s    B")
    yield (
        "Accuracy",
        table(
            "228 TRIALS    /    POSITION",
            "Measured within 10 cm",
            "Original CMU windows (96) and calibrated actions (101). The last two columns show the final half-second.",
            header,
            [*quality("original", "cmu"), *quality("calibrated", "all")],
            "A = free patches. B = independent body regions. Unbound, predicted and lost markers count as misses.",
            right="4 CAMERAS    /    30 Hz",
        ),
    )
    windows = {(r["group"], r["window"]): r for r in drift_rows if r["tracker"] == "v2"}

    def phase_row(key, label):
        patch, body = (windows[k, key] for k in SETS)
        return (
            label,
            f"{float(patch['within10_pct']):.1f}%",
            f"{float(body['within10_pct']):.1f}%",
            patch["outside"],
            body["outside"],
        )

    yield (
        "Drift",
        table(
            "V2    /    96 CALIBRATED CMU WINDOWS",
            "When does accuracy drop?",
            "Each row samples one frame per recording. Each set has 480 markers. Outside counts measured errors over 10 cm.",
            ("CHECKPOINT", "PATCHES", "REGIONS", "OUTSIDE    A", "OUTSIDE    B"),
            [
                phase_row(k, label)
                for k, label in [
                    ("end_standing", "End of standing"),
                    ("end_transition", "End of transition"),
                    ("start_action", "First action frame"),
                    ("end_action", "Final action frame"),
                ]
            ],
            "The original patch references stay fixed from standing through the action. White crosses show those references.",
            right="4 CAMERAS    /    30 Hz",
        ),
    )
    stress = table(
        "20 STRESS TESTS    /    POSITION",
        "Motion, occlusion and camera faults",
        "The stress set includes six long CMU windows. Rigid objects contribute only to the patch columns.",
        header,
        list(quality("stress", "all")),
        "Rotation is experimental. Uniform cylinders have no observable spin reference.",
        right="4 CAMERAS    /    30 Hz",
    )
    title(stress, "CALIBRATED ACTIONS    /    50% PATCHES + 50% REGIONS", 48, 696, 23, GRAY, True)
    for j, r in enumerate(ranking(groups)):
        title(
            stress,
            f"{j + 1}     {r['tracker'].upper()}      {r['score']:.2f}%",
            48 + 590 * j,
            766,
            38,
            MINT,
            True,
        )
    yield "Stress", stress

    def performance(row):
        return [
            row["suite"].title() + "    /    " + row["tracker"].upper(),
            *(f"{row[k + '_p95_ms']:.2f} ms" for k in STAGES),
            str(row["worst_late"]),
        ]

    yield (
        "Latency",
        table(
            "THREE REPLAYS    /    MEDIAN P95",
            "Processing time per frame",
            "Each total includes camera decode, shared reconstruction and the selected marker update.",
            ("SUITE    /    MODE", "MARKERS", "ENGINE", "TOTAL", "WORST LATE"),
            [performance(t) for t in times[:6]],
            "Worst late counts frames over 33.33 ms in the slowest run by deadline misses.",
            right="4 CAMERAS    /    30 Hz",
        ),
    )
    load = table(
        "THREE REPLAYS    /    RESOURCE USE",
        "Stress timing and peak load",
        f"Stress suite P95 below. Across all trials, peak process memory was {max(t['peak_mib'] for t in times):.1f} MiB.",
        ("SUITE    /    MODE", "MARKERS", "ENGINE", "TOTAL", "WORST LATE"),
        [performance(t) for t in times[6:]],
        "The data used in this project was obtained from mocap.cs.cmu.edu. The database was created with funding from NSF EIA-0196217.",
        right="4 CAMERAS    /    30 Hz",
    )
    title(
        load, "ALL TRIALS    /    MEAN CPU PER CORE    •    SLOWEST FRAME", 48, 696, 23, GRAY, True
    )
    for j, mode in enumerate(MODES):
        selected = [t for t in times if t["tracker"] == mode]
        cpu = np.average(
            [t["cpu_pct_core"] for t in selected], weights=[t["frames_per_run"] for t in selected]
        )
        worst = max(t["total_max_ms"] for t in selected)
        title(
            load,
            f"{mode.upper()}     {cpu:.1f}%    /    {worst:.2f} ms",
            48 + 602 * j,
            766,
            31,
            MINT,
            True,
        )
    yield "Resources", load


def assemble(root, groups, times, chapters, cursor):
    folder = root / "segments"
    lines = []
    for task in sequence(root):
        path = part(task)
        if not path.exists():
            raise ValueError(f"Missing video chapter {path}")
        lines.append(f"file '{path.name}'")
    for name, card in cards(groups, times, rows(root / "cmu_drift.csv")):
        chapters.append(dict(start_s=round(cursor / FPS, 3), trial="summary", name=name))
        cv.imwrite(str(root / (name + ".png")), card)
        encode(folder / (name + ".mp4"), repeat(card, 8 * FPS))
        lines.append(f"file '{name}.mp4'")
        cursor += 8 * FPS
    concatenate(root, folder, lines, chapters, cursor)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--assemble", action="store_true")
    parser.add_argument("--ablation", type=Path)
    args = parser.parse_args()
    meta, groups, times, chapters, cursor = reports(args.root, args.ablation)
    if args.assemble:
        assemble(args.root, groups, times, chapters, cursor)
    review(args.root, meta, chapters)
