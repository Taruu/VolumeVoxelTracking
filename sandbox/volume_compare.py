"""Audit matched runs, export comparisons and assemble the chaptered review."""

import argparse
import csv
from itertools import chain, repeat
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
from .volume_matrix import SUITES, compared_modes
from .volume_review import review

SETS = ("patch", "body")
SCORES = tuple(k + "_within10_pct" for k in SETS)
STAGES = ("marker", "algorithm", "total")


def rows(path):
    with path.open(newline="") as stream:
        yield from csv.DictReader(stream)


def timing(root, suite, cases, passes=3):
    expected = [(c["name"], i + START) for c in cases for i in range(c["active_frames"])]
    runs = {mode: [] for mode in compared_modes(root)}
    for r in range(passes):
        data = {mode: [] for mode in runs}
        for row in rows(root / suite / f"timing-{r}.csv"):
            if int(row["repeat"]) != r:
                raise ValueError("Unexpected timing repeat")
            if row["name"] not in CONTROLS:
                data[row["tracker"]].append(row)
        for mode, samples in data.items():
            if [(s["name"], int(s["frame"])) for s in samples] != expected:
                raise ValueError(f"{suite}/{mode}/{r}: missing or misordered timing samples")
            runs[mode].append(samples)
    for mode, measurements in runs.items():
        out = dict(suite=suite, tracker=mode, frames_per_run=len(expected), passes=passes)
        for key in (*STAGES, "cpu"):
            values = np.array(
                [[float(s[key + "_ms"]) for s in samples] for samples in measurements]
            )
            out[key + "_max_ms"] = values.max()
            out[key + "_p95_ms"] = np.median(np.percentile(values, 95, axis=1))
            if key == "total":
                counts = (values > 1000 / FPS).sum(axis=1)
                out.update(worst_late=counts.max(), late_total=counts.sum())
                for i, count in enumerate(counts):
                    out[f"late_run_{i}"] = count
            if key == "cpu":
                out["cpu_pct_core"] = values.mean() * FPS / 10
        out["peak_mib"] = max(float(s["rss_mb"]) for samples in measurements for s in samples)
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
    if (
        any(m in groups["original", "all"] for m in ("v6", "v8"))
        and (root.parent / "gates.csv").exists()
    ):
        checks = list(rows(root.parent / "gates.csv"))
        passed = sum(r["passed"] == "True" for r in checks)
        text[4:4] = [
            f"**{compared_modes(root)[-1].upper()} promotion checks** — {passed} of {len(checks)} passed. "
            "The calibrated ranking below applies the historical V1 accuracy test only. "
            "See [all acceptance checks](../gates.csv) and [the ranking by suite](../ranking.csv).",
            "",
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
    for mode in compared_modes(root):
        for row in rows(root / "calibrated" / mode / "phases.csv"):
            if row["name"] == "all":
                text.append(
                    f"| {mode} | {row['phase']} | {float(row[SCORES[0]]):.2f}% | {float(row[SCORES[1]]):.2f}% |"
                )
    candidate = compared_modes(root)[-1] if "v3" not in compared_modes(root) else "v2"
    if ablation:
        control = read(ablation / "manifest.json")
        matched = read(root / "calibrated" / candidate / "manifest.json")
        if (
            not control["complete"]
            or control["recovery"]
            or any(control[k] != matched[k] for k in ("source_hash", "binary", "suite", "tracker"))
        ):
            raise ValueError(
                f"Ablation does not match calibrated {candidate.upper().replace('_6', '.6')} inputs"
            )
        result = next(g for g in control["groups"] if g["group"] == "all")
        text.extend(
            [
                "",
                f"With expanded recovery and confirmation disabled, {candidate.upper().replace('_6', '.6')} measured {result[SCORES[0]]:.2f}% of patches and {result[SCORES[1]]:.2f}% of regions within 10 cm. The recovery control contributes accuracy only.",
            ]
        )
    if candidate in ("v4", "v5", "v5_6", "v6", "v7", "v8", "v9"):
        text.extend(
            [
                "",
                "## Recovery and drift during calibrated actions",
                "",
                "| Mode | Markers | Wrong / reported recoveries | Unresolved failures / total | Median seconds to 3 hits | Drift P95 |",
                "| --- | --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for r in rows(root / "recovery.csv"):
            if r["suite"] != "calibrated" or r["tracker"] == "v1":
                continue
            seconds = f"{float(r['median_s']):.3f}" if r["median_s"] else "—"
            text.append(
                f"| {r['tracker']} | {r['group']} | {r['wrong']} / {r['events']} | {r['unresolved']} / {r['failures']} | {seconds} | {float(r['drift_p95_cm']):.1f} cm |"
            )
        text.extend(
            [
                "",
                "Recovery events are tracker decisions. Offline failures begin with three consecutive misses and end at the third consecutive hit. Unresolved episodes include those cut off by the end of the action. Drift is measured on bound observations. Check coverage alongside drift.",
            ]
        )
    text.extend(
        [
            "",
            "## Three timing passes" if times[0]["passes"] == 3 else "## Single timing pass",
            "",
            "| Suite | Mode | Frames per run | Markers P95 | Engine P95 | Total P95 | Max total | Late by run | CPU | Peak MiB |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |",
        ]
    )
    for t in times:
        latency = " | ".join(f"{t[k + '_p95_ms']:.2f}" for k in STAGES)
        missed = " / ".join(str(t[f"late_run_{i}"]) for i in range(t["passes"]))
        text.append(
            f"| {t['suite']} | {t['tracker']} | {t['frames_per_run']} | {latency} | {t['total_max_ms']:.2f} | {missed} | {t['cpu_pct_core']:.1f}% | {t['peak_mib']:.1f} |"
        )
    text.extend(
        [
            "",
            "Times in ms. For repeated runs P95 columns use the median per-run percentile. Late frames exceeded 33.33 ms. The total includes shared decode and reconstruction plus the selected update. CPU is normalized to one logical core at 30 Hz. Peak RSS covers the shared replay process including any recovery control.",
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
            f"{candidate.upper()} estimates rotation on observable patches. The comparison keeps the original marker selections."
            if candidate in ("v6", "v7", "v8", "v9")
            else f"{candidate.upper().replace('_6', '.6')} estimates position only. The comparison keeps the original marker selections."
            if candidate in ("v4", "v5", "v5_6", "v6", "v7", "v8", "v9")
            else "V3 rotation validity is an experimental estimate. The uniform cylinder has no observable axial reference. Its reported valid fraction is "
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


def recovery_report(root, groups, offsets, suites=SUITES):
    counts, detail = [], []
    for suite in suites:
        for mode, g in groups[suite, "all"].items():
            records = list(rows(root / suite / mode / "recovery.csv"))
            for r in records:
                start = offsets[suite, r["name"]] + int(r["start"]) - START
                detail.append(dict(suite=suite, tracker=mode, movie_s=round(start / FPS, 3), **r))
            for k in SETS:
                subset = [r for r in records if r["phase"] == "action" and r["group"] == k]
                durations = [float(r["elapsed_s"]) for r in subset if r["elapsed_s"]]
                counts.append(
                    dict(
                        suite=suite,
                        tracker=mode,
                        group=k,
                        samples=g[k + "_samples"],
                        within10_pct=g[k + "_within10_pct"],
                        drift_p95_cm=g[k + "_drift_p95_cm"],
                        lost_pct=g[k + "_lost_pct"],
                        predicted_pct=g[k + "_predicted_pct"],
                        events=g[k + "_recovered"],
                        wrong=g[k + "_false_recoveries"],
                        wrong_pct=g[k + "_false_recovery_pct"],
                        failures=len(subset),
                        unresolved=len(subset) - len(durations),
                        median_s=np.median(durations) if durations else None,
                        p95_s=np.percentile(durations, 95) if durations else None,
                    )
                )
    write_table(root / "recovery.csv", counts)
    write_table(root / "episodes.csv", detail)


def noise_profile(root):
    # Detailed breakdown is available from the scored pass. Use the same
    # camera setup, motion, and frame indices for both sides of the comparison.
    records = []
    for mode in compared_modes(root):
        for suite, name in (("original", "slide"), ("stress", "noise")):
            frames = [f for f in rows(root / suite / mode / "frames.csv") if f["name"] == name]
            values = dict(tracker=mode, trial=name, frames=len(frames))
            for stage in (
                "decode",
                "stereo",
                "voxel",
                "association",
                "marker",
                "algorithm",
                "total",
            ):
                samples = [float(f[stage + "_ms"]) for f in frames]
                values[stage + "_p95_ms"] = np.percentile(samples, 95)
            values["late"] = sum(float(f["total_ms"]) > 1000 / FPS for f in frames)
            values["worst_frame"] = max(frames, key=lambda f: float(f["total_ms"]))["frame"]
            records.append(values)
    write_table(root / "noise_profile.csv", records)


def reports(root, ablation=None, passes=3):
    meta, groups, cases, trials, failures, paired, times = {}, {}, {}, [], [], [], []
    chapters, offsets, cursor = [], {}, 0
    machine = None
    speeds = []
    drift_rows = []
    for suite in SUITES:
        meta[suite] = {}
        for mode in compared_modes(root):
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
            timing(root, suite, [c for c in baseline["cases"] if c["name"] not in CONTROLS], passes)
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
    if "v3" not in compared_modes(root):
        recovery_report(root, groups, offsets)
        noise_profile(root)
    if "v5_6" in compared_modes(root) and "v6" not in compared_modes(root):
        from .volume_cooperation import audit_links

        audit_links(root, offsets)
    write_summary(root, groups, cases, trials, times, failures, ranked, machine, ablation)
    return meta, groups, times, chapters, cursor


def cards(groups, times, drift_rows):
    def quality(suite, group):
        for mode, g in groups[suite, group].items():
            yield [
                suite.title() + "    /    " + mode.upper().replace("_6", ".6"),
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
    guarded = "v3" not in groups["original", "all"]
    tracker = list(groups["original", "all"])[-1] if guarded else "v2"
    windows = {(r["group"], r["window"]): r for r in drift_rows if r["tracker"] == tracker}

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
            tracker.upper().replace("_6", ".6") + "    /    96 CALIBRATED CMU WINDOWS",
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
    if guarded:
        records = []
        for mode in list(groups["original", "all"])[1:]:
            group = groups["calibrated", "all"][mode]
            for k in SETS:
                events = group[k + "_recovered"]
                wrong = group[k + "_false_recoveries"]
                records.append(
                    (
                        mode.upper().replace("_6", ".6")
                        + "    /    "
                        + ("Patches" if k == "patch" else "Regions"),
                        str(events - wrong),
                        str(wrong),
                        f"{group[k + '_lost_pct']:.1f}%",
                        f"{group[k + '_drift_p95_cm']:.1f} cm",
                    )
                )
        yield (
            "Recovery",
            table(
                "101 CALIBRATED ACTIONS    /    ATTACHMENT",
                "How often did recovery work?",
                "Each event is checked against the original reference. Correct events are within 10 cm on the confirmation frame.",
                ("MODE    /    MARKERS", "CORRECT", "WRONG", "LOST", "P95 DRIFT"),
                records,
                "Stricter confirmation can reject good matches too. Drift uses measured samples and excludes lost intervals.",
                right="4 CAMERAS    /    30 Hz",
            ),
        )
    stress = table(
        "20 STRESS TESTS    /    POSITION",
        "Motion, occlusion and camera faults",
        "The stress set includes six long CMU windows. Rigid objects contribute only to the patch columns.",
        header,
        list(quality("stress", "all")),
        f"{tracker.upper()} uses local rotation only with sufficient geometry and appearance evidence."
        if tracker in ("v6", "v7", "v8", "v9")
        else f"{tracker.upper().replace('_6', '.6')} estimates position only. The uniform cylinder tests material drift when axial spin is ambiguous."
        if guarded
        else "Rotation is experimental. Uniform cylinders have no observable spin reference.",
        right="4 CAMERAS    /    30 Hz",
    )
    title(stress, "CALIBRATED ACTIONS    /    50% PATCHES + 50% REGIONS", 48, 696, 23, GRAY, True)
    for j, r in enumerate(ranking(groups)):
        title(
            stress,
            f"{j + 1}     {r['tracker'].upper().replace('_6', '.6')}      {r['score']:.2f}%",
            48 + 590 * j,
            766,
            38,
            MINT,
            True,
        )
    yield "Stress", stress

    def performance(row):
        return [
            row["suite"].title() + "    /    " + row["tracker"].upper().replace("_6", ".6"),
            *(f"{row[k + '_p95_ms']:.2f} ms" for k in STAGES),
            str(row["worst_late"]),
        ]

    yield (
        "Latency",
        table(
            "THREE REPLAYS    /    MEDIAN P95"
            if times[0]["passes"] == 3
            else "SINGLE REPLAY    /    P95",
            "Processing time per frame",
            "Each total includes camera decode, shared reconstruction and the selected marker update.",
            ("SUITE    /    MODE", "MARKERS", "ENGINE", "TOTAL", "WORST LATE"),
            [performance(t) for t in times[:6]],
            "Worst late counts frames over 33.33 ms in the slowest run by deadline misses.",
            right="4 CAMERAS    /    30 Hz",
        ),
    )
    load = table(
        "THREE REPLAYS    /    RESOURCE USE"
        if times[0]["passes"] == 3
        else "SINGLE REPLAY    /    RESOURCE USE",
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
    for j, mode in enumerate(groups["original", "all"]):
        selected = [t for t in times if t["tracker"] == mode]
        cpu = np.average(
            [t["cpu_pct_core"] for t in selected], weights=[t["frames_per_run"] for t in selected]
        )
        worst = max(t["total_max_ms"] for t in selected)
        title(
            load,
            f"{mode.upper().replace('_6', '.6')}     {cpu:.1f}%    /    {worst:.2f} ms",
            48 + 602 * j,
            766,
            31,
            MINT,
            True,
        )
    yield "Resources", load


def precision_cards(root, suite):
    if compared_modes(root)[-1] not in ("v7", "v8", "v9") or not (
        root.parent / "precision.csv"
    ).exists():
        return

    def pct(value):
        return f"{float(value):.1f}%" if value else "—"

    modes = compared_modes(root)[1:]
    heading = " AND ".join(m.upper() for m in modes) + "    /    30 Hz"
    if "v9" in modes:
        selected = SUITES if suite == "calibrated" else (suite,)
        support = []
        for r in rows(root.parent / "motion.csv"):
            if r["suite"] not in selected:
                continue
            group = "Patches" if r["group"] == "patch" else "Named"
            sample_count = int(r["samples"])
            support.append([
                r["suite"].capitalize() + "   /   " + group,
                *[
                    f"{100 * int(r[key]) / sample_count:.1f}%"
                    for key in ("retained", "arrival_estimate", "protected_valid", "conflict")
                ],
            ])
        yield (
            "Motion",
            table(
                "V9    /    PROTECTED MOTION",
                "Which estimates were available?",
                "Each column counts a share of all scored marker frames. Estimates can overlap.",
                ("SET", "RETAINED IDs", "ARRIVALS", "PROTECTED", "CONFLICT"),
                support,
                "Arrivals are new voxel IDs matched to previous offsets. Conflicting estimates freeze memory updates.",
                right="V9    /    30 Hz",
            ),
        )
    data = [
        r
        for r in rows(root.parent / "precision.csv")
        if r["suite"] == suite and r["split"] == "all"
    ]
    yield (
        "Admission",
        table(
            f"{suite.upper()}    /    MATERIAL IDENTITY",
            "What entered trusted memory?",
            "Admission precision uses labeled new cells after initialization. The final columns score warnings on measured positions.",
            ("SET", "CORRECT CELLS", "ADMISSION PREC.", "ALARM PREC.", "ALARM RECALL"),
            [
                [
                    r["tracker"].upper()
                    + "   /   "
                    + ("Patches" if r["group"] == "patch" else "Named"),
                    f"{int(r['correct_admissions']):,}",
                    pct(r["admission_precision_pct"]),
                    pct(r["drift_precision_pct"]),
                    pct(r["drift_recall_pct"]),
                ]
                for r in data
            ],
            "An alarm is correct when the measured position is over 10 cm from its bound target.",
            right=heading,
        ),
    )
    if "v8" in modes:
        yield (
            "Continuity",
            table(
                f"{suite.upper()}    /    CONTINUITY",
                "Wrong admissions and confirmed returns",
                "Cells are newly learned after initialization. Wrong returns include confirmations with no bound target.",
                ("SET", "WRONG CELLS", "WRONG RETURNS", "ALL RETURNS", "LOST"),
                [
                    [
                        r["tracker"].upper()
                        + "   /   "
                        + ("Patches" if r["group"] == "patch" else "Named"),
                        f"{int(r['wrong_admissions']):,}",
                        r["false_returns"],
                        r["returns"],
                        pct(r["lost_pct"]),
                    ]
                    for r in data
                ],
                "A tracker with zero returns has an unknown false recovery rate.",
                right=heading,
            ),
        )
        if suite in ("calibrated", "diagnostic"):
            split = "endurance" if suite == "diagnostic" else "long_cmu"
            long_rows = [r for r in rows(root.parent / "precision.csv") if r["split"] == split]
            yield (
                "Endurance",
                table(
                    "SIX LONG RECORDINGS    /    "
                    + ("COMPACT VOLUMES" if suite == "diagnostic" else "CMU STRESS"),
                    "How well does attachment last?",
                    "Each trial lasts 15 to 30 seconds."
                    if suite == "diagnostic"
                    else "These six-second clips belong to the stress suite.",
                    ("SET", "WITHIN 10 CM", "LAST ½ s", "LOST", "ALARM RECALL"),
                    [
                        [
                            r["tracker"].upper()
                            + "   /   "
                            + ("Patches" if r["group"] == "patch" else "Named"),
                            pct(r["within10_pct"]),
                            pct(r["final_pct"]),
                            pct(r["lost_pct"]),
                            pct(r["drift_recall_pct"]),
                        ]
                        for r in long_rows
                    ],
                    "Accuracy includes all misses. Alarm recall uses incorrect bound measurements only.",
                    right=heading,
                ),
            )
    if suite == "calibrated":
        feet = [r for r in rows(root.parent / "feet.csv") if r["split"] == "all"]
        scores = {(r["tracker"], r["role"], r["phase"]): r["within10_pct"] for r in feet}
        yield (
            "Foot calibration",
            table(
                "101 STANDING STARTS    /    CALIBRATION",
                "Foot tracking across the transition",
                "Both trackers learn their regions during standing and retain their identities throughout the action.",
                ("TRACKER", "STANDING", "TRANSITION", "ACTION"),
                [
                    [
                        m.upper() + "   /   " + role.replace("_", " "),
                        *[
                            pct(scores[m, role, phase])
                            for phase in ("standing", "transition", "action")
                        ],
                    ]
                    for role in ("left_foot", "right_foot")
                    for m in compared_modes(root)[1:]
                ],
                "Unmeasured and unbound positions remain misses. Only recorded action frames enter the calibrated score.",
                right="WITHIN 10 CM    /    30 Hz",
            ),
        )


def assemble(root, groups, times, chapters, cursor):
    folder = root / "segments"
    lines = []
    for task in sequence(root):
        path = part(task)
        if not path.exists():
            raise ValueError(f"Missing video chapter {path}")
        lines.append(f"file '{path.name}'")
    for name, card in chain(
        cards(groups, times, rows(root / "cmu_drift.csv")), precision_cards(root, "calibrated")
    ):
        chapters.append(dict(start_s=round(cursor / FPS, 3), trial="summary", name=name))
        # FFmpeg's safe concat list accepts only portable file names.
        stem = name.replace(" ", "_")
        cv.imwrite(str(root / (stem + ".png")), card)
        encode(folder / (stem + ".mp4"), repeat(card, 8 * FPS))
        lines.append(f"file '{stem}.mp4'")
        cursor += 8 * FPS
    concatenate(root, folder, lines, chapters, cursor)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--passes", type=int, choices=(1, 3), default=3)
    parser.add_argument("--assemble", action="store_true")
    parser.add_argument("--ablation", type=Path)
    args = parser.parse_args()
    meta, groups, times, chapters, cursor = reports(args.root, args.ablation, args.passes)
    if args.assemble:
        assemble(args.root, groups, times, chapters, cursor)
    review(args.root, meta, chapters)
