"""Generate a self-contained selector for a single run or a matched review."""

import csv
import json
import subprocess
from html import escape
from pathlib import Path

from .common import read
from .volume_inputs import CONTROLS, FPS
from .volume_metrics import band


def stats(c, base=None):
    accuracy = [c.get(k + "_within10_pct") for k in ("patch", "body")]
    error = max(
        (
            c[k + "_p95_cm"] if c.get(k + "_p95_cm") is not None else float("inf")
            for k in ("patch", "body")
            if k + "_p95_cm" in c
        ),
        default=0,
    )
    delta = [
        v - base[k + "_within10_pct"] if v is not None and base else None
        for k, v in zip(("patch", "body"), accuracy, strict=True)
    ]
    return dict(
        delta=delta,
        wrong=sum(c.get(k + "_false_recoveries", 0) for k in ("patch", "body")),
        scores=["—" if v is None else f"{v:.1f}%" for v in accuracy],
        calibration=c.get("calibration", "disabled"),
        speed=band(c.get("max_speed")),
        error="low" if error <= 10 else "medium" if error <= 30 else "high",
    )


def review(root, meta=None, chapters=None):
    if meta is None:
        m = read(root / "manifest.json")
        meta = {m.get("suite", "original"): {m.get("tracker", "v1"): m}}
        chapters = m["chapters"]
        links = {"groups": "Overall scores", "cases": "Trials", "samples": "Marker samples"}
    else:
        links = {
            "comparison": "Scores",
            "trials": "Trials",
            "timing": "Timing",
            "ranking": "Ranking",
            "cmu_speeds": "CMU speed",
            "cmu_drift": "Drift",
            "failures": "Failures",
            "controls": "Stress pairs",
        }
    rows = []
    modes = list(next(iter(meta.values())))
    baseline = modes[1] if len(modes) > 1 else None
    guarded = baseline is not None and "v3" not in modes
    if guarded:
        links.update(recovery="Recovery", episodes="Episodes")
    placed = list(meta) == ["placed"]
    if placed:
        links = {
            "comparison": "Scores",
            "trials": "Trials",
            "placements": "Surface picks",
            "recovery": "Recovery",
            "episodes": "Episodes",
            "failures": "Failures",
        }
    diagnostic = list(meta) == ["diagnostic"]
    if diagnostic and guarded:
        links = {"trial_detail": "Trial details"}
    if placed and "v5" in modes:
        links["confidence_audit"] = "V5 confidence"
        if (root / "neighbor_proposals.csv").exists():
            links.update(pair_distances="Distances", neighbor_proposals="Neighbor test")
        if (root / "stages.csv").exists():
            links["stages"] = "Stages"
    if ("v6" in modes or "v8" in modes) and guarded:
        extras = {
            "../gates": modes[-1].upper() + " acceptance",
            "../regressions": "Regression windows",
            "standing_quality": "Standing support",
            "../peers/policies": "Cooperation policies",
            "../peers/effects": "Peer effects",
            "../association/comparison": "Voxel association",
        }
        extras.update(
            material="Material audit",
            drift_events="Drift detection",
            assists="Peer proposals",
            confidence_audit="Confidence",
            condition_summary="Motion and visibility",
            profile="Stage timings",
        )
        if "v7" in modes or "v9" in modes:
            prefix = "../../" if diagnostic else "../"
            if "v9" in modes:
                extras[prefix + "motion"] = "Motion sources"
                extras[prefix + "gates"] = "V9 acceptance"
            extras[prefix + "precision"] = "Admission and drift"
            extras[prefix + "feet"] = "Foot calibration"
            extras[prefix + "precision_by_trial"] = "By marker"
            extras[prefix + "calibration_controls"] = "Calibration controls"
        links.update({k: v for k, v in extras.items() if (root / (k + ".csv")).is_file()})
    elif "v5_6" in modes and guarded:
        links.update(cooperation="Shared positions", assists="Corrections")
        if placed:
            links.update(ablation="Voxel admission", trajectories="Marker changes")
    for suite, runs in meta.items():
        first = runs[modes[0]]
        inputs = read(Path(first["source"]) / "manifest.json")["inputs"]
        for i, case in enumerate(first["cases"]):
            name = case["name"]
            if name in CONTROLS:
                continue
            chapter = chapters[len(rows)]
            source = inputs[name]
            start = chapter["start_s"]
            end = start + case.get("active_frames", case["frames"]) / FPS
            warning = " • model warning" if case["model_pass"] is False else ""
            offset = (
                f" • source {source['start_s']:.2f} s"
                if "start_s" in source and case["family"] == "cmu"
                else ""
            )
            data = {
                k: stats(
                    run["cases"][i],
                    runs[baseline]["cases"][i] if guarded and k != baseline else None,
                )
                for k, run in runs.items()
            }
            a, b = data[modes[0]]["scores"]
            rows.append(
                f'<button data-start="{start}" data-end="{end:.3f}" data-suite="{escape(suite)}" '
                f'data-stats="{escape(json.dumps(data))}">'
                f"<span><b>{escape(name)}</b> {escape(chapter['name'])}"
                f"<small>{escape(suite)} • {int(start // 60)}:{start % 60:04.1f}{offset}{warning}</small></span>"
                f"<strong>{a}</strong><strong>{b}</strong></button>"
            )
    page = Path(__file__).with_name("volume_review.html").read_text()
    if placed:
        page = (
            page.replace("Tracking review", "Surface movement")
            .replace(
                "Scores use recorded action frames only.",
                "The first frame places the trackers and is excluded from scoring.",
            )
            .replace(
                "tracks five independently placed regions at the hip, knees and feet.",
                "tracks five first-frame surface voxels on the hip, knees and feet. Each reference stays on the selected material. Unavailable picks count as misses.",
            )
        )
    if diagnostic:
        page = page.replace("Tracking review", "Material diagnostics").replace(
            "<b>B</b> tracks five independently placed regions at the hip, knees and feet.",
            "These 40 additional trials have no named regions.",
        )
    summary = ""
    if len(modes) > 1 and (root / "demo.mp4").exists() and (root / "chapters.csv").exists():
        with (root / "chapters.csv").open(newline="") as stream:
            marks = [r for r in csv.DictReader(stream) if r["trial"] == "summary"]
        options = "".join(
            f'<option value="{float(mark["start_s"])}">{escape(mark["name"])}</option>'
            for mark in marks
        )
        summary = f'<select id="summary" aria-label="Summary chapter"><option value="">Jump to results</option>{options}</select>'
        clip = (
            chapters[0]
            if diagnostic
            else next(
                c
                for c in chapters
                if c["trial"] == ("placed / 05_02" if placed else "calibrated / 05_02")
            )
        )
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-ss",
                str(clip["start_s"] + (0.4 if placed or diagnostic else 2.4)),
                "-i",
                root / "demo.mp4",
                "-frames:v",
                "1",
                "-q:v",
                "2",
                root / "poster.jpg",
            ],
            check=True,
        )
        page = page.replace("<video controls", '<video poster="poster.jpg" controls')
    memory_guide = (
        " Flow counts markers with camera support. Learning counts trusted map updates. Only V5 estimates the probability of a measured 10 cm hit."
        if "v5" in modes
        else ""
    )
    if "v5_6" in modes:
        memory_guide = " Gold lines show accepted neighbor corrections. Links counts stable pairs. Assists counts corrected markers. New cells counts additions to local maps. V5.6 keeps V5 confidence before correction."
    if "v6" in modes:
        memory_guide = " Gold lines show V5.6 corrections. Blue lines show peer proposals in V6. Blue points contribute support and green rings mark insertions. V6 marks drift in gold and memory rollback in red. Cells is the mean map size. Candidates, admissions and rejections are totals across markers."
    if "v7" in modes or "v9" in modes:
        memory_guide = " Blue points show support. Green rings mark insertions. The thin blue bars under V7 errors show estimated drift risk. Gold marks warnings and red marks rollback. Off ref. counts provisional points rejected by the reference check. Blue lines show peer proposals."
    if "v9" in modes:
        memory_guide = memory_guide.replace("under V7 errors", "under V8 and V9 errors")
        memory_guide += " V9 counts trackers with a retained ID estimate, an arrival estimate and a protected prediction. Conflict counts inconsistent votes. Added counts new cells."
    elif "v8" in modes:
        memory_guide = memory_guide.replace("under V7 errors", "under V7 and V8 errors")
        memory_guide += " V8 anchors count local patches with support at their original coordinate on a rotating compact volume. Held counts return candidates blocked by the extra identity check."
    baseline_label = baseline.upper().replace("_6", ".6") if baseline else ""
    for label, content in {
        "default_mode": modes[-1],
        "baseline_mode": baseline or "",
        "summary": summary,
        "change": (
            f'<label>Outcome <select id="change"><option value="">All</option><option value="better">All sets improved vs {baseline_label}</option><option value="worse">Any set worse vs {baseline_label}</option><option value="wrong">False recovery</option></select></label>'
            if guarded
            else ""
        ),
        "guide": (
            f"<p>Changes below A and B are percentage points versus {baseline_label}. Each one-second trace shows patch hits above region hits. False / rec. counts incorrect and total recovery events since the start of the chapter.{memory_guide}</p>"
            if guarded
            else ""
        ),
        "chapters": "\n".join(rows),
        "links": " ".join(f'<a href="{key}.csv">{value}</a>' for key, value in links.items()),
        "modes": "".join(
            f'<option value="{escape(k)}">{escape(k.upper().replace("_6", ".6"))}</option>'
            for k in modes
        ),
        "suites": "".join(f"<option>{escape(k)}</option>" for k in meta),
    }.items():
        page = page.replace(f"<!-- {label} -->", content)
    (root / "review.html").write_text(page)
