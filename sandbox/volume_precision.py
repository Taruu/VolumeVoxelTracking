"""Audit post-seed voxel admission, drift alarms and standing calibration."""

from collections import Counter, defaultdict
from .common import read
from .sphere_bench import write_table
from .volume_compare import rows
from .volume_confidence import calibration_subject
from .volume_inputs import CONTROLS
from .volume_matrix import compared_modes


def update(c, r):
    c["samples"] += 1
    c["hits"] += r["outcome"] == "hit"
    c["lost"] += r.get("state") == "lost"
    c["unbound"] += r["outcome"] == "unbound"
    c["final_samples"] += r.get("last_half") == "True"
    c["final_hits"] += r.get("last_half") == "True" and r["outcome"] == "hit"
    if r.get("recovered") == "True":
        c["returns"] += 1
        c["false_returns"] += r["outcome"] != "hit"
        c["unbound_returns"] += r["outcome"] == "unbound"
    c["rejected_return_frames"] += r.get("return_rejected") == "True"
    c["rigid_proposals"] += r.get("rigid_support") == "True"
    if r["outcome"] in ("wrong", "hit"):
        wrong = r["outcome"] == "wrong"
        flagged = r["drift"] == "True"
        c["wrong"] += wrong
        c["alarms"] += flagged
        c["detected"] += flagged and wrong
        # A fixed second operating point for users who need fewer false
        # positives. Never substitute this subset for the actual alarm gate.
        if r.get("drift_risk"):
            c["risk_samples"] += 1
            high = flagged and float(r["drift_risk"]) >= 0.5
            c["high_alarms"] += high
            c["high_detected"] += high and wrong
        c["bound_updates"] += r["template_updated"] == "True"
        c["wrong_updates"] += wrong and r["template_updated"] == "True"
    # The first seed may be discovered late. Keep its inserts separate from
    # admissions, even if the late discovery occurs in an action frame.
    if r["template_updated"] == "True":
        for key in ("correct_admissions", "wrong_admissions", "unknown_admissions"):
            c[key] += int(r[key])
    else:
        c["seed_inserts"] += int(r["admitted"])
    c["reference_rejected"] += int(r.get("reference_rejected", 0))


def rates(c):
    def ratio(a, b):
        return 100 * a / b if b else None

    fields = (
        "samples",
        "hits",
        "wrong",
        "lost",
        "unbound",
        "final_hits",
        "final_samples",
        "returns",
        "false_returns",
        "unbound_returns",
        "rejected_return_frames",
        "rigid_proposals",
        "alarms",
        "detected",
        "risk_samples",
        "high_alarms",
        "high_detected",
        "bound_updates",
        "wrong_updates",
        "correct_admissions",
        "wrong_admissions",
        "unknown_admissions",
        "seed_inserts",
        "reference_rejected",
    )
    return dict(
        **{field: c[field] for field in fields},
        within10_pct=ratio(c["hits"], c["samples"]),
        final_pct=ratio(c["final_hits"], c["final_samples"]),
        lost_pct=ratio(c["lost"], c["samples"]),
        false_return_pct=ratio(c["false_returns"], c["returns"]),
        drift_precision_pct=ratio(c["detected"], c["alarms"]),
        drift_recall_pct=ratio(c["detected"], c["wrong"]),
        high_precision_pct=ratio(c["high_detected"], c["high_alarms"]),
        high_recall_pct=ratio(c["high_detected"], c["wrong"]) if c["risk_samples"] else None,
        wrong_update_pct=ratio(c["wrong_updates"], c["bound_updates"]),
        admission_precision_pct=ratio(
            c["correct_admissions"], c["correct_admissions"] + c["wrong_admissions"]
        ),
    )


def split(name):
    if not name.partition("_")[0].isdigit():
        return "other"
    return "odd_subjects" if calibration_subject(name) else "even_subjects"


def audit(root):
    modes = compared_modes(root / "results")
    table = []
    feet = []
    per_trial = []
    for suite in ("original", "calibrated", "stress", "placed", "diagnostic"):
        directory = root / ("surface" if suite == "placed" else "results") / suite
        labels = {
            c["name"]: c["family"] for c in read(directory / modes[-1] / "manifest.json")["cases"]
        }
        for mode in modes[1:]:
            totals = defaultdict(Counter)
            foot = defaultdict(Counter)
            cases = defaultdict(Counter)
            for r in rows(directory / mode / "samples.csv"):
                if r["name"] in CONTROLS:
                    continue
                name = r["name"]
                cohort = split(name) if labels[name] == "cmu" else "other"
                if suite == "calibrated" and r["role"] in ("left_foot", "right_foot"):
                    for subset in ("all", cohort, *(("cmu",) if labels[name] == "cmu" else ())):
                        update(foot[subset, r["phase"], r["role"]], r)
                if r["phase"] != "action":
                    continue
                if suite == "diagnostic" and name.startswith("endurance_"):
                    update(totals["endurance", r["group"]], r)
                if suite == "stress" and name.startswith("long_"):
                    update(totals["long_cmu", r["group"]], r)
                for subset in ("all", cohort):
                    update(totals[subset, r["group"]], r)
                update(cases[name, r["role"]], r)
            table.extend(
                dict(suite=suite, tracker=mode, split=subset, group=group, **rates(c))
                for (subset, group), c in totals.items()
            )
            feet.extend(
                dict(tracker=mode, split=subset, phase=phase, role=role, **rates(c))
                for (subset, phase, role), c in foot.items()
            )
            per_trial.extend(
                dict(suite=suite, tracker=mode, name=name, role=role, **rates(c))
                for (name, role), c in cases.items()
            )
    write_table(root / "precision.csv", table)
    write_table(root / "feet.csv", feet)
    write_table(root / "precision_by_trial.csv", per_trial)
    return table, feet
