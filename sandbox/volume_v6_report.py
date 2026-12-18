"""Audit protected material, timing, drift, and promotion criteria for V6 through V9."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.special import expit
from .common import read
from .sphere_bench import write_table
from .volume_conditions import conditions
from .volume_confidence import calibration_subject, errors, fit, features
from .volume_compare import rows, timing, SCORES
from .volume_inputs import START, FPS, CONTROLS, STAND
from .volume_matrix import SUITES, compared_modes


def recalculate(root):
    modes = compared_modes(root)
    # Fit on odd-numbered CMU subjects only, evaluate on disjoint subjects.
    # This experiment never feeds labels back into a replay.
    calibration = []
    for mode in modes[1:]:
        data = [r for r in rows(root / "placed" / mode / "samples.csv") if r["state"] == "tracking"]
        fields = "raw_confidence original_fit agreement views drift ambiguous estimated_speed extent elapsed".split()

        def column(k):
            return np.array(
                [
                    float(r[k] == "True") if k in ("drift", "ambiguous") else float(r[k])
                    for r in data
                ]
            )

        x = features(*(column(k) for k in fields))
        y = np.array([r["hit"] == "True" for r in data], dtype=float)
        train = np.array([calibration_subject(r["name"]) for r in data])
        coeff = fit(x[train], y[train])
        if mode == modes[-1]:
            write_table(
                root / "confidence_fit.csv",
                [
                    dict(feature=k, coefficient=v)
                    for k, v in zip(["constant", *fields], coeff, strict=True)
                ],
            )
        for group in ("patch", "body"):
            for split, mask in (("fit", train), ("held_out", ~train)):
                idx = mask & np.array([r["group"] == group for r in data])
                for name, p in (("published", column("confidence")), ("refit", expit(x @ coeff))):
                    calibration.append(
                        dict(
                            tracker=mode,
                            split=split,
                            group=group,
                            score=name,
                            **errors(y[idx], p[idx]),
                        )
                    )
    write_table(root / "confidence_audit.csv", calibration)


def peer_effects(stream, base, suite, mode, offsets):
    # A matched independent path is required for subsequent effects.
    histories = defaultdict(list)
    for r, b in zip(stream, base, strict=True):
        if any(r[k] != b[k] for k in ("name", "frame", "role", "phase")):
            raise ValueError("Unaligned cooperation control")
        if r["phase"] == "action" and r["name"] not in CONTROLS:
            histories[r["name"], r["role"]].append((r, b))
    for (name, role), history in histories.items():
        for i, (r, b) in enumerate(history):
            if not int(r["helpers"]):
                continue
            future = history[i + 1 : i + 16]
            yield dict(
                suite=suite,
                tracker=mode,
                name=name,
                role=role,
                frame=r["frame"],
                movie_s=round((offsets[name] + int(r["frame"]) - START) / FPS, 3),
                peers=r["peer_ids"],
                correction_cm=r["correction_cm"],
                before_cm=r["before_cm"],
                after_cm=r["error_cm"],
                immediate_delta=int(r["hit"] == "True") - int(b["hit"] == "True"),
                following_frames=len(future),
                following_delta=sum(
                    int(x["hit"] == "True") - int(y["hit"] == "True") for x, y in future
                ),
            )


def audit(root, suites, output=None):
    modes = compared_modes(root)
    candidate = modes[-1]
    material = []
    events = []
    assists = []
    calibration = []
    splits = []
    profiles = []
    offset = 0
    for suite in suites:
        directory = root / suite
        meta = read(directory / candidate / "manifest.json")
        offsets = {}
        for case in meta["cases"]:
            if case["name"] in CONTROLS:
                continue
            offsets[case["name"]] = offset
            offset += case["active_frames"]
        groups = defaultdict(Counter)
        events_open = {}
        stages = ("registration_ms", "recovery_ms", "cooperation_ms")
        work = defaultdict(Counter)
        for r in rows(directory / candidate / "samples.csv"):
            if r["phase"] != "action" or r["name"] in CONTROLS:
                continue
            frame = work[r["name"], r["frame"]]
            for field in stages:
                frame[field] += float(r[field])
            if int(r["helpers"]):
                assists.append(
                    dict(
                        suite=suite,
                        name=r["name"],
                        role=r["role"],
                        frame=r["frame"],
                        peers=r["peer_ids"],
                        movie_s=round((offsets[r["name"]] + int(r["frame"]) - START) / FPS, 3),
                        measurement_cm=r["error_cm"],
                        correction_cm=r["correction_cm"],
                    )
                )
            k = r["group"]
            g = groups[k]
            g[r["outcome"]] += 1
            g["samples"] += 1
            g["updates"] += r["template_updated"] == "True"
            g["wrong_updates"] += r["template_updated"] == "True" and r["outcome"] == "wrong"
            g["cross_overlap"] += float(r["cross_overlap"]) > 0.5
            for key in (
                "correct_admissions",
                "wrong_admissions",
                "unknown_admissions",
                "correct_support",
                "wrong_support",
                "unknown_support",
            ):
                g[key] += int(r[key])
            if r["outcome"] in ("wrong", "hit") and r["drift"] == "True":
                g["alerts"] += 1
                g["detected"] += r["outcome"] == "wrong"
            key = r["name"], r["role"]
            if r["outcome"] != "wrong":
                events_open.pop(key, None)
            else:
                if key not in events_open:
                    ev = dict(
                        suite=suite,
                        name=key[0],
                        role=key[1],
                        start=r["frame"],
                        detected=None,
                        delay_s=None,
                    )
                    events.append(ev)
                    events_open[key] = ev
                ev = events_open[key]
                ev["end"] = r["frame"]
                if r["drift"] == "True" and ev["detected"] is None:
                    ev.update(
                        detected=r["frame"], delay_s=(int(r["frame"]) - int(ev["start"])) / FPS
                    )
        stage_times = defaultdict(list)
        for r in rows(directory / candidate / "frames.csv"):
            if r["phase"] != "action" or r["name"] in CONTROLS:
                continue
            for field in (
                "decode_ms",
                "stereo_ms",
                "voxel_ms",
                "association_ms",
                "marker_ms",
                "algorithm_ms",
                "total_ms",
            ):
                stage_times[field].append(float(r[field]))
            # First-frame placement carries no marker sample. Keep missing
            # measurements out of the substage percentiles.
            for field, t in work.get((r["name"], r["frame"]), {}).items():
                stage_times[field].append(t)
        for field, values in stage_times.items():
            profiles.append(
                dict(
                    suite=suite,
                    stage=field,
                    frames=len(values),
                    mean_ms=np.mean(values),
                    p95_ms=np.percentile(values, 95),
                    max_ms=max(values),
                )
            )
        for k, g in groups.items():
            for field in (
                "wrong",
                "lost",
                "unbound",
                "predicted",
                "alerts",
                "detected",
                "wrong_updates",
            ):
                g[field] += 0
            material.append(
                dict(
                    suite=suite,
                    group=k,
                    **g,
                    precision_pct=100 * g["detected"] / g["alerts"] if g["alerts"] else None,
                    recall_pct=100 * g["detected"] / g["wrong"] if g["wrong"] else None,
                )
            )
        for mode in modes[1:]:
            for r in rows(directory / mode / "confidence.csv"):
                calibration.append(dict(suite=suite, tracker=mode, **r))
        for mode in modes:
            for case in read(directory / mode / "manifest.json")["cases"]:
                if case["name"] in CONTROLS:
                    continue
                splits.append(dict(suite=suite, tracker=mode, **case))
    if output is not None:
        root = output
        root.mkdir(exist_ok=True)
    write_table(root / "profile.csv", profiles)
    write_table(root / "material.csv", material)
    write_table(root / "drift_events.csv", events)
    write_table(root / "assists.csv", assists)
    write_table(root / "confidence_audit.csv", calibration)
    write_table(root / "trial_detail.csv", splits)
    if "placed" in suites:
        recalculate(root)


def standing_quality(root):
    # Evaluate an initialization rule using only live support and overlap.
    # Keep private purity and positional success separate from the decision.
    directory = root / "calibrated" / compared_modes(root)[-1]
    states = {r["name"]: r["calibration"] for r in rows(directory / "cases.csv")}
    support = defaultdict(Counter)
    for r in rows(directory / "samples.csv"):
        if r["phase"] != "standing" or r["group"] != "body":
            continue
        c = support[r["name"], r["role"]]
        c["frames"] += 1
        c["fresh_distinct"] += (
            r["measured"] == "True" and int(r["support"]) >= 4 and float(r["overlap"]) < 0.25
        )
        c["hits"] += r["hit"] == "True"
        for key in ("correct_support", "wrong_support", "unknown_support"):
            c[key] += int(r[key])
    records = []
    for (name, role), c in support.items():
        if c["frames"] != STAND:
            raise ValueError(f"{name}/{role} incomplete standing interval")
        records.append(
            dict(
                name=name,
                role=role,
                calibration=states[name],
                distinct=c["fresh_distinct"] * 3 >= STAND * 2,
                **c,
            )
        )
    write_table(root / "standing_quality.csv", records)


def motion_counts(samples):
    """Keep availability, disagreement and incorrect promotions separately visible."""
    groups = defaultdict(Counter)
    for r in samples:
        if r["phase"] != "action" or r["name"] in CONTROLS:
            continue
        c = groups[r["group"]]
        c["samples"] += 1
        for field in ("retained", "protected_valid", "conflict", "promoted"):
            c[field] += r[field] == "True"
        c["arrival_estimate"] += int(r["arrivals"]) > 0
        c["agreement"] += int(r["agreement_count"]) >= 2
        c["all_three"] += int(r["agreement_count"]) == 3
        c["wrong_promotions"] += r["promoted"] == "True" and r["outcome"] == "wrong"
        c["unbound_promotions"] += r["promoted"] == "True" and r["outcome"] == "unbound"
    return groups


def gate(root, passes):
    modes = compared_modes(root / "results")
    _, baseline, candidate = modes
    suites = (*SUITES, "placed", "diagnostic")
    times = []
    matrix = {}
    machine = None
    for suite in suites:
        control = None
        base = root / ("surface" if suite == "placed" else "results")
        for mode in modes:
            m = read(base / suite / mode / "manifest.json")
            if not m.get("complete"):
                raise ValueError(f"{suite} incomplete")
            setup = (m["binary"], m["cpu"], m["cpus"])
            if machine is None:
                machine = setup
            signature = (
                m["source_hash"],
                m["chapters"],
                [(c["name"], c["patch_samples"], c.get("body_samples")) for c in m["cases"]],
            )
            if control is None:
                control = signature
            if (
                setup != machine
                or signature != control
                or m["tracker"] != mode
                or m["suite"] != suite
                or not m["shared"]
            ):
                raise ValueError(f"{suite}/{mode} is not a matched comparison")
            groups = {r["group"]: r for r in m["groups"]}
            matrix[suite, mode] = groups["all"]
            if suite == "original":
                matrix["cmu", mode] = groups["cmu"]
                matrix["still", mode] = next(c for c in m["cases"] if c["name"] == "still")
                if candidate == "v9":
                    matrix["orbit", mode] = next(c for c in m["cases"] if c["name"] == "orbit")
        cases = [c for c in m["cases"] if c["name"] not in CONTROLS]
        times.extend(timing(base, suite, cases, passes))
    write_table(root / "timing.csv", times)
    checks = []

    def check(metric, value, limit, direction=">="):
        valid = (
            value is not None
            and limit is not None
            and {
                ">=": lambda: value >= limit,
                ">": lambda: value > limit,
                "<": lambda: value < limit,
                "<=": lambda: value <= limit,
            }[direction]()
        )
        checks.append(
            dict(metric=metric, value=value, comparison=direction, limit=limit, passed=valid)
        )

    for k, target in zip(SCORES, (78, 82), strict=True):
        check("placed " + k, matrix["placed", candidate][k], target)
        check(
            "placed gain " + k, matrix["placed", candidate][k], matrix["placed", baseline][k], ">"
        )
        check("original CMU " + k, matrix["cmu", candidate][k], matrix["cmu", "v1"][k] - 2)
        check(
            "calibrated " + k,
            matrix["calibrated", candidate][k],
            matrix["calibrated", "v1"][k],
            ">",
        )
        for suite in SUITES:
            check(
                suite + " retention " + k,
                matrix[suite, candidate][k],
                matrix[suite, baseline][k] - 2,
            )
    check("stationary box", matrix["still", candidate][SCORES[0]], 100)
    for k in ("body", "patch"):
        m = matrix["placed", candidate]
        check(k + " final half second", m[k + "_last_pct"], 75)
        check(k + " drift recall", m[k + "_drift_recall_pct"], 70)
        check(k + " false recovery", m[k + "_false_recovery_pct"], 25, "<")
        if candidate in ("v7", "v8", "v9"):
            # Preserve the V6 milestone against the published V5.6 counts
            # even though that tracker is outside the three-way replay.
            if m[k + "_samples"] != 32585:
                raise ValueError("Movement denominator changed")
            old = {"patch": 897, "body": 650}[k]
        else:
            old = sum(
                r["template_updated"] == "True" and r["outcome"] == "wrong" and r["group"] == k
                for r in rows(root / "surface/placed/v5_6/samples.csv")
            )
        check(k + " incorrect updates", m[k + "_wrong_updates"], 0.4 * old, "<=")
    if candidate in ("v7", "v8", "v9"):
        from .volume_precision import audit as audit_precision

        table, feet = audit_precision(root)
        for group in ("patch", "body"):
            for suite in ("placed", "calibrated"):
                values = {
                    r["tracker"]: r
                    for r in table
                    if r["split"] == "all" and r["suite"] == suite and r["group"] == group
                }
                check(
                    f"{suite} {group} wrong update share",
                    values[candidate]["wrong_update_pct"],
                    values[baseline]["wrong_update_pct"],
                    "<=",
                )
                for metric in ("drift_precision_pct", "admission_precision_pct"):
                    check(
                        f"{suite} {group} {metric}",
                        values[candidate][metric],
                        values[baseline][metric],
                        ">",
                    )
                if candidate in ("v8", "v9"):
                    for metric, direction in (("drift_recall_pct", ">"), ("wrong_admissions", "<")):
                        check(
                            f"{suite} {group} {metric}",
                            values[candidate][metric],
                            values[baseline][metric],
                            direction,
                        )
                    # Preserve zero as an explicit count, never a successful
                    # rate estimate when no returns were confirmed.
                    check(
                        f"{suite} {group} wrong returns",
                        values[candidate]["false_returns"],
                        values[baseline]["false_returns"],
                        "<=",
                    )
        if candidate in ("v8", "v9"):
            for split, group in (
                ("endurance", "patch"),
                ("long_cmu", "patch"),
                ("long_cmu", "body"),
            ):
                values = {
                    r["tracker"]: r for r in table if r["split"] == split and r["group"] == group
                }
                for metric in ("within10_pct", "final_pct"):
                    check(
                        f"{split} {group} {metric}",
                        values[candidate][metric],
                        values[baseline][metric],
                        ">",
                    )
        for role in ("left_foot", "right_foot"):
            values = {
                r["tracker"]: r["within10_pct"]
                for r in feet
                if r["phase"] == "action" and r["role"] == role and r["split"] == "all"
            }
            check("calibrated " + role, values[candidate], values[baseline], ">")
    if candidate == "v9":
        motion = []
        for suite in suites:
            base = root / ("surface" if suite == "placed" else "results")
            counts = motion_counts(rows(base / suite / candidate / "samples.csv"))
            for group, c in counts.items():
                if c["samples"] != matrix[suite, candidate][group + "_samples"]:
                    raise ValueError(f"{suite}/{group} motion denominator changed")
                motion.append(dict(suite=suite, group=group, **c))
        write_table(root / "motion.csv", motion)
        complete = [r for r in table if r["tracker"] == candidate and r["split"] == "all"]
        check("V9 wrong admissions", sum(r["wrong_admissions"] for r in complete), 4000, "<")
        for group, target, calibrated, recall, false_limit in (
            ("patch", 80, 70, 80, 10),
            ("body", 83, 83, 90, 15),
        ):
            key = group + "_within10_pct"
            check("V9 movement " + group, matrix["placed", candidate][key], target)
            check("V9 calibrated " + group, matrix["calibrated", candidate][key], calibrated)
            check("V9 recall " + group, matrix["placed", candidate][group + "_drift_recall_pct"], recall)
            subset = [r for r in complete if r["group"] == group]
            returns = sum(r["returns"] for r in subset)
            false = sum(r["false_returns"] for r in subset)
            rate = 100 * false / returns if returns else None
            check("V9 false returns " + group, rate, false_limit, "<")
            if group == "body":
                check("V9 correct named returns", returns - false, 10)
        endurance = next(r for r in table if r["tracker"] == candidate and r["split"] == "endurance")
        check("V9 endurance", endurance["within10_pct"], 90)
        check("V9 orbit", matrix["orbit", candidate][SCORES[0]], 98)
    check("timing passes", passes, 3)
    for r in times:
        if r["tracker"] == candidate:
            for metric, limit in zip(("marker", "algorithm", "total"), (6, 15, 25), strict=True):
                check(r["suite"] + " " + metric + " P95", r[metric + "_p95_ms"], limit, "<=")
    write_table(root / "gates.csv", checks)
    comparison = [
        dict(
            mode=mode, suite=s, score=(g[SCORES[0]] + g[SCORES[1]]) / 2, **{k: g[k] for k in SCORES}
        )
        for (s, mode), g in matrix.items()
        if s in (*SUITES, "placed")
    ]
    write_table(root / "ranking.csv", sorted(comparison, key=lambda r: (r["suite"], -r["score"])))
    print("Gates passed", sum(r["passed"] for r in checks), "of", len(checks))


def report(root, passes):
    modes = compared_modes(root / "results")
    standing_quality(root / "results")
    audit(root / "results", SUITES)
    audit(root / "surface", ("placed",))
    conditions(root / "results", SUITES, candidate=modes[-1])
    conditions(root / "results", ("diagnostic",), root / "results/extra", candidate=modes[-1])
    conditions(root / "surface", ("placed",), candidate=modes[-1])
    audit(root / "results", ("diagnostic",), root / "results/extra")
    gate(root, passes)
    group = []
    for mode in modes:
        meta = read(root / "results/diagnostic" / mode / "manifest.json")
        group.extend(dict(tracker=mode, **c) for c in meta["cases"])
    write_table(root / "diagnostic.csv", group)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--passes", type=int, choices=(1, 3), default=3)
    args = parser.parse_args()
    report(args.root, args.passes)
