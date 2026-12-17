"""Audit instantaneous peer corrections separately from full trajectory effects."""

import csv
from collections import Counter

from .common import read
from .sphere_bench import write_table
from .volume_inputs import CONTROLS, FPS, START


def summarize(samples, suite, offsets, assists):
    groups = {"patch": Counter(), "body": Counter()}
    for row in samples:
        name = row["name"]
        if row["phase"] != "action" or name in CONTROLS:
            continue
        totals = groups[row["group"]]
        totals["samples"] += 1
        totals["linked"] += int(row["links"]) > 0
        totals["proposed"] += int(row["helpers"]) > 0
        for key in ("admitted", "provisional", "rejected_voxels"):
            totals[key] += int(row[key])
        distance = float(row["correction_cm"])
        if not distance:
            continue
        totals["corrected"] += 1
        totals["sum_cm"] += distance
        if row["before_cm"] and row["error_cm"]:
            before, after = float(row["before_cm"]), float(row["error_cm"])
            totals["rescued"] += before > 10 >= after
            totals["spoiled"] += after > 10 >= before
            totals["closer"] += before > after
            totals["evaluated"] += 1
        frame = int(row["frame"])
        assists.append(
            dict(
                suite=suite,
                name=name,
                frame=frame,
                movie_s=round((offsets[suite, name] + frame - START) / FPS, 3),
                **{
                    k: row[k]
                    for k in (
                        "group",
                        "role",
                        "peer_ids",
                        "confidence",
                        "correction_cm",
                        "before_cm",
                        "error_cm",
                    )
                },
            )
        )
    for group, totals in groups.items():
        fields = (
            "samples",
            "linked",
            "proposed",
            "corrected",
            "evaluated",
            "closer",
            "rescued",
            "spoiled",
            "admitted",
            "provisional",
            "rejected_voxels",
        )
        yield dict(
            suite=suite,
            group=group,
            **{k: totals[k] for k in fields},
            mean_shift_cm=totals["sum_cm"] / max(1, totals["corrected"]),
        )


def audit_links(root, offsets):
    assists, summary = [], []
    suites = list(dict.fromkeys(suite for suite, _ in offsets))
    for suite in suites:
        with (root / suite / "v5_6/samples.csv").open(newline="") as stream:
            summary.extend(summarize(csv.DictReader(stream), suite, offsets, assists))
    write_table(root / "cooperation.csv", summary)
    write_table(root / "assists.csv", assists)
    if suites != ["placed"]:
        return
    records = []
    baseline = None
    for mode in ("v5", "v5_local", "v5_6"):
        manifest = read(root / "placed" / mode / "manifest.json")
        identity = (manifest["source_hash"], manifest["binary"], manifest["chapters"])
        if not manifest["complete"] or (baseline and identity != baseline):
            raise ValueError(f"{mode} has incompatible movement inputs")
        baseline = identity
        g = next(g for g in manifest["groups"] if g["group"] == "all")
        for group in ("patch", "body"):
            metrics = {
                k: g[group + "_" + k]
                for k in (
                    "samples",
                    "within5_pct",
                    "within10_pct",
                    "last_pct",
                    "lost_pct",
                    "drift_p95_cm",
                    "recovered",
                    "false_recoveries",
                )
            }
            if len(records) >= 2 and records[-2]["samples"] != metrics["samples"]:
                raise ValueError(f"{mode} has different scoring denominators")
            records.append(
                dict(
                    tracker=mode,
                    group=group,
                    admission=mode != "v5",
                    cooperation=mode == "v5_6",
                    **metrics,
                )
            )
    write_table(root / "ablation.csv", records)
    with (
        (root / "placed/v5/samples.csv").open(newline="") as base,
        (root / "placed/v5_local/samples.csv").open(newline="") as gate,
        (root / "placed/v5_6/samples.csv").open(newline="") as current,
    ):
        changes = trajectories(csv.DictReader(base), csv.DictReader(gate), csv.DictReader(current))
    write_table(root / "trajectories.csv", changes)


def trajectories(independent, local, shared):
    """Count complete trajectories, including misses long after a small correction."""
    summary = {}
    for rows in zip(independent, local, shared, strict=True):
        base, gate, current = rows
        keys = ("name", "frame", "role", "group", "phase", "bound")
        if any(any(r[k] != current[k] for k in keys) for r in (base, gate)):
            raise ValueError("Movement samples do not align")
        if current["phase"] != "action":
            continue
        key = current["name"], current["role"]
        if key not in summary:
            summary[key] = dict(
                name=key[0],
                role=key[1],
                group=current["group"],
                samples=0,
                v5_hits=0,
                local_hits=0,
                shared_hits=0,
                first_correction=None,
                corrections=0,
            )
        record = summary[key]
        record["samples"] += 1
        for field, row in zip(("v5_hits", "local_hits", "shared_hits"), rows, strict=True):
            record[field] += row["hit"] == "True"
        if float(current["correction_cm"]):
            if record["first_correction"] is None:
                record["first_correction"] = int(current["frame"])
            record["corrections"] += 1
    for record in summary.values():
        record["admission_delta"] = record["local_hits"] - record["v5_hits"]
        record["sharing_delta"] = record["shared_hits"] - record["local_hits"]
        record["net_hits"] = record["shared_hits"] - record["v5_hits"]
    return sorted(summary.values(), key=lambda r: r["net_hits"])
