"""Pool frame timings directly, so p95s include the actual covariance of stages."""

import csv
from pathlib import Path

import numpy as np

from .common import ROOT, read, save
from .evaluation import predictions
from .performance import core_limits
from .sphere_cases import ROLES, requested_rate


def device():
    return next(
        (
            line.split(":", 1)[1].strip()
            for line in Path("/proc/cpuinfo").read_text().splitlines()
            if line.startswith("model name")
        ),
        "unknown",
    )


def profile(rows, fps, roles=ROLES):
    times = {
        key: np.array([r[key + "_ms"] for r in rows])
        for key in (
            "decode",
            "filter",
            "stereo",
            "voxel",
            "association",
            "sphere",
            "algorithm",
            "total",
            "cpu",
        )
    }
    times["map"] = times["voxel"] + times["association"]
    times["reconstruction"] = times["filter"] + times["stereo"] + times["map"]
    measured = np.array(
        [
            sum(
                r["spheres"][role]["state"] in ("discovered", "tracking")
                for role in roles
            )
            for r in rows
        ]
    )
    latency = {}
    for name, mask in [
        ("any_measured", measured > 0),
        ("all_measured", measured == len(roles)),
    ]:
        latency[name] = {"frames": int(mask.sum())}
        if mask.any():
            for key, source in (
                ("images_to_spheres", "algorithm"),
                ("decode_to_spheres", "total"),
                ("fit", "sphere"),
            ):
                vals = times[source][mask]
                latency[name][key] = dict(
                    mean_ms=float(vals.mean()),
                    p95_ms=float(np.percentile(vals, 95)),
                    max_ms=float(vals.max()),
                )
    stats = {
        key: dict(
            mean_ms=float(vals.mean()),
            median_ms=float(np.median(vals)),
            p95_ms=float(np.percentile(vals, 95)),
            max_ms=float(vals.max()),
            sum_s=float(vals.sum() / 1000),
            budget_pct=float(vals.mean() * fps / 10),
        )
        for key, vals in times.items()
    }
    return dict(
        **core_limits(times["algorithm"]),
        frames=len(rows),
        fps=fps,
        seconds=len(rows) / fps,
        peak_mib=max(r["rss_mb"] for r in rows),
        late=sum(int(r["total_ms"] > 1000 / fps) for r in rows),
        stages=stats,
        latency=latency,
    )


def summarize(root):
    manifest = read(root / "manifest.json")
    if not manifest["complete"]:
        raise ValueError("Incomplete benchmark")
    fps = manifest["settings"]["simulation"]["fps"]
    rows = []
    cases = []
    for case in manifest["results"]:
        path = root / case["layout"] / case["motion"]
        replay = predictions(path / "predictions.jsonl")
        active = read(path / "evaluation.json")["frames"]
        sample = [replay[f["frame"]] for f in active]
        if len(sample) != case["frames"] or any(
            abs(row["t"] * fps - row["frame"]) > 1e-5 for row in sample
        ):
            raise ValueError("Frame rate or sample count mismatch")
        rows.extend(sample)
        cases.append(
            (
                case["layout"],
                case["motion"],
                profile(sample, fps),
                case["within10_pct"],
                case["all8_within10_pct"],
            )
        )

    def weighted(key):
        return sum(c[key] * c["frames"] for c in manifest["results"]) / len(rows)

    report = profile(rows, fps) | dict(
        cpu=manifest["cpu"],
        within10_pct=weighted("within10_pct"),
        all8_within10_pct=weighted("all8_within10_pct"),
    )
    cases.append(
        ("ALL", "ALL", report, report["within10_pct"], report["all8_within10_pct"])
    )
    with (root / "performance.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        stages = (
            "voxel",
            "association",
            "map",
            "stereo",
            "reconstruction",
            "sphere",
            "algorithm",
            "total",
            "cpu",
        )
        metrics = ("mean_ms", "p95_ms", "max_ms")
        writer.writerow(
            [
                "layout",
                "motion",
                "fps",
                "frames",
                "late",
                "core_pass",
                "core_target_pct",
                "core_poor_pct",
                "core_p95_band",
                "core_over60",
                "core_over80",
                "peak_mib",
                "cpu_one_core_pct",
                "within10_pct",
                "all8_within10_pct",
            ]
            + [f"{s}_{k}" for s in stages for k in metrics]
        )
        for layout, motion, d, score, all8 in cases:
            writer.writerow(
                [
                    layout,
                    motion,
                    fps,
                    d["frames"],
                    d["late"],
                    d["core_pass"],
                    d["core_target_pct"],
                    d["core_poor_pct"],
                    d["core_p95_band"],
                    d["core_over60"],
                    d["core_over80"],
                    d["peak_mib"],
                    d["stages"]["cpu"]["budget_pct"],
                    score,
                    all8,
                ]
                + [d["stages"][s][k] for s in stages for k in metrics]
            )
    with (root / "latency.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        kinds = ("images_to_spheres", "decode_to_spheres", "fit")
        writer.writerow(
            ["layout", "motion", "fps", "selection", "frames"]
            + [f"{s}_{k}" for s in kinds for k in metrics]
        )
        for layout, motion, d, _, _ in cases:
            for label, group in d["latency"].items():
                writer.writerow(
                    [layout, motion, fps, label, group["frames"]]
                    + [group.get(s, {}).get(k) for s in kinds for k in metrics]
                )
    save(root / "compute.json", report)
    return report


if __name__ == "__main__":
    rate = requested_rate()
    summarize(ROOT / "runs" / ("spheres" if rate == 18 else f"spheres-{rate}"))
