"""Post-replay motion and contact strata from the simulator's private geometry."""

import csv
from collections import defaultdict
from itertools import groupby
from pathlib import Path

import numpy as np

from .common import read
from .sphere_bench import LOWER, percentile, write_table
from .sphere_cases import CACHE
from .volume_bench import PATCHES
from .volume_compare import rows
from .volume_inputs import CONTROLS, FPS, START
from .volume_metrics import band
from .voxel_metrics import Geometry

ROLES = PATCHES + LOWER


def context(target, part, geometry, previous):
    if target is None or part is None:
        return "unknown", None
    # Distance to other oriented bounds. Adjacent parts may also be close at rest.
    local = np.einsum("ni,nij->nj", target - geometry.centers, geometry.rotations)
    outside = np.maximum(0.0, np.abs(local) - geometry.sizes * 0.5)
    squared = np.einsum("ij,ij->i", outside, outside)
    squared[part] = np.inf
    near = "near" if np.any(squared <= 0.03**2) else "clear"
    if previous is None:
        return near, None
    trace = np.sum(geometry.rotations[part] * previous.rotations[part])
    return near, float(FPS * np.degrees(np.arccos(np.clip((trace - 1) * 0.5, -1, 1))))


def conditions(root, suites, output=None, candidate="v6"):
    output = output or root
    output.mkdir(exist_ok=True)
    bins = defaultdict(list)
    with (output / "conditions.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(
            "suite name frame phase role speed_mps local_visible proximity angular_deg_s outcome error_cm".split()
        )
        for suite in suites:
            directory = root / suite / candidate
            inputs = read(Path(read(directory / "manifest.json")["source"]) / "manifest.json")[
                "inputs"
            ]
            for name, stream in groupby(rows(directory / "samples.csv"), key=lambda r: r["name"]):
                if name in CONTROLS:
                    continue
                record = inputs[name]
                truth = read(CACHE / record["dataset"] / "truth/frames.json")
                overlay = read(directory / name / "display.json")
                for i, frame in groupby(stream, key=lambda r: int(r["frame"])):
                    data = overlay[i - START]
                    if data["frame"] != i or truth[i]["frame"] != i:
                        raise ValueError(f"{name} alignment error at {i}")
                    geom = Geometry.from_objects(truth[i]["objects"], record["simulation"])
                    prev = (
                        Geometry.from_objects(truth[i - 1]["objects"], record["simulation"])
                        if i > START
                        else None
                    )
                    for r in frame:
                        part = int(r["reference_part"]) if r["reference_part"] else None
                        near, spin = context(
                            data["targets"][ROLES.index(r["role"])], part, geom, prev
                        )
                        writer.writerow(
                            [
                                suite,
                                name,
                                i,
                                r["phase"],
                                r["role"],
                                r["speed_mps"],
                                r["local_visible"],
                                near,
                                spin,
                                r["outcome"],
                                r["error_cm"],
                            ]
                        )
                        if r["phase"] != "action":
                            continue
                        speed = band(float(r["speed_mps"]) if r["speed_mps"] else None)
                        rotation = (
                            "unknown"
                            if spin is None
                            else ("0-30", "30-180", "180+")[int(spin >= 30) + int(spin >= 180)]
                        )
                        for condition, label in (
                            ("speed_mps", speed),
                            ("visible", r["local_visible"] or "unknown"),
                            ("proximity", near),
                            ("rotation_deg_s", rotation),
                            ("role", r["role"]),
                        ):
                            bins[suite, r["group"], condition, label].append(
                                (r["hit"] == "True", r["error_cm"])
                            )
    results = []
    for (suite, group, key, label), samples in sorted(bins.items()):
        errors = [float(x) for _, x in samples if x]
        results.append(
            dict(
                suite=suite,
                group=group,
                condition=key,
                band=label,
                samples=len(samples),
                within10_pct=100 * sum(h for h, _ in samples) / len(samples),
                measured_errors=len(errors),
                median_cm=percentile(errors),
                p95_cm=percentile(errors, 95),
            )
        )
    write_table(output / "condition_summary.csv", results)
