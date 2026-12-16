"""Frame-weighted CMU-96 and paired scene results, independent of movie rendering."""

import argparse
from pathlib import Path

from .cmu_suite import ANGLES, BASE, INDEX, ROOMS, plan
from .common import read
from .evaluation import predictions
from .mocap_bench import precision, samples, timing
from .sphere_bench import write_table


def report(root):
    manifest = read(root / "manifest.json")
    cases = {(c["layout"], c["motion"]): c for c in manifest["cases"]}
    if not manifest["complete"] or set(cases) != set(plan()):
        raise ValueError("Expected the complete CMU-96 suite")
    records = {}
    catalog = []
    for (layout, motion), case in cases.items():
        key = layout + "/" + motion
        source = manifest["inputs"][key]
        work = root / key / str(case["workers"])
        rows = predictions(work / "predictions.jsonl")
        frames = read(work / "evaluation.json")["frames"]
        points = list(samples(rows, frames, motion, layout))
        records[layout, motion] = (rows, frames, points)
        if motion in INDEX:
            catalog.append(
                dict(
                    clip=motion,
                    title=source["source_file"].split("__")[1],
                    start_s=source["start_s"],
                    model_check=source["kinematics"]["passed"],
                    within10_pct=case["within10_pct"],
                    all_within10_pct=case["all_within10_pct"],
                    lost_pct=case["lost_pct"],
                    no_pair=case["no_pair"],
                    core_p95_ms=case["core_p95_ms"],
                )
            )
    write_table(root / "catalog.csv", sorted(catalog, key=lambda x: x["within10_pct"]))

    groups = []

    def add(name, keys, start=0.4, end=float("inf")):
        rows, points, hits = [], [], 0
        for key in keys:
            trace, frames, measurements = records[key]
            for f in frames:
                if start <= f["t"] < end:
                    rows.append(trace[f["frame"]])
                    hits += f["within10"] == 5
            points.extend(s for s in measurements if start <= s["t"] < end)
        if len(points) != 5 * len(rows):
            raise ValueError("Missing CMU tracker samples")
        groups.append(
            dict(
                group=name,
                all_within10_pct=100 * hits / len(rows),
                **precision(points),
                **timing(rows),
            )
        )

    add("catalog", [(BASE, k) for k in INDEX])
    add("catalog-model-pass", [(BASE, c["clip"]) for c in catalog if c["model_check"]])
    for side in ROOMS:
        for angle in ANGLES:
            layout = f"{side}m-{angle}"
            add("paired/" + layout, [(layout, k) for k in ("ride", "turn", "strike")])
            add("seated/" + layout, [(layout, "ride")], 3.2, 6.7)
    for k in ("fixed", "clear", "seat", "box", "chair"):
        add("seated/" + k, [(BASE, k)], 3.2, 6.7)
    write_table(root / "groups.csv", groups)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    report(parser.parse_args().root)
