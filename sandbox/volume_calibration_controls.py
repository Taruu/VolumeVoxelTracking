"""Cross V6/V7 marker updates with both standing acquisition policies on the same images."""

import argparse
import filecmp
import json
import subprocess
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from .common import read, save
from .runner import fingerprint
from .sphere_bench import LOWER, write_table
from .volume_inputs import START, names

MODES = ("v6", "v6_floor", "v7_trim", "v7")


def compare(task):
    directory, binary, source, config, name = task
    settings = read(directory / config)
    settings["volume_markers"]["mode"] = "floor_test"
    baseline = read(directory / "v6" / name / "display.json")
    totals = defaultdict(Counter)
    with TemporaryDirectory(dir=directory) as tmp:
        tmp = Path(tmp)
        save(tmp / "settings.json", settings)
        log = tmp / "predictions.jsonl"
        voxel = tmp / "voxels.jsonl"
        subprocess.run(
            [binary, source / name / "input", tmp / "settings.json", "persistent", log, voxel],
            check=True,
        )
        if not filecmp.cmp(voxel, source / name / "voxels.jsonl", shallow=False):
            raise ValueError(f"{name} reconstruction changed")
        with (
            log.open() as stream,
            (directory / "v6" / name / "predictions.jsonl").open() as old,
            (directory / "v7" / name / "predictions.jsonl").open() as new,
        ):
            for i, (current, before, after) in enumerate(zip(stream, old, new, strict=True)):
                if i < START:
                    continue
                row = json.loads(current)
                frame = baseline[i - START]
                if row["frame"] != i or frame["frame"] != i:
                    raise ValueError(f"{name} frame mismatch")
                variants = row["variants"]
                for key, prior in (("v6", before), ("v7", after)):
                    control = json.loads(prior)
                    for a, b in zip(
                        control["volume_markers"], variants[key]["volume_markers"], strict=True
                    ):
                        if any(a[k] != b[k] for k in ("position", "state", "support_ids")):
                            raise ValueError(f"{name}/{key} cannot reproduce frame {i}")
                for mode in MODES:
                    for role, m, target in zip(
                        LOWER,
                        variants[mode]["volume_markers"][5:],
                        frame["targets"][5:],
                        strict=True,
                    ):
                        c = totals[mode, frame["phase"], role]
                        c["frames"] += 1
                        c["compact"] += m["memory"]["extent"] < 0.4
                        measured = m["state"] in ("discovered", "tracking")
                        c["measured"] += measured
                        c["hits"] += (
                            measured
                            and target is not None
                            and float(np.linalg.norm(np.array(m["position"]) - target)) <= 0.1
                        )
    return [
        dict(
            name=name,
            tracker=mode,
            phase=phase,
            role=role,
            **c,
            within10_pct=100 * c["hits"] / c["frames"],
        )
        for (mode, phase, role), c in totals.items()
    ]


def run(root, binary, jobs):
    directory = root / "results/calibrated"
    m = read(directory / "v7/manifest.json")
    if not m.get("replayed") or m["binary"] != fingerprint(binary):
        raise ValueError("Require the original measured executable and replays")
    source = Path(m["source"])
    tasks = [
        (directory, binary, source, m["trials"][name]["config"], name)
        for name in names("calibrated")
    ]
    data = []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for records in pool.map(compare, tasks):
            print("Checked", records[0]["name"], flush=True)
            data.extend(records)
    write_table(root / "calibration_controls.csv", data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--binary", type=Path, default=Path("build/release/replay"))
    parser.add_argument("--jobs", type=int, default=4)
    run(**vars(parser.parse_args()))
