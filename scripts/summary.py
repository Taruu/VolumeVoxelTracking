"""Combine completed suites, verifying data and engine identity before publication."""

import argparse
import csv
import hashlib
import json
from pathlib import Path


def load(path):
    return json.loads(path.read_text())


def export(root):
    suites = [
        "counts",
        "resolution",
        "motion",
        "smoke",
        "quick-camera-sweep",
        "quick-algorithm-sweep",
        "quick-robustness",
    ]
    binary = None
    results = []
    for suite in suites:
        batch = root / suite
        manifest = load(batch / "manifest.json")
        rows = load(batch / "results.json")
        if not manifest["complete"] or [j["key"] for j in manifest["jobs"]] != [
            r["key"] for r in rows
        ]:
            raise ValueError(f"Incomplete results in {batch}")
        if binary is not None and binary != manifest["binary_hash"]:
            raise ValueError("Mixed engine builds")
        binary = manifest["binary_hash"]
        for row in rows:
            data = batch / row["key"] / "predictions.jsonl"
            if hashlib.sha256(data.read_bytes()).hexdigest() != row["prediction_hash"]:
                raise ValueError(f"Stale predictions in {data}")
            results.append({"suite": suite, **row})
    with (root / "summary.csv").open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    print(f"{len(results)} completed replays, engine {binary}")
    print(root / "summary.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    export(parser.parse_args().root)
