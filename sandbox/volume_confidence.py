"""Fit and audit the V5 movement confidence on disjoint CMU subjects."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from .sphere_bench import write_table
from .common import read
from .volume_matrix import STAGES


def calibration_subject(name):
    subject, _, _ = name.partition("_")
    return subject.isdigit() and int(subject) % 2 == 1


def features(raw, original, agreement, views, drift, ambiguous, speed, extent, age):
    return np.column_stack(
        (
            np.ones(len(raw)),
            raw,
            original,
            agreement,
            views / 4,
            drift,
            ambiguous,
            np.minimum(speed, 4),
            extent < 0.4,
            np.minimum(age, 2),
        )
    )


def fit(x, y):
    # L2 regularization prevents rare recovery outcomes driving extreme logits.
    def objective(w):
        logits = x @ w
        penalty = w.copy()
        penalty[0] = 0
        return np.sum(np.logaddexp(0, logits) - y * logits) + 0.5 * penalty @ penalty, x.T @ (
            expit(logits) - y
        ) + penalty

    result = minimize(
        objective,
        np.zeros(x.shape[1]),
        method="L-BFGS-B",
        jac=True,
        bounds=[(None, 0 if i in (5, 6, 7, 9) else None) for i in range(x.shape[1])],
        options={"ftol": 1.0e-12},
    )
    if not result.success:
        raise ValueError(result.message)
    return result.x


def errors(y, prob):
    bins = np.minimum(9, (10 * prob).astype(int))
    ece = sum(abs((y - prob)[bins == i].sum()) for i in range(10)) / len(y)
    return dict(
        count=len(y),
        actual_pct=100 * y.mean(),
        confidence_pct=100 * prob.mean(),
        brier=np.mean((y - prob) ** 2),
        ece_pct=100 * ece,
    )


def stage_report(root):
    # Confidence is a readout only. Require identical positions, measurements
    # and recovery events across stages 4 and 5, including all lost samples.
    catalog = []
    baseline = read(root / "placed/v5/manifest.json")
    for mode in ("v1", "v4", *STAGES[3:], "v5"):
        folder = root / "placed" / mode
        m = read(folder / "manifest.json")
        if not m["complete"] or any(
            m[key] != baseline[key] for key in ("binary", "chapters", "source_hash")
        ):
            raise ValueError(f"{mode}: unmatched stage")
        group = next(g for g in m["groups"] if g["group"] == "all")
        catalog.append(dict(mode=mode, **group))
        if mode == "v5_4":
            for case in m["cases"]:
                rel = Path(case["name"]) / "predictions.jsonl"
                with (
                    (folder / rel).open() as raw,
                    (root / "placed" / "v5" / rel).open() as calibrated,
                ):
                    for a, b in zip(raw, calibrated, strict=True):
                        for left, right in zip(
                            json.loads(a)["volume_markers"],
                            json.loads(b)["volume_markers"],
                            strict=True,
                        ):
                            left.pop("confidence")
                            right.pop("confidence")
                            if left != right:
                                raise ValueError(f"Confidence feedback changed {rel}")
    write_table(root / "stages.csv", catalog)


def audit(root):
    if (root / "placed/v5_1/manifest.json").exists():
        stage_report(root)
    with (root / "placed/v5/samples.csv").open(newline="") as stream:
        samples = [row for row in csv.DictReader(stream) if row["state"] == "tracking"]
    fields = "raw_confidence original_fit agreement views drift ambiguous estimated_speed extent elapsed".split()

    def col(k):
        return np.array(
            [float(r[k] == "True") if r[k] in ("True", "False") else float(r[k]) for r in samples]
        )

    x = features(*(col(f) for f in fields))
    y = col("hit")
    train = np.array([calibration_subject(r["name"]) for r in samples])
    w = fit(x[train], y[train])
    print("Refitted coefficients", np.round(w, 5))
    write_table(
        root / "confidence_fit.csv",
        [dict(feature=k, coefficient=v) for k, v in zip(["constant", *fields], w, strict=True)],
    )
    records = []
    for group in ("patch", "body"):
        select = np.array([r["group"] == group for r in samples])
        for split, mask in (("fit", train), ("evaluation", ~train)):
            idx = select & mask
            for key in ("raw_confidence", "confidence"):
                records.append(
                    dict(group=group, split=split, score=key, **errors(y[idx], col(key)[idx]))
                )
    write_table(root / "confidence_audit.csv", records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    audit(parser.parse_args().root)
