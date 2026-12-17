"""Reproduce the two V7 drift models from historical V6 measurements only."""

import argparse
from pathlib import Path
import numpy as np
from scipy.special import expit
from scipy.optimize import minimize
from .volume_compare import rows
from .volume_confidence import calibration_subject


def features(r):
    # Keep in sync with VolumeMarkers::alarm. All distances in metres.
    return [
        1,
        float(r["original_fit"]),
        float(r["agreement"]),
        float(r["views"]) / 4,
        float(r["extent"]) < 0.4,
        min(2, float(r["elapsed"])),
        float(r["raw_confidence"]),
        float(r["trend"]),
        min(1, 10 * float(r["registration_error_m"])),
        float(r["groups"]) / 8,
        min(1, float(r["support"]) / 48),
        min(1, float(r["centroid_shift_cm"]) / 12),
    ]


def train(root):
    data = {"body": [], "patch": []}
    for path in ("surface/placed", "results/calibrated"):
        for r in rows(root / path / "v6/samples.csv"):
            if (
                r["phase"] == "action"
                and r["outcome"] in ("wrong", "hit")
                and r["state"] == "tracking"
                and calibration_subject(r["name"])
            ):
                data[r["group"]].append((features(r), r["outcome"] == "wrong"))
    for group, records in data.items():
        x, y = map(lambda a: np.asarray(a, float), zip(*records))

        def objective(w):
            z = x @ w
            penalty = w.copy()
            penalty[0] = 0
            return np.sum(np.logaddexp(0, z) - y * z) + 0.5 * penalty @ penalty, x.T @ (
                expit(z) - y
            ) + penalty

        result = minimize(
            objective, np.zeros(x.shape[1]), method="L-BFGS-B", jac=True, options={"ftol": 1.0e-12}
        )
        if not result.success:
            raise ValueError(result.message)
        print(group, len(records), ", ".join(f"{v:.6f}" for v in result.x))
        prob = expit(x @ result.x)
        for t in (0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5):
            select = prob >= t
            print(t, round(y[select].mean(), 3), round(y[select].sum() / y.sum(), 3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    train(parser.parse_args().root)
