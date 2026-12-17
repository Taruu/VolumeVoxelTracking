"""Fit V8 temporal alerts on prior V7 odd-subject CMU recordings only."""

import argparse
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.special import expit
from scipy.optimize import minimize
from .volume_confidence import calibration_subject
from .volume_compare import rows


def train(root):
    data = defaultdict(list)
    for path in ("surface/placed", "results/calibrated"):
        history = {}
        for r in rows(root / path / "v7/samples.csv"):
            if not calibration_subject(r["name"]):
                continue
            key = r["name"], r["role"]
            if r["state"] != "tracking" or r["phase"] == "standing":
                history.pop(key, None)
                continue
            risk = float(r["drift_risk"])
            if risk <= 0:
                continue
            v = np.array(
                [
                    risk,
                    float(r["original_fit"]),
                    float(r["raw_confidence"]),
                    float(r["trend"]),
                    min(1.0, float(r["support"]) / 48),
                    min(1.0, float(r["centroid_shift_cm"]) / 12),
                    float(r["views"]) / 4,
                    float(r["agreement"]),
                    min(1.0, float(r["registration_error_m"]) * 10),
                ]
            )
            old, peak = history.get(key, (v, 0))
            avg = 0.87 * old + 0.13 * v
            peak = max(0.97 * peak, risk)
            history[key] = avg, peak
            if r["phase"] == "action" and r["outcome"] in ("wrong", "hit"):
                x = [1, risk, peak, float(r["extent"]) < 0.4, min(2.0, float(r["elapsed"])), *avg]
                data[r["group"]].append((x, r["outcome"] == "wrong"))
    for group, records in data.items():
        x, y = map(lambda a: np.asarray(a, float), zip(*records))

        def objective(w):
            z = x @ w
            p = w.copy()
            p[0] = 0
            return np.sum(np.logaddexp(0, z) - y * z) + 0.5 * p @ p, x.T @ (expit(z) - y) + p

        result = minimize(
            objective,
            np.zeros(x.shape[1]),
            method="L-BFGS-B",
            jac=True,
            options={"ftol": 1.0e-12, "maxiter": 500},
        )
        if not result.success:
            raise ValueError(result.message)
        print(group, len(records), ", ".join(f"{v:.6f}" for v in result.x))
        prob = expit(x @ result.x)
        for t in (0.05, 0.075, 0.1, 0.125, 0.15, 0.175, 0.2, 0.225, 0.25, 0.275):
            sel = prob >= t
            print(t, round(y[sel].mean(), 3), round(y[sel].sum() / y.sum(), 3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    train(parser.parse_args().root)
