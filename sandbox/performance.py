"""One engine service-time contract for all synthetic and recorded trials."""

import numpy as np

TARGET_MS = 15.0
BUDGET_MS = 20.0
POOR_MS = 50.0
P95_MS = 60.0
MAX_MS = 80.0


def core_limits(times):
    t = np.asarray(times, float)
    if not t.size or not np.isfinite(t).all() or t.min() < 0:
        raise ValueError("Invalid engine timings")
    p95 = float(np.percentile(t, 95))
    worst = float(t.max())
    return dict(
        core_target_pct=float(100 * np.mean(t <= TARGET_MS)),
        core_budget_pct=float(100 * np.mean(t <= BUDGET_MS)),
        core_in_budget=p95 <= BUDGET_MS,
        core_poor_pct=float(100 * np.mean(t >= POOR_MS)),
        core_p95_band="target"
        if p95 <= TARGET_MS
        else "within budget"
        if p95 <= BUDGET_MS
        else "poor"
        if p95 >= POOR_MS
        else "needs optimization",
        core_mean_ms=float(t.mean()),
        core_p50_ms=float(np.median(t)),
        core_p95_ms=p95,
        core_max_ms=worst,
        core_over60=int(sum(t > P95_MS)),
        core_over80=int(sum(t > MAX_MS)),
        core_pass=p95 <= P95_MS and worst <= MAX_MS,
    )
