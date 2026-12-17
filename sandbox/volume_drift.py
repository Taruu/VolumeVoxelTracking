"""Where do calibrated markers first slip? Count each CMU frame and marker once."""

from collections import Counter, defaultdict

from .volume_inputs import START, STAND, ACTION


def outcome(row):
    if row["bound"] != "True":
        return "unbound"
    if row["measured"] != "True":
        return row["state"]
    return "hit" if row["hit"] == "True" else "outside"


def drift(samples, mode, cmu):
    # Group the same material anchors by their status immediately before the action.
    keys = {}
    counts = defaultdict(Counter)
    for row in samples:
        if row["name"] not in cmu:
            continue
        i = int(row["frame"])
        key = (row["name"], row["role"])
        group = row["group"]
        status = outcome(row)
        if i == ACTION - 1:
            keys[key] = status
        ranges = []
        for frame, label in [
            (START + STAND - 1, "end_standing"),
            (ACTION - 1, "end_transition"),
            (ACTION, "start_action"),
            (ACTION + 59, "end_action"),
        ]:
            if i == frame:
                ranges.append(label)
        if i >= ACTION:
            ranges.extend(["action", "entered_" + keys[key]])
            if i < ACTION + 15:
                ranges.append("first_15")
            if i >= ACTION + 45:
                ranges.append("last_15")
        for label in ranges:
            counts[group, label][status] += 1
    for (group, label), c in counts.items():
        total = sum(c.values())
        yield dict(
            tracker=mode,
            group=group,
            window=label,
            samples=total,
            within10_pct=100 * c["hit"] / total,
            **{k: c[k] for k in ("hit", "outside", "lost", "predicted", "unbound")},
        )
