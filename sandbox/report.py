import os

import cv2 as cv
import numpy as np

from .common import read


def graphs(folder, rows):
    os.environ.setdefault("MPLCONFIGDIR", str((folder / ".mpl").resolve()))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    for mode in sorted(set(r["mode"] for r in rows)):
        group = [r for r in rows if r["mode"] == mode]
        for ax, x, y in [
            (axes[0], "p95_algorithm_ms", "p95_cm"),
            (axes[1], "cores", "measured_pct"),
        ]:
            ax.scatter(
                [r[x] for r in group],
                [r[y] if r[y] is not None else np.nan for r in group],
                label=mode,
                alpha=0.7,
            )
            ax.grid(alpha=0.2)
    axes[0].set(xlabel="P95 algorithm time (ms)", ylabel="P95 position error (cm)")
    axes[1].set(xlabel="CPU cores at input FPS", ylabel="Measured coverage (%)")
    axes[1].legend()
    fig.savefig(folder / "overview.png", dpi=140)
    plt.close(fig)
    for row in rows:
        series = read(folder / row["key"] / "trajectory.json")
        if not series:
            continue
        fig, axes = plt.subplots(
            3, 1, figsize=(8, 6), sharex=True, layout="constrained"
        )
        for k, ax in enumerate(axes):
            for ident in sorted(set(s["id"] for s in series)):
                points = [s for s in series if s["id"] == ident]
                t = [s["t"] for s in points]
                ax.plot(t, [s["actual"][k] for s in points], label=f"Truth {ident}")
                ax.scatter(
                    t,
                    [s["estimate"][k] for s in points],
                    s=4,
                    label=f"Estimate {ident}",
                )
            ax.set_ylabel("XYZ"[k] + " (m)")
        axes[0].set_title(row["case"] + " / " + row["mode"])
        if ident <= 3:
            axes[0].legend(ncol=2)
        axes[-1].set_xlabel("Time (s)")
        fig.savefig(folder / row["key"] / "trajectory.png")
        plt.close(fig)


def video(data, rows, dest):
    rig = read(data / "input/rig.json")
    truth = read(data / "truth/frames.json")
    camera = read(data / "truth/cameras.json")[0]
    src = cv.VideoCapture(str(data / "input/0.avi"))
    out = cv.VideoWriter(
        str(dest),
        cv.VideoWriter_fourcc(*"mp4v"),
        rig["fps"],
        (rig["width"], rig["height"]),
    )
    if not out.isOpened():
        raise RuntimeError("MP4 encoder unavailable")
    try:
        for frame, row in zip(truth, rows):
            ok, im = src.read()
            if not ok:
                raise ValueError("Missing video frame")
            for group, color in [
                (frame["views"][0]["objects"], (80, 240, 80)),
                (row["trackers"], (20, 120, 255)),
            ]:
                for item in group:
                    if item.get("state") == "lost":
                        continue
                    p = np.array(camera["rows"]) @ (
                        np.array(item["position"]) - frame["views"][0]["origin"]
                    )
                    if p[2] <= 0:
                        continue
                    x, y = np.rint(
                        p[:2] * camera["f"] / p[2] + [camera["cx"], camera["cy"]]
                    ).astype(int)
                    cv.drawMarker(
                        im,
                        (x, y),
                        color,
                        cv.MARKER_CROSS if "state" in item else cv.MARKER_TILTED_CROSS,
                        12,
                        2,
                    )
                    cv.putText(im, str(item["id"]), (x + 6, y + 12), 0, 0.4, color)
            cv.putText(im, "X truth    + estimate", (8, 18), 0, 0.48, (255, 255, 255))
            out.write(im)
    finally:
        src.release()
        out.release()
