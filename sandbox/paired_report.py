"""Report unique replay costs, recorded motion accuracy and quilt occlusion."""

import argparse
import csv
import subprocess

import cv2 as cv
import numpy as np

from .common import ROOT, read, save
from .evaluation import predictions
from .mocap import CLIPS
from .paired import VIDEO
from .sphere_bench import EXTENDED, LOWER, write_table
from .sphere_cases import settings_at
from .sphere_compute import profile
from .sphere_motion import analyze_motion
from .sphere_video import GOLD, GRAY, LINE, MINT, PANEL, WHITE, page, reel, title


def weighted(rows, key="within10_pct"):
    return float(
        np.average([r[key] for r in rows], weights=[r["frames"] for r in rows])
    )


def summarize(root, focused):
    primary = read(root / "manifest.json")
    reduced = read(focused / "manifest.json")
    if (
        not primary["complete"]
        or not reduced["complete"]
        or primary["fps"] != reduced["fps"]
        or primary["cpu"] != reduced["cpu"]
    ):
        raise ValueError("Incomplete or mismatched runs")
    fps = primary["fps"]
    output = dict(
        fps=fps,
        cpu=primary["cpu"],
        engine=primary["engine"],
        focused_engine=reduced["engine"],
        modes={},
    )
    pooled = []
    breakdown = []
    for mode in ("gray", "color", "lower", "focused"):
        if mode == "focused":
            records = reduced["results"]
            directory = focused / "lower"
        else:
            directory = root / mode
            records = [
                r
                for r in primary["results"]
                if r["mode"] == mode and r["role_count"] != 8
            ]
        samples = []
        for r in records:
            layout, motion = r["layout"], r["motion"]
            case = directory / layout / motion
            identity = read(case / "case.json")
            match = read(root / "color" / layout / motion / "case.json")
            if (
                identity["dataset"] != match["dataset"]
                or identity["engine"]
                != (reduced if mode == "focused" else primary)["engine"]
            ):
                raise ValueError("Incompatible replays")
            rows = [r for r in predictions(case / "predictions.jsonl") if r["t"] >= 0.4]
            if len(rows) != r["frames"]:
                raise ValueError("Incorrect frame count")
            roles = LOWER if mode in ("focused", "lower") else EXTENDED
            stats = profile(rows, fps, roles)
            costs = dict(
                mode=mode,
                layout=layout,
                motion=motion,
                **{k: v for k, v in stats.items() if k not in ("stages", "latency")},
            )
            for stage, values in stats["stages"].items():
                for metric in ("mean_ms", "p95_ms", "max_ms"):
                    costs[stage + "_" + metric] = values[metric]
            costs["cpu_one_core_pct"] = stats["stages"]["cpu"]["budget_pct"]
            costs["within10_pct"] = r["within10_pct"]
            breakdown.append(costs)
            samples += rows
        stats = profile(samples, fps, roles)
        stats["trials"] = len(records)
        stats["failed"] = sum(not r["core_pass"] for r in records)
        stats["within10_pct"] = weighted(records)
        stats["recorded_pct"] = weighted([r for r in records if r["motion"] in CLIPS])
        stats["motions"] = {
            m: weighted([r for r in records if r["motion"] == m]) for m in VIDEO
        }
        for m in ("supine", "blanket"):
            group = [r for r in records if r["motion"] == m]
            stats[m + "_window"] = {
                k: weighted(group, k)
                for k in (
                    "covered_window_pct",
                    "window_measured_pct",
                    "window_body_pixels",
                )
            }
        output["modes"][mode] = stats
        pooled.append(
            dict(
                mode=mode,
                roles=len(roles),
                frames=stats["frames"],
                trials=len(records),
                failed=stats["failed"],
                late=stats["late"],
                cpu_one_core_pct=stats["stages"]["cpu"]["budget_pct"],
                core_target_pct=stats["core_target_pct"],
                core_budget_pct=stats["core_budget_pct"],
                core_in_budget=stats["core_in_budget"],
                core_poor_pct=stats["core_poor_pct"],
                core_p95_band=stats["core_p95_band"],
                core_mean_ms=stats["core_mean_ms"],
                core_p95_ms=stats["core_p95_ms"],
                core_max_ms=stats["core_max_ms"],
                within10_pct=stats["within10_pct"],
                recorded_pct=stats["recorded_pct"],
            )
        )
        if mode in ("color", "gray"):
            save(
                directory / "manifest.json",
                dict(
                    complete=True,
                    engine=primary["engine"],
                    settings=settings_at(fps),
                    cpu=primary["cpu"],
                    results=records,
                ),
            )
            analyze_motion(directory)
        del samples
    save(root / "summary.json", output)
    write_table(root / "summary.csv", pooled)
    write_table(root / "stages.csv", breakdown)
    with (root / "roles.csv").open() as f:
        rows = [
            r
            for r in csv.DictReader(f)
            if r["mode"] == "color" and r["role_count"] == "11" and r["motion"] in CLIPS
        ]
    write_table(
        root / "recorded_roles.csv",
        [
            dict(
                role=name,
                within10_pct=np.average(
                    [float(r["within10_pct"]) for r in rows if r["role"] == name],
                    weights=[
                        next(
                            c["frames"]
                            for c in primary["results"]
                            if c["layout"] == r["layout"] and c["motion"] == r["motion"]
                        )
                        for r in rows
                        if r["role"] == name
                    ],
                ),
            )
            for name in EXTENDED
        ],
    )
    return output


def accuracy_card(report):
    gray, color, lower, focused = [
        report["modes"][name] for name in ("gray", "color", "lower", "focused")
    ]
    img = page(
        "COLOR AND MOTION    /    FOUR CAMERAS",
        "Does clothing color help keep track of the joints?",
    )
    title(
        img,
        "A hit requires the correct joint within 10 cm. Predictions and missing positions count as misses.",
        46,
        190,
        28,
    )
    for x, label in [
        (46, "MOTION"),
        (633, "GRAYSCALE"),
        (919, "COLOR"),
        (1210, "FIVE POINTS"),
        (1527, "FOCUSED FIVE"),
    ]:
        title(img, label, x, 288, 23, GRAY, True)
    for i, (motion, label) in enumerate(
        [
            ("dance", "Pirouette"),
            ("stool", "Sit and stand"),
            ("jumps", "Turning jumps"),
            ("supine", "Bed without quilt"),
            ("blanket", "Bed with quilt"),
        ]
    ):
        y = 356 + i * 97
        title(img, label, 46, y, 32, WHITE, True)
        for x, m in zip(
            [633, 919, 1210, 1527], [gray, color, lower, focused], strict=True
        ):
            v = m["motions"][motion]
            title(
                img,
                f"{v:.1f}%",
                x,
                y,
                33,
                MINT if m is color or m is focused else WHITE,
                True,
            )
        cv.line(img, (46, y + 64), (1875, y + 64), LINE, 1)
    title(
        img,
        "Grayscale and color use 11 roles across four layouts. Both five-point tests use adjacent corners and color.",
        46,
        880,
        25,
        GRAY,
    )
    title(
        img,
        "The focused fit excludes points beyond the hip. The five-point scores cover the hip, knees and feet only.",
        46,
        942,
        25,
        GRAY,
    )
    return img


def cost_card(report):
    img = page("PERFORMANCE    /    ENGINE ONLY", "Core budget by tracker setup")
    title(
        img,
        report["cpu"]
        + f"     /     {report['fps']} fps     /     input decode and display excluded",
        46,
        191,
        28,
    )
    for x, label in [
        (46, "SETUP"),
        (612, "MEAN"),
        (930, "P95"),
        (1230, "MAX"),
        (1530, "TRIALS PASSED"),
    ]:
        title(img, label, x, 297, 23, GRAY, True)
    for i, (label, m) in enumerate(
        zip(
            ["Grayscale", "Color", "Five points", "Focused five"],
            [report["modes"][name] for name in ("gray", "color", "lower", "focused")],
            strict=True,
        )
    ):
        y = 368 + i * 104
        title(img, label, 46, y, 33, WHITE, True)
        for x, k in [
            (612, "core_mean_ms"),
            (930, "core_p95_ms"),
            (1230, "core_max_ms"),
        ]:
            title(
                img,
                f"{m[k]:.1f} ms",
                x,
                y,
                33,
                GOLD if m[k] > (60 if k == "core_p95_ms" else 80) else WHITE,
                True,
            )
        title(
            img,
            f"{m['trials'] - m['failed']} / {m['trials']}",
            1530,
            y,
            33,
            GOLD if m["failed"] else MINT,
            True,
        )
        cv.line(img, (46, y + 66), (1876, y + 66), LINE, 1)
    title(
        img,
        "Each trial must meet both limits. P95 must stay at or below 60 ms and the slowest frame at or below 80 ms.",
        46,
        838,
        27,
        WHITE,
    )
    title(
        img,
        "Aim for 15 ms, with a 20 ms P95 budget. At 50 ms tracking feels delayed. The table shows pooled times.",
        46,
        933,
        25,
        GRAY,
    )
    return img


def video(root, focused, report):
    cv.setNumThreads(1)
    fps = report["fps"]
    settings = settings_at(fps)
    title_page = page(
        "DUAL STEREO   /   MOTION LAB", "Recorded movement through four virtual cameras"
    )
    title(
        title_page,
        "Three CMU motion recordings drive the first tests. The final pair repeats a scripted in-bed movement.",
        46,
        202,
        29,
    )
    for i, (name, detail) in enumerate(
        [
            (
                "01   /   Eleven trackers",
                "Hip, chest, knees, feet, elbows, head and hands",
            ),
            (
                "02   /   Five trackers",
                "The same dance with only the hip, knees and feet",
            ),
            (
                "03   /   Blanket test",
                "Matching heel slides with and without an opaque cover",
            ),
        ]
    ):
        y = 327 + i * 153
        cv.rectangle(title_page, (46, y), (1875, y + 123), PANEL, -1)
        title(title_page, name, 77, y + 33, 34, MINT, True)
        title(title_page, detail, 638, y + 35, 30)
    title(
        title_page,
        "Colored dots on the stick figure show colors sampled by the engine. White crosses in the map show the target positions.",
        46,
        825,
        25,
        GRAY,
    )
    title(
        title_page,
        "CMU Graphics Lab Motion Capture Database    /    NSF EIA-0196217    /    BVH processing by EntVista Studio",
        46,
        943,
        23,
        GRAY,
    )
    temp = root / "color.partial.mp4"
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        "1920x1080",
        "-r",
        str(fps),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-threads",
        "3",
        "-crf",
        "17",
        "-preset",
        "veryfast",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(temp),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:

        def hold(img, seconds):
            for _ in range(seconds * fps):
                encoder.stdin.write(img)

        hold(title_page, 5)
        for i, motion in enumerate(
            ["stool", "jumps", "dance", "dance", "supine", "blanket"]
        ):
            layout = VIDEO[motion]
            five = i == 3
            source = focused / "lower" if five else root / "color"
            cloud = root / "color" / layout / motion / "voxels.jsonl"
            print("Rendering", motion, 5 if five else 11, flush=True)
            for j, img in enumerate(
                reel(source, layout, motion, i, settings, not five, cloud)
            ):
                if j == round(fps * 2.15):
                    cv.imwrite(
                        str(root / ("five.jpg" if five else motion + ".jpg")), img
                    )
                encoder.stdin.write(img)
        hold(accuracy_card(report), 7)
        hold(cost_card(report), 6)
    if encoder.returncode:
        raise RuntimeError("Encoder failed")
    temp.replace(root / "color.mp4")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fps", type=int, choices=[18, 30], default=30)
    p.add_argument("--video", action="store_true")
    args = p.parse_args()
    root = ROOT / f"runs/paired-{args.fps}"
    focused = ROOT / f"runs/focused-{args.fps}"
    report = summarize(root, focused)
    cv.imwrite(str(root / "accuracy.png"), accuracy_card(report))
    cv.imwrite(str(root / "performance.png"), cost_card(report))
    if args.video:
        video(root, focused, report)
