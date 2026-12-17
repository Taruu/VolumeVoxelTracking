"""Frame-aligned presentation of independent markers and their offline references."""

from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path

import cv2 as cv
import numpy as np

from .cmu_video import concatenate, encode, table
from .common import digest, read
from .evaluation import predictions
from .volume_inputs import CONTROLS
from .human_demo import GRAY, INK, MINT, WHITE, title
from .mocap_video import BLUE, page
from .runner import fingerprint
from .sphere_video import GOLD, LINE, PANEL, RED
from .volume_bench import PATCHES
from .voxel_scenes import FPS, START
from .voxel_video import motion, pct, view, volume

WIDTH = 640
XS = (568, 1232)
STAGES = (
    ("Decode", "decode"),
    ("Engine", "algorithm"),
    ("  Markers", "marker"),
    ("Total", "total"),
)
LABELS = ("Hip", "L knee", "R knee", "L foot", "R foot")
FAMILIES = {"solid": "RIGID", "chair": "CHAIR", "prop": "PROP", "cmu": "CMU"}


def layout(case, chapter, number, count):
    name = case["name"]
    flag = "     /     MODEL WARNING" if case["model_pass"] is False else ""
    img = page(
        f"{FAMILIES[case['family']]}    /    {name}      •      TRIAL {number:03} OF {count}{flag}",
        chapter["name"],
        "30 Hz    /    1× replay",
    )
    for x, label in zip(
        (48, *XS),
        (
            "VIRTUAL CAMERAS    /    TWO PAIRS",
            "A    /    FREE VOXEL PATCHES",
            "B    /    INDEPENDENT REGIONS"
            if case["family"] != "solid"
            else "VOXEL MOTION    /    TOP VIEW",
        ),
        strict=True,
    ):
        title(img, label, x, 171, 21, BLUE, True)
    title(img, "PROCESSING", 48, 617, 20, BLUE, True)
    title(img, "NOW", 391, 617, 19, GRAY, True, True)
    title(img, "TRIAL P95", 544, 617, 19, GRAY, True, True)
    for k, (label, key) in enumerate(STAGES):
        y = 655 + k * 40
        title(img, label, 48, y, 23, GRAY if k == 2 else WHITE)
        title(
            img,
            f"{case['core_p95_ms' if key == 'algorithm' else key + '_p95_ms']:.2f} ms",
            544,
            y,
            22,
            GRAY,
            True,
            True,
        )
    title(img, "CPU AT 30 Hz   /   SINGLE CORE %", 48, 845, 19, BLUE, True)
    title(img, "Engine", 48, 880, 21)
    title(img, "Total", 48, 916, 21)
    for x, key, names in zip(XS, ("patch", "body"), (PATCHES, LABELS), strict=True):
        if key + "_samples" not in case:
            continue
        for j, label in enumerate(names):
            left = x + j * 129
            img[818:893, left : left + 123] = PANEL
            title(
                img,
                f"{j + 1}   {label}" if key == "body" else label,
                left + 11,
                823,
                19,
                GRAY,
                True,
            )
        title(img, "Within 10 cm   /   action", x, 912, 21)
        title(img, pct(case[key + "_within10_pct"]), x + WIDTH, 907, 26, WHITE, True, True)
        cv.rectangle(img, (x + 235, 924), (x + 513, 930), LINE, -1)
        cv.rectangle(
            img,
            (x + 235, 924),
            (x + 235 + round(2.78 * case[key + "_within10_pct"]), 930),
            MINT,
            -1,
        )
    cv.line(img, (48, 970), (1872, 970), LINE, 4)
    for x, color, label in [
        (48, MINT, "≤ 10 cm"),
        (210, RED, "> 10 cm"),
        (370, GOLD, "Predicted"),
        (549, GRAY, "Unbound"),
    ]:
        cv.circle(img, (x + 7, 1015), 7, color, -1, cv.LINE_AA)
        title(img, label, x + 26, 998, 22)
    cv.drawMarker(img, (736, 1015), WHITE, cv.MARKER_CROSS, 18, 3, cv.LINE_AA)
    title(img, "Reference", 758, 998, 22)
    return img


def overlay(img, base, project, x, row, data, offset):
    board = base.copy()
    group = "patch" if offset == 0 else "body"
    hits = data[group + "_hits"]
    title(img, "SEED" if hits is None else f"{hits} / 5", x + WIDTH, 168, 24, WHITE, True, True)
    dots = []
    for j in range(5):
        i = offset + j
        marker = row["volume_markers"][i]
        state = marker["state"]
        error = data["errors"][i]
        target = data["targets"][i]
        color = GRAY
        if state == "lost":
            text = "Lost"
        elif state == "predicted":
            text = "Pred."
            color = GOLD
        elif target is None:
            text = "Unbound"
        elif hits is None:
            text = "Seed"
            color = BLUE
        else:
            text = f"{error:.1f} cm"
            color = MINT if error <= 10 else RED
        title(img, text, x + j * 129 + 11, 850, 21, color, True)
        pt = project(marker["position"])
        if target is not None:
            ref = project(target)
            if state != "lost":
                cv.line(board, ref, pt, INK, 4, cv.LINE_AA)
                cv.line(board, ref, pt, WHITE, 1, cv.LINE_AA)
            for c, w in ((INK, 6), (WHITE, 3)):
                cv.drawMarker(board, ref, c, cv.MARKER_CROSS, 21, w, cv.LINE_AA)
        if state != "lost":
            dots.append((pt, color, str(j + 1)))
    for pt, color, digit in dots:
        cv.circle(board, pt, 17, INK, -1, cv.LINE_AA)
        cv.circle(board, pt, 14, color, -1, cv.LINE_AA)
        cv.putText(
            board, digit, tuple(pt + [-7, 7]), cv.FONT_HERSHEY_SIMPLEX, 0.65, INK, 2, cv.LINE_AA
        )
    img[209:800, x : x + WIDTH] = cv.resize(board, (WIDTH, 591), interpolation=cv.INTER_AREA)


def performance(img, rows, k, data):
    r = rows[k]
    for i, (_, key) in enumerate(STAGES):
        value = r[key + "_ms"]
        title(
            img,
            f"{value:.2f} ms",
            391,
            655 + i * 40,
            22,
            RED if value > 1000 / FPS else WHITE,
            True,
            True,
        )
    cv.rectangle(img, (48, 819), (544, 825), LINE, -1)
    cv.rectangle(
        img, (48, 819), (48 + round(496 * min(1, r["total_ms"] * FPS / 1000)), 825), BLUE, -1
    )
    for i, key in enumerate(("engine_cpu_ms", "cpu_ms")):
        avg = np.mean([v[key] for v in rows[max(0, k - FPS + 1) : k + 1]]) * FPS / 10
        y = 880 + i * 36
        cv.rectangle(img, (154, y + 12), (431, y + 19), LINE, -1)
        cv.rectangle(img, (154, y + 12), (154 + round(2.77 * min(100, avg)), y + 19), BLUE, -1)
        title(img, pct(avg), 544, y, 21, WHITE, True, True)
    cv.line(img, (48, 970), (48 + round(1824 * (k + 1) / len(rows)), 970), MINT, 4)
    title(
        img,
        f"{data['fresh']:,} voxels    /    {pct(data['coverage_pct'])} coverage    /    {r['rss_mb']:.0f} MiB    /    Frame {k + 1:03} of {len(rows):03}",
        1872,
        998,
        22,
        WHITE,
        True,
        True,
    )


def frames(root, source, record, case, chapter, number, count, pitch):
    work = root / case["name"]
    original = source / case["name"]
    rows = predictions(work / "predictions.jsonl")[START:]
    info = read(work / "display.json")
    with np.load(original / "display.npz") as archive:
        clouds = [archive[str(r["frame"])] for r in rows]
    bounds = [p for d in info for p in d["targets"] if p is not None]
    bounds.extend(m["position"] for r in rows for m in r["volume_markers"] if m["state"] != "lost")
    camera = view(clouds, bounds)
    base = layout(case, chapter, number, count)
    streams = []
    try:
        for j in range(4):
            path = original / "input" / f"{j}.avi"
            if fingerprint(path) != record["sha256_inputs"][path.name]:
                raise ValueError(f"Different camera video {path}")
            cap = cv.VideoCapture(str(path))
            streams.append(cap)
            for _ in range(START):
                if not cap.grab():
                    raise ValueError(f"Missing background {path}")
        for k, (row, cloud, data) in enumerate(zip(rows, clouds, info, strict=True)):
            if row["frame"] != data["frame"] or row["frame"] != k + START:
                raise ValueError("Frame alignment failed")
            img = base.copy()
            if "phase" in data:
                title(img, data["phase"].upper(), 1872, 98, 21, BLUE, True, True)
            for j, cap in enumerate(streams):
                ok, bgr = cap.read()
                if not ok:
                    raise ValueError("Short camera input")
                x, y = 48 + 252 * (j % 2), 209 + 192 * (j // 2)
                img[y : y + 183, x : x + 244] = cv.resize(
                    bgr, (244, 183), interpolation=cv.INTER_AREA
                )
                img[y : y + 30, x : x + 43] = INK
                title(img, ("1L", "1R", "2L", "2R")[j], x + 9, y + 1, 18, WHITE, True)
            board = volume(camera, cloud, pitch)
            board = cv.addWeighted(board, 0.73, camera[0], 0.27, 0)
            overlay(img, board, camera[1], XS[0], row, data, 0)
            if case["family"] != "solid":
                overlay(img, board, camera[1], XS[1], row, data, 5)
            else:
                x = XS[1]
                img[209:800, x : x + WIDTH] = PANEL
                top = motion(camera, clouds[k - 1] if k else None, cloud)
                img[259:714, x : x + WIDTH] = cv.resize(top, (WIDTH, 455))
                for j, (color, label) in enumerate(
                    ((MINT, "Hit"), (RED, "Miss"), (GRAY, "Unscored"))
                ):
                    cv.circle(img, (x + 70 + j * 182, 757), 7, color, -1, cv.LINE_AA)
                    title(img, label, x + 90 + j * 182, 740, 22)
                for j, (label, key) in enumerate(
                    (("IDs retained", "retention_pct"), ("Moving hits", "moving_pct"))
                ):
                    title(img, label, x, 822 + j * 62, 24)
                    title(img, pct(data[key]), 1872, 822 + j * 62, 24, WHITE, True, True)
            performance(img, rows, k, data)
            yield img
    finally:
        for cap in streams:
            cap.release()


def results(manifest):
    groups = {g["group"]: g for g in manifest["groups"]}
    names = {
        "solid": "Rigid controls",
        "chair": "Chair",
        "prop": "Props",
        "cmu_pass": "CMU  /  model pass",
        "cmu_warning": "CMU  /  warning",
        "cmu": "CMU  /  all",
    }
    rows = []
    for key, label in names.items():
        if key not in groups:
            continue
        g = groups[key]
        rows.append(
            (
                label,
                str(g["trials"]),
                pct(g["patch_within10_pct"]),
                pct(g.get("body_within10_pct")),
                pct(g["coverage_pct"]),
            )
        )
    yield (
        "Quality",
        table(
            "VOLUME MARKERS    /    01",
            "Measured within 10 cm",
            "A follows five material points. B follows independent regions at the hip, knees and feet.",
            ("TEST", "TRIALS", "A    PATCHES", "B    REGIONS", "COVERAGE"),
            rows,
            "Predictions, lost markers and unbound patches count as misses. Coverage measures visible surface reconstruction.",
            right="5 PER SET    /    30 Hz",
        ),
    )
    g = groups["all"]
    rows = [
        (label, f"{g[key + '_mean_ms']:.2f} ms", f"{g[key + '_p95_ms']:.2f} ms", "", "")
        for key, label in (
            ("decode", "Camera decode"),
            ("stereo", "Stereo"),
            ("voxel", "Voxel update"),
            ("core", "Engine incl. markers"),
            ("total", "Decode + engine"),
        )
    ]
    rows[3] = (*rows[3][:3], pct(100 * g["engine_cpu_cores"]), str(g["core_late"]))
    rows[4] = (*rows[4][:3], pct(100 * g["cpu_cores"]), str(g["late"]))
    card = table(
        "VOLUME MARKERS    /    02",
        "Replay performance",
        f"{manifest['cpu']}    /    {g['frames']:,} frames    /    Marker p95 {g['marker_p95_ms']:.2f} ms    /    Peak {g['peak_mib']:.0f} MiB",
        ("STAGE", "MEAN", "P95", "CPU  /  1 CORE", "> 33.33 ms"),
        rows,
        "The data used in this project was obtained from mocap.cs.cmu.edu. The database was created with funding from NSF EIA-0196217.",
        right="4 CAMERAS    /    30 Hz",
    )
    title(
        card,
        "CPU is process time at 30 Hz. Offline scoring, visualization and encoding are excluded.",
        48,
        863,
        27,
        GRAY,
    )
    yield "Performance", card


def segment(task):
    path, args = task
    cv.setNumThreads(1)
    if not path.exists():
        encode(path, frames(*args))
    return path.name


def movie(root, jobs):
    m = read(root / "manifest.json")
    source = Path(m["source"])
    if not m.get("complete") or m["source_hash"] != fingerprint(source / "manifest.json"):
        raise ValueError("Require completed scores and matching source")
    original = read(source / "manifest.json")
    sources = [
        fingerprint(Path(__file__).with_name(f + ".py"))
        for f in (
            "volume_video",
            "volume_bench",
            "voxel_video",
            "cmu_video",
            "sphere_video",
            "mocap_video",
            "human_demo",
        )
    ]
    folder = root / ("segments-" + digest([sources, m]))
    folder.mkdir(exist_ok=True)
    m["cases"] = [c for c in m["cases"] if c["name"] not in CONTROLS]
    chapters = m["chapters"][: len(m["cases"])]
    tasks = []
    for n, (c, ch) in enumerate(zip(m["cases"], chapters, strict=True), 1):
        name = c["name"]
        for path, key in (
            (source / name / "display.npz", "display"),
            (root / name / "predictions.jsonl", "predictions"),
            (root / name / "display.json", "overlay"),
        ):
            if fingerprint(path) != m["trials"][name][key]:
                raise ValueError(f"Changed input {path}")
        args = (
            root,
            source,
            original["inputs"][name],
            c,
            ch,
            n,
            len(chapters),
            original["tracking"]["voxel"],
        )
        tasks.append((folder / f"{n:03}.mp4", args))
    lines = []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for path in pool.map(segment, tasks):
            print("Encoded", path, flush=True)
            lines.append(f"file '{path}'")
    cursor = sum(c.get("active_frames", c["frames"]) for c in m["cases"])
    for label, card in results(m):
        chapters.append(dict(start_s=round(cursor / FPS, 3), trial="summary", name=label))
        cv.imwrite(str(root / (label.lower() + ".png")), card)
        encode(folder / f"{label}.mp4", repeat(card, 8 * FPS))
        lines.append(f"file '{label}.mp4'")
        cursor += 8 * FPS
    concatenate(root, folder, lines, chapters, cursor)
