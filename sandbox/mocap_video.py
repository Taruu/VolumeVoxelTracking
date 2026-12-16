"""One real-speed movie from the timed mocap trials and a verified voxel replay."""

import argparse
import json
import subprocess
from collections import deque
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2 as cv
import numpy as np

from .common import ROOT, read
from .evaluation import predictions
from .human_demo import CORNERS, FACES, GRAY, INK, MINT, WHITE, title
from .mocap_bench import FPS, map_to_trackers
from .optimization import signal
from .runner import fingerprint
from .sphere_bench import LOWER
from .sphere_cases import CACHE
from .sphere_video import GOLD, LINE, PANEL, RED, marker, video_command

MOVES = {
    "dance": "Dance and pirouette",
    "stool": "Sit and stand",
    "jumps": "Turning jumps",
    "kick": "Soccer kick",
    "jogstop": "Jog to a stop",
}
VIEWS = {
    "near-45": "Near cameras   /   45°",
    "corners-90": "High corners   /   90°",
    "side-90": "Front and side   /   90°",
    "opposite-180": "Opposite corners   /   180°",
}
BLUE = (255, 195, 106)
INTERVAL = 1000 / FPS


def page(tag, heading, right):
    img = np.full((1080, 1920, 3), INK, np.uint8)
    title(img, tag, 47, 30, 21, MINT, True)
    title(img, heading, 44, 64, 51, WHITE, True)
    title(img, "VOLUME VOXEL TRACKING", 1874, 30, 20, GRAY, True, True)
    title(img, right, 1874, 78, 32, WHITE, True, True)
    cv.line(img, (48, 150), (1872, 150), LINE, 2)
    return img


def projection(frames, rows, width, height, angle=31):
    # Frame the whole trial once. Evaluation labels affect only the offline view.
    yaw, pitch = np.radians([angle, 16])
    c, s, cp, sp = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
    basis = np.array([[c, 0, -s], [-s * sp, -cp, -c * sp]])
    depth = np.array([s * cp, sp, c * cp])
    refs = np.array([f["reference"] for f in frames])
    estimates = [
        pt["position"]
        for f in frames
        for pt in rows[f["frame"]]["spheres"].values()
        if pt["state"] != "lost"
    ]
    bounds = (
        np.vstack(
            (
                refs.reshape(-1, 3),
                refs[:, 0] + [0, 0.98, 0],
                np.asarray(estimates).reshape(-1, 3),
            )
        )
        @ basis.T
    )
    low, high = bounds.min(0), bounds.max(0)
    scale = min((np.array([width, height]) - [120, 74]) / (high - low))
    center = (high + low) / 2

    def project(xyz):
        return np.rint(
            (np.asarray(xyz) @ basis.T - center) * scale + [width / 2, height / 2]
        ).astype(np.int32)

    floor = np.full((height, width, 3), PANEL, np.uint8)
    for k in np.arange(-4, 4.1, 0.25):
        for segment in ([[-4, 0, k], [4, 0, k]], [[k, 0, -4], [k, 0, 4]]):
            cv.line(
                floor,
                *project(segment),
                LINE if k == 0 else (56, 44, 32),
                1,
                cv.LINE_AA,
            )
    return floor, project, depth


def status(error, state):
    if error is None:
        return GOLD if state == "predicted" else GRAY
    return MINT if error <= 10 else RED


def scene(view, cloud, row, frame, tracking, cover=False):
    floor, project, depth = view
    img = floor.copy()
    fresh = [v for v in cloud if v[6] == 0]
    if fresh:
        points = np.array([v[2:5] for v in fresh])
        order = np.argsort(points @ depth)
        cubes = project(points[order, None] + CORNERS * tracking["voxel"])
        colors = np.array([(v[7] or [150, 155, 165])[::-1] for v in fresh])[order]
        if not cover:
            colors = colors * 0.44 + [119, 88, 42]
        shades = (colors[:, None, :] * np.array([0.85, 0.58, 1])[None, :, None]).astype(
            int
        )
        for faces, palette in zip(
            np.ascontiguousarray(cubes[:, FACES]), shades.tolist(), strict=True
        ):
            for face, color in zip(faces, palette):
                cv.fillConvexPoly(img, face, color, cv.LINE_AA)
    nodes = [row["spheres"][r] for r in LOWER]
    pts = project([v["position"] for v in nodes])
    refs = project(frame["reference"])
    for a, b in tracking["spheres"]["links"]:
        states = {nodes[i]["state"] for i in (a, b)}
        if "lost" in states:
            continue
        cv.line(img, pts[a], pts[b], INK, 11, cv.LINE_AA)
        cv.line(
            img, pts[a], pts[b], GOLD if "predicted" in states else WHITE, 5, cv.LINE_AA
        )
    for i, (pt, node) in enumerate(zip(pts, nodes)):
        if node["state"] == "lost":
            continue
        if not cover:
            cv.line(img, pt, refs[i], WHITE, 1, cv.LINE_AA)
        if node["state"] == "predicted":
            cv.circle(img, pt, 14, GOLD, 4, cv.LINE_AA)
        else:
            marker(img, pt, status(frame["error_cm"][i], node["state"]))
    if not cover:
        for pt in refs:
            cv.drawMarker(img, pt, INK, cv.MARKER_CROSS, 15, 5, cv.LINE_AA)
            cv.drawMarker(img, pt, WHITE, cv.MARKER_CROSS, 15, 2, cv.LINE_AA)
    return img, len(fresh)


def intro(manifest, hero):
    img = page(
        "MOTION CAPTURE    /    CPU BENCHMARK",
        "Five virtual trackers",
        "30 FPS    /    1× speed",
    )
    img[196:990, 950:1872] = hero
    title(img, "From four cameras", 46, 247, 74, WHITE, True)
    title(img, "to five points", 46, 335, 74, MINT, True)
    title(img, "Hip, left and right knees, left and right feet", 48, 470, 32)
    count = len(manifest["inputs"])
    facts = [
        (
            "INPUT",
            f"Two simulated stereo pairs at {manifest.get('resolution', '720p')}",
        ),
        ("MOTION", f"CMU motion   /   {count} trials"),
        ("TIMING", "Engine only, before video rendering"),
    ]
    for i, (label, text) in enumerate(facts):
        y = 635 + i * 95
        cv.line(img, (48, y - 25), (880, y - 25), LINE)
        title(img, label, 48, y, 22, BLUE, True)
        title(img, text, 220, y - 6, 28)
    return img


def dashboard(case, number, count, source, resolution, heading, layout):
    img = page(
        f"TRIAL  {number:02} / {count:02}      •      CMU  {source}      •      1× REPLAY",
        heading,
        layout,
    )
    title(img, "PAIR A + B    /    LEFT VIEWS", 48, 175, 21, GRAY, True)
    title(img, f"4 × {resolution}{FPS}", 608, 175, 21, WHITE, True, True)
    title(img, "VOXELS  +  TRACKERS", 632, 175, 21, GRAY, True)
    title(img, "ENGINE TIME", 1360, 175, 21, GRAY, True)
    title(img, "PER CAMERA SET", 1872, 175, 21, GRAY, True, True)
    img[222:535, 1360:1872] = PANEL
    title(img, "Decoded images to trackers", 1384, 238, 24)
    for i, label in enumerate(
        ["Voxel update + fit", "Five-point fit only", "CPU cores at 30 Hz"]
    ):
        title(img, label, 1384, 391 + i * 43, 23)
    title(img, "POSITION ERROR", 1360, 567, 21, GRAY, True)
    for i, name in enumerate(LOWER):
        y = 622 + i * 51
        title(img, name.replace("_", " ").capitalize(), 1360, y, 26)
        cv.line(img, (1360, y + 42), (1872, y + 42), LINE)
    for i, (x, label) in enumerate(
        [
            (64, "Within 10 cm"),
            (293, "Over 10 cm"),
            (510, "Predicted"),
            (706, "Reference joint"),
        ]
    ):
        if i < 2:
            marker(img, (x, 927), [MINT, RED][i])
        elif i == 2:
            cv.circle(img, (x, 927), 12, GOLD, 3, cv.LINE_AA)
        else:
            cv.drawMarker(img, (x, 927), WHITE, cv.MARKER_CROSS, 17, 3, cv.LINE_AA)
        title(img, label, x + 23, 911, 24)
    title(img, "Clip points within 10 cm", 1360, 911, 24, GRAY)
    title(img, f"{case['within10_pct']:.1f}%", 1872, 905, 31, WHITE, True, True)
    title(
        img,
        "Engine timing excludes file decoding, scoring and video rendering.",
        48,
        994,
        22,
        GRAY,
    )
    return img


def telemetry(img, row, frame, history):
    ms = row["algorithm_ms"]
    tint = MINT if ms <= INTERVAL else RED
    title(img, f"{ms:.2f} ms", 1381, 270, 49, tint, True)
    title(img, f"/ {INTERVAL:.2f} ms", 1848, 291, 25, GRAY, True, True)
    cv.rectangle(img, (1385, 348), (1847, 358), LINE, -1)
    cv.rectangle(
        img, (1385, 348), (1385 + round(462 * min(ms / INTERVAL, 1)), 358), tint, -1
    )
    history.append(row["engine_cpu_ms"])
    for i, text in enumerate(
        (
            f"{map_to_trackers(row):.2f} ms",
            f"{row['sphere_ms']:.2f} ms",
            f"{np.mean(history) / INTERVAL:.2f}",
        )
    ):
        title(img, text, 1848, 389 + i * 43, 25, BLUE, True, True)
    title(
        img,
        f"{frame['within10']} / 5 within 10 cm",
        1872,
        567,
        21,
        MINT if frame["within10"] == 5 else WHITE,
        True,
        True,
    )
    for i, (role, error) in enumerate(zip(LOWER, frame["error_cm"], strict=True)):
        state = row["spheres"][role]["state"]
        text = f"{error:.1f} cm" if error is not None else state
        title(img, text, 1872, 622 + i * 51, 26, status(error, state), True, True)


def accuracy(manifest, cases):
    quality = manifest["precision"]
    img = page(
        "RESULTS    /    POSITION ACCURACY",
        "Tracker accuracy by movement",
        f"{quality['samples']:,} samples",
    )
    title(
        img,
        "Share of points measured within 10 cm. Predictions and lost points count as misses.",
        48,
        188,
        31,
    )
    layouts = list(dict.fromkeys(c["layout"] for c in cases))
    motions = list(dict.fromkeys(c["motion"] for c in cases))
    scores = {(c["layout"], c["motion"]): c["within10_pct"] for c in cases}
    width = 1420 // len(layouts)
    for i, layout in enumerate(layouts):
        x = 450 + i * width
        title(img, VIEWS[layout], x, 296, 23, BLUE, True)
        for j, motion in enumerate(motions):
            y = 365 + j * 92
            if i == 0:
                title(img, MOVES[motion], 48, y, 31, WHITE, True)
            pct = scores[layout, motion]
            bar = width - 162
            cv.rectangle(img, (x, y + 13), (x + bar, y + 29), LINE, -1)
            cv.rectangle(
                img, (x, y + 13), (x + round(bar * pct / 100), y + 29), MINT, -1
            )
            title(img, f"{pct:.1f}%", x + width - 33, y, 31, WHITE, True, True)
    cv.line(img, (48, 836), (1872, 836), LINE, 2)
    for i, (metric, label) in enumerate(
        (
            ("within10_pct", "of points within 10 cm"),
            ("all_within10_pct", "of frames with all five within 10 cm"),
            ("lost_pct", "of points lost"),
        )
    ):
        x = [48, 660, 1440][i]
        title(img, f"{quality[metric]:.1f}%", x, 865, 53, MINT, True)
        title(img, label, x, 948, 28)
    return img


def performance(manifest):
    timing = manifest["timing"][0]
    workers = {0: "Auto workers", 1: "One worker", 2: "Two workers"}[timing["workers"]]
    img = page(
        "RESULTS    /    ENGINE ONLY",
        "Processing time per four-camera set",
        f"{timing['frames']:,} sets   /   {workers}",
    )
    title(img, manifest["cpu"], 48, 187, 29)
    title(
        img,
        f"Replay build   /   {manifest['binary'][:12]}",
        1872,
        190,
        25,
        GRAY,
        right=True,
    )
    for x, label in [
        (48, "TIMED WORK"),
        (942, "MEDIAN"),
        (1180, "P95"),
        (1420, "MAXIMUM"),
    ]:
        title(img, label, x, 305, 22, GRAY, True, x != 48)
    stages = [
        ("sphere", "Fit five points from the voxel snapshot"),
        ("map_to_trackers", "Voxel clustering, association and fit"),
        ("core", "Full engine from decoded images"),
    ]
    for i, (key, label) in enumerate(stages):
        y = 384 + i * 105
        tint = MINT if key == "core" else WHITE
        title(img, label, 48, y, 32, tint, True)
        for j, metric in enumerate(("p50", "p95", "max")):
            ms = timing[f"{key}_{metric}_ms"]
            title(img, f"{ms:.2f} ms", 942 + 239 * j, y, 32, tint, True, True)
        cv.line(img, (48, y + 69), (1420, y + 69), LINE)
    img[295:664, 1480:1872] = PANEL
    title(img, "ENGINE CPU LOAD", 1510, 331, 23, BLUE, True)
    title(img, f"{timing['engine_cpu_cores']:.2f}", 1507, 389, 77, MINT, True)
    title(img, "average CPU cores", 1510, 505, 29)
    title(img, f"at {FPS} updates per second", 1510, 549, 26, GRAY)
    title(
        img,
        f"{timing['core_late']:,} of {timing['frames']:,} engine updates exceeded the {INTERVAL:.2f} ms frame interval.",
        48,
        736,
        39,
        WHITE,
        True,
    )
    title(
        img,
        "The rows overlap. P95 is the 95th percentile. Timing excludes decoding, scoring, rendering and display.",
        48,
        824,
        27,
        GRAY,
    )
    cv.line(img, (48, 934), (1872, 934), LINE)
    title(
        img,
        "The data used in this project was obtained from mocap.cs.cmu.edu. The database was created with funding from NSF EIA-0196217.",
        48,
        973,
        22,
        GRAY,
    )
    return img


def trial(root, binary, manifest, case, number, count):
    key = case["layout"] + "/" + case["motion"]
    source = manifest["inputs"][key]
    data = CACHE / source["dataset"] / "input"
    work = root / key / str(case["workers"])
    tracking = read(work / "tracking.json")
    rows = predictions(work / "predictions.jsonl")
    frames = read(work / "evaluation.json")["frames"]
    view = projection(frames, rows, 704, 650)
    by_index = {f["frame"]: f for f in frames}
    # Pick a representative supported pose for the opening still.
    hero = max(frames, key=lambda f: (f["within10"], np.ptp(f["reference"], axis=0)[0]))
    history = deque(maxlen=FPS)
    sim = source["simulation"]
    layout = VIEWS.get(case["layout"], f"{sim['room'][0]} m room   /   {sim['angle']}°")
    base = dashboard(
        case,
        number,
        count,
        source["source_file"].split("__")[0],
        manifest.get("resolution", "720p"),
        source.get("title") or MOVES[case["motion"]],
        layout,
    )
    with TemporaryDirectory(dir=root) as tmp:
        pred, vox = Path(tmp) / "check.jsonl", Path(tmp) / "voxels.jsonl"
        subprocess.run(
            [binary, data, work / "tracking.json", "persistent", pred, vox], check=True
        )
        for measured, replay in zip(rows, predictions(pred), strict=True):
            if signal(measured) != signal(replay):
                raise ValueError(f"{key}: voxel replay changed tracker outputs")
        if number == 1:
            with vox.open() as clouds:
                points = json.loads(
                    next(v for i, v in enumerate(clouds) if i == hero["frame"])
                )
            for j, angle in enumerate(np.linspace(12, 50, 4 * FPS)):
                pose = projection([hero], rows, 922, 794, angle)
                still, _ = scene(
                    pose, points, rows[hero["frame"]], hero, tracking, cover=True
                )
                cover = intro(manifest, still)
                if j == 2 * FPS:
                    cv.imwrite(str(root / "cover.png"), cover)
                yield cover
        cameras = [cv.VideoCapture(str(data / f"{i}.avi")) for i in (0, 2)]
        try:
            active = 0
            with vox.open() as clouds:
                for row, cloud in zip(rows, clouds, strict=True):
                    views = [cap.read()[1] for cap in cameras]
                    if any(cam is None for cam in views):
                        raise ValueError(f"{key}: incomplete camera stream")
                    frame = by_index.get(row["frame"])
                    if frame is None:
                        continue
                    active += 1
                    img = base.copy()
                    for i, cam in enumerate(views):
                        y = 222 + 335 * i
                        width = round(315 * cam.shape[1] / cam.shape[0])
                        x = 48 + (560 - width) // 2
                        img[y : y + 315, x : x + width] = cv.resize(
                            cam, (width, 315), interpolation=cv.INTER_AREA
                        )
                        cv.rectangle(img, (60, y + 12), (96, y + 47), INK, -1)
                        title(img, "AB"[i], 69, y + 16, 20, WHITE, True)
                    points = json.loads(cloud)
                    img[222:872, 632:1336], fresh = scene(
                        view, points, row, frame, tracking
                    )
                    title(
                        img, f"{fresh:,} fresh voxels", 1336, 175, 21, WHITE, True, True
                    )
                    telemetry(img, row, frame, history)
                    cv.line(img, (48, 971), (1872, 971), LINE, 5)
                    cv.line(
                        img,
                        (48, 971),
                        (48 + round(1824 * active / len(frames)), 971),
                        MINT,
                        5,
                    )
                    title(
                        img,
                        f"FRAME   {active:03} / {len(frames):03}      •      {(active - 1) / FPS:.2f} s",
                        1872,
                        994,
                        22,
                        WHITE,
                        True,
                        True,
                    )
                    if number == 1 and frame is hero:
                        cv.imwrite(str(root / "preview.png"), img)
                    yield img
            if active != case["frames"]:
                raise ValueError(f"{key}: incomplete evaluation")
        finally:
            for cap in cameras:
                cap.release()


def render(root, binary):
    cv.setNumThreads(1)
    manifest = read(root / "manifest.json")
    if not manifest["complete"] or "cases" not in manifest:
        raise ValueError(
            "A completed mocap run with engine CPU measurements is required"
        )
    if manifest["binary"] != fingerprint(binary):
        raise ValueError("Reproduce the benchmark with the current replay binary first")
    cases = [r for r in manifest["cases"] if r["workers"] == manifest["workers"][0]]
    if "title" in next(iter(manifest["inputs"].values())):
        from .cmu_video import movie

        return movie(root, binary, manifest, cases)
    temp = root / "demo.partial.mp4"
    with subprocess.Popen(video_command(temp, FPS), stdin=subprocess.PIPE) as encoder:

        def hold(img, seconds):
            for _ in range(seconds * FPS):
                encoder.stdin.write(img)

        for i, case in enumerate(cases, 1):
            print("Rendering", case["layout"], case["motion"], flush=True)
            for img in trial(root, binary, manifest, case, i, len(cases)):
                encoder.stdin.write(img)
        for name, card, seconds in (
            ("accuracy", accuracy(manifest, cases), 7),
            ("performance", performance(manifest), 9),
        ):
            cv.imwrite(str(root / f"{name}.png"), card)
            hold(card, seconds)
    if encoder.returncode:
        raise RuntimeError("Demo encoding failed")
    temp.replace(root / "demo.mp4")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--binary", type=Path, default=ROOT / "build/release/replay")
    args = parser.parse_args()
    render(args.root, args.binary)
