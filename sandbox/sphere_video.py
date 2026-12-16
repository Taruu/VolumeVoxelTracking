"""Render the four synchronized feeds, observed voxels and offline joint errors."""

import json
import subprocess
from collections import deque
from functools import lru_cache

import cv2 as cv
import numpy as np

from .common import read
from .human_demo import CORNERS, FACES, GRAY, INK, MINT, WHITE, title
from .sphere_bench import OUT, ROLES
from .sphere_cases import CACHE, requested_rate

PANEL = (39, 30, 22)
LINE = (71, 56, 45)
GOLD = (64, 188, 255)
RED = (123, 137, 255)
LAYOUTS = {
    "near-45": "Front + diagonal",
    "side-90": "Front + side",
    "corners-90": "Adjacent corners",
    "opposite-180": "Opposite corners",
}
MOTIONS = {
    "sport": "High knees, squat and jump",
    "turn": "Full turn with arms extended",
    "bed": "Sit on the bed and recline",
    "floor": "Lie down, roll and stand",
    "wall": "Walk behind a partition",
    "exit": "Leave all views and return",
}
REELS = ["opposite-180", "near-45", "corners-90", "side-90", "side-90", "side-90"]
RECORDED = {
    "dance": "Dance and pirouette",
    "stool": "Sit on a high stool and stand",
    "jumps": "Turning jumps",
}
ADDITIONAL = {
    **RECORDED,
    "supine": "Heel slides on the bed",
    "blanket": "The same moves under a quilt",
}


def page(tag, heading):
    img = np.full((1080, 1920, 3), INK, np.uint8)
    title(img, tag, 46, 29, 21, MINT, True)
    title(img, heading, 44, 69, 46, WHITE, True)
    title(
        img,
        "VOLUME VOXEL TRACKING     /     SYNTHETIC LAB",
        1876,
        31,
        20,
        GRAY,
        True,
        True,
    )
    cv.line(img, (46, 151), (1874, 151), LINE, 2)
    return img


def intro(settings):
    img = page(
        "DUAL STEREO    /    SIX SCRIPTED MOVES",
        "Can eight virtual trackers follow a moving body?",
    )
    title(
        img,
        "Each layout uses two stereo pairs. Each pair has a 20 cm baseline and looks toward the middle of the room.",
        46,
        190,
        30,
    )
    for i, (name, label) in enumerate(LAYOUTS.items()):
        x = 46 + 464 * i
        cv.rectangle(img, (x, 285), (x + 436, 805), PANEL, -1)
        title(img, label, x + 24, 305, 31, WHITE, True)
        title(img, name.split("-")[-1] + "°", x + 410, 310, 25, MINT, True, True)
        center = np.array([x + 218, 555])
        cv.rectangle(img, center - 172, center + 172, LINE, 2)
        for a, b, c in settings["layouts"][name]:
            p = center + np.rint([a * 62, c * 62]).astype(int)
            vec = (center - p) / np.linalg.norm(center - p)
            side = np.array([-vec[1], vec[0]])
            cv.arrowedLine(
                img,
                p,
                np.rint(center - vec * 26).astype(int),
                (143, 155, 108),
                2,
                cv.LINE_AA,
                tipLength=0.1,
            )
            for sign in (-1, 1):
                cv.circle(
                    img,
                    np.rint(p + side * sign * 10).astype(int),
                    7,
                    MINT,
                    -1,
                    cv.LINE_AA,
                )
        cv.circle(img, center, 13, WHITE, 2, cv.LINE_AA)
        title(img, "FRONT", x + 182, 752, 19, GRAY, True)
    title(
        img,
        "The same six moves repeat in each layout. A hit requires the correct joint within 10 cm of its true position.",
        46,
        858,
        30,
        WHITE,
        True,
    )
    title(
        img,
        "Pose references     /     MPI-INF-3DHP and SLP      •      Original simulated motions      •      VRChat body roles, positions only",
        46,
        941,
        24,
        GRAY,
    )
    return img


@lru_cache(maxsize=3)
def ball(color):
    y, x = np.mgrid[-16:17, -16:17] / 15
    z = np.sqrt(np.clip(1 - x * x - y * y, 0, 1))
    diffuse = np.clip(0.42 * z - 0.31 * x - 0.45 * y + 0.45, 0.28, 1)
    spec = np.exp(-((x + 0.32) ** 2 + (y + 0.4) ** 2) * 14)
    rgb = np.clip(
        np.array(color) * diffuse[:, :, None] + 180 * spec[:, :, None], 0, 255
    ).astype(np.uint8)
    return rgb, z > 0


def marker(img, point, color):
    x, y = point
    if 17 <= x < img.shape[1] - 17 and 17 <= y < img.shape[0] - 17:
        cv.circle(img, point, 16, INK, -1, cv.LINE_AA)
        rgb, m = ball(color)
        img[y - 16 : y + 17, x - 16 : x + 17][m] = rgb[m]


TINTS = (
    (
        np.linspace([170, 98, 50], [241, 193, 123], 32)[:, None, :]
        * np.array([0.8, 0.55, 1])[None, :, None]
    )
    .astype(int)
    .tolist()
)


def map3d(img, stick, cloud, frame, row, motion, size, graph, roles=ROLES):
    # Fixed world-space framing even when no cameras can see the subject.
    origin, scale, yaw, pitch = {
        "dance": ([0.26, 0.98, 0.46], 210, 23, 17),
        "stool": ([-0.25, 0.90, 0], 268, 25, 17),
        "jumps": ([0, 1.15, 0.22], 239, 22, 17),
        "supine": ([0, 0.66, -1.25], 257, 62, 38),
        "blanket": ([0, 0.66, -1.25], 257, 62, 38),
        "exit": ([1.07, 0.87, 1.12], 226, -17, 24),
        "wall": ([0.62, 0.9, 0], 245, 15, 19),
        "bed": ([0, 0.84, -0.35], 296, 55, 17),
        "floor": ([0, 0.78, 0], 269, 28, 38),
        "sport": ([0, 1.02, 0], 278, 30, 18),
    }.get(motion, ([0, 0.85, 0], 308, 25, 18))
    y, p = np.radians([yaw, pitch])
    c, s, cp, sp = np.cos(y), np.sin(y), np.cos(p), np.sin(p)
    mat = np.array([[c, 0, s], [-s * sp, -cp, c * sp]])

    def proj(points):
        return np.rint(
            (np.asarray(points) - origin) @ mat.T * scale * 0.83 + [272, 310]
        ).astype(np.int32)

    for k in range(-10, 16):
        for ends in [
            [[-2, 0, k * 0.2], [3, 0, k * 0.2]],
            [[k * 0.2, 0, -2], [k * 0.2, 0, 3]],
        ]:
            cv.line(img, *proj(ends), LINE if not k else (54, 44, 33), 1, cv.LINE_AA)
    stick[:] = img
    draw_skeleton(stick, row, proj, graph)
    fresh = [v for v in cloud if v[6] == 0]
    points = np.array([v[2:5] for v in fresh])
    if len(points):
        depth = (points - origin) @ [-s * cp, sp, c * cp]
        order = np.argsort(depth)
        cube = proj(points[order, None, :] + CORNERS[None, :, :] * size * 0.96)
        shades = [TINTS[k] for k in np.clip(15 + depth[order] * 22, 0, 31).astype(int)]
        if any(len(v) > 7 and v[7] for v in fresh):
            bgr = np.array([(v[7] or [150, 155, 165])[::-1] for v in fresh])[order]
            shades = (
                (bgr[:, None, :] * np.array([0.88, 0.62, 1.0])[None, :, None])
                .astype(int)
                .tolist()
            )
        for poly, colors in zip(cube, shades, strict=True):
            for idx, side in enumerate(
                FACES if yaw < 0 else [FACES[0], [0, 1, 3, 2], FACES[2]]
            ):
                cv.fillConvexPoly(img, poly[side], colors[idx], cv.LINE_AA)
    for i, role in enumerate(roles):
        track = row["spheres"][role]
        ref = proj(frame["reference"][i])
        pt = proj(track["position"])
        if track["state"] != "lost":
            cv.line(img, pt, ref, WHITE, 1, cv.LINE_AA)
            if track["state"] == "predicted":
                cv.circle(img, pt, 14, GOLD, 3, cv.LINE_AA)
            else:
                marker(img, pt, MINT if frame["error_cm"][i] <= 10 else RED)
    for pt in proj(frame["reference"]):
        cv.drawMarker(img, pt, INK, cv.MARKER_CROSS, 13, 5, cv.LINE_AA)
        cv.drawMarker(img, pt, WHITE, cv.MARKER_CROSS, 13, 2, cv.LINE_AA)
    title(img, f"{len(points):,} fresh voxels", 16, 12, 20, GRAY)
    if not sum(frame["pixels"]):
        title(img, "Reference only", 526, 12, 20, GOLD, True, True)


def draw_skeleton(img, row, project, graph):
    """Connect only solver outputs. Missing endpoints suppress the affected segment."""
    nodes = [row["spheres"][seed[0]] for seed in graph["nodes"]]
    pts = project([node["position"] for node in nodes])
    for a, b in graph["links"]:
        states = {nodes[i]["state"] for i in (a, b)}
        if "lost" in states:
            continue
        cv.line(img, pts[a], pts[b], INK, 12, cv.LINE_AA)
        cv.line(
            img, pts[a], pts[b], GOLD if "predicted" in states else WHITE, 6, cv.LINE_AA
        )
    for (name, *_), pt, node in zip(graph["nodes"], pts, nodes, strict=True):
        if node["state"] == "lost":
            continue
        radius = 23 if name == "head" else 10 if name in ROLES else 6
        color = (
            GOLD
            if node["state"] == "predicted"
            else (255, 196, 104)
            if name in ROLES
            else WHITE
        )
        if node.get("rgb") and node["state"] != "predicted":
            color = tuple(node["rgb"][::-1])
        cv.circle(img, pt, radius + 2, INK, -1, cv.LINE_AA)
        cv.circle(
            img,
            pt,
            radius,
            color,
            3 if node["state"] == "predicted" or name == "head" else -1,
            cv.LINE_AA,
        )
    if all(node["state"] == "lost" for node in nodes):
        title(img, "Tracking lost", 186, 245, 30, GOLD, True)
        title(img, "No connected points", 174, 299, 21, GRAY)


def reel(root, layout, motion, index, settings, extended=False, cloud_path=None):
    path = root / layout / motion
    source = CACHE / read(path / "case.json")["dataset"] / "input"
    data = read(path / ("extended.json" if extended else "evaluation.json"))
    roles = [r["role"] for r in data["roles"]]
    step = 1830 // len(roles)
    graph = read(
        (path if (path / "tracking.json").exists() else root) / "tracking.json"
    )["spheres"]
    frames = {f["frame"]: f for f in data["frames"]}
    fps = settings["simulation"]["fps"]
    history = deque(maxlen=fps)
    images = [cv.VideoCapture(str(source / f"{i}.avi")) for i in range(4)]
    base = page(
        f"{'CMU MOTION CAPTURE' if motion in RECORDED else 'SCRIPTED MOTION'}    /    {len(roles)} TRACKERS     •     {fps} FPS",
        (MOTIONS | ADDITIONAL)[motion],
    )
    title(
        base,
        LAYOUTS[layout] + "    /    " + layout.split("-")[-1] + "°",
        1875,
        84,
        29,
        WHITE,
        True,
        True,
    )
    title(base, "VOXELS AND JOINTS", 767, 171, 21, GRAY, True)
    title(base, "CONNECTED TRACKERS", 1336, 171, 21, GRAY, True)
    base[216:812, 767:1312] = PANEL
    base[216:812, 1336:1881] = PANEL
    for i, role in enumerate(roles):
        title(
            base,
            role.replace("_", " ").capitalize(),
            46 + step * i,
            822,
            21,
            GRAY,
            True,
        )
    for i, label in enumerate(["PAIR A    /    L + R", "PAIR B    /    L + R"]):
        title(base, label, 46, 171 + 304 * i, 20, MINT, True)
    for i, label in enumerate(
        ["Within 10 cm", "Over 10 cm", "Predicted", "True joint"]
    ):
        x = 60 + i * 177
        if i < 2:
            marker(base, (x, 782), [MINT, RED][i])
        if i == 2:
            cv.circle(base, (x, 782), 12, GOLD, 3, cv.LINE_AA)
        if i == 3:
            cv.drawMarker(base, (x, 782), WHITE, cv.MARKER_CROSS, 16, 2, cv.LINE_AA)
        title(base, label, x + 20, 769, 19)
    cv.line(base, (46, 908), (1876, 908), LINE, 2)
    for x, label in [
        (46, "MAP UPDATE"),
        (263, "IMAGES TO SPHERES"),
        (552, "WITH DECODE / BUDGET"),
        (906, "CPU  •  ONE CORE  /  1 s"),
        (1240, "WITHIN 10 cm"),
        (1490, "CLIP SCORE"),
    ]:
        title(base, label, x, 923, 19, GRAY, True)
    title(base, f"{data['summary']['within10_pct']:.1f}%", 1490, 958, 32, MINT, True)
    try:
        with (
            open(path / "predictions.jsonl") as pred,
            open(cloud_path or path / "voxels.jsonl") as vox,
        ):
            for n, (line, cloud) in enumerate(zip(pred, vox, strict=True)):
                cams = [cap.read()[1] for cap in images]
                if n not in frames:
                    continue
                row = json.loads(line)
                f = frames[n]
                img = base.copy()
                for j, cam in enumerate(cams):
                    x = 46 + 352 * (j % 2)
                    y = 213 + 304 * (j // 2)
                    img[y : y + 246, x : x + 328] = cv.resize(
                        cam, (328, 246), interpolation=cv.INTER_AREA
                    )
                    if j % 2 == 0:
                        title(
                            img,
                            f"{row['pair_observations'][j // 2]} observations",
                            726,
                            y - 42,
                            20,
                            GRAY,
                            right=True,
                        )
                map3d(
                    img[216:812, 767:1312],
                    img[216:812, 1336:1881],
                    json.loads(cloud),
                    f,
                    row,
                    motion,
                    settings["tracking"]["voxel"],
                    graph,
                    roles,
                )
                for i, (role, e) in enumerate(zip(roles, f["error_cm"], strict=True)):
                    state = row["spheres"][role]["state"]
                    text = f"{e:.1f} cm" if e is not None else state
                    color = (
                        (MINT if e <= 10 else RED)
                        if e is not None
                        else (GOLD if state == "predicted" else GRAY)
                    )
                    title(img, text, 46 + step * i, 853, 28, color, True)
                status = (
                    f"{f['visible_pairs']} of 2 pairs see the body"
                    if sum(f["pixels"])
                    else "Outside all views"
                )
                title(
                    img,
                    status,
                    1860,
                    230,
                    21,
                    GOLD if f["visible_pairs"] < 2 else GRAY,
                    True,
                    True,
                )
                measured = any(e is not None for e in f["error_cm"])
                title(
                    img,
                    f"{row['algorithm_ms']:.2f} ms" if measured else "No fix",
                    263,
                    958,
                    31,
                    WHITE if measured else GOLD,
                    True,
                )
                history.append(row["cpu_ms"])
                load = sum(history) / len(history) * fps / 10
                title(
                    img,
                    f"{row['voxel_ms'] + row['association_ms']:.2f} ms",
                    46,
                    958,
                    31,
                    WHITE,
                    True,
                )
                title(
                    img,
                    f"{row['total_ms']:.1f} / {1000 / fps:.1f} ms",
                    552,
                    958,
                    31,
                    RED if row["total_ms"] > 1000 / fps else WHITE,
                    True,
                )
                title(img, f"{load:.1f}%", 906, 958, 31, WHITE, True)
                cv.rectangle(img, (1025, 973), (1195, 987), LINE, -1)
                cv.rectangle(
                    img,
                    (1025, 973),
                    (1025 + round(min(load, 100) * 1.7), 987),
                    MINT if load < 100 else RED,
                    -1,
                )
                title(img, f"{f['within10']} / {len(roles)}", 1240, 958, 31, MINT, True)
                title(
                    img,
                    f"{f['t'] - data['frames'][0]['t']:.2f} s",
                    1876,
                    958,
                    31,
                    GRAY,
                    False,
                    True,
                )
                cv.line(img, (46, 1030), (1874, 1030), LINE, 5)
                cv.line(
                    img,
                    (46, 1030),
                    (46 + int(1828 * (n - min(frames) + 1) / len(frames)), 1030),
                    MINT,
                    5,
                )
                yield img
    finally:
        for cap in images:
            cap.release()


def scores(rows):
    img = page(
        "RESULTS    /    ALL LAYOUTS", "How often did each tracker land within 10 cm?"
    )
    title(
        img,
        "Share of all joint samples. Each role is scored separately. Predictions and losses count as misses.",
        46,
        195,
        30,
    )
    table = {(r["layout"], r["motion"]): r["within10_pct"] for r in rows}
    for j, key in enumerate(MOTIONS):
        x = 453 + j * 239
        title(
            img,
            ["Exercise", "Turn", "Bed", "Floor", "Wall", "Exit"][j],
            x + 24,
            295,
            29,
            GRAY,
            True,
        )
        best = max(table[k, key] for k in LAYOUTS)
        for i, k in enumerate(LAYOUTS):
            y = 360 + i * 107
            v = table[k, key]
            if j == 0:
                title(
                    img,
                    LAYOUTS[k] + "   " + k.split("-")[-1] + "°",
                    44,
                    y + 22,
                    29,
                    WHITE,
                    True,
                )
            cv.rectangle(img, (x, y), (x + 220, y + 89), PANEL, -1)
            cv.rectangle(
                img,
                (x, y + 83),
                (x + round(2.2 * v), y + 89),
                MINT if v == best else GRAY,
                -1,
            )
            title(
                img, f"{v:.1f}%", x + 23, y + 18, 36, MINT if v == best else WHITE, True
            )
    title(
        img,
        "Green marks the highest score for each move. Camera height and distance also vary by layout.",
        46,
        826,
        27,
        GRAY,
    )
    exits = [r for r in rows if r["motion"] == "exit"]
    count = sum(r["recovery_s"] is not None for r in exits)
    title(
        img,
        f"After leaving all views, {count} of {len(exits)} layouts recovered six accurate joints before the clip ended.",
        46,
        920,
        34,
        GOLD,
        True,
    )
    return img


def timing(d):
    img = page(
        "PERFORMANCE    /    CPU REPLAY", "How much time did the voxel map take?"
    )
    title(
        img,
        f"{d['cpu']}     /     {d['frames']:,} frames after calibration     /     {d['fps']} fps",
        46,
        193,
        30,
    )
    for x, h in [(46, "STAGE"), (765, "AVERAGE"), (1020, "95TH PERCENTILE")]:
        title(img, h, x, 298, 21, GRAY, True)
    for i, (key, label) in enumerate(
        [
            ("filter", "Foreground filter"),
            ("stereo", "Stereo matching for both pairs"),
            ("voxel", "Voxel clustering"),
            ("association", "Persistent update and association"),
            ("sphere", "Body spheres"),
            ("total", "Full replay including decode"),
        ]
    ):
        y = 358 + i * 84
        color = MINT if key in ("voxel", "association") else WHITE
        title(img, label, 46, y, 30, color, True)
        for x, metric in [(933, "mean_ms"), (1225, "p95_ms")]:
            title(
                img, f"{d['stages'][key][metric]:.2f} ms", x, y, 30, color, True, True
            )
        cv.line(img, (46, y + 56), (1224, y + 56), LINE)
    cv.rectangle(img, (1300, 290), (1874, 838), PANEL, -1)
    title(img, "MAP UPDATE", 1344, 343, 23, MINT, True)
    title(img, f"{d['stages']['map']['mean_ms']:.2f} ms", 1340, 390, 77, WHITE, True)
    title(img, "Clustering and association", 1344, 495, 27, GRAY)
    title(
        img,
        f"{d['stages']['map']['budget_pct']:.1f}% of the frame interval",
        1344,
        575,
        31,
        MINT,
        True,
    )
    title(img, f"{d['late']} late frames in replay", 1344, 650, 28, WHITE)
    title(img, f"{d['peak_mib']:.1f} MiB peak replay memory", 1344, 713, 28, WHITE)
    title(
        img,
        "These times exclude simulation, file export and video rendering. Live capture and VR output remain untested.",
        46,
        925,
        27,
        GRAY,
    )
    return img


def comparison(current, other=None):
    img = page(
        "COMPUTE LATENCY   /   CPU REPLAY", "When are the tracker positions ready?"
    )
    title(
        img,
        "Latency uses frames with at least one measured body sphere. CPU load and deadlines include every active frame.",
        46,
        182,
        26,
    )
    groups = sorted([current, other] if other else [current], key=lambda v: v["fps"])
    for j, d in enumerate(groups):
        x = 46 + j * 930
        cv.rectangle(img, (x, 262), (x + 896, 875), PANEL, -1)
        title(img, f"{d['fps']} fps", x + 36, 291, 46, WHITE, True)
        title(
            img,
            f"{d['stages']['cpu']['budget_pct']:.1f}% of one CPU core",
            x + 850,
            306,
            30,
            MINT,
            True,
            True,
        )
        for col, label in zip([478, 663, 851], ["MEAN", "P95", "WORST"]):
            title(img, label, x + col, 398, 21, GRAY, True, True)
        group = d["latency"]["any_measured"]
        for i, (key, label) in enumerate(
            [
                ("fit", "Sphere fitting only"),
                ("images_to_spheres", "Decoded images to pose"),
                ("decode_to_spheres", "Including decode"),
            ]
        ):
            y = 450 + i * 68
            color = MINT if i == 1 else WHITE
            title(img, label, x + 35, y, 26, color, True)
            for col, k in zip([478, 663, 851], ["mean_ms", "p95_ms", "max_ms"]):
                text = f"{group[key][k]:.2f} ms" if group["frames"] else "—"
                title(img, text, x + col, y, 26, color, True, True)
        cv.line(img, (x + 35, 662), (x + 848, 662), LINE, 2)
        title(
            img,
            f"{d['late']} of {d['frames']:,} frames exceeded {1000 / d['fps']:.2f} ms",
            x + 35,
            697,
            29,
            GOLD if d["late"] else WHITE,
            True,
        )
        title(
            img,
            f"{d['within10_pct']:.1f}% of joint samples within 10 cm",
            x + 35,
            779,
            28,
            WHITE,
        )
    title(
        img,
        "Camera exposure, USB transfer, output transport and display latency are outside this test.",
        46,
        934,
        27,
        GRAY,
    )
    return img


def motion_card(reports):
    img = page(
        "MOVEMENT LATENCY    /    HIGH STEPS AND JUMP",
        "How long after the foot moves does the tracker follow?",
    )
    title(
        img,
        "We timed each foot crossing 10 cm above its resting height, then waited for the map and sphere to cross that level.",
        46,
        185,
        26,
    )
    for x, label in [
        (46, "OUTPUT"),
        (460, "MEDIAN RESPONSE    /    INCLUDES DECODE AND QUEUE"),
        (1340, "P95"),
        (1610, "DETECTED"),
    ]:
        title(img, label, x, 294, 21, GRAY, True)
    for j, d in enumerate(reports):
        for i, key in enumerate(["voxel", "sphere"]):
            s = d[key]
            y = 370 + j * 236 + 94 * i
            color = (255, 196, 104) if i == 0 else MINT
            title(
                img,
                f"{d['fps']} fps    /    " + ["Voxel map", "Foot sphere"][i],
                46,
                y,
                32,
                WHITE,
                True,
            )
            stats = s["replay_response_ms"]
            if stats:
                width = round(max(0, min(1, stats["median"] / 120)) * 710)
                cv.rectangle(img, (460, y + 9), (1170, y + 35), LINE, -1)
                cv.rectangle(img, (460, y + 9), (460 + width, y + 35), color, -1)
                title(img, f"{stats['median']:.1f} ms", 485 + width, y, 31, color, True)
                title(img, f"{stats['p95']:.1f} ms", 1340, y, 31, WHITE, True)
            title(
                img,
                f"{s['events'] - s['missed']} / {s['events']}",
                1610,
                y,
                31,
                WHITE,
                True,
            )
    title(
        img,
        "The map uses the lowest visible points under each leg. The sphere uses the estimated foot position.",
        46,
        865,
        26,
        GRAY,
    )
    title(
        img,
        "Simulated timing includes frame sampling and measured processing. Camera hardware and display delay are excluded.",
        46,
        941,
        26,
        GRAY,
    )
    return img


def video_command(temp, fps):
    return [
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


def run(root=OUT):
    cv.setNumThreads(1)
    manifest = read(root / "manifest.json")
    if not manifest["complete"]:
        raise ValueError("Incomplete benchmark")
    settings = manifest["settings"]
    fps = settings["simulation"]["fps"]
    temp = root / "report.partial.mp4"
    with subprocess.Popen(video_command(temp, fps), stdin=subprocess.PIPE) as encoder:

        def hold(img, seconds):
            for _ in range(seconds * fps):
                encoder.stdin.write(img)

        hold(intro(settings), 4)
        for i, (layout, motion) in enumerate(zip(REELS, MOTIONS, strict=True)):
            print(layout, motion, flush=True)
            for j, img in enumerate(reel(root, layout, motion, i, settings)):
                if i == 0 and j == round(1.17 * fps):
                    cv.imwrite(str(root / "preview.jpg"), img)
                encoder.stdin.write(img)
        hold(scores(manifest["results"]), 7)
        current = read(root / "compute.json")
        hold(timing(current), 6)
        other = None
        if fps == 30 and (OUT / "compute.json").exists():
            previous = read(OUT / "manifest.json")
            config = previous["settings"]
            config["simulation"]["fps"] = fps
            if (
                previous["complete"]
                and previous["engine"] == manifest["engine"]
                and config == settings
                and previous["cpu"] == current["cpu"]
                and read(OUT / "tracking.json") == read(root / "tracking.json")
            ):
                other = read(OUT / "compute.json")
        summary = comparison(current, other)
        cv.imwrite(str(root / "comparison.png"), summary)
        hold(summary, 7)
        reports = [read(root / "motion.json")]
        if other:
            reports.insert(0, read(OUT / "motion.json"))
        lag = motion_card(reports)
        cv.imwrite(str(root / "movement.png"), lag)
        hold(lag, 8)
    if encoder.returncode:
        raise RuntimeError("Encoder failed")
    temp.replace(root / "report.mp4")


if __name__ == "__main__":
    rate = requested_rate()
    run(OUT if rate == 18 else OUT.with_name(f"spheres-{rate}"))
