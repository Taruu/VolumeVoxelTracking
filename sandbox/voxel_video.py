"""Real-speed camera, reconstruction and persistent-ID motion review."""

from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from textwrap import shorten

import cv2 as cv
import numpy as np

from .cmu_video import concatenate, encode
from .common import read
from .human_demo import CORNERS, FACES, GRAY, MINT, WHITE, title
from .mocap_video import BLUE, page
from .runner import fingerprint
from .sphere_video import GOLD, LINE, PANEL, RED
from .voxel_scenes import FPS, START
from .voxel_score import INTRO_SECONDS

W, H = 724, 668


def pct(x):
    return "—" if x is None else f"{x:.1f}%"


def view(clouds, bounds=None):
    # Frame the full motion once, so the camera never follows the reconstruction.
    points = np.vstack([v[::6, 1:4] for v in clouds])
    if not len(points):
        points = np.array([[-1, 0, -1], [1, 2, 1]])
    yaw, pitch = np.radians([29, 19])
    c, s, cp, sp = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
    basis = np.array([[c, 0, -s], [-s * sp, -cp, -c * sp]])
    depth = np.array([s * cp, sp, c * cp])
    low, high = np.percentile(points @ basis.T, [0.1, 99.9], axis=0)
    if bounds is not None and len(bounds):
        projected = np.asarray(bounds) @ basis.T
        low = np.minimum(low, projected.min(axis=0))
        high = np.maximum(high, projected.max(axis=0))
    scale = min((np.array([W, H]) - 90) / np.maximum(high - low, 0.5))

    def project(p):
        return np.rint(
            (np.asarray(p) @ basis.T - (low + high) / 2) * scale + [W / 2, H / 2]
        ).astype(np.int32)

    floor = np.full((H, W, 3), PANEL, np.uint8)
    for k in np.arange(-4, 4.1, 0.25):
        for segment in ([[-4, 0, k], [4, 0, k]], [[k, 0, -4], [k, 0, 4]]):
            cv.line(floor, *project(segment), LINE, 1, cv.LINE_AA)
    xmin, xmax = np.percentile(points[:, [0, 2]], [0.1, 99.9], axis=0)
    top_scale = min(390 / max(0.6, xmax[0] - xmin[0]), 270 / max(0.6, xmax[1] - xmin[1]))

    def above(p):
        return np.rint((p[:, [1, 3]] - (xmin + xmax) / 2) * top_scale + [225, 160]).astype(np.int32)

    return floor, project, depth, above


def volume(camera, cloud, pitch):
    floor, project, depth, _ = camera
    image = floor.copy()
    order = np.argsort(cloud[:, 1:4] @ depth)
    cubes = project(cloud[order, None, 1:4] + CORNERS * pitch)
    shades = (
        cloud[order, None, 4:7][:, :, ::-1] * np.array([0.78, 0.54, 1])[None, :, None]
    ).astype(int)
    for faces, colors in zip(np.ascontiguousarray(cubes[:, FACES]), shades.tolist(), strict=True):
        for face, color in zip(faces, colors):
            cv.fillConvexPoly(image, face, color, cv.LINE_AA)
    return image


def motion(camera, old, cloud):
    panel = np.full((320, 450, 3), PANEL, np.uint8)
    above = camera[-1]
    xy = above(cloud)
    if old is not None:
        _, a, b = np.intersect1d(old[:, 0], cloud[:, 0], return_indices=True)
        for start, end, status in zip(above(old[a]), xy[b], cloud[b, 7], strict=True):
            cv.line(panel, start, end, [GRAY, MINT, RED][int(status)], 1, cv.LINE_AA)
    for pt, code in zip(xy, cloud[:, 7], strict=True):
        cv.circle(panel, pt, 2, [GRAY, MINT, RED][int(code)], -1, cv.LINE_AA)
    return panel


def dashboard(case, record, index, count):
    label = {"cmu": "CMU", "solid": "RIGID SHAPE", "chair": "CMU + CHAIR", "prop": "CMU + PROP"}[
        case["family"]
    ]
    name = case["name"]
    source = record.get("source", name)
    image = page(
        f"{label}    /    {source}       •       TRIAL {index:03} OF {count:03}",
        shorten(record["title"], width=45, placeholder="…"),
        "30 Hz    /    1× speed",
    )
    for x, text in [
        (48, "STEREO PAIRS   /   LEFT + RIGHT"),
        (672, "FRESH VOXELS   /   RGB"),
        (1422, "ID MOVEMENT   /   TOP VIEW"),
    ]:
        title(image, text, x, 178, 21, BLUE, True)
    for j, text in enumerate(["On surface", "Coverage", "IDs retained", "Moving hits"]):
        title(image, text, 48, 707 + 60 * j, 24)
    for j, (label, color) in enumerate([("Hit", MINT), ("Miss", RED), ("Unscored", GRAY)]):
        x = [1425, 1540, 1667][j]
        cv.circle(image, (x + 5, 572), 6, color, -1)
        title(image, label, x + 23, 555, 22)
    title(image, "TIME PER SET", 1422, 631, 21, BLUE, True)
    title(image, "FRAME", 1710, 631, 19, GRAY, True, True)
    title(image, "P95", 1872, 631, 19, GRAY, True, True)
    for j, (text, key) in enumerate(
        [
            ("Engine", "algorithm"),
            ("Voxel update", "voxel"),
            ("Association", "association"),
            ("With decode", "total"),
        ]
    ):
        y = 677 + 54 * j
        title(image, text, 1422, y, 23)
        title(image, f"{case[key + '_p95_ms']:.2f} ms", 1872, y, 23, GRAY, False, True)
    title(image, "30 Hz budget    /    33.33 ms", 1422, 913, 21, GRAY)
    cv.line(image, (48, 973), (1872, 973), LINE, 4)
    return image


def overlay(img, row, count):
    for j, key in enumerate(("surface_pct", "coverage_pct", "retention_pct", "moving_pct")):
        v = row[key]
        y = 707 + j * 60
        color = MINT if v is not None and v >= (90, 75, 40, 20)[j] else GOLD
        cv.rectangle(img, (259, y + 14), (529, y + 20), LINE, -1)
        if v:
            cv.rectangle(img, (259, y + 14), (259 + round(v * 2.7), y + 20), color, -1)
        title(img, pct(v), 647, y, 24, color, True, True)
    title(
        img,
        f"{row['fresh']:,} fresh     /     {row['dropped']:,} dropped     /     {row['switches']:,} switches",
        682,
        907,
        23,
        WHITE,
        True,
    )
    for j, key in enumerate(("algorithm", "voxel", "association", "total")):
        v = row[key + "_ms"]
        color = RED if v > 1000 / FPS else GOLD if key == "total" and v > 15 else WHITE
        title(img, f"{v:.2f} ms", 1710, 677 + j * 54, 23, color, True, True)
    cv.rectangle(img, (1422, 893), (1872, 900), LINE, -1)
    cv.rectangle(
        img, (1422, 893), (1422 + round(450 * min(1, row["total_ms"] * FPS / 1000)), 900), BLUE, -1
    )
    i = row["frame"]
    cv.line(img, (48, 973), (48 + round(1824 * (i - START + 1) / count), 973), MINT, 4)
    flags = "   •   ".join(k.replace("_", " ").upper() for k in row["flags"].split())
    title(
        img,
        shorten(flags, width=76, placeholder="…") if flags else "NO FRAME FLAGS",
        48,
        994,
        22,
        GOLD if flags else GRAY,
        True,
    )
    title(
        img,
        f"{row['name']}    /    FRAME {i:03}    /    {row['t']:.2f} s",
        1872,
        992,
        24,
        WHITE,
        True,
        True,
    )


def frames(work, case, record, index, count, pitch):
    rows = read(work / "frames.json")
    with np.load(work / "display.npz") as archive:
        clouds = [archive[str(r["frame"])] for r in rows]
    camera = view(clouds)
    base = dashboard(case, record, index, count)
    streams = []
    try:
        for j in range(4):
            path = work / "input" / f"{j}.avi"
            if fingerprint(path) != record["sha256_inputs"][path.name]:
                raise ValueError(f"Different camera video {path}")
            cap = cv.VideoCapture(str(path))
            streams.append(cap)
            for _ in range(START):
                if not cap.grab():
                    raise ValueError("Missing background frames")
        old = None
        for i, (row, cloud) in enumerate(zip(rows, clouds, strict=True), START):
            if row["frame"] != i or len(cloud) != row["fresh"]:
                raise ValueError("Misaligned display data")
            img = base.copy()
            for j, cap in enumerate(streams):
                ok, feed = cap.read()
                if not ok:
                    raise ValueError(f"Missing camera {j}, frame {i}")
                x, y = 48 + (j % 2) * 302, 220 + (j // 2) * 227
                img[y : y + 225, x : x + 300] = cv.resize(
                    feed, (300, 225), interpolation=cv.INTER_AREA
                )
            img[220 : 220 + H, 672 : 672 + W] = volume(camera, cloud, pitch)
            img[220:540, 1422:1872] = motion(camera, old, cloud)
            old = cloud
            overlay(img, row, len(rows))
            yield img
    finally:
        for cap in streams:
            cap.release()


def segment(task):
    root, folder, case, record, index, count, pitch = task
    cv.setNumThreads(1)
    name = case["name"]
    path = folder / f"{index:03}.mp4"
    encode(path, frames(root / name, case, record, index, count, pitch))
    return path.name


def intro(root, manifest):
    image = page(
        "VOXEL MOTION    /    SIMULATED STEREO",
        "Can the same voxel follow a moving surface?",
        f"{len(manifest['cases'])} trials",
    )
    with np.load(root / "swivel/display.npz") as archive:
        hero = archive["139"]
    image[213 : 213 + H, 1148 : 1148 + W] = volume(
        view([hero]), hero, manifest["tracking"]["voxel"]
    )
    for i, (heading, text) in enumerate(
        [
            ("01   Four camera feeds", "Two synchronized stereo pairs at 640 × 480 and 30 Hz"),
            ("02   Reconstructed volume", "Fresh 2.7 cm voxels colored from the camera images"),
            (
                "03   Motion of each ID",
                "Green tracks stay on target within 3 cm of expected motion.",
            ),
            ("04   Moving hits", "Moving points must also beat a stationary prediction."),
        ]
    ):
        y = 220 + 171 * i
        title(image, heading, 49, y, 37, MINT, True)
        title(image, text, 49, y + 62, 28)
        cv.line(image, (48, y + 130), (1070, y + 130), LINE)
    title(
        image,
        "Motion is scored offline. Red marks misses, gray marks unscored points. Playback is at recorded speed.",
        48,
        973,
        27,
        GRAY,
    )
    return image


def summary(heading, records, footer, timing=False):
    image = page("BENCHMARK RESULTS    /    PERSISTENT VOXELS", heading, "30 Hz")
    labels = (
        ["GROUP", "VOXEL P95", "ENGINE P95", "WITH DECODE", "LATE SETS"]
        if timing
        else ["GROUP", "ON SURFACE", "COVERAGE", "ID RETENTION", "MOVING HITS"]
    )
    xs = [48, 758, 1126, 1496, 1872]
    for j, (x, label) in enumerate(zip(xs, labels, strict=True)):
        title(image, label, x, 227, 24, BLUE, True, j != 0)
    for i, (label, r) in enumerate(records):
        if timing:
            values = [f"{r[k + '_p95_ms']:.2f} ms" for k in ("voxel", "algorithm", "total")]
            values.append(str(r["replay_late"]))
        else:
            values = [pct(r[k + "_pct"]) for k in ("surface", "coverage", "retention", "moving")]
        y = 293 + i * 82
        for j, (x, value) in enumerate(zip(xs, [label, *values], strict=True)):
            title(image, value, x, y, 32, MINT if j == 4 else WHITE, True, j != 0)
        cv.line(image, (48, y + 65), (1872, y + 65), LINE)
    title(image, footer, 48, 900, 26, GRAY)
    title(
        image,
        "Motion data from mocap.cs.cmu.edu. The database was created with funding from NSF EIA-0196217.",
        48,
        984,
        22,
        GRAY,
    )
    return image


def cards(manifest):
    labels = [
        "All trials",
        "Rigid shapes",
        "Chair and rider",
        "Moving props and body",
        "CMU catalog",
        "CMU model pass",
        "CMU model warnings",
    ]
    groups = list(zip(labels, manifest["groups"], strict=True))
    yield (
        "quality",
        summary(
            "Reconstruction and motion",
            groups,
            "Moving hits count dropped IDs as misses. Coverage measures visible surface cells within 5 cm of a fresh point.",
        ),
    )
    cases = manifest["cases"]
    worst = sorted(
        (r for r in cases if r["moving_pct"] is not None), key=lambda r: r["moving_pct"]
    )[:6]
    records = [
        (
            r["name"]
            + "   "
            + shorten(manifest["inputs"][r["name"]]["title"], width=23, placeholder="…"),
            r,
        )
        for r in worst
    ]
    yield (
        "failures",
        summary(
            "Lowest moving-point scores",
            records,
            "Use problems.csv to locate individual frames. Check the matching camera files and voxel IDs before changing association.",
        ),
    )
    yield (
        "timing",
        summary(
            "Processing time per camera set",
            groups,
            f"{manifest['trials_over_15ms']} trials exceeded 15 ms P95 with decoding. Late sets exceeded 33.33 ms including decode. Rendering and scoring are excluded.",
            True,
        ),
    )


def movie(root, jobs):
    cv.setNumThreads(1)
    manifest = read(root / "manifest.json")
    if not manifest["complete"]:
        raise ValueError("Score all trials before making the movie")
    cases = manifest["cases"]
    folder = root / "segments"
    folder.mkdir(exist_ok=True)
    cover = intro(root, manifest)
    cv.imwrite(str(root / "cover.png"), cover)
    encode(folder / "intro.mp4", repeat(cover, INTRO_SECONDS * FPS))
    lines = ["file 'intro.mp4'"]
    chapters = [{"start_s": 0, "trial": "intro", "name": "Voxel motion"}]
    cursor = INTRO_SECONDS * FPS
    tasks = [
        (
            root,
            folder,
            case,
            manifest["inputs"][case["name"]],
            i,
            len(cases),
            manifest["tracking"]["voxel"],
        )
        for i, case in enumerate(cases, 1)
    ]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for path, case in zip(pool.map(segment, tasks), cases, strict=True):
            name = case["name"]
            print("Encoded", path, name, flush=True)
            lines.append(f"file '{path}'")
            chapters.append(
                {
                    "start_s": round(cursor / FPS, 3),
                    "trial": name,
                    "name": manifest["inputs"][name]["title"],
                }
            )
            cursor += case["frames"]
    for name, card in cards(manifest):
        cv.imwrite(str(root / f"{name}.png"), card)
        encode(folder / f"{name}.mp4", repeat(card, 8 * FPS))
        lines.append(f"file '{name}.mp4'")
        chapters.append(
            {"start_s": round(cursor / FPS, 3), "trial": name, "name": name.capitalize()}
        )
        cursor += 8 * FPS
    concatenate(root, folder, lines, chapters, cursor)
