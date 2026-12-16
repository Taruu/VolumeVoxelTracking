"""Render the 17-trial voxel and 15-node graph comparison from public camera inputs."""

import argparse
import json
import subprocess
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import cv2 as cv
import numpy as np

from . import cmu_suite, mocap, mocap_bench, voxel_scenes
from .cmu_video import concatenate, encode
from .common import ROOT, read, save
from .evaluation import predictions
from .human_demo import CORNERS, FACES, title
from .runner import fingerprint
from .sphere_cases import CACHE
from .voxel_bench import tracking_settings
from .voxel_scenes import FPS, START, SOLIDS, INTERACTIONS

graph = read(ROOT / "configs/standing.json")
voxel_pitch = tracking_settings()["voxel"]
trials = [
    ("tumble", "Tumbling prism"),
    ("slide", "Linear motion"),
    ("orbit", "Orbiting sphere"),
    ("drum", "Cylinder rotation"),
    ("cross", "Crossing paths"),
    ("still", "Stationary control"),
    ("jumps360", "Turning jumps"),
    ("turn", "Dance and pirouette"),
    ("balance", "One-leg balance"),
    ("strike", "Running kick"),
    ("clear", "Sit and stand"),
    ("fixed", "Stationary chair"),
    ("ride", "Rolling chair"),
    ("swivel", "Seated turn"),
    ("push", "Box push"),
    ("kick", "Ball kick"),
    ("dance", "Dance sequence"),
]


def prepare(name):
    if name in SOLIDS or name in INTERACTIONS:
        record = voxel_scenes.prepare(name)
        return CACHE / record["dataset"], record
    if name == "dance":
        return mocap_bench.prepare("corners-90", name, "480p")
    _, _, data, record = cmu_suite.prepare((cmu_suite.BASE, name, "480p"))
    return data, record


W, H = 894, 748
ink = (20, 15, 12)
white = (250, 247, 241)
pale = (202, 183, 165)
cyan = (255, 203, 85)
mint = (183, 240, 94)
amber = (82, 182, 255)
base = (31, 24, 18)
edge = (67, 53, 43)
AA = cv.LINE_AA


def txt(im, x, y, s, size=24, color=white, bold=False, right=False):
    title(im, str(s), x, y, size, color, bold, right)


def stroke(im, a, b, c, k=1):
    cv.line(im, tuple(a), tuple(b), c, k, AA)


def label(im, x, y, s, c):
    cv.circle(im, (x + 7, y + 16), 6, c, -1, AA)
    txt(im, x + 26, y, s, 23, pale, True)


def scene_data(dest, count):
    rows = predictions(dest / "predictions.jsonl")[START:]
    clouds = []
    with (dest / "voxels.jsonl").open() as stream:
        for i, line in enumerate(stream):
            if i < START:
                continue
            data = json.loads(line)
            if rows[i - START]["frame"] != i or len(data) != rows[i - START]["voxels"]:
                raise ValueError(f"Misaligned frame {i} in {dest}")
            fresh = [
                [v[0], *v[2:5], *(v[7] or [149, 164, 180])] for v in data if v[5] > 0 and v[6] == 0
            ]
            clouds.append(np.asarray(fresh, float).reshape(-1, 7))
    if len(clouds) != count or len(rows) != count:
        raise ValueError(f"Incomplete replay in {dest}")
    if dest.name not in SOLIDS and any(len(r["spheres"]) != len(graph["nodes"]) for r in rows):
        raise ValueError(f"Incomplete graph in {dest}")
    return rows, clouds


def scene_view(n, clouds, rows):
    xyz = np.concatenate([q[:, 1:4] for q in clouds])
    yaw, pitch = np.deg2rad(
        (31, 22)
        if n in SOLIDS
        else (
            {
                "kick": 19,
                "strike": 39,
                "push": 55,
                "ride": 52,
                "fixed": 52,
                "swivel": 52,
                "clear": 52,
            }.get(n, 24),
            13,
        )
    )
    c, s, cp, sp = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
    basis = np.array([[c, 0, -s], [-s * sp, -cp, -c * sp]])
    front = np.array([s * cp, sp, c * cp])
    lo, hi = np.percentile(xyz @ basis.T, [0.02, 99.98], axis=0)
    if n not in SOLIDS:
        joints = np.array(
            [p["position"] for r in rows for p in r["spheres"].values() if p["state"] != "lost"]
        )
        if len(joints):
            lo = np.minimum(lo, (joints @ basis.T).min(0))
            hi = np.maximum(hi, (joints @ basis.T).max(0))
    scale = min((np.array([W, H]) - [100, 84]) / np.maximum(hi - lo, 0.6))
    center = (lo + hi) / 2

    def proj(x):
        return np.rint((np.asarray(x) @ basis.T - center) * scale + [W / 2, H / 2]).astype(np.int32)

    y, x = np.mgrid[:H, :W]
    g = np.exp(-((x - W * 0.51) ** 2 + (y - H * 0.54) ** 2) / 185000)
    floor = (np.asarray(base) + g[:, :, None] * np.array([22, 13, 6])).astype(np.uint8)
    bottom = xyz[:, 1].min() - 0.07 if n in SOLIDS else 0
    for i in range(-28, 29):
        a = i * 0.25
        for seg in [[[-7, bottom, a], [7, bottom, a]], [[a, bottom, -7], [a, bottom, 7]]]:
            stroke(floor, *proj(seg), (62, 48, 37) if i % 4 else (78, 61, 45))
    fade = np.clip((y / H - 0.15) / 0.55, 0, 0.94)[:, :, None]
    floor = (
        floor * fade + (np.asarray(base) + g[:, :, None] * np.array([22, 13, 6])) * (1 - fade)
    ).astype(np.uint8)
    return floor, proj, front, scale, bottom


def volume(im, cloud, scene):
    floor, proj, front, scale, bottom = scene
    xyz = cloud[:, 1:4]
    if not len(xyz):
        return
    shadow = xyz.copy()
    shadow[:, 1] = bottom
    pts = proj(shadow)
    shade = np.zeros((H // 4, W // 4), np.uint8)
    for pt in pts // 4:
        cv.circle(shade, pt, max(1, round(scale * 0.006)), 150, -1)
    shade = cv.GaussianBlur(shade, (13, 13), 3)
    im[:] = cv.subtract(im, cv.cvtColor(cv.resize(shade // 7, (W, H)), cv.COLOR_GRAY2BGR))
    depth = xyz @ front
    order = np.argsort(depth)
    cubes = proj(xyz[order, None, :] + CORNERS * voxel_pitch * 0.955)
    rgb = cloud[order, None, 4:7][:, :, ::-1]
    fac = np.array([0.92, 0.60, 1.21])[None, :, None]
    colors = np.clip((rgb * fac + np.array([2, 4, 3])), 0, 255).astype(np.uint8)
    for faces, col in zip(np.ascontiguousarray(cubes[:, FACES]), colors.tolist(), strict=True):
        for face_, color in zip(faces, col):
            cv.fillConvexPoly(im, face_, color, AA)


@lru_cache(maxsize=12)
def orb(r, col):
    y, x = np.mgrid[-r : r + 1, -r : r + 1] / r
    z = np.sqrt(np.clip(1 - x * x - y * y, 0, 1))
    diffuse = np.clip(0.52 + 0.47 * z - 0.26 * x - 0.36 * y, 0.35, 1.15)
    spec = 170 * np.exp(-((x + 0.30) ** 2 + (y + 0.4) ** 2) * 16)
    return np.clip(np.array(col) * diffuse[:, :, None] + spec[:, :, None], 0, 255).astype(
        np.uint8
    ), x * x + y * y < 1


def marker(im, pt, r, col):
    x, y = pt
    cv.circle(im, pt, r + 4, (26, 19, 14), -1, AA)
    cv.circle(im, pt, r + 1, col, -1, AA)
    shade, mask = orb(r, col)
    im[y - r : y + r + 1, x - r : x + r + 1][mask] = shade[mask]


def rig(im, scene, cloud, row):
    floor, proj, front, scale, bottom = scene
    states = [row["spheres"][name] for name, *_ in graph["nodes"]]
    xyz = np.array([r["position"] for r in states])
    pos = proj(xyz)
    state = np.array(
        [{"discovered": 0, "tracking": 0, "predicted": 1, "lost": 2}[p["state"]] for p in states]
    )
    for pt in proj(cloud[:, 1:4]):
        cv.circle(im, pt, 2, (113, 88, 64), -1, AA)
    for width, color in [(12, (34, 24, 17)), (7, (230, 219, 191)), (3, white)]:
        for i, j in graph["links"]:
            kind = max(state[i], state[j])
            if kind == 2:
                continue
            if kind == 0:
                stroke(im, pos[i], pos[j], color, width)
            elif width == 7:
                for a in np.arange(0, 1, 0.16):
                    seg = np.round(
                        pos[i] + np.array([[a], [min(a + 0.085, 1)]]) * (pos[j] - pos[i])
                    ).astype(int)
                    stroke(im, *seg, amber, 4)
    for i in np.argsort(xyz @ front):
        if state[i] == 2:
            continue
        r = 17 if i in (0, 1, 8) else 12
        marker(im, pos[i], r, [mint, amber][state[i]])
    return [int((state == i).sum()) for i in range(3)]


def paths(im, scene, cloud, history):
    pts = scene[1](cloud[:, 1:4])
    current = {int(k): p for k, p in zip(cloud[:, 0], pts)}
    history.append(current)
    colors = np.linspace([94, 80, 54], mint, 8).astype(int).tolist()
    for t, (prev, nxt) in enumerate(zip(history, list(history)[1:])):
        for k in prev.keys() & nxt.keys():
            stroke(im, prev[k], nxt[k], colors[9 - len(history) + t], 2)
    old = history[-2] if len(history) > 1 else {}
    for k, pt in current.items():
        cv.circle(im, pt, 3, mint if k in old else amber, -1, AA)
    return len(old.keys() & current.keys())


def plate(n, index, desc, scene):
    img = np.full((1080, 1920, 3), ink, np.uint8)
    txt(img, 52, 24, "VOLUME VOXEL TRACKING", 21, cyan, True)
    txt(img, 50, 53, desc, 51, white, True)
    txt(img, 1866, 22, "SIMULATED REPLAY     /     30 FPS     /     1×", 21, pale, True, True)
    txt(img, 1866, 65, f"{index + 1:02}   /   {len(trials):02}", 32, white, True, True)
    for j, (label_, color) in enumerate(
        [
            ("Voxel reconstruction", cyan),
            ("Persistent voxel IDs" if n in SOLIDS else "Full-body virtual trackers", mint),
        ]
    ):
        x = 52 + 922 * j
        cv.rectangle(img, (x - 1, 144), (x + W, 971), edge, -1)
        cv.rectangle(img, (x, 145), (x + W - 1, 220), base, -1)
        cv.rectangle(img, (x + 23, 168), (x + 28, 197), color, -1)
        txt(img, x + 45, 161, label_, 30, white, True)
        img[222 : 222 + H, x : x + W] = scene[0]
    txt(img, 52, 991, f"{100 * voxel_pitch:g} cm voxels    /    25 cm grid", 23, pale, True)
    if n in SOLIDS:
        label(img, 975, 991, "Retained", mint)
        label(img, 1142, 991, "New or returning", amber)
        txt(img, 1866, 991, "8-frame trails", 23, pale, True, True)
    else:
        label(img, 975, 991, "Measured", mint)
        label(img, 1153, 991, "Predicted", amber)
    stroke(img, (52, 1048), (1867, 1048), edge, 5)
    return img


def frames(dest, index, count):
    n, desc = trials[index]
    rows, clouds = scene_data(dest, count)
    scene = scene_view(n, clouds, rows)
    baseim = plate(n, index, desc, scene)
    history = deque(maxlen=9)
    for i, (r, q) in enumerate(zip(rows, clouds, strict=True)):
        img = baseim.copy()
        left = img[222 : 222 + H, 52 : 52 + W]
        right = img[222 : 222 + H, 974 : 974 + W]
        volume(left, q, scene)
        txt(img, 922, 166, f"{len(q):,} fresh", 24, cyan, True, True)
        if n in SOLIDS:
            kept = paths(right, scene, q, history)
            txt(img, 1844, 166, f"{kept:,} retained", 24, mint, True, True)
        else:
            good, pred, lost = rig(right, scene, q, r)
            txt(img, 1844, 166, f"{good} / 15 measured", 24, mint, True, True)
            txt(img, 1866, 991, f"{pred} predicted     /     {lost} lost", 23, pale, True, True)
        txt(img, 944, 991, f"Frame {r['frame']:03}     /     {r['t']:.2f} s", 23, white, True, True)
        stroke(img, (52, 1048), (52 + round(1815 * (i + 1) / len(rows)), 1048), cyan, 5)
        yield img


def segment(task):
    root, binary, index = task
    cv.setNumThreads(1)
    name, _ = trials[index]
    data, record = prepare(name)
    mocap_bench.validate_rig(data, record["simulation"])
    count = read(data / "input/rig.json")["frames"] - START
    dest = root / name
    dest.mkdir()
    config = root / ("voxels.json" if name in SOLIDS else "tracking.json")
    subprocess.run(
        [
            binary,
            data / "input",
            config,
            "persistent",
            dest / "predictions.jsonl",
            dest / "voxels.jsonl",
        ],
        check=True,
    )
    encode(root / "segments" / f"{name}.mp4", frames(dest, index, count))
    return dict(name=name, frames=count, dataset=data.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--jobs", default=3, type=int)
    parser.add_argument("--binary", default=ROOT / "build/release/replay", type=Path)
    args = parser.parse_args()
    root = args.out
    if args.jobs < 1 or root.exists():
        parser.error("Choose a fresh output directory and at least one worker")
    binary_hash = fingerprint(args.binary)
    CACHE.mkdir(parents=True, exist_ok=True)
    mocap.CLIPS.update(cmu_suite.INDEX)
    mocap.fetch()
    (root / "segments").mkdir(parents=True)
    tracking = tracking_settings()
    save(root / "voxels.json", tracking)
    save(root / "tracking.json", tracking | dict(spheres=graph))
    tasks = [(root, args.binary, index) for index in range(len(trials))]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        clips = list(pool.map(segment, tasks))
    if fingerprint(args.binary) != binary_hash:
        raise ValueError("Build changed during replay")
    save(root / "inputs.json", dict(binary=binary_hash, clips=clips))
    cursor = 0
    chapters = []
    lines = []
    for (name, desc), clip in zip(trials, clips, strict=True):
        chapters.append(dict(start_s=round(cursor / FPS, 3), trial=name, name=desc))
        lines.append(f"file '{name}.mp4'")
        cursor += clip["frames"]
    concatenate(root, root / "segments", lines, chapters, cursor)
    print(root / "demo.mp4", cursor, "frames", flush=True)


if __name__ == "__main__":
    main()
