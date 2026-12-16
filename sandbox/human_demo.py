"""Four synchronized grayscale feeds and the current C++ observations, without labels."""

import json
import math
import subprocess
from functools import lru_cache
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .common import ROOT, read, save
from .runner import dataset
from .suites import expand

WIDTH, HEIGHT = 1920, 1080
PANEL_W, PANEL_H = 796, 840
WHITE = (246, 246, 236)
MINT = (182, 238, 87)
GRAY = (182, 165, 144)
INK = (24, 18, 14)
CHAPTERS = [
    (0, "Calibration"),
    (0.4, "Reach"),
    (1.95, "Turn"),
    (4.65, "Squat"),
    (6.02, "Sit"),
    (7.05, "Lie down"),
    (9.25, "Side roll"),
    (12.2, "Sit up"),
    (14.55, "Stand"),
]
CORNERS = np.indices((2, 2, 2)).reshape(3, -1).T - 0.5
FACES = [[1, 3, 7, 5], [4, 5, 7, 6], [2, 3, 7, 6]]


@lru_cache(maxsize=32)
def face(size, bold):
    name = "Bold" if bold else "Regular"
    path = Path(f"/usr/share/fonts/truetype/lato/Lato-{name}.ttf")
    if not path.exists():
        from matplotlib import get_data_path

        path = (
            Path(get_data_path())
            / "fonts/ttf"
            / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")
        )
    return ImageFont.truetype(str(path), size)


@lru_cache(maxsize=128)
def glyph(text, size, bold):
    font = face(size, bold)
    x, y, r, b = font.getbbox(text)
    im = Image.new("L", (r - x + 4, size * 2))
    ImageDraw.Draw(im).text((2 - x, 0), text, fill=255, font=font)
    return np.asarray(im, dtype=np.float32)[:, :, None] / 255


def title(frame, text, x, y, size, color=WHITE, bold=False, right=False):
    a = glyph(text, size, bold)
    h, w = a.shape[:2]
    if right:
        x -= w
    dst = frame[y : y + h, x : x + w]
    dst[:] = dst * (1 - a) + np.array(color) * a


def smooth(t, a, b):
    v = max(0, min(1, (t - a) / (b - a)))
    return v * v * (3 - 2 * v)


def map_view(points, size, time):
    # The virtual observer tilts down for the floor exercise. No model poses enter the projection.
    low = smooth(time, 4.6, 6.6) - smooth(time, 13.2, 15.9)
    yaw = math.radians(24 + 10 * math.sin(time * 0.52))
    pitch = math.radians(16 + 21 * low)
    c, s = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    basis = np.array([[c, 0, -s], [-s * sp, -cp, -c * sp]])
    front = np.array([s * cp, sp, c * cp])
    zoom = 346 - 55 * low

    def project(p):
        return np.rint(
            (np.asarray(p) - [0, 0.87 - 0.52 * low, 0]) @ basis.T * zoom
            + [PANEL_W / 2, 450]
        ).astype(np.int32)

    panel = np.full((PANEL_H, PANEL_W, 3), (37, 29, 21), np.uint8)
    for k in range(-7, 8):
        for line in (
            np.array([[-1.4, 0, k * 0.2], [1.4, 0, k * 0.2]]),
            np.array([[k * 0.2, 0, -1.4], [k * 0.2, 0, 1.4]]),
        ):
            cv.line(
                panel,
                *project(line),
                (78, 63, 46) if k == 0 else (57, 46, 36),
                1,
                cv.LINE_AA,
            )
    if len(points):
        # Same-frame footprints and depth-sorted voxel cubes. Never interpolate missing measurements.
        shadow = points.copy()
        shadow[:, 1] = 0
        for p in project(shadow):
            cv.circle(panel, p, 2, (70, 73, 30), -1)
        depth = points @ front
        order = np.argsort(depth)
        cube = project(points[order, None, :] + CORNERS[None, :, :] * size * 0.96)
        colors = np.clip((depth[order] + 0.65) / 1.3, 0, 1)
        tints = (
            np.array(
                [
                    np.linspace([232, 145, 49], [166, 254, 131], 32) * v
                    for v in (0.79, 0.56, 1.0)
                ]
            )
            .astype(int)
            .tolist()
        )
        for poly, k in zip(cube, (colors * 31).astype(int)):
            for idx, side in enumerate(FACES):
                cv.fillConvexPoly(panel, poly[side], tints[idx][k], cv.LINE_AA)
    title(panel, "VOXEL MAP", 24, 20, 19, MINT, True)
    title(panel, "20 cm grid", PANEL_W - 24, 20, 18, GRAY, right=True)
    if not len(points):
        title(panel, "Waiting for observations", 260, 360, 22, GRAY)
    return panel


def base_frame(rig, size):
    frame = np.full((HEIGHT, WIDTH, 3), INK, np.uint8)
    title(frame, "VolumeVoxelTracking", 34, 23, 36, WHITE, True)
    title(frame, "ARTICULATED MOTION    /    SYNTHETIC REPLAY", 442, 36, 18, GRAY, True)
    title(
        frame,
        f"{rig['width']} × {rig['height']}    /    {rig['fps']} FPS    /    4 CAMERAS",
        34,
        949,
        19,
        GRAY,
        True,
    )
    title(frame, f"{size * 1000:.0f} mm voxels", 1091, 949, 19, GRAY, True)
    return frame


def compose(base, images, points, tracks, t, size):
    frame = base.copy()
    for j, image in enumerate(images):
        x, y = 36 + 528 * (j % 2), 94 + 430 * (j // 2)
        frame[y : y + 410, x : x + 512] = cv.resize(
            image, (512, 410), interpolation=cv.INTER_AREA
        )
        cv.rectangle(frame, (x, y), (x + 128, y + 36), INK, -1)
        title(
            frame,
            ("A  /  LEFT", "A  /  RIGHT", "B  /  LEFT", "B  /  RIGHT")[j],
            x + 10,
            y + 6,
            17,
            MINT if j < 2 else (248, 185, 112),
            True,
        )
    frame[94:934, 1090:1886] = map_view(points, size, t)
    stage = next(k for start, k in reversed(CHAPTERS) if t >= start)
    title(frame, stage, 1650, 20, 36, MINT, True, True)
    title(frame, f"{t:05.2f} s", 1884, 25, 30, WHITE, True, True)
    title(
        frame,
        f"{len(points):,} observed     /     {tracks} measured group{'s' if tracks != 1 else ''}",
        1884,
        947,
        21,
        WHITE,
        True,
        True,
    )
    for j, (start, name) in enumerate(CHAPTERS):
        end = CHAPTERS[j + 1][0] if j + 1 < len(CHAPTERS) else 16
        x1, x2 = int(36 + 1848 * start / 16), int(36 + 1848 * end / 16) - 4
        cv.rectangle(frame, (x1, 997), (x2, 1002), (68, 57, 46), -1)
        if t >= start:
            cv.rectangle(
                frame, (x1, 997), (min(x2, int(36 + 1848 * t / 16)), 1002), MINT, -1
            )
        if j:
            title(
                frame,
                name,
                x1,
                1015,
                18,
                WHITE if stage == name else GRAY,
                stage == name,
            )
    return frame


def render(data, folder, size):
    cv.setNumThreads(1)
    rig = read(data / "input/rig.json")
    if len(rig["cameras"]) != 4:
        raise ValueError("The demo requires two stereo pairs")
    feeds = [cv.VideoCapture(str(data / "input" / f"{k}.avi")) for k in range(4)]
    base = base_frame(rig, size)
    path = folder / "four-cameras.mp4"
    proc = subprocess.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pixel_format",
            "bgr24",
            "-video_size",
            f"{WIDTH}x{HEIGHT}",
            "-framerate",
            str(rig["fps"]),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-threads",
            "3",
            "-crf",
            "17",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(path),
        ],
        stdin=subprocess.PIPE,
    )
    try:
        with (
            (folder / "predictions.jsonl").open() as rows,
            (folder / "voxels.jsonl").open() as clouds,
        ):
            for i, line, cloud in zip(range(rig["frames"]), rows, clouds, strict=True):
                row = json.loads(line)
                images = [feed.read()[1] for feed in feeds]
                if row["frame"] != i or any(im is None for im in images):
                    raise ValueError(f"Bad replay at frame {i}")
                points = np.asarray(
                    [v[2:5] for v in json.loads(cloud) if v[6] == 0]
                ).reshape(-1, 3)
                tracks = sum(
                    v["state"] in ("discovered", "tracking") for v in row["trackers"]
                )
                frame = compose(base, images, points, tracks, row["t"], size)
                if i in (24, 132, 205, 252, 348):
                    cv.imwrite(str(folder / f"frame-{i}.jpg"), frame)
                proc.stdin.write(frame.tobytes())
    finally:
        for feed in feeds:
            feed.release()
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("Video encoding failed")
    return path


def experiment():
    return next(job for job in expand("human") if job["case"] == "full-motion")


def main():
    job = experiment()
    data = dataset(ROOT / "runs/cache", job["simulation"])
    folder = ROOT / "runs/human"
    folder.mkdir(exist_ok=True)
    save(folder / "tracking.json", job["tracking"])
    subprocess.run(
        [
            ROOT / "build/release/replay",
            data / "input",
            folder / "tracking.json",
            job["mode"],
            folder / "predictions.jsonl",
            folder / "voxels.jsonl",
        ],
        check=True,
    )
    print(render(data, folder, job["tracking"]["voxel"]))


if __name__ == "__main__":
    main()
