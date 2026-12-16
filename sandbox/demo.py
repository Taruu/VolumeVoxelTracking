"""Render the C++ engine snapshot stream next to raw synthetic video. No labels."""

import json
import subprocess
from collections import deque

import cv2 as cv
import numpy as np

from .common import ROOT, read, save
from .runner import dataset
from .suites import expand

INK = (23, 18, 14)
WHITE = (249, 245, 236)
MUTED = (176, 160, 143)
MINT = (182, 234, 98)
GOLD = (87, 178, 255)
BASIS = np.array([[0.866, 0, -0.5], [-0.23, -0.89, -0.398]])


def project(x):
    return np.rint((np.asarray(x) - [0, 1.1, 0]) @ BASIS.T * 405 + [397, 325]).astype(
        np.int32
    )


def label(img, text, p, color=WHITE, scale=0.55, weight=1):
    cv.putText(img, text, p, cv.FONT_HERSHEY_SIMPLEX, scale, color, weight, cv.LINE_AA)


def grid():
    bg = np.full((668, 788, 3), (34, 27, 21), np.uint8)
    for k in range(-8, 9):
        for axis in (0, 2):
            line = np.array([[-0.8, 0.78, 0.1 * k], [0.8, 0.78, 0.1 * k]])
            if axis:
                line = line[:, ::-1]
            cv.line(
                bg, *project(line), (66, 53, 43) if k else (105, 92, 67), 1, cv.LINE_AA
            )
    for index, name in enumerate("XYZ"):
        a, b = project([[0, 0.78, 0], np.eye(3)[index] * 0.78 + [0, 0.78, 0]])
        cv.arrowedLine(bg, a, b, (160, 138, 103), 1, cv.LINE_AA, tipLength=0.035)
        label(bg, name, b + [5, -5], MUTED, 0.46)
    label(bg, "03   /   FLOATING VOXELS", (24, 36), MINT, 0.55)
    return bg


def render(data, folder, voxel):
    rig = read(data / "input/rig.json")
    feeds = [cv.VideoCapture(str(data / "input" / f"{j}.avi")) for j in (0, 2)]
    out = folder / "demo.mp4"
    encoder = subprocess.Popen(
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
            "1440x810",
            "-framerate",
            str(rig["fps"]),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-threads",
            "3",
            "-preset",
            "veryfast",
            "-crf",
            "17",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(out),
        ],
        stdin=subprocess.PIPE,
    )
    bg = grid()
    trail = deque(maxlen=rig["fps"] * 2)
    corners = (np.indices((2, 2, 2)).reshape(3, -1).T - 0.5) * voxel * 0.90
    faces = [[1, 3, 7, 5], [4, 5, 7, 6], [2, 3, 7, 6]]
    shades = [(160, 134, 44), (165, 192, 60), MINT]
    try:
        with (
            (folder / "voxels.jsonl").open() as voxels,
            (folder / "predictions.jsonl").open() as rows,
        ):
            for i in range(rig["frames"]):
                row = json.loads(next(rows))
                cloud = np.array(
                    [v[2:5] for v in json.loads(next(voxels)) if v[6] == 0]
                ).reshape(-1, 3)
                frame = np.full((810, 1440, 3), INK, np.uint8)
                label(frame, "VolumeVoxelTracking", (30, 48), WHITE, 0.92, 2)
                label(frame, "SYNTHETIC REPLAY    /    C++20", (432, 46), MUTED, 0.53)
                label(
                    frame,
                    f"{i / rig['fps']:05.2f} s      FRAME  {i + 1:03d} / {rig['frames']}",
                    (1100, 46),
                    WHITE,
                    0.56,
                )
                for j, cap in enumerate(feeds):
                    ok, img = cap.read()
                    if not ok:
                        raise RuntimeError("Bad camera stream")
                    y = 78 + j * 342
                    frame[y : y + 326, 30:610] = cv.resize(
                        img, (580, 326), interpolation=cv.INTER_AREA
                    )
                    cv.rectangle(frame, (30, y), (234, y + 36), INK, -1)
                    label(
                        frame,
                        f"0{j + 1}   /   PAIR  {'AB'[j]}    LEFT",
                        (42, y + 24),
                        WHITE,
                        0.48,
                    )
                world = bg.copy()
                tracks = [
                    v
                    for v in row["trackers"]
                    if v["state"] in ("discovered", "tracking")
                ]
                if tracks:
                    track = max(tracks, key=lambda v: v["voxel_count"])
                    trail.append(track["position"])
                if len(trail) > 1:
                    cv.polylines(world, [project(trail)], False, GOLD, 2, cv.LINE_AA)
                order = np.argsort(cloud @ np.array([0.447, 0.46, 0.775]))
                polys = project(cloud[order, None, :] + corners[None, :, :])
                for cube in polys:
                    for side, color in zip(faces, shades):
                        cv.fillConvexPoly(world, cube[side], color, cv.LINE_AA)
                if tracks:
                    cv.drawMarker(
                        world,
                        project(track["position"]),
                        GOLD,
                        cv.MARKER_CROSS,
                        20,
                        2,
                        cv.LINE_AA,
                    )
                label(world, f"{len(cloud):04d}   OBSERVED", (565, 36), WHITE, 0.52)
                label(
                    world,
                    "+   Tracker centre and path"
                    if tracks
                    else "Waiting for a measurement",
                    (24, 640),
                    GOLD,
                    0.53,
                )
                label(world, "Grid spacing   10 cm", (570, 640), MUTED, 0.5)
                frame[78:746, 622:1410] = world
                label(
                    frame,
                    f"4 cameras    /    {rig['width']} x {rig['height']}    /    {rig['fps']} fps",
                    (30, 785),
                    MUTED,
                )
                label(frame, f"Voxel size   {voxel * 100:g} cm", (622, 785), WHITE)
                label(frame, "Persistent stereo", (1220, 785), MINT)
                encoder.stdin.write(frame.tobytes())
    finally:
        for feed in feeds:
            feed.release()
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("Video export failed")
    return out


def main():
    job = next(expand("smoke", read(ROOT / "configs/demo.json")))
    data = dataset(ROOT / "runs/cache", job["simulation"])
    folder = ROOT / "runs/demo"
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
