"""Offline analytic ray intersections, independent of the C++ camera implementation."""

import math
from pathlib import Path

import cv2 as cv
import numpy as np

from . import room_motion
from .challenges import bedroom
from .common import save
from .human import SIZES
from .materials import dye, quilt
from .scene import cameras, objects, truth


def directions(v, x, y):
    r = np.asarray(v["rows"], np.float32)
    return (
        r[2]
        + ((x - v["cx"]) / v["f"])[..., None] * r[0]
        + ((y - v["cy"]) / v["f"])[..., None] * r[1]
    )


def room(c, v):
    y, x = np.indices((c["height"], c["width"]), np.float32)
    d = directions(v, x, y)
    o = np.asarray(v["origin"], np.float32)
    w, h, length = c["room"]
    lo = np.array([-w / 2, 0, -length / 2], np.float32)
    hi = np.array([w / 2, h, length / 2], np.float32)
    if not ((lo < o) & (o < hi)).all():
        raise ValueError("A camera is outside the room")
    with np.errstate(divide="ignore"):
        distance = (np.where(d >= 0, hi, lo) - o) / d
    z = distance.min(-1)
    X, Y, Z = np.moveaxis(o + z[..., None] * d, -1, 0)
    tiled = (np.floor(X * 2) + np.floor(Z * 2)) % 2
    im = np.where(Y < 0.001, 74 + 16 * tiled, 60 + 10 * np.cos(X + Z) + 15 * (Y < 0.1))
    buffers = (im.astype(np.uint8), z, np.zeros(x.shape, np.uint8))
    if "props" in c:
        if c["props"] != "clear":
            room_motion.furniture(c, buffers, v, draw)
    elif c["furniture"] and c["scene"].startswith("human_lab_"):
        bedroom(buffers, v, c["scene"], draw)
    elif c["furniture"] and c["scene"].startswith("human_"):
        studio(buffers, v, c["scene"] == "human_obstructed")
    elif c["furniture"]:
        for p, size in [
            ([1.7, 0.45, -1.7], [0.9, 0.9, 0.6]),
            ([-1.9, 0.65, -1.5], [0.6, 1.3, 0.8]),
        ]:
            draw(buffers, v, p, np.eye(3), size)
    if c["scene"] == "pillar":
        draw(buffers, v, [0, 1, 1.05], np.eye(3), [0.25, 2, 0.2])
    if c["scene"] == "occlusion":
        for camera in cameras(c)[::2]:
            p = np.array(camera["origin"]) + 0.5 * camera["baseline"] * np.array(
                camera["rows"][0]
            )
            p[0::2] *= 0.48
            draw(buffers, v, p, np.eye(3), [0.46, 1.8, 0.46])
    return buffers


def studio(buffers, v, obstructed):
    """Fixed exercise mat, bench, bookcase, window slats and a movable screen."""

    def block(p, size, tone):
        draw(buffers, v, p, np.eye(3), size, tone=tone)

    block([0, 0.001, 0], [2.65, 0.002, 2.4], 49)
    for k in (-1, 1):
        block([k * 1.28, 0.002, 0], [0.012, 0.002, 2.34], 87)
        block([0, 0.002, k * 1.15], [2.56, 0.002, 0.012], 87)
    for k in range(7):
        block([-0.76 + 0.24 * k, 0.002, -1.05], [0.095, 0.002, 0.015], 76)
    # Padded bench on the rear wall.
    block([0.78, 0.245, -1.82], [1.82, 0.38, 0.58], 40)
    block([0.78, 0.61, -2.05], [1.82, 0.68, 0.18], 76)
    for x in [0.2, 0.78, 1.36]:
        block([x, 0.46, -1.79], [0.55, 0.105, 0.51], 102)
        block([x, 0.75, -1.95], [0.55, 0.45, 0.11], 87)
    for x in [-0.11, 1.67]:
        block([x, 0.45, -1.82], [0.12, 0.32, 0.6], 66)
    # Storage against the side wall.
    block([-2.2, 1.04, -0.35], [0.27, 2.08, 1.74], 37)
    for row in range(6):
        block([-2.02, 0.08 + 0.39 * row, -0.35], [0.42, 0.045, 1.78], 94)
        if row == 5:
            break
        for col in range(4):
            h = 0.16 + 0.045 * ((col + row) % 4)
            block(
                [-1.99, 0.105 + 0.39 * row + h / 2, -0.95 + 0.40 * col],
                [0.29, h, 0.35],
                57 + 13 * ((col + 2 * row) % 4),
            )
    for k in range(12):
        block([-0.92 + k * 0.16, 1.86, -2.11], [0.128, 1.16, 0.045], 95 + k % 3 * 8)
    block([-0.045, 1.25, -2.09], [2, 0.065, 0.09], 44)
    if obstructed:
        block([-0.24, 0.54, 1.18], [0.32, 1.08, 0.14], 88)
        block([1.23, 0.29, 0.12], [0.15, 0.58, 1.35], 97)


def interval(o, d, half, shape):
    with np.errstate(divide="ignore", invalid="ignore"):
        a = (-half - o) / d
        b = (half - o) / d
        enter = np.minimum(a, b)
        leave = np.maximum(a, b)
        if shape == "box":
            return enter.max(-1), leave.min(-1)
        axes = [0, 2] if shape == "cylinder" else [0, 1, 2]
        q = o[axes] / half[axes]
        u = d[..., axes] / half[axes]
        A = (u * u).sum(-1)
        B = (u * q).sum(-1)
        root = np.sqrt(B * B - A * (q @ q - 1))
        near, far = (-B - root) / A, (-B + root) / A
        if shape == "cylinder":
            near = np.maximum(near, enter[..., 1])
            far = np.minimum(far, leave[..., 1])
        return near, far


CORNERS = np.indices((2, 2, 2)).reshape(3, -1).T * 2 - 1


def draw(
    buffers, v, p, R, size, ident=0, shape="box", texture=None, band=None, tone=94
):
    im, z, labels = buffers
    half = np.array(size) * 0.5
    o = (np.array(v["origin"]) - p) @ R
    xyz = (CORNERS * half - o) @ R.T @ np.array(v["rows"]).T
    if xyz[:, 2].max() <= 0:
        return
    h, w = z.shape
    x0, y0, x1, y1 = 0, 0, w, h
    if xyz[:, 2].min() > 0.001:
        uv = xyz[:, :2] * v["f"] / xyz[:, 2:] + [v["cx"], v["cy"]]
        x0, y0 = np.maximum(0, np.floor(uv.min(0)).astype(int))
        x1, y1 = np.minimum([w, h], np.ceil(uv.max(0)).astype(int) + 1)
    if band:
        y0, y1 = max(y0, band[0]), min(y1, band[1])
    if x0 >= x1 or y0 >= y1:
        return
    sl = np.s_[y0:y1, x0:x1]
    y, x = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    d = directions(v, x, y) @ R.astype(np.float32)
    t, end = interval(o, d, half, shape)
    valid = (t > 0) & (t < end) & (t < z[sl])
    if not valid.any():
        return
    z[sl][valid] = t[valid]
    labels[sl][valid] = ident
    if not ident:
        im[sl][valid] = tone
        return
    local = (o + t[valid, None] * d[valid]) / half
    face = np.abs(local).argmax(1)
    k = np.arange(len(face))
    # Texture coordinates are object-local and stable between views.
    a, b = (
        np.clip(((local[k, (face + 1) % 3] + 1) * 12).astype(int), 0, 23),
        np.clip(((local[k, (face + 2) % 3] + 1) * 12).astype(int), 0, 23),
    )
    normal = local.copy()
    if shape == "box":
        normal[:] = 0
        normal[k, face] = np.sign(local[k, face])
    if shape == "cylinder":
        cap = np.abs(local[:, 1]) > 0.99999
        normal[cap, 0] = normal[cap, 2] = 0
        normal[~cap, 1] = 0
    shade = normal @ (R.T @ np.array([0.35, 0.8, 0.42]))
    im[sl][valid] = np.clip(
        175 + shade * 16 + texture[ident - 1, face, a, b], 0, 255
    ).astype(np.uint8)


def render_frame(c, v, t, bg, texture, rng, index):
    if c["vibration"]:
        v = dict(
            v,
            origin=(np.array(v["origin"]) + rng.normal(0, c["vibration"], 3)).tolist(),
        )
        bg = room(c, v)
    h = c["height"]

    def expose(time):
        buf = tuple(x.copy() for x in bg)
        bands = 8 if c["rolling_ms"] else 1
        for b in range(bands):
            sample = time + c["rolling_ms"] * ((b + 0.5) / bands - 0.5) / 1000
            for i, p, r in objects(c, sample):
                draw(
                    buf,
                    v,
                    p,
                    r.as_matrix(),
                    SIZES[i - 1] if c["scene"].startswith("human_") else c["size"],
                    i,
                    c["shape"],
                    texture,
                    (b * h // bands, (b + 1) * h // bands),
                )
        if c["scene"] == "human_lab_blanket":
            quilt(buf, v, time, draw, texture)
        if "props" in c:
            room_motion.props(c, buf, v, time, draw, texture)
        if c.get("rgb"):
            buf = (dye(buf[0], buf[2], c["scene"].startswith("human_")), buf[1], buf[2])
        if c["scene"] == "human_lab_blanket" or "props" in c:
            buf[2][buf[2] == 18] = 0
        return buf

    im, z, labels = expose(t)
    if c["blur_ms"]:
        dt = c["blur_ms"] / 2000
        im = cv.addWeighted(
            im,
            0.5,
            cv.addWeighted(expose(t - dt)[0], 0.5, expose(t + dt)[0], 0.5, 0),
            0.5,
            0,
        )
    gain = c["exposure"][index] * c["light"]
    if gain != 1:
        im = cv.convertScaleAbs(im, alpha=gain)
    if c["distortion"]:
        K = np.array([[v["f"], 0, v["cx"]], [0, v["f"], v["cy"]], [0, 0, 1]])
        maps = cv.initUndistortRectifyMap(
            K,
            np.array([c["distortion"], 0.0, 0.0, 0.0]),
            None,
            K,
            im.shape[:2][::-1],
            cv.CV_32FC1,
        )
        im = cv.remap(im, *maps, cv.INTER_LINEAR)
        z, labels = [cv.remap(x, *maps, cv.INTER_NEAREST) for x in (z, labels)]
    if c["noise"]:
        im = cv.add(
            im, rng.normal(0, c["noise"], im.shape).astype(np.int16), dtype=cv.CV_8U
        )
    if c["jpeg"]:
        im = cv.imdecode(
            cv.imencode(".jpg", im, [cv.IMWRITE_JPEG_QUALITY, c["jpeg"]])[1], 0
        )
    return im, z, labels, v


def generate(folder, c):
    cv.setNumThreads(1)
    w, h, fps = c["width"], c["height"], c["fps"]
    if (
        w % 2
        or h % 2
        or w < 160
        or h < 90
        or fps < 10
        or c["seconds"] < 0.8
        or c["pairs"] not in (1, 2)
        or not 1 <= c["count"] <= 254
        or not 0 < c["fov"] < 160
        or c["shape"] not in ("box", "sphere", "cylinder")
    ):
        raise ValueError("Unsupported simulation configuration")
    if min(c["size"]) <= 0 or not 0 <= c["drop"] <= 1 or c["baseline"] <= 0:
        raise ValueError("Invalid dimensions or drop rate")
    n = round(fps * c["seconds"])
    public = Path(folder) / "input"
    private = Path(folder) / "truth"
    for path in (public, private):
        path.mkdir(parents=True, exist_ok=True)
    views = cameras(c)
    rig = dict(
        width=w,
        height=h,
        fps=fps,
        background=math.floor(0.30 * fps),
        frames=n,
        cameras=[dict(v, f=v["f"] * (1 + c["calibration_error"])) for v in views],
        timing=[],
    )
    save(private / "settings.json", c)
    save(private / "cameras.json", views)
    scale = {"high": 58, "medium": 30, "low": 9, "uniform": 0}[c["texture"]]
    tex = np.random.default_rng(c["seed"]).uniform(
        -scale, scale, (c["count"] + int(c["scene"] == "human_lab_blanket" or "props" in c), 3, 24, 24)
    )
    if c["scene"].startswith("human_"):
        # Keep a few pixels per texture feature on narrow limbs.
        tex = np.repeat(np.repeat(tex[:, :, :12, :12], 2, axis=2), 2, axis=3)
    records = [
        dict(frame=i, t=i / fps, objects=truth(c, i / fps), views=[]) for i in range(n)
    ]
    for j, v in enumerate(views):
        rng = np.random.default_rng(c["seed"] + j + 1)
        bg = room(c, v)
        path = private / str(j)
        path.mkdir()
        timing = []
        output = cv.VideoWriter(
            str(public / f"{j}.avi"),
            cv.VideoWriter_fourcc(*"FFV1"),
            fps,
            (w, h),
            bool(c.get("rgb")),
        )
        if not output.isOpened():
            raise RuntimeError("FFV1 encoding unavailable")
        try:
            for i, g in enumerate(records):
                t = (
                    i / fps
                    + (c["offset_ms"][j] + rng.uniform(-1, 1) * c["jitter_ms"]) / 1000
                )
                present = i < rig["background"] or rng.random() >= c["drop"]
                timing.append(dict(t=t, present=bool(present)))
                im, z, labels, actual = render_frame(c, v, t, bg, tex, rng, j)
                output.write(im if present else np.zeros_like(im))
                if not cv.imwrite(str(path / f"{i}.png"), labels):
                    raise OSError("Mask write failed")
                if c["depth"]:
                    np.save(path / f"{i}.npy", z)
                pixels = np.bincount(labels.ravel(), minlength=c["count"] + 1)[1:]
                g["views"].append(
                    dict(
                        t=t,
                        present=bool(present),
                        pixels=pixels.tolist(),
                        origin=actual["origin"],
                        objects=truth(c, t),
                    )
                )
        finally:
            output.release()
        rig["timing"].append(timing)
    save(private / "frames.json", records)
    save(public / "rig.json", rig)
