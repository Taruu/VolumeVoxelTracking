"""World coordinates in metres, +Y up, camera axes right/down/forward."""

import math

import numpy as np
from scipy.spatial.transform import Rotation

from . import mocap, room_motion
from .challenges import exercise
from .human import NAMES, skeleton


def unit(v):
    return v / np.linalg.norm(v)


def cameras(c):
    w, h = c["width"], c["height"]
    f = w / 2 / math.tan(math.radians(c["fov"] / 2))
    out = []
    for j in range(c["pairs"]):
        a = math.radians(j * c["angle"])
        origin = [
            math.sin(a) * c["distance"],
            c["heights"][j],
            math.cos(a) * c["distance"],
        ]
        p = c["rigs"][j] if c["rigs"] else {}
        o = np.array(p.get("origin", origin), float)
        forward = unit(np.array(p.get("target", [0, 1.1, 0])) - o)
        right = unit(np.cross(forward, [0, 1, 0]))
        roll = Rotation.from_rotvec(forward * math.radians(p.get("roll", 0)))
        right = roll.apply(right)
        rows = np.array([right, np.cross(forward, right), forward])
        if not np.isfinite(rows).all():
            raise ValueError("Invalid camera orientation")
        b = p.get("baseline", c["baseline"])
        for side in (-1, 1):
            out.append(
                dict(
                    origin=(o + side * b * 0.5 * right).tolist(),
                    rows=rows.tolist(),
                    f=f,
                    cx=(w - 1) / 2,
                    cy=(h - 1) / 2,
                    baseline=b,
                )
            )
    return out


def pose(c, i, t):
    # The calibration interval ends at 0.4 seconds. No artificial launch velocity.
    s = c["scene"]
    if s == "empty" or t < 0.4:
        return None
    if s.startswith("human_lab_"):
        p, r = exercise(s, t, c["seconds"])[i]
        if "props" in c:
            p = p + room_motion.displacement(c, t)
        return p, r
    if s.startswith("human_"):
        return skeleton(s, t, c["seconds"])[i]
    u = t - 0.4
    a = u * c["speed"]
    n = c["count"]
    cols = math.ceil(math.sqrt(n))
    p = np.array(
        [
            ((i % cols) - (cols - 1) / 2) * 0.40,
            1.1 + (i // cols - (math.ceil(n / cols) - 1) / 2) * 0.33,
            0.0,
        ]
    )
    r = np.zeros(3)
    # Triangle wave keeps the target within the room at high speeds.
    x = 0.65 - abs((a % 2.6) - 1.3)
    if s in ("linear", "pillar", "occlusion", "floor", "combined", "multi"):
        p[0] += x if n == 1 else 0.14 * math.sin(3 * a + i)
        if s == "floor":
            p[1] = c["size"][1] / 2 + 0.015
        if s == "combined":
            r = [0.4 * a, a, 0.2 * a]
    elif s == "circular":
        p += [0.5 * math.sin(2 * a), 0, 0.5 * math.cos(2 * a)]
    elif s == "sine":
        p += [0.55 * math.sin(2 * a), 0.23 * math.sin(4 * a), 0]
    elif s == "depth":
        p[2] = x
    elif s.startswith("rotate_"):
        r["xyz".index(s[-1])] = a
    elif s == "acceleration":
        p[0] = -0.6 + min(1.2, a * a * 2)
    elif s == "stop":
        p[0] = min(0.35, a - 0.4)
    elif s == "reversal":
        p[0] = 0.4 - abs(a - 0.8)
    elif s == "reentry":
        p[0] = 3.1 * math.sin(math.pi * u / (c["seconds"] - 0.4))
    elif s in ("crossing", "touch", "mixed", "connected"):
        sign = 1 if i else -1
        b = math.cos(math.pi * u / (c["seconds"] - 0.4))
        if s == "crossing":
            p[:] = [sign * 0.65 * b, 1.1, 0.19 * sign]
        if s == "touch":
            p[:] = [sign * (c["size"][0] / 2 + 0.42 * abs(b)), 1.1, 0]
        if s == "mixed":
            p[:] = [sign * 0.46, 1.1, 0.4 * math.sin(4 * a) * i]
        if s == "connected":
            r[2] = i * math.sin(4 * a)
            p[:] = [0.19 * sign * math.cos(r[2]), 1.1 + 0.19 * math.sin(r[2]), 0]
    elif s != "still":
        raise ValueError(f"Unknown scene {s}")
    return p, Rotation.from_rotvec(r)


def objects(c, t):
    for i in range(c["count"]):
        value = pose(c, i, t)
        if value is not None:
            yield i + 1, *value


def truth(c, t):
    result = []
    dt = 1.0e-5
    for i, p, r in objects(c, t):
        q, s = pose(c, i - 1, t + dt)
        result.append(
            dict(
                id=i,
                **({"part": NAMES[i - 1]} if c["scene"].startswith("human_") else {}),
                position=p.tolist(),
                rotation=r.as_quat().tolist(),
                velocity=((q - p) / dt).tolist(),
                angular_velocity=((s * r.inv()).as_rotvec() / dt).tolist(),
                observable=c["texture"] != "uniform",
            )
        )
    clip = c["scene"].removeprefix("human_lab_")
    if result and clip in mocap.CLIPS:
        joints = mocap.pose(clip, t)[1]
        if "props" in c:
            delta = room_motion.displacement(c, t)
            joints = {k: (v + delta).tolist() for k, v in joints.items()}
        result[0]["joints"] = joints
    return result
