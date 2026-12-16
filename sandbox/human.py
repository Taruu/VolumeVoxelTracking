"""Scripted articulated test mannequin. All anatomy stays on the simulator side."""

import math
from functools import lru_cache

import numpy as np
from scipy.spatial.transform import Rotation

# Full extents in metres. Adjacent ellipsoids overlap at the joints.
PARTS = {
    "pelvis": (0.345, 0.255, 0.255),
    "waist": (0.30, 0.29, 0.215),
    "chest": (0.435, 0.405, 0.25),
    "neck": (0.13, 0.155, 0.14),
    "head": (0.201, 0.258, 0.22),
}
for side in ("left", "right"):
    for name, dims in (
        ("thigh", (0.166, 0.525, 0.186)),
        ("shin", (0.126, 0.509, 0.143)),
        ("foot", (0.127, 0.116, 0.281)),
        ("upper_arm", (0.125, 0.375, 0.138)),
        ("forearm", (0.105, 0.337, 0.119)),
        ("hand", (0.094, 0.193, 0.105)),
    ):
        PARTS[f"{side}_{name}"] = dims
NAMES = tuple(PARTS)
SIZES = np.array(list(PARTS.values()))
DOWN = np.array([0.0, -1.0, 0.0])


def axis(index, angle):
    co, si = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    if index == 0:
        return np.array([[1.0, 0, 0], [0, co, -si], [0, si, co]])
    if index == 1:
        return np.array([[co, 0, si], [0, 1.0, 0], [-si, 0, co]])
    return np.array([[co, -si, 0], [si, co, 0], [0, 0, 1.0]])


def ease(t, a, b):
    s = max(0.0, min(1.0, (t - a) / (b - a)))
    return s * s * (3 - 2 * s)


def timecode(scene, t, seconds):
    u = max(0, min(1, (t - 0.4) / (seconds - 0.4)))
    if scene == "human_turn":
        return 4.25 * u
    if scene == "human_floor":
        return 4.25 + 4.35 * u
    if scene == "human_roll":
        return 8.6 + 3.2 * u
    if scene == "human_rise":
        return 11.8 + 3.8 * u
    if scene == "human_reach":
        return 1.65 * u
    if scene == "human_still":
        return 0.0
    if scene in ("human_demo", "human_obstructed"):
        return 15.6 * u
    raise ValueError(f"Unknown mannequin motion {scene}")


@lru_cache(maxsize=256)
def skeleton(scene, t, seconds):
    """Forward kinematics with a ground-constrained leg chain and axial floor roll."""
    u = timecode(scene, t, seconds)
    turn = ease(u, 1.45, 4.2)
    yaw = 15.0 + 290 * turn
    step = math.sin(12 * math.pi * turn)
    reach = ease(u, 0.12, 0.95) - ease(u, 1.18, 1.85)
    # Reverse the descent to return to standing after the roll.
    v = 8.35 - (u - 11.8) * 1.12 if u > 11.8 else u
    squat = ease(v, 4.25, 5.55)
    sit = ease(v, 5.55, 6.65)
    recline = ease(v, 6.65, 8.35)
    roll = ease(u, 8.85, 9.95) - ease(u, 10.45, 11.55)
    overhead = ease(u, 8.32, 8.95) - ease(u, 11.45, 11.97)
    body = axis(1, yaw) @ axis(2, -88 * roll)
    tilt = 32 * squat - 24 * sit - 98 * recline
    spine = axis(0, tilt)
    shin = 51 * squat - 78 * sit - 62 * recline
    hip = 121 * squat
    if squat >= 1:
        # Keep the pelvis at seated height while extending the feet forward.
        hip = math.degrees(math.acos(0.113 - math.cos(math.radians(shin))))
    pelvis_y = 0.078 + 0.43 * (
        math.cos(math.radians(hip)) + math.cos(math.radians(shin))
    )
    pelvis_z = 0.105 - 0.43 * (
        math.sin(math.radians(hip)) - math.sin(math.radians(shin))
    )
    # Slide the heels away while the trunk reclines.
    pelvis_z += 0.53 * recline + 0.27 * sit
    root = np.array([0.0, pelvis_y, 0.0]) + axis(1, yaw) @ np.array(
        [0.0, 0.0, pelvis_z]
    )
    parts = []

    def add(center, rot):
        parts.append((body @ center, body @ rot))

    def link(start, rot, length):
        end = start + rot @ DOWN * length
        add((start + end) * 0.5, rot)
        return end

    add(np.zeros(3), spine)
    add(-spine @ DOWN * 0.178, spine)
    add(-spine @ DOWN * 0.383, spine)
    add(-spine @ DOWN * 0.571, spine)
    head = (
        spine
        @ axis(0, -0.55 * tilt * (1 - recline))
        @ axis(1, 14 * math.sin(2 * math.pi * turn))
    )
    add(-spine @ DOWN * 0.613 - head @ DOWN * 0.116, head)
    for sign in (-1, 1):
        lift = max(0, sign * step)
        knee = link(np.array([0.097 * sign, 0, 0]), axis(0, -hip - 26 * lift), 0.43)
        ankle = link(knee, axis(0, shin + 23 * lift), 0.43)
        foot = axis(0, -78 * recline)
        add(ankle + foot @ np.array([0.0, -0.013, 0.066]), foot)
        shoulder = spine @ np.array([sign * (0.196 - 0.042 * roll), 0.471, 0])
        spread = (
            12
            + reach * (80 if sign < 0 else 119)
            + 8 * squat
            + overhead * (159 if sign > 0 else 5)
        )
        swing = 12 * sign * step + 97 * squat - 64 * sit - 31 * recline
        if sign < 0:
            swing += roll * 55
        upper = spine @ axis(0, -swing) @ axis(2, sign * spread)
        elbow = link(shoulder, upper, 0.305)
        lower = upper @ axis(0, -(12 + reach * 24 + roll * (62 if sign < 0 else 0)))
        wrist = link(elbow, lower, 0.266)
        link(wrist, lower, 0.145)
    # Analytic support of each rotated ellipsoid against the floor plane.
    bottom = min(
        p[1] - np.linalg.norm(r[1] * size / 2) for (p, r), size in zip(parts, SIZES)
    )
    root[1] = 0.004 - bottom
    return tuple((root + p, Rotation.from_matrix(r)) for p, r in parts)
