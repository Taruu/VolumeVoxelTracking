"""Deterministic exercise and bedroom scenarios. These transforms are never replay inputs."""

import math
from functools import lru_cache

import numpy as np
from scipy.spatial.transform import Rotation

from . import mocap
from .human import DOWN, SIZES, axis, ease, skeleton


def pulse(u, a, b, c, d):
    return ease(u, a, b) - ease(u, c, d)


def bed_motion(t):
    # Supine, then alternate heel slides. Positive knee flexion brings
    # the heel toward the hip while the shin and thigh stay connected.
    spine = axis(0, -90)
    root = np.array([0.0, 0.61, -1.25])
    body = []

    def add(center, r):
        body.append((root + center, Rotation.from_matrix(r)))

    def bone(start, r, length):
        end = start + r @ DOWN * length
        add((start + end) / 2, r)
        return end

    for h in (0.0, 0.178, 0.383, 0.571, 0.729):
        add(-spine @ DOWN * h, spine)
    for sign in (-1, 1):
        phase = t - (1.55 if sign > 0 else 0)
        bend = 49 * pulse(phase, 1.8, 2.46, 2.57, 3.22)
        knee = bone(np.array([0.097 * sign, 0.0, 0.0]), axis(0, -90 - bend), 0.43)
        ankle = bone(knee, axis(0, -90 + bend), 0.43)
        foot = axis(0, -84 + 0.65 * bend)
        add(ankle + foot @ np.array([0, -0.013, 0.066]), foot)
        arm = spine @ axis(2, sign * 10)
        elbow = bone(spine @ np.array([sign * 0.196, 0.471, 0]), arm, 0.305)
        forearm = arm @ axis(0, -12 - 78 * pulse(phase, 1.67, 2.22, 2.58, 3.1))
        wrist = bone(elbow, forearm, 0.266)
        bone(wrist, forearm, 0.145)
    return tuple(body)


def walk_legs(parts, base, position, direction, phase):
    # Plant alternate world-space ankles. Solve the two equal leg lengths
    # analytically in the plane of the travel direction and gravity.
    for sign, offset in ((-1, 5), (1, 11)):
        local = phase + (1 if sign < 0 else 0)
        stride = local % 2
        swing = ease(stride, 1, 2)
        delta = 0.5 - stride + 2 * swing
        lift = 0.075 * math.sin(math.pi * swing)
        socket = position + base @ np.array([sign * 0.097, 0, 0])
        target = socket + direction * delta
        target[1] = 0.075 + lift
        d = target - socket
        normal = base[:, 2]
        pole = normal - d * (normal @ d) / (d @ d)
        knee = (socket + target) / 2 + pole / np.linalg.norm(pole) * math.sqrt(
            max(0, 0.43**2 - d @ d / 4)
        )
        for j, (a, b) in enumerate(((socket, knee), (knee, target))):
            parts[offset + j] = ((a + b) / 2, mocap.basis(a - b, base[:, 0]))
        parts[offset + 2] = (target + base @ np.array([0, -0.013, 0.066]), base)


@lru_cache(maxsize=256)
def exercise(scene, t, seconds):
    if scene in ("human_lab_supine", "human_lab_blanket"):
        return bed_motion(t)
    if scene.removeprefix("human_lab_") in mocap.CLIPS:
        return mocap.pose(scene.removeprefix("human_lab_"), t)[0]
    u = max(0.0, min(1.0, (t - 0.7) / (seconds - 1.0)))
    if scene == "human_lab_floor":
        # A controlled descent, side roll and recovery from the original motion suite.
        return skeleton("human_demo", t, seconds)
    yaw = tilt = hip = shin = reach = jump = x = z = walk = leg = wave = twist = 0.0
    z = 0.10
    spread = 21.0
    if scene == "human_lab_sport":
        high = pulse(u, 0.02, 0.15, 0.18, 0.31)
        leg = high * 87 - pulse(u, 0.32, 0.43, 0.46, 0.58) * 83
        twist = 20 * leg / 85
        squat = pulse(u, 0.57, 0.69, 0.72, 0.81) + 0.55 * pulse(
            u, 0.9, 0.93, 0.94, 0.995
        )
        hip = 78 * squat
        shin = 24 * squat
        tilt = 31 * squat
        z -= 0.43 * (math.sin(math.radians(hip)) - math.sin(math.radians(shin)))
        reach = 85 * squat
        spread += 125 * pulse(u, 0.70, 0.82, 0.89, 0.98)
        jump = max(0.0, 0.23 - 0.5 * 9.81 * ((u - 0.857) * (seconds - 1)) ** 2)
        wave = -leg * 0.85
    elif scene == "human_lab_bed":
        seated = pulse(u, 0.05, 0.27, 0.76, 0.98)
        lean = pulse(u, 0.31, 0.48, 0.56, 0.73)
        hip = 82 * seated
        tilt = 19 * seated - 109 * lean
        reach = 55 * seated - 50 * lean
        z -= 0.43 * math.sin(math.radians(hip))
        wave = 34 * math.sin(4 * math.pi * u) * seated * (1 - lean)
        spread += 12 * lean
    elif scene in ("human_lab_wall", "human_lab_exit"):
        distance = pulse(u, 0.03, 0.40, 0.60, 0.97)
        walk = math.sin(10 * math.pi * distance)
        if scene == "human_lab_exit":
            x = 2.14 * distance
            z += 2.04 * distance
            yaw = 45 * pulse(u, 0, 0.1, 0.9, 1)
        else:
            x = 1.32 * distance
            yaw = 60 * pulse(u, 0, 0.27, 0.72, 1)
            spread += 60 * pulse(u, 0.35, 0.46, 0.53, 0.67)
    elif scene == "human_lab_turn":
        progress = ease(u, 0.04, 0.94)
        yaw = 360 * progress
        walk = math.sin(12 * math.pi * progress)
        spread += 61 * pulse(u, 0.02, 0.14, 0.77, 0.94)
        wave = 44 * math.sin(4 * math.pi * u)
    else:
        raise ValueError(scene)
    base = axis(1, yaw)
    spine = axis(1, twist) @ axis(0, tilt)
    parts = []

    def add(center, rot):
        parts.append((base @ center, base @ rot))

    def link(start, rot, length):
        end = start + rot @ DOWN * length
        add(0.5 * (start + end), rot)
        return end

    add(np.zeros(3), np.eye(3))
    for height in (0.178, 0.383, 0.571, 0.729):
        add(-spine @ DOWN * height, spine)
    for sign in (-1, 1):
        lift = max(0.0, sign * leg)
        flex = hip + lift + 26 * max(0.0, sign * walk)
        knee = link(np.array([0.097 * sign, 0, 0]), axis(0, -flex), 0.43)
        ankle = link(
            knee, axis(0, shin + 0.24 * lift + 23 * max(0.0, sign * walk)), 0.43
        )
        add(ankle + [0.0, -0.013, 0.066], np.eye(3))
        arm = (
            spine
            @ axis(0, -reach - sign * wave + sign * walk * 27)
            @ axis(2, sign * spread)
        )
        elbow = link(spine @ np.array([0.196 * sign, 0.471, 0]), arm, 0.305)
        forearm = arm @ axis(0, -(12 + abs(leg) * 0.6))
        wrist = link(elbow, forearm, 0.266)
        link(wrist, forearm, 0.145)
    bottom = min(
        p[1] - np.linalg.norm(r[1] * size / 2) for (p, r), size in zip(parts, SIZES)
    )
    root = np.array([x, 0.004 - bottom + jump, z])
    if scene in ("human_lab_wall", "human_lab_exit"):
        delta = (
            np.array([2.14, 0, 2.04])
            if scene.endswith("exit")
            else np.array([1.32, 0, 0])
        )
        steps = 10 if scene.endswith("exit") else 6
        root[1] = 0.903
        parts = [(root + p, r) for p, r in parts]
        walk_legs(parts, base, root, delta / steps, distance * steps)
        return tuple((p, Rotation.from_matrix(r)) for p, r in parts)
    return tuple((root + p, Rotation.from_matrix(R)) for p, R in parts)


def bedroom(buffers, v, scene, draw):
    def block(p, dims, tone, shape="box"):
        draw(buffers, v, p, np.eye(3), dims, tone=tone, shape=shape)

    # Back wall window, frame, curtain folds, baseboards and parquet.
    block([0, 1.64, -2.712], [1.84, 1.45, 0.04], 137)
    for x in (-0.94, 0, 0.94):
        block([x, 1.64, -2.68], [0.045, 1.55, 0.055], 62)
    for y in (0.91, 1.64, 2.37):
        block([0, y, -2.68], [1.95, 0.05, 0.055], 70)
    for k in range(6):
        for sign in (-1, 1):
            block(
                [sign * (1.02 + k * 0.07), 1.42, -2.64],
                [0.08, 2.04, 0.08],
                85 + 16 * (k % 2),
                "cylinder",
            )
    for sign in (-1, 1):
        block([sign * 2.71, 0.075, 0], [0.04, 0.15, 5.46], 105)
        block([0, 0.075, sign * 2.71], [5.46, 0.15, 0.04], 105)
    block([0, 0.001, 0.34], [3.22, 0.002, 2.65], 49)
    for sign in (-1, 1):
        block([sign * 1.52, 0.002, 0.34], [0.018, 0.002, 2.48], 87)
        block([0, 0.002, 0.34 + sign * 1.24], [3.04, 0.002, 0.018], 87)
    for k in range(3):
        block([-2.55, 1.08, -1.02 + 0.55 * k], [0.32, 2.16, 0.532], 85 + 7 * k)
        block([-2.375, 1.03, -0.83 + 0.55 * k], [0.04, 0.21, 0.03], 35)
    # Recess the bed against the back wall for floor exercises.
    x = 1.48 if scene in ("human_lab_floor", "human_lab_stool") else 0
    z = (
        -1.24
        if scene in ("human_lab_bed", "human_lab_supine", "human_lab_blanket")
        else -1.60
    )
    block([x, 0.161, z], [1.45, 0.298, 2.18], 43)
    block([x, 0.376, z], [1.45, 0.132, 2.18], 118)
    block([x, 0.54, z - 1.065], [1.49, 0.89, 0.085], 55)
    for side in (-1, 1):
        block([x + side * 0.345, 0.512, z - 0.75], [0.615, 0.18, 0.39], 136, "sphere")
    block([x, 0.452, z + 0.46], [1.452, 0.02, 1.14], 89)
    for k in range(3):
        block([x, 0.463, z + 0.79 + 0.06 * k], [1.45, 0.003, 0.022], 111)
    block([x - 0.99, 0.27, z - 0.73], [0.435, 0.54, 0.48], 76)
    block([x - 0.99, 0.70, z - 0.73], [0.041, 0.32, 0.041], 105)
    block([x - 0.99, 0.92, z - 0.73], [0.345, 0.265, 0.345], 141, "cylinder")
    if scene == "human_lab_stool":
        block([-0.55, 0.635, -0.17], [0.4, 0.09, 0.38], 95)
        block([-0.55, 0.30, -0.17], [0.1, 0.60, 0.1], 68, "cylinder")
    if scene == "human_lab_wall":
        block([0.98, 1.29, 1.04], [1.27, 2.58, 0.12], 91)
        block([0.98, 0.09, 1.115], [1.27, 0.18, 0.04], 117)
        block([0.91, 1.54, 1.113], [0.63, 0.88, 0.04], 49)
        block([0.91, 1.54, 1.14], [0.52, 0.77, 0.02], 109)
        block([0.91, 1.6, 1.163], [0.38, 0.38, 0.01], 72, "sphere")
