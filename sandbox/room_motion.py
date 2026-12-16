"""Simulation-only furniture, independent movers and a shared chair/rider transform."""

import numpy as np

from .human import ease


def ride(t):
    # Both feet are off the floor during this part of CMU 13_01 (start 11 s).
    return 0.92 * (ease(t, 3.2, 4.65) - ease(t, 5.15, 6.7))


def displacement(c, t):
    delta = np.array(c["offset"])
    if c["props"] == "ride":
        delta[0] += ride(t)
    return delta


def furniture(c, buf, view, draw):
    # Static objects are visible during calibration. Never use a body instance ID.
    edge = c["room"][0] / 2
    for side in (-1, 1):
        x, z = side * (edge - 0.62), -edge + 0.44
        for y in (0.12, 0.64, 1.16, 1.68):
            draw(buf, view, [x, y, z], np.eye(3), [1, 0.05, 0.58], tone=118)
        for dx in (-0.46, 0.46):
            draw(buf, view, [x + dx, 0.9, z], np.eye(3), [0.07, 1.8, 0.56], tone=94)
        for j in range(3):
            for k in (-1, 1):
                draw(
                    buf,
                    view,
                    [x + k * 0.21, 0.32 + j * 0.52, z],
                    np.eye(3),
                    [0.36, 0.34, 0.44],
                    tone=65 + (j + k + 1) * 23,
                )
    for i in range(3):
        draw(
            buf,
            view,
            [-0.75 + i * 0.69, 0.24, -edge + 0.43],
            np.eye(3),
            [0.61, 0.48, 0.72],
            tone=110 + 18 * i,
        )


def props(c, buf, view, t, draw, texture):
    # ID 18 is textured for stereo and removed from the body mask after coloring.
    def part(xyz, dims, shape="box"):
        draw(buf, view, xyz, np.eye(3), dims, 18, shape, texture)

    kind = c["props"]
    progress = ease(t, 0.55, c["seconds"] - 0.25)
    if kind == "box":
        part([-1.38 + 2.76 * progress, 0.36, 0.95], [0.6, 0.72, 0.52])
    elif kind in ("chair", "ride", "fixed"):
        if kind == "chair":
            x, z, height = 1.35 - 2.7 * progress, 0.94, 0.46
        else:
            x = -0.40 + c["offset"][0] + (ride(t) if kind == "ride" else 0)
            z, height = -0.35 + c["offset"][2], 0.625
        part([x, height, z], [0.51, 0.085, 0.44])
        part([x, height + 0.28, z - 0.215], [0.50, 0.55, 0.055])
        part([x, height / 2, z], [0.085, height, 0.085], "cylinder")
        for a in (-1, 1):
            part([x, 0.08, z + a * 0.16], [0.5, 0.055, 0.06])
            part([x, 0.08, z + a * 0.08], [0.065, 0.06, 0.16])
            for b in (-1, 1):
                part([x + b * 0.21, 0.045, z + a * 0.16], [0.09] * 3, "sphere")
