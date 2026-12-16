"""Surface materials are applied during rendering. Replay receives pixels only."""

from functools import lru_cache

import cv2 as cv
import numpy as np

from .challenges import bed_motion
from .human import ease


def quilt(buf, view, t, draw, texture):
    # A sliding, opaque padded quilt with a coarse deforming surface over knees.
    amount = ease(t, 0.95, 1.65) - ease(t, 4.96, 5.63)
    if amount <= 0:
        return
    length = 1.55 * amount
    front = -0.18

    def panel(center, dims, shape="box"):
        draw(buf, view, center, np.eye(3), dims, 18, shape, texture)

    panel([0, 0.635, front - length / 2], [1.16, 0.33, length])
    for sign, idx in ((-1, 5), (1, 11)):
        thigh, r = bed_motion(t)[idx]
        knee = thigh + r.apply([0, -0.215, 0])
        rise = max(0.0, knee[1] - 0.65)
        if rise > 0.01 and amount > 0.98:
            panel(
                [sign * 0.12, 0.72, knee[2]], [0.78, 2 * (rise + 0.18), 0.98], "sphere"
            )
    # Keep the cloth visible in the camera but out of the body's instance mask.


@lru_cache(maxsize=2)
def palette_for(human):
    # BGR cloth palette with shared materials, asymmetric sleeves and shoes.
    palette = np.array(
        [
            [210, 134, 94],
            [97, 161, 223],
            [206, 110, 221],
            [95, 212, 162],
            [63, 151, 248],
            [243, 188, 71],
            [121, 224, 210],
            [195, 212, 116],
        ],
        float,
    )
    material = (
        [0, 1, 1, 2, 2, 0, 0, 4, 4, 4, 2, 0, 0, 5, 5, 5, 2, 7]
        if human
        else list(range(8)) * 32
    )
    # Keep geometry texture in luminance. Saturated material colors are approximate.
    table = np.array(
        [
            np.clip(m + (np.arange(256)[:, None] - m @ [0.114, 0.587, 0.299]), 0, 255)
            for m in palette
        ],
        np.uint8,
    )
    lut = np.concatenate(
        [
            np.repeat(np.arange(256, dtype=np.uint8)[None, :, None], 3, axis=2),
            table[material],
        ]
    )
    return lut


def dye(im, labels, human):
    rgb = cv.cvtColor(im, cv.COLOR_GRAY2BGR)
    y, x = labels.nonzero()
    rgb[y, x] = palette_for(human)[labels[y, x], im[y, x]]
    return rgb
