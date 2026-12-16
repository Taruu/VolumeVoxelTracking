"""CMU BVH recordings, independently evaluated by forward kinematics in the renderer."""

import hashlib
from functools import lru_cache

import numpy as np
from scipy.spatial.transform import Rotation

from .common import ROOT

REV = "6fb1a0e673f023f44684fd53aeb695e492aa36d5"
SOURCE = (
    f"https://huggingface.co/datasets/EntVista/metrixel-cmu-mocap-clean/resolve/{REV}"
)
CLIPS = {
    "dance": (
        "05_02__dance-expressive-arms-pirouette__120fps.bvh",
        "4cd3e211cf4437b9229ca1c5262a4a39567a0ba8272599070d2d0ce0a3ea82fe",
    ),
    "stool": (
        "13_01__sit-on-high-stool-stand-up__120fps.bvh",
        "3efd4edbcbafb9e831e096b8d9a3b3bd80b15123878dc0ec4aed87d41f3fbd6f",
    ),
    "jumps": (
        "75_08__360-jumps__60fps.bvh",
        "fa64c680f3ffea743e15075db8a34d8fd3371aae1355d4bf985c6c6d59f4e06b",
    ),
}
ASSETS = ROOT / "runs/mocap"


def fetch():
    from urllib.request import urlopen

    ASSETS.mkdir(exist_ok=True, parents=True)
    for name, digest in [
        (
            "LICENSE.md",
            "1d5ea28c0f12fcf910cec44889ddb450f5c1c7713f26ad4f707aef99168f98c3",
        ),
        *CLIPS.values(),
    ]:
        path = ASSETS / name
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == digest:
            continue
        remote = ("data/" if name.endswith(".bvh") else "") + name
        with urlopen(SOURCE + "/" + remote, timeout=60) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError("Unexpected recording checksum")
        path.write_bytes(data)


@lru_cache(maxsize=3)
def recording(clip):
    name, digest = CLIPS[clip]
    data = (ASSETS / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("Unexpected recording checksum")
    hierarchy, motion = data.decode().split("MOTION")
    count, step, values = motion.strip().split("\n", 2)
    frames = int(count.split()[-1])
    rate = round(1 / float(step.split()[-1]))
    samples = np.fromstring(values, sep=" ").reshape(frames, -1)
    stack = []
    xyz = {}
    rot = {}
    column = 0
    for line in hierarchy.splitlines():
        words = line.split()
        if not words:
            continue
        if words[0] in ("ROOT", "JOINT", "End"):
            joint = words[1]
        elif words[0] == "{":
            stack.append(joint)
        elif words[0] == "}":
            stack.pop()
        elif words[0] == "OFFSET":
            offset = np.array(words[1:], float)
        elif words[0] == "CHANNELS":
            if words[-3:] != ["Zrotation", "Yrotation", "Xrotation"]:
                raise ValueError("Unexpected BVH rotation order")
            if len(stack) == 1:
                xyz[joint] = samples[:, :3] + offset
                column = 3
            else:
                parent = stack[-2]
                xyz[joint] = xyz[parent] + rot[parent] @ offset
            local = Rotation.from_euler(
                "ZYX", samples[:, column : column + 3], degrees=True
            ).as_matrix()
            rot[joint] = local if len(stack) == 1 else rot[parent] @ local
            column += 3
    if column != samples.shape[1]:
        raise ValueError("Unused BVH channels")
    return rate, xyz


if __name__ == "__main__":
    fetch()

# Window starts in seconds in each original recording. The signal is never time-warped.
START = {"dance": 3.55, "jumps": 3.5, "stool": 11.0}


@lru_cache(maxsize=3)
def world(clip):
    rate, joints = recording(clip)
    start = round(START[clip] * rate)
    hip = (joints["lfemur"] + joints["rfemur"]) / 2
    lateral = joints["lfemur"][start] - joints["rfemur"][start]
    lateral[1] = 0
    lateral /= np.linalg.norm(lateral)
    up = np.array([0.0, 1.0, 0.0])
    # Mirror into the renderer's convention of left at negative X.
    axes = np.stack([-lateral, up, np.cross(lateral, up)])
    length = sum(
        np.linalg.norm(joints[a][0] - joints[b][0])
        for a, b in (("lfemur", "ltibia"), ("ltibia", "lfoot"))
    )
    origin = hip[start].copy()
    origin[1] = min(joints[q][:, 1].min() for q in ["ltoes", "rtoes", "lfoot", "rfoot"])
    return rate, {
        k: ((x[start:] - origin) @ axes.T) * (0.86 / length) + [0, 0.045, 0]
        for k, x in joints.items()
    }


def unit(v):
    return v / np.linalg.norm(v)


def basis(up, side):
    y = unit(up)
    z = unit(np.cross(side, y))
    return np.stack((np.cross(y, z), y, z), axis=1)


@lru_cache(maxsize=512)
def pose(clip, t):
    rate, xyz = world(clip)
    sample = max(0, t - 0.4) * rate
    i = int(sample)
    if i + 1 >= len(xyz["root"]):
        raise ValueError("Recording window too long")
    p = {k: a[i] + (a[i + 1] - a[i]) * (sample - i) for k, a in xyz.items()}
    hip = (p["lfemur"] + p["rfemur"]) / 2
    side = p["rfemur"] - p["lfemur"]
    spine = basis(p["lowerneck"] - hip, p["rhumerus"] - p["lhumerus"])
    parts = []
    ends = {}

    def add(center, m):
        parts.append((center, Rotation.from_matrix(m)))

    def bone(a, b, normal):
        add((a + b) * 0.5, basis(a - b, normal))

    add(hip, basis(p["upperback"] - hip, side))
    add((hip + p["thorax"]) * 0.5, spine)
    add((p["thorax"] + p["lowerneck"]) * 0.5, spine)
    add((p["lowerneck"] + p["head"]) * 0.5, spine)
    add(p["head"] + 0.06 * unit(p["head"] - p["upperneck"]), spine)
    for code, label in [("l", "left"), ("r", "right")]:
        h, k, a, toe, s, e, w, hand = [
            p[code + n]
            for n in (
                "femur",
                "tibia",
                "foot",
                "toes",
                "humerus",
                "radius",
                "wrist",
                "hand",
            )
        ]
        ends[label + "_knee"] = k.tolist()
        ends[label + "_elbow"] = e.tolist()
        bone(h, k, side)
        bone(k, a, side)
        z = unit(toe - a)
        y = unit(np.cross(z, side))
        add(a + 0.063 * z, np.stack([np.cross(y, z), y, z], axis=1))
        bone(s, e, spine[:, 2])
        bone(e, w, spine[:, 2])
        bone(w, hand + 0.06 * unit(hand - w), spine[:, 2])
    return tuple(parts), ends
