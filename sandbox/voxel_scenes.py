"""Camera inputs for the volume benchmark. Scene geometry stays on the simulator side."""

import math
from pathlib import Path

import cv2 as cv
import numpy as np
from scipy.spatial.transform import Rotation

from . import cmu_suite, renderer, room_motion
from .common import DEFAULT, digest, save
from .human import NAMES, PARTS, ease
from .materials import dye
from .runner import cache_key, dataset, fingerprint, size
from .scene import cameras, truth
from .sphere_cases import CACHE, SETTINGS

FPS = 30
START = 12
# name, motion, geometry, dimensions, speed, count
SOLIDS = {
    "still": ("still", "box", [0.5, 0.4, 0.35], 0, 1),
    "slide": ("linear", "box", [0.6, 0.32, 0.38], 0.85, 1),
    "tumble": ("combined", "box", [0.6, 0.24, 0.33], 1.65, 1),
    "orbit": ("circular", "sphere", [0.45] * 3, 1.2, 1),
    "drum": ("rotate_x", "cylinder", [0.36, 0.76, 0.36], 2.2, 1),
    "cross": ("crossing", "box", [0.38, 0.32, 0.24], 0, 2),
}
INTERACTIONS = {
    "swivel": ("fixed", "Seated turn through 360°"),
    "ride": ("ride", "Rolling chair and seated rider"),
    "fixed": ("fixed", "Stationary chair and seated rider"),
    "push": ("81_06", "Pushing a box"),
    "kick": ("10_03", "Kicking a ball"),
}
CHAIRS = ("fixed", "ride", "swivel")


def plan():
    return [*SOLIDS, *INTERACTIONS, *cmu_suite.INDEX]


def solids(name):
    scene, shape, dims, speed, count = SOLIDS[name]
    return (
        DEFAULT["simulation"]
        | SETTINGS["simulation"]
        | cmu_suite.rig(cmu_suite.BASE)
        | {
            "width": 640,
            "height": 480,
            "fps": FPS,
            "seconds": 3.4,
            "scene": scene,
            "shape": shape,
            "size": dims,
            "speed": speed,
            "count": count,
            "props": "clutter",
        }
    )


def swivel(t):
    return Rotation.from_euler("y", 2 * math.pi * ease(t, 3.2, 6.7))


def chair_parts(sim, t):
    parts = []

    def capture(buf, view, xyz, rotation, dims, ident, shape, texture):
        parts.append((np.array(xyz), dims, shape))

    room_motion.props(sim, None, None, t, capture, None)
    return parts


def ball_path(feet):
    """Use the low, fast part of the recorded right-foot swing for contact."""
    velocity = np.gradient(feet, axis=0) * FPS
    velocity[:, 1] = 0
    speed = np.linalg.norm(velocity, axis=1)
    contact = int(np.argmax(np.where(feet[:, 1] < 0.21, speed, 0)))
    if feet[contact, 1] >= 0.21 or speed[contact] < 1:
        raise ValueError("No low foot swing for ball contact")
    direction = velocity[contact] / speed[contact]
    start = feet[contact] + direction * 0.21
    start[1] = 0.11
    # Roll away along the floor, with constant deceleration to a stop.
    elapsed = np.clip((np.arange(len(feet)) - contact) / FPS, 0, 0.45)
    distance = 6 * elapsed * (1 - elapsed / 0.9)
    axis = np.cross([0, 1, 0], direction)
    return [(start + d * direction, Rotation.from_rotvec(axis * d / 0.11)) for d in distance]


def component(entity, part, center, dims, shape, rotation):
    return {
        "entity": entity,
        "part": part,
        "position": center.tolist(),
        "size": dims,
        "shape": shape,
        "rotation": rotation.as_quat().tolist(),
    }


def interaction(name, sim):
    frames = []
    for i in range(round(sim["seconds"] * FPS)):
        t = i / FPS
        body = truth(sim, t)
        items = []
        for o in body:
            items.append(
                {
                    "position": o["position"],
                    "rotation": o["rotation"],
                    "shape": "sphere",
                    "size": list(PARTS[o["part"]]),
                    "part": o["part"],
                    "entity": "body",
                    **({"joints": o["joints"]} if "joints" in o else {}),
                }
            )
        frames.append({"frame": i, "t": t, "objects": items})
    active = frames[START:]
    if name == "kick":
        ball = ball_path(
            np.array([f["objects"][NAMES.index("right_foot")]["position"] for f in active])
        )
    for j, frame in enumerate(active):
        t, items = frame["t"], frame["objects"]

        if name == "push":
            a, b = [np.array(o["position"]) for o in items if o["part"].endswith("_hand")]
            side = b - a
            yaw = Rotation.from_euler("y", -math.atan2(side[2], side[0]))
            center = (a + b) / 2 + yaw.apply([0, 0, 0.33])
            center[1] = 0.36
            items.append(component("box", "box", center, [0.72, 0.72, 0.55], "box", yaw))
        elif name == "kick":
            p, r = ball[j]
            items.append(component("ball", "ball", p, [0.22] * 3, "sphere", r))
        else:
            parts = chair_parts(sim, t)
            pivot = parts[0][0]
            turn = swivel(t) if name == "swivel" else Rotation.identity()
            # Seat and back swivel on the pedestal. Casters stay planted during the turn.
            if name == "swivel":
                for o in items:
                    o["position"] = (pivot + turn.apply(o["position"] - pivot)).tolist()
                    o["rotation"] = (turn * Rotation.from_quat(o["rotation"])).as_quat().tolist()
                    if "joints" in o:
                        o["joints"] = {
                            role: (pivot + turn.apply(point - pivot)).tolist()
                            for role, point in o["joints"].items()
                        }
            for k, (p, dims, shape) in enumerate(parts):
                r = turn if k < 2 else Rotation.identity()
                items.append(
                    component("chair", f"chair_{k}", pivot + r.apply(p - pivot), dims, shape, r)
                )
    return frames


def render_interaction(folder, name, sim, *, chair_background=False):
    """Render a common depth buffer, keeping distinct component masks for scoring."""
    cv.setNumThreads(1)
    public, private = folder / "input", folder / "truth"
    public.mkdir()
    private.mkdir()
    frames = interaction(name, sim)
    if chair_background:
        if name != "fixed":
            raise ValueError("Background control requires a stationary chair")
        for frame in frames[:START]:
            frame["objects"] = frames[START]["objects"][len(NAMES) :]
    views = cameras(sim)
    tex = np.random.default_rng(sim["seed"]).uniform(-58, 58, (18, 3, 24, 24))
    tex = tex[:, :, :12, :12].repeat(2, axis=2).repeat(2, axis=3)
    # All components of an accessory use the same material as the existing chair.
    extra = len(frames[START]["objects"]) - len(tex)
    texture = np.concatenate([tex, np.repeat(tex[-1:], extra, axis=0)])
    timing = [{"t": f["t"], "present": True} for f in frames]
    for j, view in enumerate(views):
        bg = renderer.room(sim, view)
        masks = private / str(j)
        masks.mkdir()
        writer = cv.VideoWriter(
            str(public / f"{j}.avi"),
            cv.VideoWriter_fourcc(*"FFV1"),
            FPS,
            (sim["width"], sim["height"]),
        )
        if not writer.isOpened():
            raise RuntimeError("Cannot write FFV1 camera video")
        try:
            for frame in frames:
                buf = tuple(a.copy() for a in bg)
                # Keep the chair's texture and material IDs identical before the rider enters.
                offset = len(NAMES) if chair_background and frame["frame"] < START else 0
                for k, o in enumerate(frame["objects"], 1 + offset):
                    renderer.draw(
                        buf,
                        view,
                        o["position"],
                        Rotation.from_quat(o["rotation"]).as_matrix(),
                        o["size"],
                        k,
                        o["shape"],
                        texture,
                    )
                writer.write(dye(buf[0], np.minimum(buf[2], 18), True))
                if offset:
                    buf[2][buf[2] > 0] -= offset
                if not cv.imwrite(str(masks / f"{frame['frame']}.png"), buf[2]):
                    raise OSError("Cannot save instance mask")
        finally:
            writer.release()
    save(
        public / "rig.json",
        {
            "width": sim["width"],
            "height": sim["height"],
            "fps": FPS,
            "frames": len(frames),
            "background": 9,
            "cameras": views,
            "timing": [timing] * 4,
        },
    )
    save(private / "frames.json", frames)
    save(private / "cameras.json", views)
    save(private / "settings.json", sim)


def prepare(name):
    if name in SOLIDS:
        sim = solids(name)
        data = dataset(CACHE, sim)
        title = {
            "still": "Stationary box",
            "slide": "Sliding box",
            "tumble": "Tumbling prism",
            "orbit": "Orbiting sphere",
            "drum": "Rotating cylinder",
            "cross": "Two crossing boxes",
        }[name]
        return {
            "name": name,
            "family": "solid",
            "title": title,
            "simulation": sim,
            "dataset": data.name,
        }
    if name in INTERACTIONS:
        source, title = INTERACTIONS[name]
        sim, _, _ = cmu_suite.configure(cmu_suite.BASE, source, "480p")
        key = digest([name, cache_key(sim), fingerprint(Path(__file__))])
        data = CACHE / key
        if not (data / ".complete").is_file():
            from tempfile import TemporaryDirectory

            with TemporaryDirectory(dir=CACHE) as tmp:
                stage = Path(tmp) / key
                stage.mkdir()
                render_interaction(stage, name, sim)
                (stage / ".vvt-cache").touch()
                (stage / ".complete").write_text(str(size(stage)))
                stage.rename(data)
        return {
            "name": name,
            "family": "chair" if name in CHAIRS else "prop",
            "title": title,
            "source": "13_01" if name in CHAIRS else source,
            "simulation": sim,
            "dataset": key,
        }
    _, _, data, record = cmu_suite.prepare((cmu_suite.BASE, name, "480p"))
    return dict(name=name, family="cmu", **record)
