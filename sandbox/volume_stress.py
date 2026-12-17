"""Reproducible fault injection and matched stress controls. No tracker inputs from labels."""

import cv2 as cv
import numpy as np
from . import cmu_suite, renderer
from .common import read
from .sphere_cases import CACHE
from .scene import truth
from .volume_inputs import (
    LONG,
    OCCLUDE,
    FAULTS,
    DEGRADE,
    LOOKALIKES,
    material,
    prefix,
    render_objects,
    write_trial,
)
from .voxel_scenes import FPS, START, solids


def missing(name, frames):
    lost = np.zeros((4, frames), bool)
    # Keep the initial seed set identical across camera failures.
    if name in ("camera_off", "pair_off"):
        lost[: 1 if name == "camera_off" else 2, START + 1 :] = True
    if name == "drop10":
        rng = np.random.default_rng(42)
        active = frames - START - 1
        ids = rng.choice(4 * active, round(0.1 * 4 * active), replace=False)
        lost[ids // active, START + 1 + ids % active] = True
    return lost


def masked(tmp, name, source):
    base = "05_02" if name in FAULTS else "slide"
    record = read(source / "manifest.json")["inputs"][base]
    public = source / base / "input"
    private = CACHE / record["dataset"] / "truth"
    rig = read(public / "rig.json")
    frames = [{k: f[k] for k in ("frame", "t", "objects")} for f in read(private / "frames.json")]
    lost = missing(name, len(frames))
    sim = record["simulation"] | dict(fault=name)

    def generate(j, view):
        cap = cv.VideoCapture(str(public / f"{j}.avi"))
        try:
            for i in range(len(frames)):
                ok, pic = cap.read()
                mask = cv.imread(str(private / str(j) / f"{i}.png"), 0)
                if not ok or mask is None:
                    raise ValueError(f"{name} missing input {j}/{i}")
                if i == 0:
                    bg = pic.copy()
                if START + 30 <= i < START + 30 + OCCLUDE.get(name, 0):
                    # An opaque screen with background appearance hides all target pixels.
                    pic = bg
                    mask.fill(0)
                yield pic, mask, not lost[j, i]
        finally:
            cap.release()

    write_trial(tmp, rig, sim, frames, generate)
    return record | dict(
        simulation=sim, name=name, control="original/" + base, title=name.replace("_", " ").title()
    )


def paired(tmp, name, source):
    pair = name in LOOKALIKES or name.startswith("clean_")
    base = "cross" if pair else "drum"
    sim = solids(base)
    if pair and not name.endswith("cross"):
        sim.update(scene="touch")
    if not pair:
        # The cylinder's symmetry axis in the renderer is local Y.
        sim.update(scene="rotate_y", texture="uniform" if name == "spin_uniform" else "high")
    sim.update(test=name)
    rig = read(source / base / "input/rig.json")
    frames = []
    for i in range(rig["frames"]):
        t = i / FPS
        sample = t
        if name.endswith("split") and i >= START:
            sample = 0.4 + 1.5 + (t - 0.4) / 2
        items = truth(sim, sample)
        for obj in items:
            obj.update(size=sim["size"], shape=sim["shape"])
            if name.endswith("split"):
                obj["velocity"] = (np.array(obj["velocity"]) * 0.5).tolist()
        frames.append(dict(frame=i, t=t, objects=items))
    identical = name in LOOKALIKES
    tex = material(sim, sim["count"] + 1, False)
    if identical:
        tex[1] = tex[0]

    def generate(j, view):
        bg = renderer.room(sim, view)
        for frame in frames:
            yield (*render_objects(bg, view, frame["objects"], tex, False, identical), True)

    write_trial(tmp, rig, sim, frames, generate)
    control = {
        "same_cross": "original/cross",
        "same_touch": "clean_touch",
        "same_split": "clean_split",
        "spin_uniform": "spin_texture",
    }.get(name)
    return dict(
        name=name,
        title=name.replace("_", " ").title(),
        simulation=sim,
        family="solid",
        control=control,
    )


def stress(tmp, name, source):
    if name.startswith("long_"):
        clip = name[5:]
        cmu_suite.FOCUS[name] = (clip, LONG[clip], 180, "clutter", "Six seconds / " + clip)
        _, _, data, record = cmu_suite.prepare((cmu_suite.BASE, name, "480p"))
        return prefix(tmp, record | dict(name=name, family="cmu"), data / "input")
    if name in OCCLUDE or name in FAULTS:
        return masked(tmp, name, source)
    if name in DEGRADE:
        sim = solids("slide") | DEGRADE[name]
        renderer.generate(tmp, sim)
        return dict(
            name=name,
            title=name.replace("_", " ").title(),
            family="solid",
            simulation=sim,
            control="original/slide",
        )
    return paired(tmp, name, source)
