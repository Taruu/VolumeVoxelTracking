"""Forty deterministic camera trials. Reference poses stay in the simulator."""

from math import sin, cos, pi

from scipy.spatial.transform import Rotation
from .common import read
from . import renderer
from .voxel_scenes import FPS, START, solids
from .volume_inputs import material, render_objects, write_trial

COUNTS = dict(
    admission=6, endurance=6, bend=6, contact=6, obstruction=6, rotation=4, peer=4, camera=2
)
CASES = {
    f"{family}_{n}": (family, n) for family, count in COUNTS.items() for n in range(1, count + 1)
}


def pose(family, n, t):
    # XYZ in metres. Linked blocks bend around their common edge.
    w = 1.35 + 0.15 * n
    x = 0.38 * sin(w * t)
    y = 1.1 + 0.08 * sin(0.9 * t)
    size = [0.32, 0.27, 0.25]

    def obj(x, y, z, angles=(0, 0, 0), shape="box", dims=size):
        return dict(
            position=[x, y, z],
            rotation=Rotation.from_euler("xyz", angles).as_quat().tolist(),
            shape=shape,
            size=dims,
        )

    if family == "bend":
        angle = (0.25 + 0.13 * n) * sin(t * w)
        rot = Rotation.from_euler("xyz", [angle if n % 2 else 0, angle if n > 3 else 0, angle])
        v = rot.apply([0, 0.21, 0])
        return [
            obj(x, y - 0.21, 0, dims=[0.21, 0.42, 0.21]),
            obj(x + v[0], y + v[1], v[2], rot.as_euler("xyz"), dims=[0.21, 0.42, 0.21]),
        ]
    if family == "rotation":
        return [
            obj(
                0,
                y,
                0,
                [0.4 * sin(t) if n < 3 else 0, w * t, 0.35 * t if n == 2 else 0],
                "cylinder" if n > 2 else "box",
                [0.48, 0.33, 0.41] if n < 3 else [0.4, 0.46, 0.4],
            )
        ]
    if family == "contact":
        gap = max(0, cos(t * pi / 1.5)) * 0.46
        z = 0.18 * sin(t * w) if n > 2 else 0.0
        return [
            obj(-0.16 - gap, y, z),
            obj(0.16 + gap, y, -z, [0, 0, 0.2 * sin(t)] if n >= 5 and gap > 0.1 else [0, 0, 0]),
        ]
    if family == "peer":
        u = max(t - 0.85, 0.0)
        d = min(0.65, 0.27 * u)
        other = x + 0.39 + (d if n % 2 else 0.16 * sin(u * 4))
        return [
            obj(x - 0.2, y, 0),
            obj(other - 0.2, y + (d if n % 2 == 0 else 0), 0.12 * sin(2 * u) if n > 2 else 0),
        ]
    if family == "admission" and n >= 5:
        return [obj(x, y, 0), obj(-0.55 + 0.38 * t, y, 0.35)]
    if family == "endurance":
        return [obj(x, y, 0.23 * cos(w * t), [0.25 * sin(t), (0.1 * n) * t, 0.15 * cos(0.4 * t)])]
    return [obj(x, y, 0)]


def diagnostic(tmp, name, source):
    family, n = CASES[name]
    length = FPS * ((12 + 3 * n) if family == "endurance" else 4 if family == "obstruction" else 3)
    rig = read(source / "slide/input/rig.json")
    frames = []
    for i in range(START + length):
        items = pose(family, n, (i - START) / FPS) if i >= START else []
        for j, o in enumerate(items, 1):
            o.update(id=j, observable=True)
        frames.append(dict(frame=i, t=i / FPS, objects=items))
    sim = solids("slide") | dict(
        count=len(items),
        seconds=len(frames) / FPS,
        seed=6100 + list(CASES).index(name),
        texture="uniform" if family == "rotation" and n == 4 else "high",
        test=name,
    )
    tex = material(sim, len(items) + 1, False)
    same = family in ("contact", "peer", "admission") and n % 2 == 0
    if same:
        tex[1] = tex[0]

    def generate(j, view):
        bg = renderer.room(sim, view)
        for i, frame in enumerate(frames):
            image, labels = render_objects(bg, view, frame["objects"], tex, False, same)
            f = i - START
            if family == "obstruction" and 30 <= f < 30 + (3, 9, 18, 30, 45, 60)[n - 1]:
                cols = slice(None) if n % 2 == 0 else slice(0, 320)
                image[:, cols] = bg[0][:, cols, None]
                labels[:, cols] = 0
            if family == "peer" and n >= 3 and 32 <= f < 50:
                mask = labels == 2
                image[mask] = bg[0][mask, None]
                labels[mask] = 0
            missing = (
                family == "camera" and 15 <= f < 70 and (j == (f // 6) % 4 if n == 1 else j < 2)
            )
            yield image, labels, not missing

    write_trial(tmp, rig, sim, frames, generate)
    return dict(
        name=name,
        title=f"{family.title()} {n}",
        family="solid",
        simulation=sim,
        perturbation=n if family == "admission" and n <= 4 else 0,
    )
