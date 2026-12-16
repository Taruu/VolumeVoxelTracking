"""The same motion scripts viewed by each independent four-camera layout."""

import argparse

from .common import DEFAULT, ROOT, read
from .human import NAMES
from .runner import dataset

ROLES = (
    "hip",
    "chest",
    "left_foot",
    "right_foot",
    "left_knee",
    "right_knee",
    "left_elbow",
    "right_elbow",
)
SETTINGS = read(ROOT / "configs/spheres.json")
CACHE = ROOT / "runs/cache"


def requested_rate():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fps", type=int, choices=[18, 30], default=SETTINGS["simulation"]["fps"]
    )
    return parser.parse_args().fps


def settings_at(fps):
    return SETTINGS | {"simulation": SETTINGS["simulation"] | {"fps": fps}}


def simulation(layout, motion, fps=SETTINGS["simulation"]["fps"], *, seconds=None):
    rigs = [dict(origin=p, target=[0, 0.92, 0]) for p in SETTINGS["layouts"][layout]]
    return (
        DEFAULT["simulation"]
        | SETTINGS["simulation"]
        | dict(
            fps=fps,
            rgb=True,
            rigs=rigs,
            scene="human_lab_" + motion,
            seconds=SETTINGS["motions"][motion] if seconds is None else seconds,
            shape="sphere",
            count=len(NAMES),
        )
    )


def cases():
    for layout in SETTINGS["layouts"]:
        for motion in SETTINGS["motions"]:
            yield layout, motion


def prepare(job):
    layout, motion, fps = job
    data = dataset(CACHE, simulation(layout, motion, fps))
    return layout, motion, data.name


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    rate = requested_rate()
    CACHE.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        for result in pool.map(prepare, ((a, b, rate) for a, b in cases())):
            print(*result, flush=True)
