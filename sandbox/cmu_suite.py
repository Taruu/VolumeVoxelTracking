"""Fixed CMU-96 trial plan and paired room tests for five virtual trackers."""

from concurrent.futures import ProcessPoolExecutor
from math import cos, radians, sin

import numpy as np

from . import mocap
from .common import ROOT, read
from .kinematics import audit
from .mocap_bench import FPS, RESOLUTIONS
from .runner import dataset
from .sphere_cases import CACHE, simulation

INDEX = read(ROOT / "configs/cmu96.json")
ROOMS = {4: 1.78, 7: 3.20}
ANGLES = (45, 90, 180)
BASE = "7m-90"
# start in original recording, active frame count, furniture, display title
FOCUS = {
    "ride": ("13_01", 11.0, 246, "ride", "Riding a rolling chair"),
    "turn": ("05_02", 3.55, 156, "clutter", "Dance and pirouette"),
    "strike": ("10_03", 0.9, 63, "clutter", "Running soccer kick"),
    "fixed": ("13_01", 11.0, 246, "fixed", "Fixed chair"),
    "seat": ("13_01", 11.0, 246, "clutter", "Sit and stand without a chair"),
    "box": ("13_01", 11.0, 246, "box", "Box crossing the view"),
    "chair": ("13_01", 11.0, 246, "chair", "Empty chair crossing the view"),
    "clear": ("13_01", 11.0, 246, "clear", "Empty room control"),
    "jumps360": ("75_08", 3.5, 174, "clutter", "Turning jumps"),
    "running": ("104_10", 0.0, 82, "clutter", "Run and brake"),
    "balance": ("49_20", 0.7, 186, "clutter", "One-leg balance"),
}


def plan():
    for clip in INDEX:
        yield BASE, clip
    for motion in FOCUS:
        if motion in ("ride", "turn", "strike"):
            for side in ROOMS:
                for angle in ANGLES:
                    yield f"{side}m-{angle}", motion
        else:
            yield BASE, motion


def window(clip):
    # Maximize joint travel in a two-second interval, independent of tracker output.
    rate, joints = mocap.recording(clip)
    parts = ["lfoot", "rfoot", "ltibia", "rtibia", "lhand", "rhand", "head"]
    xyz = np.stack([joints[k] for k in parts], axis=1)
    travel = np.linalg.norm(np.diff(xyz, axis=0), axis=2).sum(axis=1)
    score = np.convolve(travel, np.ones(2 * rate - 1), mode="valid")
    if len(xyz) < 2 * rate or not np.isfinite(score).all():
        raise ValueError(f"Invalid source {clip}")
    return int(np.argmax(score)) / rate


def rig(layout):
    side, angle = map(int, layout.split("m-"))
    radius = ROOMS[side]
    rigs = []
    for sign, height in [(-1, 1.55), (1, 1.90)]:
        a = radians(sign * angle / 2)
        rigs.append(
            dict(origin=[radius * sin(a), height, radius * cos(a)], target=[0, 0.92, 0])
        )
    return dict(room=[side, 2.8, side], rigs=rigs, angle=angle, distance=radius)


def configure(layout, motion, resolution):
    if motion in FOCUS:
        clip, start, frames, props, title = FOCUS[motion]
    else:
        clip, start, frames, props = motion, window(motion), 60, "clutter"
        title = INDEX[clip][0].split("__")[1].replace("-", " ").capitalize()
        if len(title) > 37:
            title = title[:37].rsplit(" ", 1)[0] + "…"
    mocap.CLIPS[motion] = INDEX[clip]
    mocap.START[motion] = start
    rate, joints = mocap.world(motion)
    hip = (joints["lfemur"] + joints["rfemur"])[: frames * (rate // FPS)] / 2
    offset = -(hip.min(0) + hip.max(0)) / 2
    offset[1] = 0
    seconds = (frames + 12) / FPS
    width, height = RESOLUTIONS[resolution]
    sim = simulation("corners-90", motion, FPS, seconds=seconds) | rig(layout)
    sim.update(
        props=props,
        offset=offset.tolist(),
        width=width,
        height=height,
        bvh_sha256=INDEX[clip][1],
        start_s=start,
    )
    return sim, title, rate


def prepare(job):
    layout, motion, resolution = job
    sim, title, rate = configure(layout, motion, resolution)
    # Retain extreme flexion and low poses in the stress suite. Report the
    # standing-model tolerance check separately from trajectory validity.
    check = audit(motion, sim["seconds"], FPS)
    data = dataset(CACHE, sim)
    return (
        layout,
        motion,
        data,
        dict(
            dataset=data.name,
            source_file=mocap.CLIPS[motion][0],
            sha256=sim["bvh_sha256"],
            start_s=sim["start_s"],
            source_fps=rate,
            simulation=sim,
            title=title,
            kinematics=check,
        ),
    )


def inputs(resolution, jobs):
    mocap.CLIPS.update(INDEX)
    mocap.fetch()
    CACHE.mkdir(exist_ok=True, parents=True)
    tasks = [(layout, motion, resolution) for layout, motion in plan()]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for i, result in enumerate(pool.map(prepare, tasks), 1):
            print(f"Inputs {i}/{len(tasks)}", *result[:2], flush=True)
            yield result


def main():
    import argparse
    from pathlib import Path

    from .mocap_bench import benchmark

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--before", type=Path)
    parser.add_argument("--resolution", choices=RESOLUTIONS, default="480p")
    parser.add_argument("--binary", type=Path, default=ROOT / "build/release/replay")
    parser.add_argument(
        "--jobs", type=int, default=4, help="Camera simulation processes"
    )
    parser.add_argument("--video", action="store_true")
    parser.set_defaults(
        workers=[2], parallel_decode=True, strict_processing=False, strict_budget=False
    )
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a fresh output directory")
    from .cmu_report import report

    make_video = args.video
    args.video = False
    benchmark(args, inputs(args.resolution, args.jobs))
    report(args.out)
    if make_video:
        from .mocap_video import render

        render(args.out, args.binary)


if __name__ == "__main__":
    main()
