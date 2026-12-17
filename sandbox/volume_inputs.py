"""Private simulator for continuous standing starts and controlled stress replays."""

import argparse
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2 as cv
import numpy as np
from scipy.spatial.transform import Rotation

from . import cmu_suite, mocap, renderer, voxel_score
from .common import ROOT, digest, read, save
from .human import NAMES, PARTS, skeleton
from .materials import dye
from .runner import fingerprint
from .sphere_cases import CACHE
from .sphere_bench import LOWER, reference
from .voxel_body import exact_frames
from .voxel_scenes import FPS, START, INTERACTIONS, SOLIDS, plan, component

STAND = TRANSITION = FPS
ACTION = START + STAND + TRANSITION
LONG = {"05_02": 2.0, "13_01": 11.0, "49_20": 0.5, "75_08": 4.0, "87_05": 0.5, "114_12": 1.0}
OCCLUDE = {"hidden_100": 3, "hidden_300": 9, "hidden_600": 18}
LOOKALIKES = ("same_cross", "same_touch", "same_split")
FAULTS = ("camera_off", "pair_off", "drop10")
DEGRADE = {"blur": {"blur_ms": 16}, "noise": {"noise": 12}, "low_texture": {"texture": "low"}}
STRESS = [
    *("long_" + n for n in LONG),
    *OCCLUDE,
    *LOOKALIKES,
    "spin_texture",
    "spin_uniform",
    *FAULTS,
    *DEGRADE,
]
# Extra paired controls do not enter the 20 stress scores.
CONTROLS = ["clean_touch", "clean_split", "spin_clean"]


def names(suite):
    if suite == "diagnostic":
        from .volume_diagnostic import CASES

        return list(CASES)
    if suite == "original":
        return plan()
    if suite == "calibrated":
        return [n for n in plan() if n not in SOLIDS]
    if suite == "stress":
        return STRESS + CONTROLS
    raise ValueError(suite)


def phase(i, action):
    if i < START:
        return "background"
    if i >= action:
        return "action"
    return "standing" if i < START + STAND else "transition"


def extend(frames):
    """Keep the original action geometry unchanged, including exact knee references."""
    target = frames[START]["objects"]
    neutral = skeleton("human_still", 0.4, 1.4)
    offset = np.array(target[0]["position"]) - neutral[0][0]
    offset[1] = 0
    standing = [
        component("body", name, p + offset, PARTS[name], "sphere", r)
        for name, (p, r) in zip(NAMES, neutral, strict=True)
    ]
    begin, end = reference(dict(objects=standing), LOWER), reference(frames[START], LOWER)
    intro = []
    for i in range(START, ACTION):
        t = max(0, (i - START - STAND + 1) / (TRANSITION + 1))
        w = t * t * (3 - 2 * t)
        items = []
        for a, b in zip(standing, target[: len(NAMES)], strict=True):
            if a["part"] != b["part"]:
                raise ValueError("Body component order changed")
            p = (1 - w) * np.array(a["position"]) + w * np.array(b["position"])
            r, q = Rotation.from_quat([a["rotation"], b["rotation"]])
            rot = r * Rotation.from_rotvec(w * (r.inv() * q).as_rotvec())
            items.append(component("body", a["part"], p, a["size"], "sphere", rot))
        items[0]["joints"] = dict(zip(LOWER, ((1 - w) * begin + w * end).tolist(), strict=True))
        # Accessories remain fixed at their initial pose during the lead-in.
        items.extend(target[len(NAMES) :])
        intro.append(dict(frame=i, t=i / FPS, objects=items))
    return (
        frames[:START]
        + intro
        + [
            dict(frame=i, t=i / FPS, objects=f["objects"], action_t=f["t"] - START / FPS)
            for i, f in enumerate(frames[START:], ACTION)
        ]
    )


def material(sim, count, human):
    amplitude = {"uniform": 0, "low": 9, "medium": 30, "high": 58}[sim["texture"]]
    tex = np.random.default_rng(sim["seed"]).uniform(-amplitude, amplitude, (count, 3, 24, 24))
    if human:
        tex = tex[:, :, :12, :12].repeat(2, axis=2).repeat(2, axis=3)
        tex[18:] = tex[17]
    return tex


def render_objects(buf, view, objects, tex, human, identical=False):
    image, z, labels = (a.copy() for a in buf)
    for k, item in enumerate(objects, 1):
        renderer.draw(
            (image, z, labels),
            view,
            item["position"],
            Rotation.from_quat(item["rotation"]).as_matrix(),
            item["size"],
            k,
            item["shape"],
            tex,
        )
    colors = np.minimum(labels, 1 if identical else 18)
    return dye(image, colors, human), labels


def write_trial(tmp, rig, sim, frames, generate):
    public, private = tmp / "input", tmp / "truth"
    public.mkdir()
    private.mkdir()
    rig["frames"] = len(frames)
    rig["timing"] = []
    for j, view in enumerate(rig["cameras"]):
        folder = private / str(j)
        folder.mkdir()
        timing = []
        writer = cv.VideoWriter(
            str(public / f"{j}.avi"), cv.VideoWriter_fourcc(*"FFV1"), FPS, (640, 480)
        )
        if not writer.isOpened():
            raise RuntimeError("Cannot write FFV1")
        try:
            for i, (bgr, labels, present) in enumerate(generate(j, view)):
                timing.append(dict(t=i / FPS, present=bool(present)))
                writer.write(bgr if present else np.zeros_like(bgr))
                if not cv.imwrite(
                    str(folder / f"{i}.png"), labels if present else np.zeros_like(labels)
                ):
                    raise OSError("Mask export failed")
        finally:
            writer.release()
        if len(timing) != len(frames):
            raise ValueError("Camera length mismatch")
        rig["timing"].append(timing)
    save(public / "rig.json", rig)
    save(private / "frames.json", frames)
    save(private / "cameras.json", rig["cameras"])
    save(private / "settings.json", sim)


def prefix(tmp, record, public):
    data = CACHE / record["dataset"]
    private = data / "truth"
    name = record["name"]
    frames = extend(
        exact_frames(name, record) if name in INTERACTIONS else read(private / "frames.json")
    )
    sim = record["simulation"] | dict(
        seconds=len(frames) / FPS, standing_frames=STAND, transition_frames=TRANSITION
    )
    tex = material(sim, max(18, len(frames[START]["objects"])), True)
    rig = read(public / "rig.json")

    def generate(j, view):
        bg = renderer.room(sim, view)
        stream = cv.VideoCapture(str(public / f"{j}.avi"))
        try:
            for i, f in enumerate(frames):
                if START <= i < ACTION:
                    if i == START or i >= START + STAND:
                        pic, mask = render_objects(bg, view, f["objects"], tex, True)
                else:
                    ok, pic = stream.read()
                    k = i if i < START else i - STAND - TRANSITION
                    mask = cv.imread(str(private / str(j) / f"{k}.png"), 0)
                    if not ok or mask is None:
                        raise ValueError(f"{name} missing source frame {k}")
                yield pic, mask, True
        finally:
            stream.release()

    write_trial(tmp, rig, sim, frames, generate)
    return record | dict(simulation=sim, action=ACTION)


def prep(task):
    source, root, suite, name, binary, version = task
    cv.setNumThreads(1)
    work = root / name
    work.mkdir(exist_ok=True)
    key = digest([version, suite, name])
    dest = CACHE / key
    if not (dest / "record.json").exists():
        with TemporaryDirectory(dir=CACHE) as tmp:
            stage = Path(tmp) / key
            stage.mkdir()
            mocap.CLIPS.update(cmu_suite.INDEX)
            if suite == "calibrated":
                original = read(source / "manifest.json")["inputs"][name]
                public = source / name / "input"
                if {p.name: fingerprint(p) for p in public.iterdir()} != original["sha256_inputs"]:
                    raise ValueError(f"{name} changed footage")
                record = prefix(stage, original, public)
            elif suite == "diagnostic":
                from .volume_diagnostic import diagnostic

                record = diagnostic(stage, name, source)
            else:
                from .volume_stress import stress

                record = stress(stage, name, source)
            save(stage / "record.json", record | dict(dataset=key))
            stage.rename(dest)
    record = read(dest / "record.json")
    public = work / "input"
    if not public.exists():
        public.symlink_to((dest / "input").resolve(), target_is_directory=True)
    if public.resolve() != (dest / "input").resolve():
        raise ValueError("Input version changed. Use a new directory.")
    record["sha256_inputs"] = {p.name: fingerprint(p) for p in public.iterdir()}
    if not (work / "done.json").exists():
        subprocess.run(
            [
                binary,
                public,
                root / "tracking.json",
                "persistent",
                work / "predictions.jsonl",
                work / "voxels.jsonl",
            ],
            check=True,
        )
        voxel_score.score_case((root, record, read(root / "tracking.json")["voxel"], 0))
        save(work / "done.json", record)
    elif read(work / "done.json") != record:
        raise ValueError("Changed inputs")
    print("Prepared", suite, name, flush=True)
    return record


def build(source, root, suite, binary, jobs):
    original = read(source / "manifest.json")
    if not original["complete"] or suite == "original":
        raise ValueError("Require completed original benchmark and a new suite")
    root.mkdir(exist_ok=True, parents=True)
    version = digest(
        [
            fingerprint(source / "manifest.json"),
            fingerprint(Path(__file__)),
            fingerprint(Path(__file__).with_name(f"volume_{suite}.py"))
            if suite in ("stress", "diagnostic")
            else "",
        ]
    )
    save(root / "tracking.json", original["tracking"])
    tasks = [(source, root, suite, n, binary, version) for n in names(suite)]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        records = list(pool.map(prep, tasks))
    save(
        root / "manifest.json",
        dict(
            complete=True,
            suite=suite,
            mode="persistent",
            tracking=original["tracking"],
            source_hash=fingerprint(source / "manifest.json"),
            inputs={r["name"]: r for r in records},
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "runs/voxel-v1")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--suite", choices=["calibrated", "stress", "diagnostic"], required=True)
    parser.add_argument("--binary", type=Path, default=ROOT / "build/release/replay")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    build(args.source, args.out, args.suite, args.binary, args.jobs)
