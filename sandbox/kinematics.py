"""Check the truth trajectories before judging estimates against them."""

import numpy as np

from .challenges import exercise
from .common import ROOT
from .human import SIZES
from .mocap import CLIPS
from .sphere_bench import write_table
from .sphere_cases import SETTINGS


def audit(motion, seconds, fps=60):
    # These are simulation tolerances. The model only represents hinge flexion.
    knees = []
    elbows = []
    floor = []
    gaps = []
    speed = []
    prior = None
    for t in np.arange(0.4, seconds, 1 / fps):
        poses = exercise("human_lab_" + motion, float(t), seconds)
        xyz = np.array([p for p, r in poses])
        rotations = np.array([r.as_matrix() for p, r in poses])
        if not (np.isfinite(xyz).all() and np.isfinite(rotations).all()):
            raise ValueError(f"{motion}: nonfinite transforms")
        down = -rotations[:, :, 1]
        floor.append(
            min(xyz[:, 1] - np.linalg.norm(rotations[:, 1, :] * SIZES / 2, axis=1))
        )
        if prior is not None:
            speed.append(float(np.max(np.linalg.norm(xyz - prior, axis=1))) * fps)
        prior = xyz
        for offset in (5, 11):
            for i, angle, a, b in [
                (offset, knees, 0.43, 0.43),
                (offset + 3, elbows, 0.305, 0.266),
            ]:
                # The local X axis is the hinge axis in the scripted clips.
                cosine = np.clip(down[i] @ down[i + 1], -1.0, 1.0)
                flex = np.degrees(np.arccos(cosine))
                if motion not in CLIPS:
                    signed = np.cross(down[i], down[i + 1]) @ rotations[i, :, 0]
                    if (1 if angle is knees else -1) * signed < -1e-6:
                        flex = -flex
                    gaps.append(
                        np.linalg.norm(
                            xyz[i] + a * down[i] / 2 - xyz[i + 1] + b * down[i + 1] / 2
                        )
                    )
                angle.append(flex)
    max_gap = max(gaps, default=0.0)
    return dict(
        motion=motion,
        source="CMU" if motion in CLIPS else "script",
        fps=fps,
        knee_min_deg=min(knees),
        knee_max_deg=max(knees),
        elbow_min_deg=min(elbows),
        elbow_max_deg=max(elbows),
        worst_connection_mm=max_gap * 1000 if gaps else None,
        lowest_surface_mm=1000 * min(floor),
        peak_segment_speed_m_s=max(speed),
        passed=bool(
            min(knees) >= -0.1
            and max(knees) <= 140
            and min(elbows) >= -0.1
            and max(elbows) <= 150
            and max_gap < 1e-5
            and min(floor) >= (-0.02 if motion in CLIPS else 0)
        ),
    )


def run():
    rows = [audit(m, s) for m, s in SETTINGS["motions"].items()]
    target = ROOT / "runs/kinematics.csv"
    target.parent.mkdir(exist_ok=True)
    write_table(target, rows)
    if not all(r["passed"] for r in rows):
        raise SystemExit(
            "Failed trajectories: "
            + str([r["motion"] for r in rows if not r["passed"]])
        )


if __name__ == "__main__":
    run()
