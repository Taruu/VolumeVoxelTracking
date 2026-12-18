"""Benchmark independent virtual markers on the public voxel suite inputs."""

import argparse
from pathlib import Path

from .common import ROOT, read
from .sphere_bench import LOWER, calibration

PATCHES = tuple(f"P{k}" for k in range(1, 6))


def settings(tracking, body):
    # Reuse only the neutral placement. No links, braces, joint constraints or hip plane.
    regions = []
    if body:
        graph = calibration("standing", lower=True)
        # The two forward stereo pairs see the front of the upper band.
        # Seed the volume 8 cm behind that observed surface.
        for _, x, y, z, radius in graph["nodes"]:
            regions.append(dict(offset=[x, y - 0.865, z - 0.18], radius=radius))
        if tuple(r[0] for r in graph["nodes"]) != LOWER:
            raise ValueError("Unexpected calibration order")
    return tracking | dict(volume_markers=dict(automatic=len(PATCHES), regions=regions))


def replay(source, root, binary, suite="original", mode="v1", jobs=4, recovery=True):
    from .volume_inputs import build
    from .volume_matrix import replay as run

    if root.exists():
        raise ValueError(f"Choose a fresh output directory instead of {root}")
    if (
        suite != "original"
        and read(source / "manifest.json").get("suite", "original") == "original"
    ):
        prepared = root.parent / (root.name + "-inputs")
        build(source, prepared, suite, binary, jobs)
        source = prepared
    run(source, root, binary, suite, mode, recovery=recovery)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--suite", choices=("original", "calibrated", "stress", "diagnostic"), default="original"
    )
    parser.add_argument(
        "--tracker",
        choices=(
            "v1",
            "v2",
            "v3",
            "v4",
            "v5",
            "v5_1",
            "v5_2",
            "v5_3",
            "v5_4",
            "v5_6",
            "v5_local",
            "v6",
            "v7",
            "v8",
            "v9",
            *(f"v6_{i}" for i in range(1, 7)),
            "v6_output",
            "v6_persistent",
            "v6_independent",
        ),
        default="v1",
    )
    parser.add_argument("--source", type=Path, default=ROOT / "runs/voxel-v1")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--binary", type=Path, default=ROOT / "build/release/replay")
    parser.add_argument("--stage", choices=("all", "replay", "score", "video"), default="all")
    parser.add_argument(
        "--no-recovery",
        action="store_true",
        help="Disable expanded search and three-frame confirmation for the template ablation",
    )
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("Use at least one worker")
    if args.stage in ("all", "replay"):
        replay(
            args.source,
            args.out,
            args.binary,
            args.suite,
            args.tracker,
            args.jobs,
            not args.no_recovery,
        )
    if args.stage in ("all", "score"):
        from .volume_score import evaluate

        evaluate(args.out, args.jobs)
    if args.stage in ("all", "video"):
        from .volume_review import review
        from .volume_video import movie

        movie(args.out, args.jobs)
        review(args.out)


if __name__ == "__main__":
    main()
