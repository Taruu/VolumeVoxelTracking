"""Resumable matched benchmark. Keep scoring and movie encoding outside timed passes."""

import argparse
from pathlib import Path
from .volume_matrix import replay, describe
from .volume_placement import initial_selections
from .common import read


def run(root, original, calibrated, stress, diagnostic, binary, passes, candidate="v6"):
    for repeat in range(passes):
        for suite, source in (
            ("original", original),
            ("calibrated", calibrated),
            ("stress", stress),
            ("placed", original),
            ("diagnostic", diagnostic),
        ):
            folder = root / ("surface" if suite == "placed" else "results") / suite
            target = "original" if suite == "placed" else suite
            if (folder / f"timing-{repeat}.csv").exists():
                info = describe(source, binary, target, candidate)[1]
                prior = read(folder / candidate / "manifest.json")
                if any(info[k] != prior[k] for k in ("binary", "cpus", "source_hash", "tracker")):
                    raise ValueError(f"Incompatible run {folder}")
                continue
            picks = initial_selections(source, folder.parent) if suite == "placed" else None
            mode = {"v6": "material", "v7": "precision", "v8": "continuity", "v9": "transport"}[candidate]
            replay(source, folder, binary, target, mode, repeat=repeat, placements=picks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "original", "calibrated", "stress", "diagnostic", "binary"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--passes", type=int, choices=(1, 3), default=3)
    parser.add_argument("--candidate", choices=("v6", "v7", "v8", "v9"), default="v6")
    run(**vars(parser.parse_args()))
