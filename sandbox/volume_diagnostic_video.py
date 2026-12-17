"""Encode the additional 40 trials as a separate movie, never in the 228 denominator."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path
from .cmu_video import concatenate, encode, table
from .common import read
from .volume_compare_video import segment
from .volume_matrix import compared_modes
from .volume_compare import precision_cards
from .volume_review import review
from .volume_inputs import FPS, names


def movie(root, jobs):
    output = root / "extra"
    folder = output / "segments"
    folder.mkdir(exist_ok=True, parents=True)
    output.mkdir(exist_ok=True)
    modes = compared_modes(root)
    meta = [read(root / "diagnostic" / mode / "manifest.json") for mode in modes]
    for m in meta:
        if (
            not m.get("complete")
            or m["chapters"] != meta[0]["chapters"]
            or m["binary"] != meta[0]["binary"]
        ):
            raise ValueError("Unmatched diagnostic run")
    tasks = [(root, "diagnostic", i, i + 1) for i in range(len(names("diagnostic")))]
    chapters = [dict(c, trial="diagnostic / " + c["trial"]) for c in meta[0]["chapters"]]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        lines = []
        for path in pool.map(segment, tasks):
            print("Encoded", path, flush=True)
            lines.append(f"file '{path}'")
    cursor = meta[0]["frames"]
    data = []
    for name, m in zip(modes, meta, strict=True):
        label = name.upper().replace("_6", ".6")
        g = m["groups"][0]
        data.append(
            [
                label,
                *(
                    f"{g['patch_' + field]:.1f}%"
                    for field in ("within5_pct", "within10_pct", "last_pct", "lost_pct")
                ),
            ]
        )
    summary = table(
        "40 DIAGNOSTIC TRIALS    /    PATCHES",
        "Where attachment breaks down",
        "Additional trials are scored separately. Longer sequences contribute more marker samples.",
        ("TRACKER", "5 CM", "10 CM", "LAST ½ s", "LOST"),
        data,
        "Blue points show contributing voxels. Green rings show map insertions. Gold bars mark drift.",
    )
    encode(folder / "Diagnostics.mp4", repeat(summary, 8 * FPS))
    lines.append("file 'Diagnostics.mp4'")
    chapters.append(dict(start_s=round(cursor / FPS, 3), trial="summary", name="Diagnostics"))
    cursor += 8 * FPS
    for name, card in precision_cards(root, "diagnostic"):
        encode(folder / (name + ".mp4"), repeat(card, 8 * FPS))
        lines.append(f"file '{name}.mp4'")
        chapters.append(dict(start_s=round(cursor / FPS, 3), trial="summary", name=name))
        cursor += 8 * FPS
    concatenate(output, folder, lines, chapters, cursor)
    review(output, {"diagnostic": dict(zip(modes, meta, strict=True))}, chapters)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--jobs", type=int, default=5)
    args = parser.parse_args()
    movie(args.root, args.jobs)
