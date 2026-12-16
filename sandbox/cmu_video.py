"""One real-speed movie, with controlled experiments followed by the CMU catalog."""

import csv
import subprocess
from textwrap import shorten
from concurrent.futures import ProcessPoolExecutor
from itertools import chain, repeat
from pathlib import Path

import cv2 as cv
import numpy as np

from .cmu_suite import ANGLES, BASE, FOCUS, INDEX, ROOMS
from .common import digest, read
from .human_demo import GRAY, MINT, WHITE, title
from .mocap_video import BLUE, FPS, LINE, page, performance, trial
from .runner import fingerprint
from .sphere_bench import write_table
from .sphere_video import video_command


def table(tag, heading, subhead, labels, rows, note, right="5 TRACKERS    /    30 Hz"):
    img = page(tag, heading, right)
    title(img, subhead, 48, 188, 29)
    xs = (48, 788, 1170, 1520, 1872)
    for i, label in enumerate(labels):
        title(img, label, xs[i], 295, 23, BLUE, True, i != 0)
    for j, row in enumerate(rows):
        y = 371 + 87 * j
        for i, text in enumerate(row):
            title(img, text, xs[i], y, 31, MINT if i == 1 else WHITE, True, i != 0)
        cv.line(img, (48, y + 59), (1872, y + 59), LINE)
    title(img, note, 48, 965, 26, GRAY)
    return img


def summaries(root, manifest, cases):
    data = {(c["layout"], c["motion"]): c for c in cases}
    main = [data[BASE, k] for k in INDEX]
    ranked = sorted(main, key=lambda r: r["within10_pct"])
    mean = np.mean([r["within10_pct"] for r in main])
    labels = ["TRIAL", "WITHIN 10 CM", "ALL FIVE", "LOST", "ENGINE P95"]

    def row(name, c):
        return [
            name,
            f"{float(c['within10_pct']):.1f}%",
            f"{float(c['all_within10_pct']):.1f}%",
            f"{float(c['lost_pct']):.1f}%",
            f"{float(c['core_p95_ms']):.2f} ms",
        ]

    yield (
        "catalog",
        table(
            "CMU   /   96 RECORDINGS",
            "Where tracking struggled",
            f"Across 96 two-second windows, {mean:.1f}% of points were within 10 cm. These six trials scored lowest.",
            labels,
            [
                row(
                    c["motion"]
                    + "   "
                    + shorten(
                        manifest["inputs"][BASE + "/" + c["motion"]]["title"],
                        width=26,
                        placeholder="…",
                    ),
                    c,
                )
                for c in ranked[:6]
            ],
            "Each trial starts from the same standing calibration. Predicted and lost points count as misses.",
        ),
    )
    rooms = []
    for side in ROOMS:
        for angle in ANGLES:
            layout = f"{side}m-{angle}"
            values = [data[layout, motion] for motion in ("ride", "turn", "strike")]
            rooms.append(
                [
                    f"{side} m room    /    {angle}°",
                    *(f"{v['within10_pct']:.1f}%" for v in values),
                    f"{max(v['core_p95_ms'] for v in values):.2f} ms",
                ]
            )
    yield (
        "angles",
        table(
            "PAIRED TESTS   /   VIEWPOINT",
            "Room size and camera angle",
            "Each column repeats the same motion. Percentages show the share of points within 10 cm.",
            ["LAYOUT", "ROLLING CHAIR", "PIROUETTE", "KICK", "WORST P95"],
            rooms,
            "Camera distance changes with room size. The last column shows the slowest engine P95 among the three trials.",
        ),
    )
    yield (
        "furniture",
        table(
            "PAIRED TESTS   /   CMU 13_01",
            "Moving furniture and occlusion",
            "The same sit-to-stand recording, with a different room setup each time. Cameras are 90° apart in a 7 m room.",
            labels,
            [
                row(FOCUS[k][-1], data[BASE, k])
                for k in ("clear", "seat", "box", "chair", "fixed", "ride")
            ],
            "The empty chair and box move independently. In the last trial the chair carries the seated subject 92 cm and back.",
        ),
    )
    with (root / "groups.csv").open() as stream:
        groups = {r["group"]: r for r in csv.DictReader(stream)}
    seated = []
    for side in ROOMS:
        for angle in ANGLES:
            r = groups[f"seated/{side}m-{angle}"]
            seated.append(row(f"{side} m room    /    {angle}°", r))
    fixed = float(groups["seated/fixed"]["within10_pct"])
    yield (
        "seated",
        table(
            "ROLLING CHAIR   /   3.5 SECONDS SEATED",
            "What happens during the ride?",
            f"The fixed chair scored {fixed:.1f}% within 10 cm over the same interval in the 7 m room at 90°.",
            labels,
            seated,
            "An estimate can have voxel support and still be far from the joint. The lost column counts only missing estimates.",
        ),
    )
    yield "performance", performance(manifest)


def encode(path, frames):
    cmd = video_command(path.with_suffix(".partial.mp4"), FPS)
    cmd[cmd.index("-threads") + 1] = "2"
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
        for img in frames:
            encoder.stdin.write(img)
    if encoder.returncode:
        raise RuntimeError(f"Encoding failed for {path.name}")
    path.with_suffix(".partial.mp4").replace(path)


def segment(task):
    root, binary, folder, number, case, count = task
    path = folder / f"{number:03}.mp4"
    if not path.exists():
        manifest = read(root / "manifest.json")
        encode(path, trial(root, binary, manifest, case, number, count))
    return path.name


def presentation_order(cases):
    # Start with the requested independent movers and the coupled chair test.
    first = (
        "fixed",
        "ride",
        "chair",
        "box",
        "clear",
        "seat",
        "turn",
        "strike",
        "jumps360",
        "running",
        "balance",
    )
    lead = [(BASE, name) for name in first]

    def order(case):
        key = case["layout"], case["motion"]
        if key in lead:
            return lead.index(key)
        return len(lead) + int(case["motion"] in INDEX)

    return sorted(cases, key=order)


def movie(root, binary, manifest, cases):
    # Reuse completed segments if encoding is interrupted. Never reuse across
    # benchmarks or changes to rendering code.
    sources = [
        fingerprint(Path(__file__).with_name(name))
        for name in (
            "cmu_video.py",
            "mocap_video.py",
            "sphere_video.py",
            "human_demo.py",
            "cmu_suite.py",
        )
    ]
    folder = root / ("segments-" + digest([sources, manifest]))
    folder.mkdir(exist_ok=True)
    cases = presentation_order(cases)
    tasks = [(root, binary, folder, i, c, len(cases)) for i, c in enumerate(cases, 1)]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for name, case in zip(pool.map(segment, tasks), cases, strict=True):
            print("Encoded", name, case["layout"], case["motion"], flush=True)
    assemble(root, folder, manifest, cases)


def assemble(root, folder, manifest, cases):
    lines = []
    chapters = [dict(start_s=0, trial="intro", name="Five virtual trackers")]
    frame = 4 * FPS
    for i, case in enumerate(cases, 1):
        lines.append(f"file '{i:03}.mp4'")
        key = case["layout"] + "/" + case["motion"]
        chapters.append(
            dict(
                start_s=round(frame / FPS, 3),
                trial=key,
                name=manifest["inputs"][key]["title"],
            )
        )
        frame += case["frames"]
    cards = []
    for name, img in summaries(root, manifest, cases):
        cv.imwrite(str(root / f"{name}.png"), img)
        chapters.append(dict(start_s=round(frame / FPS, 3), trial="results", name=name))
        cards.append(repeat(img, 9 * FPS))
        frame += 9 * FPS
    encode(folder / "results.mp4", chain.from_iterable(cards))
    lines.append("file 'results.mp4'")
    concatenate(root, folder, lines, chapters, frame)


def concatenate(root, folder, lines, chapters, frame):
    """Mux existing 30 Hz segments, preserving frame-aligned chapter markers."""
    (folder / "sequence.txt").write_text("\n".join(lines) + "\n")
    marks = [";FFMETADATA1"]
    for i, item in enumerate(chapters):
        start = round(item["start_s"] * FPS)
        end = (
            round(chapters[i + 1]["start_s"] * FPS) if i + 1 < len(chapters) else frame
        )
        marks.extend(
            [
                "[CHAPTER]",
                f"TIMEBASE=1/{FPS}",
                f"START={start}",
                f"END={end}",
                f"title={item['trial']}   {item['name']}",
            ]
        )
    (folder / "chapters.txt").write_text("\n".join(marks) + "\n")
    temp = root / "demo.partial.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "concat",
            "-i",
            folder / "sequence.txt",
            "-f",
            "ffmetadata",
            "-i",
            folder / "chapters.txt",
            "-map_chapters",
            "1",
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            temp,
        ],
        check=True,
    )
    write_table(root / "chapters.csv", chapters)
    temp.replace(root / "demo.mp4")
