"""Movement-only comparison of five first-frame surface picks and five automatic patches."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import chain, repeat
from pathlib import Path

from .cmu_video import concatenate, encode, table
from .common import digest, read
from .human_demo import INK, MINT, title
from .runner import fingerprint
from .sphere_bench import write_table
from .volume_compare import rows, recovery_report, precision_cards
from .volume_compare_video import frames
from .volume_inputs import FPS, names
from .volume_matrix import compared_modes
from .volume_placement import check
from .volume_review import review


def movement(root, index, case):
    # Reuse the matched dashboard, with an independent catalog and a seed frame.
    flag = "    /    MODEL WARNING" if case["model_pass"] is False else ""
    label = f"SURFACE PICKS    /    {case['name']}      •      {index + 1:03} OF 101{flag}"
    for i, img in enumerate(frames(root, "placed", index, index + 1)):
        img[0:51, 0:1220] = INK
        title(img, label, 30, 22, 21, MINT, True)
        img[50:117, 1440:1920] = INK
        title(img, "MOVEMENT" if i else "PLACEMENT   /   UNSCORED", 1888, 59, 27, MINT, True, True)
        yield img


def segment(task):
    path, root, index, case = task
    if not path.exists():
        encode(path, movement(root, index, case))
    return path.name


def cards(groups, placed):
    def score(mode):
        g = groups[mode]
        return [
            mode.upper().replace("_6", ".6"),
            *(
                f"{g[k]:.1f}%"
                for k in (
                    "patch_within10_pct",
                    "body_within10_pct",
                    "patch_last_pct",
                    "body_last_pct",
                )
            ),
        ]

    yield (
        "Movement",
        table(
            "101 RECORDED ACTIONS    /    SURFACE PICKS",
            "Following the same material point",
            f"{placed} of 505 named markers had a visible starting voxel. Both sets score from the second frame of each recording.",
            ("TRACKER", "A    PATCHES", "B    NAMED", "LAST ½ s    A", "LAST ½ s    B"),
            [score(mode) for mode in groups],
            "Each target follows its original surface. Lost, predicted and unplaced markers count as misses.",
            right="WITHIN 10 CM    /    30 Hz",
        ),
    )
    records = []
    for mode in list(groups)[1:]:
        g = groups[mode]
        for group, label in (("patch", "Automatic"), ("body", "Named picks")):
            wrong = g[group + "_false_recoveries"]
            records.append(
                [
                    mode.upper().replace("_6", ".6") + "    /    " + label,
                    str(g[group + "_recovered"] - wrong),
                    str(wrong),
                    f"{g[group + '_lost_pct']:.1f}%",
                    f"{g[group + '_drift_p95_cm']:.1f} cm",
                ]
            )
    yield (
        "Recovery",
        table(
            "101 RECORDED ACTIONS    /    RECOVERY",
            "Which recoveries were correct?",
            "Correct events are within 10 cm when confirmed. Check the lost rate alongside the number of incorrect events.",
            ("SET", "CORRECT", "WRONG", "LOST", "P95 DRIFT"),
            records,
            "The data used in this project was obtained from mocap.cs.cmu.edu. The database was created with funding from NSF EIA-0196217.",
            right="4 CAMERAS    /    30 Hz",
        ),
    )


def report(root, summary, visible):
    placements = list(rows(root / "placements.csv"))
    text = [
        "# Surface movement",
        "",
        f"{visible}/505 intended body locations had a visible voxel in the first recorded pose. "
        "The benchmark uses the selected material point throughout each clip. "
        "The first frame is excluded for all ten markers. Unavailable picks count as misses.",
        "",
        "| Mode | First-frame named measurements | Set | Scored samples | Within 5 cm | Within 10 cm | Last 0.5 s within 10 cm | P95 drift | Wrong / reported recoveries |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for mode in summary:
        initial = sum(r["tracker"] == mode and r["state"] == "discovered" for r in placements)
        for group, label in (("patch", "Automatic"), ("body", "Named")):
            g = {
                k.removeprefix(group + "_"): v
                for k, v in summary[mode].items()
                if k.startswith(group + "_")
            }
            count = f"{initial}/505" if group == "body" else "—"
            events = f"{g['false_recoveries']} / {g['recovered']}" if g["recovered"] else "—"
            text.append(
                f"| {mode.upper().replace('_6', '.6')} | {count} | {label} | {g['samples']} | {g['within5_pct']:.2f}% | {g['within10_pct']:.2f}% | "
                f"{g['last_pct']:.2f}% | {g['drift_p95_cm']:.2f} cm | {events} |"
            )
    text.extend(
        [
            "",
            "Drift uses measured samples only. V1 emits no explicit recovery events. "
            "Timing in the video is from a single replay. The separate 228-trial matrix reports timing by suite.",
            "",
            "See [initial measurements](placements.csv), [unresolved failures and returns](episodes.csv), "
            "[ranked misses](failures.csv) and [interactive review](review.html).",
        ]
    )
    (root / "results.md").write_text("\n".join(text) + "\n")


def movie(root, jobs):
    check(root)
    folder = root / "segments"
    folder.mkdir(exist_ok=True)
    meta = {k: read(root / "placed" / k / "manifest.json") for k in compared_modes(root)}
    base = meta["v1"]
    for mode, m in meta.items():
        if (
            not m["complete"]
            or m["tracker"] != mode
            or m["suite"] != "placed"
            or m["source_hash"] != base["source_hash"]
            or m["binary"] != base["binary"]
            or m["chapters"] != base["chapters"]
            or [c["name"] for c in m["cases"]] != names("calibrated")
        ):
            raise ValueError(f"{mode}: incompatible surface replay")
    chapters = [dict(c, trial="placed / " + c["trial"]) for c in base["chapters"]]
    tasks = []
    version = [
        fingerprint(Path(__file__)),
        fingerprint(Path(__file__).with_name("volume_compare_video.py")),
    ]
    for i, case in enumerate(base["cases"]):
        key = digest([version, *[m["trials"][case["name"]] for m in meta.values()]])
        tasks.append((folder / f"{i + 1:03}-{key}.mp4", root, i, case))
    lines = []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for path in pool.map(segment, tasks):
            print("Encoded", path, flush=True)
            lines.append(f"file '{path}'")
    summary = {k: next(g for g in m["groups"] if g["group"] == "all") for k, m in meta.items()}
    offsets = {("placed", c["trial"]): round(c["start_s"] * FPS) for c in base["chapters"]}
    recovery_report(root, {("placed", "all"): summary}, offsets, ("placed",))
    if "v5_6" in compared_modes(root) and "v6" not in compared_modes(root):
        from .volume_cooperation import audit_links

        audit_links(root, offsets)
    write_table(
        root / "comparison.csv",
        [dict(tracker=k, **g) for k, m in meta.items() for g in m["groups"]],
    )
    write_table(
        root / "trials.csv", [dict(tracker=k, **c) for k, m in meta.items() for c in m["cases"]]
    )
    inputs = read(Path(base["source"]) / "manifest.json")["inputs"]
    failures = [
        dict(tracker=k, recording=inputs[f["name"]].get("source_file", ""), **f)
        for k in meta
        for f in rows(root / "placed" / k / "failures.csv")
    ]
    failures.sort(key=lambda f: (-int(f["frames"]), -float(f["worst_error_cm"] or 0)))
    write_table(root / "failures.csv", failures)
    cursor = base["frames"]
    placed = sum(bool(r["voxel_id"]) for r in rows(root / "picks.csv"))
    report(root, summary, placed)
    if "v5" in meta:
        from .volume_confidence import audit

        audit(root)
    for name, card in chain(cards(summary, placed), precision_cards(root, "placed")):
        chapters.append(dict(start_s=round(cursor / FPS, 3), trial="summary", name=name))
        encode(folder / (name + ".mp4"), repeat(card, 8 * FPS))
        lines.append(f"file '{name}.mp4'")
        cursor += 8 * FPS
    concatenate(root, folder, lines, chapters, cursor)
    review(root, {"placed": meta}, chapters)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    movie(args.root, args.jobs)
