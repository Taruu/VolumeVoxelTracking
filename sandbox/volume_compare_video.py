"""Frame-aligned three-way review of all scored trials, with the original camera pixels."""

import argparse
import fcntl
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import cv2 as cv
import numpy as np
from .cmu_video import encode
from .common import read, digest
from .evaluation import predictions
from .human_demo import GRAY, INK, MINT, WHITE, title, glyph
from .mocap_video import BLUE
from .runner import fingerprint
from .sphere_video import GOLD, LINE, PANEL, RED
from .volume_inputs import START, FPS, CONTROLS, names
from .volume_matrix import compared_modes, SUITES
from .voxel_video import view, volume, pct

XS = (462, 946, 1430)
W, H = 458, 423
LABELS = ("P1", "P2", "P3", "P4", "P5", "Hip", "L knee", "R knee", "L foot", "R foot")
STYLE = (GRAY, MINT, BLUE)
RECOVER = (242, 147, 229)
AA = cv.LINE_AA


# Cache small numeral labels separately from long, changing header strings.
@lru_cache(maxsize=3072)
def stamp(text, size, color):
    alpha = glyph(text, size, True)
    result = (np.asarray(color) * alpha).astype(np.uint8)
    return result, (255 * (1 - alpha)).astype(np.uint8)


def value(image, x, y, text, size=21, color=WHITE, right=False):
    a, b = stamp(str(text), size, color)
    h, w = a.shape[:2]
    if right:
        x -= w
    dst = image[y : y + h, x : x + w]
    dst[:] = cv.add(a, cv.multiply(dst, cv.cvtColor(b, cv.COLOR_GRAY2BGR), scale=1 / 255))


def layout(number, suite, case, label, modes):
    img = np.full((1080, 1920, 3), INK, np.uint8)
    total = 40 if suite == "diagnostic" else 228
    warning = "    /    MODEL WARNING" if case["model_pass"] is False else ""
    title(
        img,
        f"{suite.upper()}    /    {case['name']}      •      {number:03} OF {total}{warning}",
        30,
        22,
        21,
        MINT,
        True,
    )
    title(img, label, 28, 51, 43, WHITE, True)
    title(img, "VOLUME TRACKING     /     30 Hz     •     1×", 1888, 22, 20, GRAY, True, True)
    cv.line(img, (32, 120), (1888, 120), LINE, 2)
    title(img, "VIRTUAL CAMERAS", 31, 145, 21, BLUE, True)
    title(img, "2 PAIRS", 432, 146, 19, GRAY, True, True)
    guarded = "v3" not in modes
    last = "V4    /    Adaptive context" if guarded else "V3    /    Rigid fit"
    middle = "V2    /    Template"
    if "v5" in modes:
        middle, last = "V4    /    Adaptive context", "V5    /    Local memory"
    if "v5_6" in modes:
        middle, last = "V5    /    Local memory", "V5.6    /    Cooperative"
    if "v6" in modes:
        middle, last = "V5.6    /    Cooperative", "V6    /    Protected memory"
    if "v7" in modes:
        middle, last = "V6    /    Protected memory", "V7    /    Verified admission"
    if "v8" in modes:
        middle, last = "V7    /    Verified admission", "V8    /    Temporal evidence"
    if "v9" in modes:
        middle, last = "V8    /    Temporal evidence", "V9    /    Protected motion"
    for k, (x, label) in enumerate(zip(XS, ("V1    /    Centroid", middle, last), strict=True)):
        title(img, label, x, 140, 26, STYLE[k], True)
        cv.line(img, (x, 184), (x + W, 184), STYLE[k], 3)
        for j, name in enumerate(LABELS):
            if j >= 5 and case["family"] == "solid":
                continue
            left = x + (j % 5) * 92
            y = 663 + 103 * (j // 5)
            img[y : y + 72, left : left + 89] = PANEL
            title(img, name, left + 8, y + 5, 18, GRAY, True)
        if case["family"] == "solid":
            title(img, "RIGID CONTROL    /    PATCHES ONLY", x, 780, 19, GRAY, True)
        for j, name in enumerate(
            ["Confidence", "Voxels / marker", "False / rec." if guarded else "Recovered"]
        ):
            title(img, name, x + [0, 153, 328][j], 854, 18, GRAY, True)
        cv.line(img, (x, 844), (x + W, 844), LINE)
    title(img, "FRESH VOXELS", 32, 521, 18, GRAY, True)
    title(img, "COVERAGE", 432, 521, 18, GRAY, True, True)
    title(img, "PROCESSING", 31, 618, 19, BLUE, True)
    for j, key in enumerate(m.upper().replace("_6", ".6") for m in modes):
        title(img, key, 246 + j * 92, 618, 19, STYLE[j], True, True)
    for j, label in enumerate(("Markers  ms", "Engine  ms", "Total  ms", "CPU  % core")):
        title(img, label, 31, 661 + j * 46, 21)
    title(img, "Shared peak memory", 31, 863, 20, GRAY)
    title(img, "33.33 ms frame budget", 31, 901, 18, GRAY)
    cv.line(img, (32, 954), (1888, 954), LINE, 4)
    for x, label, col in (
        (32, "≤ 10 cm", MINT),
        (173, "> 10 cm", RED),
        (311, "Predicted", GOLD),
        (477, "Unbound", GRAY),
        (640, "Recovered", RECOVER),
    ):
        cv.circle(img, (x + 7, 1009), 7, col, -1, AA)
        title(img, label, x + 24, 993, 21)
    cv.drawMarker(img, (851, 1009), WHITE, cv.MARKER_CROSS, 18, 2, AA)
    title(img, "Reference", 870, 993, 21)
    title(img, "Position errors in cm", 1226, 993, 20, GRAY)
    return img


def panel(img, x, board, project, row, data, case, history=None, voxels=None):
    cloud = img[190 : 190 + H, x : x + W]
    cloud[:] = board
    markers = row["volume_markers"]
    dots = []
    assisted = set()
    if "material" in markers[0]:
        details = [m["material"] for m in markers]
        if voxels is not None:
            learned = {v for d in details for v in d["learned"]}
            support = {v for m in markers for v in m["support_ids"]}
            for ident, px, py, pz in voxels[:, :4]:
                if ident in learned or ident in support:
                    pt = project(np.array([px, py, pz]))
                    if ident in learned:
                        cv.circle(cloud, pt, 4, MINT, 1, AA)
                    else:
                        cv.circle(cloud, pt, 1, BLUE, -1, AA)
        # A blue line marks a proposed search direction. A gold line on the
        # V5.6 panel marks an actual correction to the reported position.
        for marker in markers:
            for peer in marker["cooperation"]["neighbors"]:
                dest = project(marker["position"])
                source = project(markers[peer - 1]["position"])
                cv.line(cloud, source, dest, INK, 4, AA)
                cv.line(cloud, source, dest, BLUE, 2, AA)
        added = sum(m["cooperation"]["admitted"] for m in markers)
        rejected = sum(m["cooperation"]["rejected"] for m in markers)
        candidates = sum(d["candidates"] for d in details)
        cells = round(np.mean([m["memory"]["cells"] for m in markers]))
        description = (
            f"Cells {cells}   Candidates {candidates}   Added {added}   Rejected {rejected}"
        )
        if "drift_risk" in details[0]:
            blocked = sum(d["reference_rejected"] for d in details)
            description = (
                f"Cells {cells}    Candidates {candidates}    Added {added}    Off ref. {blocked}"
            )
            for j, detail in enumerate(details):
                x0 = x + 7 + 92 * (j % 5)
                y = 722 + 103 * (j // 5)
                width = round(74 * detail["drift_risk"])
                if width:
                    cv.line(img, (x0, y), (x0 + width, y), BLUE, 2)
        if "rigid_support" in details[0]:
            rigid = sum(d["rigid_support"] for d in details)
            held = sum(d["return_rejected"] for d in details)
            description = f"Cells {cells}   Added {added}   Off ref. {blocked}   Anchors {rigid}   Held {held}"
        if "motion" in markers[0]:
            estimates = [m["motion"] for m in markers]
            kept = sum(e["retained"] for e in estimates)
            arrivals = sum(e["arrivals"] > 0 for e in estimates)
            frozen = sum(e["protected_valid"] for e in estimates)
            conflict = sum(e["conflict"] for e in estimates)
            description = (
                f"IDs {kept}   Arrivals {arrivals}   Protected {frozen}"
                f"   Conflict {conflict}   Added {added}"
            )
        value(
            img,
            x,
            918,
            description,
            15,
            BLUE,
        )
        drift = sum(m["memory"]["drift"] for m in markers)
        paths = sum(
            m["memory"]["hypotheses"]
            for m in markers
            if m["material"]["mode"] in ("confirming", "searching", "predicting")
        )
        cloud[6:35, 202 : W - 5] = INK
        value(
            cloud,
            W - 12,
            7,
            f"Drift {drift}    Recovery paths {paths}",
            16,
            GOLD if drift else BLUE,
            True,
        )
        for j, m in enumerate(markers):
            if m["memory"]["drift"] or m["material"]["rollback"]:
                x0 = x + 7 + 92 * (j % 5)
                y = 728 + 103 * (j // 5)
                cv.line(img, (x0, y), (x0 + 74, y), RED if m["material"]["rollback"] else GOLD, 3)
    elif "cooperation" in markers[0]:
        details = [m["cooperation"] for m in markers]
        for j, (marker, entry) in enumerate(zip(markers, details, strict=True)):
            if not any(entry["correction"]):
                continue
            assisted.add(j)
            dest = project(marker["position"])
            for sender in entry["neighbors"]:
                source = project(markers[sender - 1]["position"])
                cv.line(cloud, source, dest, INK, 4, AA)
                cv.line(cloud, source, dest, GOLD, 2, AA)
        links = sum(d["links"] for d in details) // 2
        added = sum(d["admitted"] for d in details)
        value(
            img,
            x,
            918,
            f"Links   {links}      Assists   {len(assisted)}      New cells   {added}",
            17,
            GOLD if assisted else BLUE,
        )
        if assisted:
            cloud[6:37, 225 : W - 5] = INK
            peak = max(np.linalg.norm(d["correction"]) for d in details) * 100
            value(cloud, W - 12, 7, f"Correction   {peak:.1f} cm", 18, GOLD, True)
    for j, m in enumerate(markers):
        err = data["errors"][j]
        state = m["state"]
        pt = project(m["position"])
        ref = data["targets"][j]
        if state == "lost":
            label, color = "Lost", GRAY
        elif state == "predicted":
            label, color = "Pred", GOLD
        elif err is None:
            label, color = "N/A", GRAY
        elif data["patch_hits" if j < 5 else "body_hits"] is None:
            label, color = "Seed", BLUE
        else:
            label, color = f"{err:.1f}", MINT if err <= 10 else RED
        value(img, x + 9 + 92 * (j % 5), 693 + 103 * (j // 5), label, 22, color)
        if ref is not None:
            dest = project(ref)
            if state != "lost":
                cv.line(cloud, pt, dest, INK, 3, AA)
                cv.line(cloud, pt, dest, WHITE, 1, AA)
            for c, w in ((INK, 4), (WHITE, 2)):
                cv.drawMarker(cloud, dest, c, cv.MARKER_CROSS, 13, w, AA)
        if state != "lost":
            dots.append((pt, color, j, m["recovered"]))
    for pt, color, j, recovered in dots:
        border = RECOVER if recovered else GOLD if j in assisted else INK
        if j < 5:
            cv.circle(cloud, pt, 12, border, -1, AA)
            cv.circle(cloud, pt, 10, color, -1, AA)
        else:
            cv.rectangle(cloud, pt - 11, pt + 11, border, -1)
            cv.rectangle(cloud, pt - 9, pt + 9, color, -1)
        cv.putText(
            cloud, str(j % 5 + 1), tuple(pt + [-5, 5]), cv.FONT_HERSHEY_SIMPLEX, 0.45, INK, 1, AA
        )
    for j, label in enumerate(("patch", "body")):
        if label + "_samples" not in case:
            continue
        hits = data[label + "_hits"]
        y = 624 + 103 * j
        if j == 0:
            cv.circle(img, (x + 10, y + 16), 7, WHITE, 2, AA)
        else:
            cv.rectangle(img, (x + 3, y + 9), (x + 17, y + 23), WHITE, 2)
        value(img, x + 28, y, ("Patches", "Regions")[j], 20)
        value(
            img,
            x + 182,
            y,
            "Seed" if hits is None else f"{hits}/5",
            20,
            BLUE if hits is None else WHITE,
        )
        value(img, x + W, y, "Action   " + pct(case[label + "_within10_pct"]), 20, GRAY, True)
    value(img, x, 882, pct(100 * np.mean([m["confidence"] for m in markers])), 24)
    value(img, x + 153, 882, f"{np.mean([m['voxel_count'] for m in markers]):.1f}", 24)
    count = sum(m["recovered"] for m in markers)
    if history is not None:
        wrong = sum(
            m["recovered"] and (e is None or e > 10)
            for m, e in zip(markers, data["errors"], strict=True)
        )
        history["wrong"] += wrong
        history["total"] += count
        totals = f"{history['wrong']} / {history['total']}" if x != XS[0] else "—"
        value(img, x + 328, 882, totals, 24, RED if wrong else RECOVER if count else WHITE)
        # One second of measured hit counts per set. Break the trace at phase boundaries.
        if history.get("phase") != data["phase"]:
            history["trace"] = []
            history["phase"] = data["phase"]
        trace = history["trace"]
        trace.append((data["patch_hits"], data["body_hits"]))
        del trace[:-FPS]
        for j, hits in enumerate(reversed(trace)):
            for k, hit in enumerate(hits):
                if hit is None:
                    continue
                y = H - 24 + k * 11
                col = MINT if hit >= 4 else GOLD if hit >= 2 else RED
                span = 1 + hit
                cloud[y + 7 - span : y + 7, W - 8 - 11 * j - 9 : W - 8 - 11 * j] = col
        value(cloud, 4, H - 34, "Hits   ·   1 s", 16, GRAY)
        if x == XS[-1] or "memory" in markers[0]:
            if "memory" in markers[0] and "cooperation" not in markers[0]:
                memory = [m["memory"] for m in markers]
                cells = round(np.mean([m["cells"] for m in memory]))
                supported = sum(m["views"] >= 2 for m in memory)
                learning = sum(m["evidence"]["updated"] for m in markers)
                value(
                    img,
                    x,
                    918,
                    f"Cells / marker   {cells}      Flow   {supported}      Learning   {learning}",
                    17,
                    BLUE,
                )
            ambiguous = sum(m["evidence"]["ambiguous"] for m in markers)
            if ambiguous and row["calibration"] != "rejected":
                cloud[6:37, 5:190] = INK
                value(cloud, 12, 7, f"Ambiguous    {ambiguous}", 18, GOLD)
    else:
        value(img, x + 328, 882, count, 24, RECOVER if count else GRAY)
        if x == XS[-1]:
            count = sum(m["rotation_valid"] for m in markers)
            cloud[H - 32 : H, 0:155] = INK
            value(cloud, 8, H - 36, f"Rotation   {count}/{len(markers)}", 17, BLUE)
    if row["calibration"] == "rejected":
        cv.rectangle(cloud, (10, 10), (220, 44), INK, -1)
        value(cloud, 17, 11, "Calibration failed", 20, RED)


def frames(root, suite, index, number):
    cv.setNumThreads(1)
    modes = compared_modes(root)
    runs = [root / suite / m for m in modes]
    manifests = [read(d / "manifest.json") for d in runs]
    cases = [m["cases"][index] for m in manifests]
    name = cases[0]["name"]
    source = Path(manifests[0]["source"])
    work = source / name
    original = read(source / "manifest.json")
    record = original["inputs"][name]
    rows = []
    overlays = []
    for run, m, c in zip(runs, manifests, cases, strict=True):
        if (
            not m.get("complete")
            or c["name"] != name
            or m["source_hash"] != fingerprint(source / "manifest.json")
        ):
            raise ValueError(f"{name} incompatible comparison")
        for path, key in [
            (work / "display.npz", "display"),
            (run / name / "predictions.jsonl", "predictions"),
            (run / name / "display.json", "overlay"),
        ]:
            if fingerprint(path) != m["trials"][name][key]:
                raise ValueError(f"Changed input {path}")
        rows.append(predictions(run / name / "predictions.jsonl")[START:])
        overlays.append(read(run / name / "display.json"))
    with np.load(work / "display.npz") as archive:
        clouds = [archive[str(r["frame"])] for r in rows[0]]
    bounds = [p for d in overlays[0] for p in d["targets"] if p is not None]
    bounds.extend(
        m["position"]
        for stream in rows
        for row in stream
        for m in row["volume_markers"]
        if m["state"] != "lost"
    )
    camera = view(clouds, bounds)

    def project(p):
        return np.rint(camera[1](p) * [W / 724, H / 668]).astype(np.int32)

    base = layout(number, suite, cases[0], record["title"], modes)
    histories = [dict(wrong=0, total=0) if "v3" not in modes else None for _ in modes]
    streams = []
    try:
        for j in range(4):
            path = work / "input" / f"{j}.avi"
            if fingerprint(path) != record["sha256_inputs"][path.name]:
                raise ValueError(f"Camera changed {path}")
            cap = cv.VideoCapture(str(path))
            streams.append(cap)
            for _ in range(START):
                if not cap.grab():
                    raise ValueError("Missing background")
        for i, cloud in enumerate(clouds):
            d = overlays[0][i]
            img = base.copy()
            for j, cap in enumerate(streams):
                ok, bgr = cap.read()
                if not ok:
                    raise ValueError("Truncated stream")
                x, y = 32 + 202 * (j % 2), 190 + 153 * (j // 2)
                img[y : y + 147, x : x + 196] = cv.resize(
                    bgr, (196, 147), interpolation=cv.INTER_AREA
                )
                img[y : y + 27, x : x + 35] = INK
                value(img, x + 6, y, ("1L", "1R", "2L", "2R")[j], 16)
            value(img, 995, 994, f"{d['speed']:.1f} m/s peak", 20, BLUE)
            perturb = record.get("perturbation", 0)
            if perturb in (3, 4) and 36 <= i + START < 72:
                cloud = cloud[cloud[:, 0] % 2 != 0] if perturb == 3 else cloud[cloud[:, 0] % 4 == 0]
            value(img, 32, 545, f"{len(cloud):,}", 31)
            value(
                img,
                432,
                545,
                "input" if perturb in (3, 4) and 36 <= i + START < 72 else pct(d["coverage_pct"]),
                31,
                WHITE,
                True,
            )
            value(img, 432, 861, f"{rows[0][i]['rss_mb']:.0f} MiB", 21, WHITE, True)
            value(
                img,
                1888,
                59,
                d["phase"].upper(),
                29,
                GOLD if d["phase"] != "action" else MINT,
                True,
            )
            value(img, 1888, 990, f"Frame   {i + 1:03} / {len(clouds):03}", 23, WHITE, True)
            cv.line(img, (32, 954), (32 + round(1856 * (i + 1) / len(clouds)), 954), MINT, 4)
            board = volume(camera, cloud, original["tracking"]["voxel"])
            board = cv.resize(
                cv.addWeighted(board, 0.70, camera[0], 0.30, 0), (W, H), interpolation=cv.INTER_AREA
            )
            for k, x in enumerate(XS):
                row = rows[k][i]
                if row["frame"] != i + START or row["frame"] != overlays[k][i]["frame"]:
                    raise ValueError("Frame alignment")
                panel(img, x, board, project, row, overlays[k][i], cases[k], histories[k], cloud)
                for j, key in enumerate(("marker_ms", "algorithm_ms", "total_ms", "cpu_ms")):
                    v = row[key]
                    if j == 3:
                        v = (
                            np.mean([r[key] for r in rows[k][max(0, i - FPS + 1) : i + 1]])
                            * FPS
                            / 10
                        )
                    value(
                        img,
                        246 + 92 * k,
                        661 + j * 46,
                        f"{v:.1f}" if j == 3 else f"{v:.2f}",
                        20,
                        RED if j == 2 and v > 1000 / FPS else WHITE,
                        True,
                    )
            yield img
    finally:
        for stream in streams:
            stream.release()


def sequence(root):
    number = 0
    for suite in SUITES:
        for i, name in enumerate(names(suite)):
            if name in CONTROLS:
                continue
            number += 1
            yield root, suite, i, number


def part(task):
    root, suite, index, number = task
    name = names(suite)[index]
    deps = [fingerprint(Path(__file__)), fingerprint(Path(__file__).with_name("voxel_video.py"))]
    for mode in compared_modes(root):
        meta = read(root / suite / mode / "manifest.json")
        deps.append([meta["source_hash"], meta["trials"][name], meta["cases"][index]])
    output = root / "extra" if suite == "diagnostic" else root
    return output / "segments" / f"{number:03}-{digest(deps)}.mp4"


def segment(task):
    path = part(task)
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not path.exists():
            encode(path, frames(*task))
    return path.name


def render(root, jobs, suite=None):
    (root / "segments").mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        tasks = (t for t in sequence(root) if suite is None or t[1] == suite)
        for name in pool.map(segment, tasks):
            print("Encoded", name, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--suite", choices=SUITES)
    args = parser.parse_args()
    render(args.root, args.jobs, args.suite)
