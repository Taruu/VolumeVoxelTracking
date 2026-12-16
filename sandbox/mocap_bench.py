"""Five lower-body trackers on CMU recordings, two stereo pairs at 30 Hz."""

import argparse
import os
import subprocess
from pathlib import Path

import numpy as np

from . import mocap
from .common import DEFAULT, ROOT, read, save
from .evaluation import predictions
from .kinematics import audit
from .optimization import signal, stats
from .runner import dataset, fingerprint
from .sphere_bench import LOWER, analyze, calibration, percentile, write_table
from .sphere_cases import CACHE, SETTINGS
from .sphere_cases import simulation as paired
from .sphere_compute import device

FPS = 30
RESOLUTIONS = {"480p": (640, 480), "720p": (1280, 720)}
PROCESSING_GOAL_MS = 10.0
PROCESSING_BUDGET_MS = 15.0
CAPTURE_TO_OUTPUT_MS = 20.0
EXTRA = {
    "kick": (
        "10_03__soccer-kick-ball__120fps.bvh",
        "b92bab9fa36b316914ab89479c94a7bd02b8820cb33207150f11923fe1bc6726",
    ),
    "jogstop": (
        "104_10__jogstop__120fps.bvh",
        "931a1feb4d371b82d529872795c79071d5ef463914f723f8672d30fa2bd5451c",
    ),
}
OFFSETS = {"kick": 0.9, "jogstop": 1.0}
DURATIONS = {k: SETTINGS["motions"][k] for k in ("dance", "stool", "jumps")} | {
    "kick": 2.5,
    "jogstop": 2.1,
}


def simulation(layout, motion, resolution="720p"):
    c = paired(layout, motion, FPS, seconds=DURATIONS[motion])
    if motion in EXTRA:
        # Keep the optional source and window in the cache identity.
        c.update(bvh_sha256=EXTRA[motion][1], start_s=OFFSETS[motion])
    width, height = RESOLUTIONS[resolution]
    return c | dict(width=width, height=height)


def prepare(layout, motion, resolution):
    sim = simulation(layout, motion, resolution)
    check = audit(motion, sim["seconds"], FPS)
    if not check["passed"] or check["source"] != "CMU":
        raise ValueError(f"Invalid source trajectory {check}")
    data = dataset(CACHE, sim)
    filename, digest = mocap.CLIPS[motion]
    return data, dict(
        dataset=data.name,
        source_file=filename,
        sha256=digest,
        start_s=mocap.START[motion],
        source_fps=mocap.recording(motion)[0],
        simulation=sim,
        kinematics=check,
    )


def validate_rig(data, sim):
    rig = read(data / "input/rig.json")
    if (rig["width"], rig["height"], rig["fps"], len(rig["cameras"])) != (
        sim["width"],
        sim["height"],
        FPS,
        4,
    ) or rig["frames"] != round(FPS * sim["seconds"]):
        raise ValueError("Unexpected mocap rig")
    stamps = np.arange(rig["frames"]) / FPS
    if len(rig["timing"]) != 4 or any(
        len(view) != len(stamps)
        or any(
            not item["present"] or abs(item["t"] - t) > 1.0e-6
            for item, t in zip(view, stamps)
        )
        for view in rig["timing"]
    ):
        raise ValueError("Unsynchronized views")


def samples(rows, frames, motion, layout):
    """Report only fresh measurements. Consecutive residual changes measure jitter during motion."""
    previous = {}
    for frame in frames:
        index = frame["frame"]
        row = rows[index]
        if set(row["spheres"]) != set(LOWER):
            raise ValueError("Expected exactly five spheres")
        for role, ref, error in zip(
            LOWER, frame["reference"], frame["error_cm"], strict=True
        ):
            sphere = row["spheres"][role]
            current = (
                np.asarray(sphere["position"]) - ref if error is not None else None
            )
            prior = previous.get(role)
            change = None
            if prior is not None and current is not None and prior[0] + 1 == index:
                change = 100 * np.linalg.norm(current - prior[1])
            previous[role] = None if current is None else (index, current)
            yield dict(
                layout=layout,
                motion=motion,
                frame=index,
                t=row["t"],
                role=role,
                state=sphere["state"],
                error_cm=error,
                step_error_cm=change,
            )


def precision(entries):
    errors = np.array([v["error_cm"] for v in entries if v["error_cm"] is not None])
    steps = [v["step_error_cm"] for v in entries if v["step_error_cm"] is not None]
    count = len(entries)
    return dict(
        samples=count,
        measured_pct=100 * len(errors) / count,
        predicted_pct=100 * sum(v["state"] == "predicted" for v in entries) / count,
        lost_pct=100 * sum(v["state"] == "lost" for v in entries) / count,
        within5_pct=100 * int(np.sum(errors <= 5)) / count,
        within10_pct=100 * int(np.sum(errors <= 10)) / count,
        median_cm=percentile(errors),
        p95_cm=percentile(errors, 95),
        step_rms_cm=float(np.sqrt(np.mean(np.square(steps)))) if steps else None,
    )


def map_to_trackers(row):
    """Cluster stereo samples, update persistent voxels, then fit the five points."""
    return row["voxel_ms"] + row["association_ms"] + row["sphere_ms"]


def timing(rows):
    live = [r | dict(fps=FPS) for r in rows if r["t"] >= 0.4]
    summary = stats(live)
    if "sphere_ms" in live[0]:
        for name, times in (
            ("map_to_trackers", [map_to_trackers(r) for r in live]),
            ("sphere", [r["sphere_ms"] for r in live]),
        ):
            summary.update(
                {
                    f"{name}_mean_ms": float(np.mean(times)),
                    f"{name}_p50_ms": percentile(times),
                    f"{name}_p95_ms": percentile(times, 95),
                    f"{name}_max_ms": max(times),
                }
            )
    if "engine_cpu_ms" in live[0]:
        summary["engine_cpu_cores"] = (
            float(np.mean([r["engine_cpu_ms"] for r in live])) * FPS / 1000
        )
    core_late = sum(r["algorithm_ms"] > 1000 / FPS for r in live)
    # Measure decode through fit on each whole set. File replay has no
    # hardware exposure or virtual tracker publication timestamps.
    total = np.asarray([r["total_ms"] for r in live])
    if not np.isfinite(total).all() or np.any(total < 0):
        raise ValueError("Invalid replay timings")
    summary.update(
        total_p50_ms=percentile(total),
        total_max_ms=float(total.max()),
        processing_goal_pct=float(100 * np.mean(total <= PROCESSING_GOAL_MS)),
        processing_budget_pct=float(100 * np.mean(total <= PROCESSING_BUDGET_MS)),
        processing_in_budget=summary["total_p95_ms"] <= PROCESSING_BUDGET_MS,
        late_pct=100 * summary["late"] / len(live),
        core_late=core_late,
        core_late_pct=100 * core_late / len(live),
    )
    return summary


def compare_runs(before, after):
    """Only compare the same clips, settings and CPU allocation."""
    for run in (before, after):
        if not run["complete"] or "cases" not in run:
            raise ValueError("Expected a complete mocap benchmark with case metrics")
    for key in ("cpu", "cpus", "parallel_decode", "roles", "workers", "tracking"):
        if before[key] != after[key]:
            raise ValueError(f"Incompatible mocap runs: {key}")
    if {k: v["dataset"] for k, v in before["inputs"].items()} != {
        k: v["dataset"] for k, v in after["inputs"].items()
    }:
        raise ValueError("Different mocap inputs")

    def index(run):
        return {(r["layout"], r["motion"], r["workers"]): r for r in run["cases"]} | {
            ("ALL", "ALL", r["workers"]): r | run["precision"] for r in run["timing"]
        }

    old, new = index(before), index(after)
    if old.keys() != new.keys():
        raise ValueError("Different mocap trials")
    metrics = (
        "core_p50_ms",
        "core_p95_ms",
        "core_max_ms",
        "core_late",
        "total_p95_ms",
        "late_pct",
        "map_to_trackers_p95_ms",
        "sphere_p95_ms",
        "engine_cpu_cores",
        "within10_pct",
        "all_within10_pct",
        "lost_pct",
    )
    return [
        dict(
            layout=k[0],
            motion=k[1],
            workers=k[2],
            **{m: new[k][m] - old[k][m] for m in metrics},
        )
        for k in new
    ]


def queue_model(rows, service, latest):
    """Model set age and uniform motion onset on fixed service traces."""
    ready = np.array([r["t"] * 1000 for r in rows])
    free = 0.0
    ages = []
    # Each active sample represents one interval of possible motion onsets
    # ending at that sample. A skip defers those onsets to the next output.
    response_sum = 0.0
    active = sum(r["t"] >= 0.4 for r in rows)
    first_pending = len(rows) - active
    i = 0
    while i < len(rows):
        start = max(free, ready[i])
        if latest:
            i = int(np.searchsorted(ready, start, side="right") - 1)
        free = start + rows[i][service]
        if rows[i]["t"] >= 0.4:
            age = free - ready[i]
            ages.append(age)
            pending = i - first_pending + 1
            gap_ms = pending * 1000 / FPS
            response_sum += pending * (age + gap_ms / 2)
            first_pending = i + 1
        i += 1
    return dict(
        service=service,
        policy="latest" if latest else "fifo",
        delivered=len(ages),
        skipped=active - len(ages),
        age_p50_ms=percentile(ages),
        age_p95_ms=percentile(ages, 95),
        age_max_ms=max(ages, default=None),
        onset_to_output_mean_ms=response_sum / active if active else None,
    )


def run(args):
    for selected in (args.layouts, args.motions, args.workers):
        if len(set(selected)) != len(selected):
            raise ValueError("Duplicate benchmark selection")
    # The optional clips are local to this command. Other benchmark suites keep
    # their original three recordings and have no extra download requirement.
    mocap.CLIPS.update(EXTRA)
    mocap.START.update(OFFSETS)
    mocap.fetch()

    def selected():
        for layout in args.layouts:
            for motion in args.motions:
                yield layout, motion, *prepare(layout, motion, args.resolution)

    benchmark(args, selected())


def benchmark(args, inputs):
    root = args.out
    if args.before and args.before.resolve() == root.resolve():
        raise ValueError("Choose a separate output directory for the new benchmark")
    root.mkdir(exist_ok=True, parents=True)
    metadata = dict(
        complete=False,
        cpu=device(),
        cpus=sorted(os.sched_getaffinity(0)),
        binary=fingerprint(args.binary),
        revision=mocap.REV,
        roles=LOWER,
        workers=args.workers,
        parallel_decode=args.parallel_decode,
        resolution=args.resolution,
        targets=dict(
            fps=FPS,
            processing_goal_ms=PROCESSING_GOAL_MS,
            processing_p95_ms=PROCESSING_BUDGET_MS,
            capture_to_output_p95_ms=CAPTURE_TO_OUTPUT_MS,
        ),
        capture_to_output_p95_ms=None,
        inputs={},
        tracking={},
    )
    save(root / "manifest.json", metadata)
    # Finish rendering before timing any replay.
    CACHE.mkdir(exist_ok=True, parents=True)
    jobs = []
    for layout, motion, data, record in inputs:
        validate_rig(data, record["simulation"])
        metadata["inputs"][layout + "/" + motion] = record
        jobs.append((layout, motion, data))
    save(root / "manifest.json", metadata)
    cases = []
    measurements = []
    pooled = []
    queues = []
    for layout, motion, data in jobs:
        path = root / layout / motion
        path.mkdir(parents=True, exist_ok=True)
        tracking = (
            DEFAULT["tracking"]
            | SETTINGS["tracking"]
            | dict(
                use_color=True,
                spheres=calibration(motion, True),
                parallel_decode=args.parallel_decode,
            )
        )
        metadata["tracking"][layout + "/" + motion] = tracking
        baseline = None
        for workers in args.workers:
            work = path / str(workers)
            work.mkdir(exist_ok=True)
            save(work / "tracking.json", tracking | dict(workers=workers))
            prediction = work / "predictions.jsonl"
            subprocess.run(
                [
                    args.binary,
                    data / "input",
                    work / "tracking.json",
                    "persistent",
                    prediction,
                ],
                check=True,
            )
            rows = predictions(prediction)
            if "engine_cpu_ms" not in rows[0]:
                raise ValueError("Rebuild replay to measure engine-only CPU time")
            current = [signal(r) for r in rows]
            if baseline is None:
                baseline = current
                result, _ = analyze(data, work, layout, motion, FPS, LOWER)
                frames = read(work / "evaluation.json")["frames"]
                entries = list(samples(rows, frames, motion, layout))
                measurements.extend(entries)
                quality = precision(entries) | {
                    k: result[k]
                    for k in (
                        "all_within10_pct",
                        "swapped_pair_frames",
                        "both_pairs",
                        "one_pair",
                        "no_pair",
                    )
                }
            elif current != baseline:
                raise ValueError(f"Worker count changed results for {layout}/{motion}")
            score = timing(rows)
            for service in ("algorithm_ms", "total_ms"):
                for latest in (False, True):
                    queues.append(
                        dict(
                            layout=layout,
                            motion=motion,
                            workers=workers,
                            **queue_model(rows, service, latest),
                        )
                    )
            cases.append(
                dict(layout=layout, motion=motion, workers=workers, **quality, **score)
            )
            print(
                f"{layout}/{motion} workers={workers} core P95 {score['core_p95_ms']:.2f} ms, "
                f"with file decode P95 {score['total_p95_ms']:.2f} ms "
                f"({'pass' if score['processing_in_budget'] else 'over budget'}), "
                f"within 10 cm {quality['within10_pct']:.1f}%",
                flush=True,
            )
            pooled.extend(
                dict(
                    workers=workers,
                    **{
                        k: v
                        for k, v in r.items()
                        if k.endswith("_ms") or k in ("t", "pair_workers")
                    },
                )
                for r in rows
            )
            write_table(root / "cases.csv", cases)
    if metadata["binary"] != fingerprint(args.binary):
        raise ValueError("Engine changed during benchmark")
    roles = [
        dict(role=role, **precision([s for s in measurements if s["role"] == role]))
        for role in LOWER
    ]
    write_table(root / "roles.csv", roles)
    write_table(root / "queues.csv", queues)
    write_table(root / "samples.csv", measurements)
    by_worker = [
        dict(
            workers=w,
            trials_over20=sum(
                not r["core_in_budget"] for r in cases if r["workers"] == w
            ),
            trials_over_processing_budget=sum(
                not r["processing_in_budget"] for r in cases if r["workers"] == w
            ),
            **timing([r for r in pooled if r["workers"] == w]),
        )
        for w in args.workers
    ]
    write_table(root / "timing.csv", by_worker)
    chosen = [r for r in cases if r["workers"] == args.workers[0]]
    summary = precision(measurements) | dict(
        all_within10_pct=float(
            np.average(
                [r["all_within10_pct"] for r in chosen],
                weights=[r["frames"] for r in chosen],
            )
        ),
        swapped_pair_frames=sum(r["swapped_pair_frames"] for r in chosen),
    )
    metadata.update(
        complete=True,
        precision=summary,
        cases=cases,
        timing=by_worker,
        worker_comparison=len(args.workers) > 1,
    )
    save(root / "manifest.json", metadata)
    if args.before:
        deltas = compare_runs(
            read(args.before / "manifest.json"), read(root / "manifest.json")
        )
        write_table(root / "deltas.csv", deltas)
    if args.video:
        from .mocap_video import render

        render(root, args.binary)
    if args.strict_budget and any(r["trials_over20"] for r in by_worker):
        raise SystemExit(2)
    if args.strict_processing and any(
        r["trials_over_processing_budget"] for r in by_worker
    ):
        raise SystemExit(2)


def arguments(parser):
    parser.add_argument("--out", type=Path, default=ROOT / "runs/mocap-bench")
    parser.add_argument(
        "--resolution",
        choices=RESOLUTIONS,
        default="720p",
        help="Per-camera resolution at 30 Hz (default 720p)",
    )
    parser.add_argument(
        "--before", type=Path, help="Write deltas.csv against a prior mocap run"
    )
    parser.add_argument(
        "--video",
        action="store_true",
        help="Render demo.mp4 for the first worker mode after all timing runs",
    )
    parser.add_argument("--binary", type=Path, default=ROOT / "build/release/replay")
    parser.add_argument(
        "--parallel-decode",
        action="store_true",
        help="Decode all four FFV1 files concurrently before each update",
    )
    parser.add_argument(
        "--motions", nargs="+", choices=list(DURATIONS), default=list(DURATIONS)
    )
    parser.add_argument(
        "--layouts", nargs="+", choices=list(SETTINGS["layouts"]), default=["near-45"]
    )
    parser.add_argument(
        "--workers",
        nargs="+",
        type=int,
        choices=[0, 1, 2],
        default=[0],
        help="0 automatic, 1 serial, 2 split pairs",
    )
    parser.add_argument(
        "--strict-budget",
        action="store_true",
        help="Exit 2 for any core P95 above 20 ms",
    )
    parser.add_argument(
        "--strict-processing",
        action="store_true",
        help=f"Exit 2 if any trial exceeds {PROCESSING_BUDGET_MS:g} ms P95 including file decode",
    )
    parser.set_defaults(func=run)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    arguments(parser)
    run(parser.parse_args())
