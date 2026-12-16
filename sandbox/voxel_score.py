"""Frame-aligned voxel benchmark reports and offline evidence for the movie."""

import json
from concurrent.futures import ProcessPoolExecutor

import cv2 as cv
import numpy as np

from .common import read, save
from .evaluation import predictions
from .runner import fingerprint
from .sphere_bench import write_table
from .sphere_cases import CACHE
from .voxel_metrics import COUNTS, Geometry, measure, rates, reference
from .voxel_scenes import FPS, START, plan

STAGES = ("algorithm", "stereo", "voxel", "association", "decode", "total")
LIMIT = 1000 / FPS
INTRO_SECONDS = 5


def flags(r):
    problems = []
    if not r["visible"]:
        problems.append("no_visible_surface")
    elif not r["fresh"]:
        problems.append("empty_cloud")
    elif r["coverage_pct"] < 75:
        problems.append("coverage")
    if r["fresh"] and r["surface_pct"] < 90:
        problems.append("off_surface")
    if r["prior"] and r["retention_pct"] < 40:
        problems.append("id_loss")
    if r["moving"] >= 20 and r["moving_pct"] < 20:
        problems.append("motion")
    if r["switches"]:
        problems.append("object_switch")
    if r["algorithm_ms"] > 10:
        problems.append("engine_over_10ms")
    if r["total_ms"] > 15:
        problems.append("replay_over_15ms")
    if r["algorithm_ms"] > LIMIT:
        problems.append("engine_late")
    if r["total_ms"] > LIMIT:
        problems.append("replay_late")
    return problems


def summarize(rows, timed=True):
    counts = {k: sum(r[k] for r in rows) for k in COUNTS}
    result = dict(frames=len(rows), **counts, **rates(counts))
    if not timed:
        result.pop("surface_pct")
        return result
    for stage in STAGES:
        times = [r[stage + "_ms"] for r in rows]
        result[stage + "_p95_ms"] = float(np.percentile(times, 95))
        result[stage + "_max_ms"] = max(times)
    result.update(
        engine_late=sum(r["algorithm_ms"] > LIMIT for r in rows),
        replay_late=sum(r["total_ms"] > LIMIT for r in rows),
        mean_fresh=counts["fresh"] / len(rows),
        incoming=sum(r["incoming"] for r in rows),
        empty_visible=sum(not r["fresh"] and r["visible"] > 0 for r in rows),
    )
    return result


def score_case(task):
    root, record, pitch, start = task
    cv.setNumThreads(1)
    name = record["name"]
    work = root / name
    data = CACHE / record["dataset"]
    for filename, sha in record["sha256_inputs"].items():
        if fingerprint(work / "input" / filename) != sha:
            raise ValueError(f"{name}: changed replay input {filename}")
    sim = record["simulation"]
    if read(data / "truth/settings.json") != sim:
        raise ValueError(f"{name}: wrong cached geometry")
    cameras = read(data / "truth/cameras.json")
    frames = read(data / "truth/frames.json")
    pred = predictions(work / "predictions.jsonl")
    if len(pred) != read(work / "input/rig.json")["frames"]:
        raise ValueError(f"{name}: incomplete replay")
    previous = None
    samples, per_entity, clouds = [], [], {}
    with (work / "voxels.jsonl").open() as stream:
        for i, (f, r, line) in enumerate(zip(frames, pred, stream, strict=True)):
            voxels = json.loads(line)
            if (
                i != r["frame"]
                or i != f["frame"]
                or abs(f["t"] - r["t"]) > 1e-6
                or len(voxels) != r["voxels"]
            ):
                raise ValueError(f"{name}: frame alignment failed at {i}")
            if i < START:
                continue
            geom = Geometry.from_objects(f["objects"], sim)
            points, parts = reference(data, cameras, i, geom)
            row, entities, cloud, status = measure(voxels, geom, points, parts, pitch, previous)
            previous = cloud
            common = {
                "name": name,
                "frame": i,
                "t": r["t"],
                "movie_s": round((start + i - START) / FPS, 3),
            }
            per_entity.extend(common | e for e in entities)
            times = {key + "_ms": r[key + "_ms"] for key in STAGES}
            row.update(**common, **times)
            row["flags"] = " ".join(flags(row))
            samples.append(row)
            rgb = np.array([v[7] or [160] * 3 for v in voxels if v[5] > 0 and v[6] == 0]).reshape(
                -1, 3
            )
            clouds[str(i)] = np.column_stack((cloud.ids, cloud.xyz, rgb, status))
    np.savez(work / "display.npz", **clouds)
    save(work / "frames.json", samples)
    write_table(work / "entities.csv", per_entity)
    return samples, per_entity


def problems(rows):
    # Rank within each category. Preserve the frame ID for exact replay.
    for issue, metric, sign in [
        ("empty_cloud", "visible", -1),
        ("coverage", "coverage_pct", 1),
        ("off_surface", "surface_pct", 1),
        ("id_loss", "retention_pct", 1),
        ("motion", "moving_pct", 1),
        ("object_switch", "switches", -1),
        ("engine_over_10ms", "algorithm_ms", -1),
        ("replay_over_15ms", "total_ms", -1),
        ("engine_late", "algorithm_ms", -1),
        ("replay_late", "total_ms", -1),
        ("no_visible_surface", "fresh", -1),
    ]:
        affected = [r for r in rows if issue in r["flags"].split()]
        for rank, r in enumerate(sorted(affected, key=lambda x: sign * x[metric]), 1):
            yield dict(issue=issue, rank=rank, metric=metric, value=r[metric], **r)


def evaluate(root, jobs):
    manifest = read(root / "manifest.json")
    if not manifest.get("replayed") or set(manifest["inputs"]) != set(plan()):
        raise ValueError("Expected a complete volume replay")
    manifest["complete"] = False
    save(root / "manifest.json", manifest)
    pitch = manifest["tracking"]["voxel"]
    tasks = []
    start = INTRO_SECONDS * FPS
    for name in plan():
        tasks.append((root, manifest["inputs"][name], pitch, start))
        start += read(root / name / "input/rig.json")["frames"] - START
    rows, cases, entities, groups = [], [], [], []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for (_, record, _, _), (frames, parts) in zip(
            tasks, pool.map(score_case, tasks), strict=True
        ):
            name = record["name"]
            rows.extend(frames)
            cases.append(
                dict(
                    name=name,
                    family=record["family"],
                    model_pass=record.get("kinematics", {}).get("passed"),
                    **summarize(frames),
                )
            )
            for entity in sorted({p["entity"] for p in parts}):
                subsets = {"full": [p for p in parts if p["entity"] == entity]}
                if record["family"] == "chair":
                    subsets["seated"] = [p for p in subsets["full"] if 96 <= p["frame"] < 201]
                for interval, subset in subsets.items():
                    entities.append(
                        dict(
                            name=name, entity=entity, interval=interval, **summarize(subset, False)
                        )
                    )
            print("Scored", name, flush=True)
    for group in ("all", "solid", "chair", "prop", "cmu", "cmu_pass", "cmu_warning"):
        names = {
            c["name"]
            for c in cases
            if group in ("all", c["family"])
            or (group == "cmu_pass" and c["model_pass"] is True)
            or (group == "cmu_warning" and c["model_pass"] is False)
        }
        subset = [r for r in rows if r["name"] in names]
        if subset:
            groups.append(dict(group=group, trials=len(names), **summarize(subset)))
    issues = list(problems(rows))
    with (root / "issues.md").open("w") as file:
        print("# Voxel replay investigation queue\n", file=file)
        print(
            "Each row points to the worst frame of one flag type. See problems.csv for all occurrences and the benchmark guide for definitions.\n",
            file=file,
        )
        print("| Flag | Frames | Trial | Frame | Movie seconds | Metric | Value |", file=file)
        print("| --- | ---: | --- | ---: | ---: | --- | ---: |", file=file)
        for r in issues:
            if r["rank"] == 1:
                count = sum(x["issue"] == r["issue"] for x in issues)
                print(
                    f"| {r['issue']} | {count} | {r['name']} | {r['frame']} | {r['movie_s']} | {r['metric']} | {r['value']:.2f} |",
                    file=file,
                )
        print(
            "\nInspect the corresponding trial's input AVIs, voxels.jsonl and entities.csv. Check the same frame and its predecessor.\n",
            file=file,
        )
    for key, records in (
        ("frames", rows),
        ("cases", cases),
        ("groups", groups),
        ("entities", entities),
        ("problems", issues),
    ):
        write_table(root / f"{key}.csv", records)
    manifest.update(
        complete=True,
        cases=cases,
        groups=groups,
        trials_over_15ms=sum(c["total_p95_ms"] > 15 for c in cases),
    )
    save(root / "manifest.json", manifest)
