"""Score marker identity against fixed material points and lower-body references offline."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2 as cv
import numpy as np
from scipy.spatial import cKDTree

from . import cmu_suite, mocap
from .common import read, save
from .evaluation import predictions
from .mocap_bench import precision, timing
from .runner import fingerprint
from .sphere_bench import LOWER, percentile, reference, write_table
from .sphere_cases import CACHE
from .volume_bench import PATCHES
from .voxel_body import exact_frames
from .voxel_metrics import Geometry, SURFACE, percent, reference as surface
from .voxel_scenes import FPS, INTERACTIONS, START
from .volume_inputs import phase, names as trial_names, CONTROLS, STAND
from .volume_identity import annotate, annotate_marker, material_quality
from .volume_metrics import diagnostics, extra, identity, overlap, angle

STAGES = (
    "cpu",
    "engine_cpu",
    "algorithm",
    "marker",
    "stereo",
    "voxel",
    "association",
    "decode",
    "total",
)


def bind(markers, geom, points, parts):
    """Freeze each initial patch in one primitive's local frame. Never snap it again."""
    tree = cKDTree(points)
    anchors = []
    for marker in markers:
        p = np.asarray(marker["position"])
        distance, idx = tree.query(p, distance_upper_bound=SURFACE)
        if marker["state"] != "discovered" or not np.isfinite(distance):
            anchors.append(None)
            continue
        part = int(parts[idx])
        anchors.append((part, (p - geom.centers[part]) @ geom.rotations[part]))
    return anchors


def follow(anchor, geom):
    if anchor is None:
        return None
    part, offset = anchor
    return geom.centers[part] + geom.rotations[part] @ offset


def sample(marker, target, previous):
    measured = marker["state"] in ("discovered", "tracking")
    position = np.array(marker["position"])
    if not np.isfinite(position).all():
        raise ValueError("Nonfinite volume marker")
    delta = position - target if measured and target is not None else None
    step = (
        None if previous is None or delta is None else float(100 * np.linalg.norm(delta - previous))
    )
    error = None if delta is None else float(100 * np.linalg.norm(delta))
    return dict(
        state=marker["state"],
        support=marker["voxel_count"],
        error_cm=error,
        step_error_cm=step,
        bound=target is not None,
        measured=measured,
        hit=error is not None and error <= 10,
    ), delta


def score_case(task):
    root, source, record, hashes, start = task
    name = record["name"]
    data = CACHE / record["dataset"]
    work = root / name
    sim = record["simulation"]
    cv.setNumThreads(1)
    if read(data / "truth/settings.json") != sim:
        raise ValueError(f"{name}: mismatched private geometry")
    if name in INTERACTIONS:
        mocap.CLIPS.update(cmu_suite.INDEX)
        truth = exact_frames(name, record)
    else:
        truth = read(data / "truth/frames.json")
    cameras = read(data / "truth/cameras.json")
    for path, key in [
        (work / "predictions.jsonl", "predictions"),
        (source / name / "frames.json", "frames"),
        (source / name / "display.npz", "display"),
    ]:
        if fingerprint(path) != hashes[key]:
            raise ValueError(f"Changed replay input {path}")
    pred = predictions(work / "predictions.jsonl")
    volume = read(source / name / "frames.json")
    solid = record["family"] == "solid"
    action = record.get("action", START)
    roles = PATCHES if solid else PATCHES + LOWER
    prior_targets = [None] * len(roles)
    identities = list(range(len(roles)))
    initial = [None] * len(roles)
    if len(pred) != len(truth) or len(pred) != len(volume) + START:
        raise ValueError(f"{name}: incomplete replay")
    frames, samples, overlay = [], [], []
    picks = None
    if hashes.get("placed"):
        cfg = read(root.parent / hashes["config"])["volume_markers"]
        if not cfg["surface_picks"] or cfg["standing_frames"] or cfg["start_frame"] != START:
            raise ValueError("Surface picks must be made once on the first action frame")
        picks = [r["voxel_id"] for r in cfg["regions"]]
    previous = [None] * len(roles)
    prior_material = [None] * len(roles)
    onset = [None] * len(roles)
    path_error = [0.0] * len(roles)
    regions = []
    if not solid and "material" in pred[START]["volume_markers"][0]:
        config_path = root / hashes["config"]
        if not config_path.exists():
            config_path = root.parent / hashes["config"]
        regions = read(config_path)["volume_markers"]["regions"]
    with np.load(source / name / "display.npz") as archive:
        for i, (r, f, v) in enumerate(zip(pred[START:], truth[START:], volume, strict=True), START):
            markers = r["volume_markers"]
            if (
                not i == r["frame"] == f["frame"] == v["frame"]
                or v["name"] != name
                or abs(r["t"] - f["t"]) > 1.0e-6
                or abs(r["t"] - i / FPS) > 1.0e-6
                or [p["id"] for p in markers] != list(range(1, len(roles) + 1))
            ):
                raise ValueError(f"{name}: misaligned frame {i}")
            geom = Geometry.from_objects(f["objects"], sim)
            if i == START:
                visible = surface(data, cameras, i, geom)
                anchors = bind(markers[: len(PATCHES)], geom, *visible)
                if picks is not None:
                    # Bind to the selected material even if tracking cannot
                    # collect enough support. A null pick remains a miss.
                    seeds = {int(p[0]): p[1:4] for p in archive[str(i)]}
                    for m, ident in zip(markers[len(PATCHES) :], picks, strict=True):
                        if ident is not None and not np.allclose(
                            m["position"], seeds[ident], atol=1.0e-9, rtol=0
                        ):
                            raise ValueError(f"{name}: seed moved during placement")
                    selected = [
                        dict(position=seeds[k], state="discovered")
                        if k is not None
                        else dict(position=[0, 0, 0], state="lost")
                        for k in picks
                    ]
                    anchors.extend(bind(selected, geom, *visible))
                parts = [a[0] if a is not None else None for a in anchors]
                if not solid and picks is None:
                    labels = [o["part"] for o in f["objects"]]
                    parts.extend(
                        labels.index(role.replace("hip", "pelvis").replace("knee", "thigh"))
                        for role in LOWER
                    )
                first_rotation = geom.rotations
            targets = [follow(a, geom) for a in anchors]
            if not solid and picks is None:
                targets.extend(reference(f, LOWER))
            raw = archive[str(i)]
            fresh = set(raw[:, 0])
            annotations = (
                annotate(data, cameras, i, geom, raw) if "material" in markers[0] else None
            )
            if len(fresh) != v["fresh"]:
                raise ValueError(f"{name}: changed cloud at {i}")
            segment = phase(i, action)
            start_i, end_i = {
                "standing": (START, START + STAND),
                "transition": (START + STAND, action),
                "action": (action, len(pred)),
            }[segment]
            common = dict(
                name=name, frame=i, phase=segment, movie_s=round((start + i - START) / FPS, 3)
            )
            details = []
            for j, (role, marker, target) in enumerate(zip(roles, markers, targets, strict=True)):
                ids = marker["support_ids"]
                if (
                    len(ids) != marker["voxel_count"]
                    or len(set(ids)) != len(ids)
                    or not set(ids) <= fresh
                ):
                    raise ValueError(f"{name}: inconsistent marker support at {i}")
                stats, previous[j] = sample(marker, target, previous[j])
                group = "patch" if role in PATCHES else "body"
                match = identity(marker, targets, j)
                speed = (
                    None
                    if prior_targets[j] is None or target is None
                    else float(FPS * np.linalg.norm(target - prior_targets[j]))
                )
                prior_targets[j] = target
                if initial[j] is None and previous[j] is not None:
                    initial[j] = previous[j]
                drift = (
                    None
                    if previous[j] is None
                    else float(100 * np.linalg.norm(previous[j] - initial[j]))
                )
                part = parts[j]
                err = (
                    None
                    if part is None or sim["texture"] == "uniform"
                    else angle(marker, first_rotation[part], geom.rotations[part])
                )
                stats.update(
                    speed_mps=speed,
                    first_half=i < start_i + 15 + int(picks is not None),
                    last_half=i >= end_i - 15,
                    confidence=marker["confidence"],
                    drift_cm=drift,
                    rotation_error_deg=err,
                    rotation_valid=marker["rotation_valid"],
                    recovered=marker.get("recovered", False),
                    overlap=overlap(markers, j),
                    cross_overlap=overlap(markers, j, True),
                    outcome="unbound"
                    if target is None
                    else "hit"
                    if stats["hit"]
                    else "wrong"
                    if stats["measured"]
                    else marker["state"],
                    switch=match is not None and match != identities[j],
                )
                if "evidence" in marker:
                    evidence = marker["evidence"]
                    stats.update(
                        id_shift_cm=100 * float(np.linalg.norm(evidence["id_motion"])),
                        centroid_shift_cm=100 * float(np.linalg.norm(evidence["centroid_motion"])),
                        best_cost=evidence["best_cost"],
                        alternate_cost=evidence["alternate_cost"],
                        ambiguous=evidence["ambiguous"],
                        template_updated=evidence["updated"],
                    )
                    if evidence["updated"] and (evidence["ambiguous"] or marker["recovered"]):
                        raise ValueError(f"{name} unsafe template update at {i}")
                if "memory" in marker:
                    memory = marker["memory"]
                    if (
                        memory["cells"] > (96 if annotations else 48)
                        or memory["hypotheses"] > (4 if annotations else 3)
                        or (memory["drift"] and stats["template_updated"])
                    ):
                        raise ValueError(f"{name} unsafe memory at {i}")
                    stats.update(memory)
                if "motion" in marker:
                    stats.update(marker["motion"])
                    if marker["motion"]["promoted"] and (
                        marker["recovered"] or stats["drift"] or marker["motion"]["conflict"]
                    ):
                        raise ValueError(f"{name} unsafe promotion at {i}")
                if annotations:
                    allowed = {part} if part is not None else set()
                    if not solid and picks is None and role.endswith("knee"):
                        allowed.add(labels.index(role.replace("knee", "shin")))
                    radius = 0.09 if j < 5 else regions[j - 5]["radius"] + 0.04
                    stats.update(
                        annotate_marker(
                            marker, marker["material"], annotations, target, part, allowed, radius
                        )
                    )
                    dominant = stats["dominant_part"]
                    stats["material_switch"] = (
                        dominant is not None
                        and prior_material[j] is not None
                        and dominant != prior_material[j]
                    )
                    if dominant is not None:
                        prior_material[j] = dominant
                    if i == start_i:
                        path_error[j] = 0.0
                        onset[j] = None
                    elif stats["step_error_cm"] is not None:
                        path_error[j] += stats["step_error_cm"]
                    stats["accumulated_step_error_cm"] = path_error[j]
                    wrong = stats["outcome"] == "wrong"
                    if not wrong:
                        onset[j] = None
                    if wrong and onset[j] is None:
                        onset[j] = i
                    stats["detection_s"] = None
                    if wrong and onset[j] >= 0 and stats["drift"]:
                        stats["detection_s"] = (i - onset[j]) / FPS
                        onset[j] = -1
                if "cooperation" in marker:
                    interaction = marker["cooperation"]
                    peers = interaction["neighbors"]
                    vector = np.array(interaction["correction"])
                    correction = 100 * float(np.linalg.norm(vector))
                    if correction > 4.000001 or (
                        correction > 0
                        and (
                            not peers
                            or marker["state"] != "tracking"
                            or marker["recovered"]
                            or stats["template_updated"]
                            or len(ids) < 4
                            or marker["confidence"] >= 0.65
                        )
                    ):
                        raise ValueError(f"{name} unsafe assistance on frame {i}")
                    for peer in peers:
                        sender = markers[peer - 1]
                        if (
                            not 1 <= peer <= len(markers)
                            or peer == marker["id"]
                            or sender["confidence"] < 0.8
                            or sender["state"] not in ("discovered", "tracking")
                            or sender["recovered"]
                            or sender["memory"]["drift"]
                            or sender["evidence"]["ambiguous"]
                            or any(sender["cooperation"]["correction"])
                        ):
                            raise ValueError(f"{name} invalid sender on frame {i}")
                    before = None
                    if correction and target is not None:
                        before = 100 * float(
                            np.linalg.norm(np.array(marker["position"]) - vector - target)
                        )
                    stats.update(
                        links=interaction["links"],
                        helpers=len(peers),
                        peer_ids=" ".join(map(str, peers)),
                        correction_cm=correction,
                        before_cm=before,
                        provisional=interaction["provisional"],
                        rejected_voxels=interaction["rejected"],
                        admitted=interaction["admitted"],
                    )
                if match is not None:
                    identities[j] = match
                entry = common | dict(group=group, role=role, **stats)
                if i != START or (group != "patch" and not hashes.get("placed")):
                    samples.append(entry)
                details.append(stats)
            row = common | {k + "_ms": r[k + "_ms"] for k in STAGES}
            row.update(
                t=r["t"],
                calibration=r.get("calibration", "disabled"),
                pair_workers=r["pair_workers"],
                rss_mb=r["rss_mb"],
                fresh=v["fresh"],
                covered=v["covered"],
                visible=v["visible"],
                retained=v["retained"],
                prior=v["prior"],
                moving=v["moving"],
                moving_correct=v["moving_correct"],
                switches=v["switches"],
                coverage_pct=v["coverage_pct"],
                retention_pct=v["retention_pct"],
                moving_pct=v["moving_pct"],
                patch_hits=None if i == START else sum(d["hit"] for d in details[:5]),
                body_hits=None
                if solid or (i == START and hashes.get("placed"))
                else sum(d["hit"] for d in details[5:]),
            )
            frames.append(row)
            overlay.append(
                dict(
                    frame=i,
                    phase=segment,
                    speed=max((d["speed_mps"] or 0 for d in details), default=0),
                    targets=[p.tolist() if p is not None else None for p in targets],
                    errors=[d["error_cm"] for d in details],
                    **{
                        k: row[k]
                        for k in (
                            "coverage_pct",
                            "retention_pct",
                            "moving_pct",
                            "patch_hits",
                            "body_hits",
                            "fresh",
                        )
                    },
                )
            )
    save(work / "display.json", overlay)
    return frames, samples


def quality(samples):
    if not samples:
        return {}
    # Unbound auto markers count as misses, including when the engine reports support.
    result = precision(samples)
    measured = sum(s["measured"] for s in samples)
    return (
        result
        | extra(samples)
        | material_quality(samples)
        | dict(
            hits=sum(s["hit"] for s in samples),
            unbound=sum(not s["bound"] for s in samples),
            measured_pct=percent(measured, len(samples)),
            false_support=sum(s["measured"] and not s["hit"] for s in samples),
        )
    )


def summary(frames, samples):
    out = timing(frames)
    out.update(
        marker_p95_ms=percentile([f["marker_ms"] for f in frames], 95),
        peak_mib=max(f["rss_mb"] for f in frames),
        switches=sum(f["switches"] for f in frames),
    )
    for k, num, den in (
        ("coverage", "covered", "visible"),
        ("retention", "retained", "prior"),
        ("moving", "moving_correct", "moving"),
    ):
        out[k + "_pct"] = percent(sum(r[num] for r in frames), sum(r[den] for r in frames))
    for mode in ("patch", "body"):
        subset = [s for s in samples if s["group"] == mode]
        if subset:
            data = quality(subset)
            data["all_five_pct"] = percent(
                sum(f[mode + "_hits"] == 5 for f in frames), len(subset) // 5
            )
            out.update({mode + "_" + k: v for k, v in data.items()})
    return out


def evaluate(root, jobs):
    manifest = read(root / "manifest.json")
    source = Path(manifest["source"])
    if (
        not manifest.get("replayed")
        or fingerprint(source / "manifest.json") != manifest["source_hash"]
    ):
        raise ValueError("Missing or incompatible voxel run")
    original = read(source / "manifest.json")
    manifest["complete"] = False
    save(root / "manifest.json", manifest)
    tasks, chapters = [], []
    cursor = 0
    suite = manifest.get("suite", "original")
    for name in trial_names("calibrated" if suite == "placed" else suite):
        record = original["inputs"][name]
        tasks.append((root, source, record, manifest["trials"][name], cursor))
        chapters.append(dict(start_s=round(cursor / FPS, 3), trial=name, name=record["title"]))
        cursor += read(source / name / "input/rig.json")["frames"] - START
    cases, frames, samples, groups, phases = [], [], [], [], []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for task, (rows, points) in zip(tasks, pool.map(score_case, tasks), strict=True):
            record = task[2]
            manifest["trials"][record["name"]]["overlay"] = fingerprint(
                root / record["name"] / "display.json"
            )
            for ph in dict.fromkeys(r["phase"] for r in rows):
                phase_rows = [r for r in rows if r["phase"] == ph]
                subset = [s for s in points if s["phase"] == ph]
                phases.append(dict(name=record["name"], phase=ph, **summary(phase_rows, subset)))
            cases.append(
                dict(
                    name=record["name"],
                    family=record["family"],
                    model_pass=record.get("kinematics", {}).get("passed"),
                    calibration=rows[-1]["calibration"],
                    control=record.get("control"),
                    max_speed=max((s["speed_mps"] or 0 for s in points), default=0.0),
                    active_frames=len(rows),
                    **{k: v for k, v in phases[-1].items() if k not in ("name", "phase")},
                )
            )
            frames.extend(rows)
            samples.extend(points)
            print("Scored", record["name"], flush=True)
    diagnostics(root, [s for s in samples if s["name"] not in CONTROLS])
    for ph in ("standing", "transition", "action"):
        phase_rows = [r for r in frames if r["phase"] == ph and r["name"] not in CONTROLS]
        if phase_rows:
            phases.append(
                dict(
                    name="all",
                    phase=ph,
                    **summary(
                        phase_rows,
                        [s for s in samples if s["phase"] == ph and s["name"] not in CONTROLS],
                    ),
                )
            )
    action_samples = [s for s in samples if s["phase"] == "action"]
    for label in ("all", "solid", "chair", "prop", "cmu", "cmu_pass", "cmu_warning"):
        names = {
            c["name"]
            for c in cases
            if c["name"] not in CONTROLS
            if label in ("all", c["family"])
            or (label == "cmu_pass" and c["model_pass"] is True)
            or (label == "cmu_warning" and c["model_pass"] is False)
        }
        if not names:
            continue
        rows = [f for f in frames if f["name"] in names and f["phase"] == "action"]
        subset = [s for s in action_samples if s["name"] in names]
        groups.append(dict(group=label, trials=len(names), **summary(rows, subset)))
    cmu = {c["name"] for c in cases if c["family"] == "cmu"}
    roles = [
        dict(
            role=role,
            **quality([s for s in action_samples if s["role"] == role and s["name"] in cmu]),
        )
        for role in PATCHES + LOWER
    ]
    for key, rows in [
        ("cases", cases),
        ("phases", phases),
        ("frames", frames),
        ("samples", samples),
        ("groups", groups),
        ("roles", roles),
        ("chapters", chapters),
    ]:
        write_table(root / f"{key}.csv", rows)
    save(
        root / "manifest.json",
        manifest
        | dict(complete=True, groups=groups, cases=cases, chapters=chapters, frames=cursor),
    )
