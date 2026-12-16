"""Offline geometry and correspondence metrics. Never passed to the tracker."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .human import PARTS
from .renderer import interval

SURFACE = 0.05
MOTION = 0.03
MOVING = 0.01
STRIDE = 4


@dataclass
class Geometry:
    centers: np.ndarray
    rotations: np.ndarray
    sizes: np.ndarray
    shapes: list
    entities: np.ndarray

    @classmethod
    def from_objects(cls, objects, sim):
        return cls(
            np.array([o["position"] for o in objects]),
            Rotation.from_quat([o["rotation"] for o in objects]).as_matrix(),
            np.array([o.get("size", PARTS.get(o.get("part"), sim["size"])) for o in objects]),
            [o.get("shape", sim["shape"]) for o in objects],
            np.array(
                [
                    o.get("entity", "body" if "part" in o else f"object_{j + 1}")
                    for j, o in enumerate(objects)
                ]
            ),
        )


def visible_surface(camera, labels, geom):
    """Sample frontmost labeled pixels, intersecting only their rendered primitives."""
    y, x = np.nonzero(labels[::STRIDE, ::STRIDE])
    x, y = x * STRIDE, y * STRIDE
    part = labels[y, x].astype(int) - 1
    origin = np.asarray(camera["origin"])
    rays = (
        np.column_stack(
            ((x - camera["cx"]) / camera["f"], (y - camera["cy"]) / camera["f"], np.ones(len(x)))
        )
        @ camera["rows"]
    )
    near = np.empty(len(x))
    for k in np.unique(part):
        mask = part == k
        rotation = geom.rotations[k]
        local = (origin - geom.centers[k]) @ rotation
        near[mask], _ = interval(local, rays[mask] @ rotation, geom.sizes[k] / 2, geom.shapes[k])
    valid = np.isfinite(near) & (near > 0)
    return origin + rays[valid] * near[valid, None], part[valid]


def reference(data, cameras, i, geom):
    views = []
    for j, camera in enumerate(cameras):
        mask = cv.imread(str(data / "truth" / str(j) / f"{i}.png"), cv.IMREAD_GRAYSCALE)
        if mask is None:
            raise ValueError(f"Missing mask {j}/{i}")
        views.append(visible_surface(camera, mask, geom))
    return tuple(np.concatenate(arrays) for arrays in zip(*views, strict=True))


def cells(points, pitch):
    # Treat a row of three signed cell coordinates as one exact set key.
    xyz = np.ascontiguousarray(np.floor(points / pitch), dtype=np.int32)
    return xyz.view(np.dtype((np.void, 3 * xyz.itemsize))).ravel()


def occupancy(observed, reference):
    overlap = len(np.intersect1d(observed, reference, assume_unique=True))
    return {
        "occupied": len(observed),
        "overlap": overlap,
        "union": len(observed) + len(reference) - overlap,
    }


@dataclass
class Cloud:
    ids: np.ndarray
    xyz: np.ndarray
    parts: np.ndarray
    geom: Geometry

    @property
    def entities(self):
        return np.where(self.parts >= 0, self.geom.entities[self.parts], "")


def match(snapshot, geom, points, part):
    fresh = [v for v in snapshot if v[5] > 0 and v[6] == 0]
    ids = np.array([v[0] for v in fresh], dtype=np.int64)
    if len(np.unique(ids)) != len(ids):
        raise ValueError("Duplicate fresh voxel ID")
    xyz = np.array([v[2:5] for v in fresh]).reshape(-1, 3)
    distance, idx = cKDTree(points).query(xyz, distance_upper_bound=SURFACE)
    matched = np.full(len(ids), -1)
    valid = np.isfinite(distance)
    matched[valid] = part[idx[valid]]
    return Cloud(ids, xyz, matched, geom)


def changes(before, after):
    """Transform the old observed point with its source primitive, including rotation."""
    _, a, b = np.intersect1d(before.ids, after.ids, assume_unique=True, return_indices=True)
    mask = before.parts[a] >= 0
    a, b = a[mask], b[mask]
    # Include dropped IDs in the denominator even for the moving-only measure.
    eligible = np.flatnonzero(before.parts >= 0)
    p = before.parts[eligible]
    local = np.einsum(
        "ni,nij->nj", before.xyz[eligible] - before.geom.centers[p], before.geom.rotations[p]
    )
    moved = after.geom.centers[p] + np.einsum("ni,nji->nj", local, after.geom.rotations[p])
    shift = np.zeros(len(before.ids))
    shift[eligible] = np.linalg.norm(moved - before.xyz[eligible], axis=1)
    expected = np.empty_like(before.xyz)
    expected[eligible] = moved
    error = np.linalg.norm(after.xyz[b] - expected[a], axis=1)
    same = before.entities[a] == after.entities[b]
    switched = (after.parts[b] >= 0) & ~same
    good = same & (error <= MOTION)
    retained = np.isin(before.ids, after.ids)
    return a, b, retained, shift, good, switched, error


COUNTS = (
    "fresh",
    "matched",
    "occupied",
    "overlap",
    "union",
    "visible",
    "covered",
    "prior",
    "retained",
    "anchors",
    "paired",
    "correct",
    "moving",
    "moving_correct",
    "switches",
    "error_sum_cm",
)


def percent(n, d):
    return 100 * n / d if d else None


def rates(r):
    return {
        "iou_pct": percent(r["overlap"], r["union"]),
        "surface_pct": percent(r["matched"], r["fresh"]),
        "coverage_pct": percent(r["covered"], r["visible"]),
        "retention_pct": percent(r["retained"], r["prior"]),
        "motion_pct": percent(r["correct"], r["anchors"]),
        "moving_pct": percent(r["moving_correct"], r["moving"]),
        "mean_error_cm": r["error_sum_cm"] / r["paired"] if r["paired"] else None,
        "dropped": r["prior"] - r["retained"],
    }


def measure(snapshot, geom, points, part, pitch, previous=None):
    cloud = match(snapshot, geom, points, part)
    # Each labeled surface cell counts once even if multiple cameras saw it.
    entity = geom.entities[part]
    current = cloud.entities
    totals = dict.fromkeys(COUNTS, 0)
    if previous is not None:
        a, b, retained, shift, good, switched, error = changes(previous, cloud)
        moving = shift > MOVING
        beats_static = error < shift[a]
        old = previous.entities
    # Colors for the movie: gray = new/unknown, mint = correct, red = motion miss.
    status = np.zeros(len(cloud.ids), np.uint8)
    if previous is not None:
        status[b] = np.where(good, 1, 2)
    per_entity = []
    for label in np.unique(geom.entities):
        selected = current == label
        ref = points[entity == label]
        target, index = np.unique(cells(ref, pitch), return_index=True)
        distances, _ = cKDTree(cloud.xyz[selected]).query(ref[index], distance_upper_bound=SURFACE)
        r = dict.fromkeys(COUNTS, 0)
        r.update(
            fresh=int(selected.sum()),
            matched=int(selected.sum()),
            **occupancy(np.unique(cells(cloud.xyz[selected], pitch)), target),
            visible=len(index),
            covered=int(np.isfinite(distances).sum()),
        )
        if previous is not None:
            source = old == label
            paired = source[a]
            r.update(
                prior=int(source.sum()),
                retained=int((source & retained).sum()),
                anchors=int(source.sum()),
                paired=int(paired.sum()),
                correct=int(good[paired].sum()),
                moving=int((source & moving).sum()),
                moving_correct=int((good & paired & moving[a] & beats_static).sum()),
                switches=int(switched[paired].sum()),
                error_sum_cm=float(error[paired].sum() * 100),
            )
        for key in COUNTS:
            totals[key] += r[key]
        per_entity.append(dict(entity=str(label), **r, **rates(r)))
        # Unmatched voxels have no reference identity, so entity precision is undefined.
        per_entity[-1].pop("surface_pct")
    totals.update(
        fresh=len(cloud.ids),
        **occupancy(np.unique(cells(cloud.xyz, pitch)), np.unique(cells(points, pitch))),
    )
    if previous is not None:
        totals.update(prior=len(previous.ids), retained=int(retained.sum()))
    totals.update(rates(totals))
    totals["incoming"] = totals["fresh"] - totals["retained"]
    totals["stale"] = len(snapshot) - len(cloud.ids)
    return totals, per_entity, cloud, status
