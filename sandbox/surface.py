"""Offline evaluation only. Match current observations to visible mannequin surfaces."""

import json

import cv2 as cv
import numpy as np
from scipy.spatial.transform import Rotation

from .common import read
from .human import NAMES, SIZES


def surface_hits(camera, exposure, labels, points):
    """Use the true ellipsoid at each pixel to recover optical depth without saving depth movies."""
    delta = points - exposure["origin"]
    optical = delta @ np.asarray(camera["rows"]).T
    depth = optical[:, 2]
    xy = optical[:, :2] * camera["f"] / np.maximum(depth[:, None], 1e-6)
    xy = np.rint(xy + [camera["cx"], camera["cy"]]).astype(np.int64)
    h, w = labels.shape
    valid = (
        (depth > 0)
        & (xy[:, 0] >= 0)
        & (xy[:, 0] < w)
        & (xy[:, 1] >= 0)
        & (xy[:, 1] < h)
    )
    ids = np.zeros(len(points), dtype=int)
    ids[valid] = labels[xy[valid, 1], xy[valid, 0]]
    error = np.full(len(points), np.inf)
    hit = np.flatnonzero(ids)
    if not len(hit):
        return ids, error
    # Inverse transform the unit-optical-depth rays into local ellipsoid coordinates.
    objects = exposure["objects"]
    R = Rotation.from_quat([o["rotation"] for o in objects]).as_matrix()
    centers = np.array([o["position"] for o in objects])
    scales = 2 / SIZES
    origins = np.einsum("ni,nij->nj", exposure["origin"] - centers, R) * scales
    coords = (xy[hit] - [camera["cx"], camera["cy"]]) / camera["f"]
    rays = np.column_stack([coords, np.ones(len(hit))]) @ np.asarray(camera["rows"])
    k = ids[hit] - 1
    d = np.einsum("ni,nij->nj", rays, R[k]) * scales[k]
    a = (d * d).sum(axis=1)
    b = (d * origins[k]).sum(axis=1)
    c = (origins[k] ** 2).sum(axis=1) - 1
    front = (-b - np.sqrt(np.maximum(0, b * b - a * c))) / a
    error[hit] = np.abs(depth[hit] - front)
    return ids, error


def coverage(data, snapshots):
    settings = read(data / "truth/settings.json")
    if settings["distortion"] or settings["rolling_ms"]:
        raise ValueError("Surface scoring requires pinhole cameras and global shutter")
    cameras = read(data / "truth/cameras.json")
    gt = read(data / "truth/frames.json")
    totals = np.zeros(len(NAMES), dtype=int)
    supported = np.zeros_like(totals)
    matches = observations = 0
    frames = []
    with snapshots.open() as stream:
        for record, line in zip(gt, stream, strict=True):
            i = record["frame"]
            if not record["objects"]:
                continue
            points = np.array([v[2:5] for v in json.loads(line) if v[6] == 0]).reshape(
                -1, 3
            )
            best = np.full(len(points), 0.05)
            parts = np.zeros(len(points), dtype=int)
            visible = np.zeros(len(NAMES), dtype=bool)
            for j, (cam, view) in enumerate(zip(cameras, record["views"], strict=True)):
                if not view["present"] or not view["objects"]:
                    continue
                visible |= np.asarray(view["pixels"]) >= 25
                mask = cv.imread(str(data / f"truth/{j}/{i}.png"), cv.IMREAD_GRAYSCALE)
                if mask is None:
                    raise ValueError(f"Missing instance mask at {j}/{i}")
                ids, err = surface_hits(cam, view, mask, points)
                better = err < best
                parts[better] = ids[better]
                best[better] = err[better]
            counts = np.bincount(parts, minlength=len(NAMES) + 1)[1:]
            detected = visible & (counts >= 3)
            totals += visible
            supported += detected
            matches += int(counts.sum())
            observations += len(points)
            frames.append(
                dict(
                    frame=i,
                    visible=int(visible.sum()),
                    supported=int(detected.sum()),
                    hits=counts.tolist(),
                    observed=len(points),
                )
            )

    def percent(n, d):
        return float(100 * n / d) if d else None

    metrics = {
        "surface_support_pct": percent(supported.sum(), totals.sum()),
        "voxel_agreement_pct": percent(matches, observations),
    }
    return metrics, dict(
        parts={
            name: dict(visible=int(v), supported=int(s), pct=percent(s, v))
            for name, v, s in zip(NAMES, totals, supported)
        },
        frames=frames,
    )
