# Articulated motion with two stereo pairs

This document describes the earlier grayscale baseline at commit `401e895`. For current commands, timing limits and results, use [the color benchmark guide](color-tracking.md).

Run the following commands in the configured project environment.

```sh
source .venv/bin/activate
python -m sandbox run --suite human --out runs/dual-stereo --resume
python -m sandbox.human_demo
```

[Human settings](../configs/human.json) specify four synchronized 640×512 grayscale cameras in two independent, parallel stereo pairs. Pair A faces the exercise mat from the front. Pair B looks down from the side. The midpoints are about 82° apart in azimuth, at heights of 1.32 and 1.94 m. Each pair has a 20 cm baseline. The noise test introduces 0/5/10/15 ms exposure offsets. All eight cases use four cameras.

The mannequin consists of 17 textured ellipsoids driven by scripted joint transforms and floor contact. The room includes a bench, shelf, slats and exercise mat. The furniture test adds two opaque screens across camera sight lines. The motions are synthetic exercises with approximate contacts, without a physics solver or motion capture. No joint hierarchy, ground-truth mask or part label enters the C++ engine.

The 16 s demo shows all four camera images and depth-sorted voxel cubes with an animated virtual viewpoint. The timing labels identify the scripted action. Current observations, including valid cached measurements, come from the engine snapshot. Older points and predicted-only groups are excluded from the display. The shaded floor marks are projections of the displayed points. Playback is offline at 24 FPS. The full sequence uses 22 mm voxels and up to 1,350 samples per group for visualization. Other cases use 25 mm voxels, 450 samples and 15 FPS.

## Results

In this run, both pairs supplied pre-fusion observations for all 849 frames containing the model. The replay logs record separate counts in `pair_observations`. These include cache reuse and precede rejection of inconsistent 3D points.

| Test | Visible parts with surface support | Voxels agreeing with a visible surface | Part centres matched to a measured group |
| --- | ---: | ---: | ---: |
| Standing | 100.00% | 98.50% | 5.88% |
| Reach and turn | 99.82% | 98.21% | 5.88% |
| Lie down | 98.91% | 96.79% | 10.50% |
| Side roll | 99.26% | 98.28% | 5.88% |
| Stand up | 98.97% | 97.18% | 9.80% |
| Furniture occlusion | 88.77% | 97.29% | 9.13% |
| Noise and timing skew | 97.15% | 85.18% | 11.31% |
| Full demo | 99.75% | 97.68% | 10.88% |

For each current voxel the evaluator projects its position into each available truth image. It uses the instance mask to identify the visible surface and computes its optical depth analytically at the exposure time. Each point can vote once, for the view with the smallest depth error below 5 cm. Surface support counts a part on a frame when it has at least 25 visible pixels in one available view and at least three agreeing observations. This metric tests whether the engine sees part of the surface. It says nothing about identifying a body part or reconstructing its entire area. See each job's `surface.json` for per-part totals and frame-level counts. Lens distortion and rolling shutter disable this pinhole metric.

The separate centre comparison assigns at most one measured tracker per part and one part per tracker, using the lab's existing 50 cm gate. It is an optimistic diagnostic of segmentation. The standing model usually forms one group for 17 parts. The full sequence produced one to three groups and 14 identity switches. Relative rotations of those groups cannot be interpreted as limb rotations. A useful next experiment is splitting connected surfaces by consistent local velocity and retaining group membership through contact.

The full sequence took 29.93 ms P95 for the engine and 35.60 ms P95 including decoding on the i5-12450H. Five updates exceeded the 24 Hz budget. Snapshot serialization, rendering and scoring are excluded. Compare timing only for matching replay settings.
