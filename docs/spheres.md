# Four-camera body tracking and movement latency

This document describes the earlier grayscale baseline at commit `401e895`. For current commands, timing limits and results, use [the color benchmark guide](color-tracking.md).

## Reproduce the comparison

Build the release targets and activate the virtual environment as described in the README. Run these commands from the repository root. Each rate has a separate output directory. Running a rate again replaces its benchmark outputs.

```sh
export OPENBLAS_NUM_THREADS=1
for fps in 18 30
do
  python -m sandbox.sphere_cases --fps "$fps"
  python -m sandbox.sphere_bench --fps "$fps"
done
python -m sandbox.sphere_video --fps 30
```

The first command in the loop pre-renders the four synchronized feeds in parallel. The benchmark can also generate missing inputs itself. Keep the cached inputs until the video is complete. The 30 fps report includes the matching 18 fps comparison when the engine, machine, settings and calibration match.

Results are in `runs/spheres` and `runs/spheres-30`. Open `report.mp4` for six representative clips and the comparison across all 24 trials. The four feeds are followed by two views of the same instant. White crosses in the map show simulation truth. The connected figure uses only the estimated graph. Blue dots are the eight scored nodes, white dots are auxiliary anchors, amber indicates prediction and lost links disappear. CPU in the preview uses up to one second of preceding process times including the displayed frame.

## What was measured

The [MPI-INF-3DHP benchmark](https://vcai.mpi-inf.mpg.de/3dhp-dataset/) and [SLP in-bed pose dataset](https://github.com/ostadabbas/SLP-Dataset-and-Code) informed the motion choices. All images and movements here are original synthetic sequences. No official dataset scores are claimed. The [VRChat tracker roles](https://docs.vrchat.com/docs/osc-trackers) guided the selection of hip, chest, both feet, both knees and both elbows. Each trial starts with the same approximate standing calibration in `configs/standing.json`. Auxiliary anchors include head, hands, shoulders and hip sockets. The C++ graph estimates positions and velocities from fresh voxel observations, using calibrated radii and distances. It coasts for up to 220 ms without support and reinitializes after a cloud gap longer than 550 ms. It has no access to the true skeleton. Tracker orientations, device calibration and live SteamVR or VRChat output remain untested.

The two independent rectified pairs have 20 cm baselines, a 66° horizontal field of view and 512 × 384 grayscale pixels per camera. Each looks toward the middle of a 5.5 × 2.8 × 5.5 m bedroom at 0.92 m height. See [the layout file](../configs/spheres.json) for coordinates. Pair spacing, elevation and distance vary together. The test uses 27 mm voxel cells, a 680 sample setting and persistent association.

## Motion to output

The clock starts when the simulated foot crosses 10 cm above its resting height in either direction. The evaluator solves for that time continuously in the motion script. It records the first sampled crossing in each estimate relative to that estimate's own standing baseline. Each layout contributes an ascent and descent for both high steps and both feet in the jump. This yields 32 events per rate, with some simultaneous events and repeated movement phases. Results are specific to these motions.

For the voxel proxy the evaluator takes the third percentile of fresh voxel heights in each leg's lateral band, 4–19 cm from the midline, with a minimum of 10 points. This works for the stationary frontal exercise with separated legs. For the foot sphere it uses the measured named foot center. Predicted and lost samples cannot trigger a crossing. Spatial noise and changes in visibility can shift the time of a crossing. One voxel event at 18 fps was early and remains in the results.

The delivery model adds measured CPU replay wall time to the sampled frame timestamps and carries forward any backlog in a single serial queue. Voxel completion is estimated immediately before the snapshot and sphere fit. Sphere completion uses the end of the tracking update. No telemetry serialization or report drawing is timed. The raw-input variant assumes decoded images are immediately available at the sample time. Hardware exposure, synchronization, USB, VR transport and display delay are unknown.

| Rate | Output | Median including decode | P95 | Crossings |
| --- | --- | ---: | ---: | ---: |
| 18 fps | Voxels | 51.7 ms | 76.0 ms | 32/32 |
| 18 fps | Foot sphere | 74.0 ms | 130.8 ms | 32/32 |
| 30 fps | Voxels | 32.5 ms | 76.5 ms | 32/32 |
| 30 fps | Foot sphere | 62.1 ms | 125.1 ms | 32/32 |

At 30 fps the median motion delays with immediate image availability were 28.0 ms for the voxel proxy and 59.1 ms for the sphere. The same-frame solver can finish quickly while the estimated marker reaches the threshold a frame or more later. See `motion.csv` for all signed crossings and `motion.json` for the distributions.

## CPU replay on the Intel Core i5-12450H

The following measurements come from one release run at each input rate, without GPU acceleration. CPU demand equals mean process CPU time per frame times the input rate. Percentages refer to one logical core. Wall-clock times include operating system scheduling. The measurements cover frames with a simulated person, including intervals outside all views.

| Quantity | 18 fps | 30 fps |
| --- | ---: | ---: |
| Frames | 2,524 | 4,236 |
| CPU demand | 22.2% | 39.4% |
| Mean voxel clustering | 1.00 ms | 1.07 ms |
| Mean persistent update and association | 2.15 ms | 2.32 ms |
| Mean map update, both stages | 3.15 ms | 3.39 ms |
| Mean filtering, stereo and map | 8.95 ms | 9.49 ms |
| Mean full replay with decode and markers | 12.38 ms | 13.19 ms |
| P95 full replay | 18.87 ms | 26.28 ms |
| Frames exceeding interval | 0 | 85 |
| Peak replay memory | 52.4 MiB | 53.9 MiB |

At 30 fps, 61 overruns occurred during the front-and-side floor trial and 24 in the adjacent-corners exercise. These are service-time overruns against 33.33 ms. The replay processes every frame. Repeated runs under controlled system load would be needed to isolate the cause.

For the 3,911 frames at 30 fps with any measured body sphere, the mean from decoded images to available markers was 10.92 ms, P95 was 21.54 ms and maximum was 49.81 ms. Including decode these rose to 14.06, 27.32 and 57.53 ms. The snapshot and fit alone averaged 0.70 ms. See `latency.csv` for any versus all eight measured, `performance.csv` for per-trial costs and `compute.json` for pooled timings.

## Tracking accuracy at 30 fps

Each cell gives the percentage of named tracker samples measured within 10 cm of the corresponding world-space reference. Missing and predicted samples count as misses. There is no left/right reassignment. See `roles.csv` and `results.csv` for individual roles and whole-frame metrics.

| Pair layout | Exercise | Turn | Bed | Floor | Partition | Exit and return |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Front and diagonal 45° | 95.7 | 95.7 | 92.3 | 84.7 | 17.8 | 30.6 |
| Front and side 90° | 96.6 | 97.2 | 94.8 | 90.3 | 37.7 | 37.1 |
| Adjacent high corners 90° | 99.7 | 99.2 | 99.3 | 70.6 | 53.3 | 39.0 |
| Opposite corners 180° | 99.6 | 99.2 | 76.7 | 90.0 | 97.1 | 41.1 |

Across all frames the 30 fps score was 76.8% with all eight correct simultaneously in 49.6% of frames. At 18 fps those scores were 68.1% and 37.1%. A pair counts as seeing the body when each camera has at least 25 target pixels. Full disappearance requires zero pixels across all four images. No fully hidden frame produced a measured joint. After the exit, six joints returned within tolerance after 0.77 s for front and side and 1.63 s for opposite corners at 30 fps. The other two layouts and all four 18 fps trials failed that test before the clips ended.

This is one textured, articulated mannequin in a controlled room with known camera geometry. The pose scripts do not simulate contact forces or clothing. Results do not establish accuracy on real people.
