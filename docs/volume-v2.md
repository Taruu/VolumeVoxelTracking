# Independent volume tracking • December 2026 comparison

See the [V4 follow-up](volume-v4.md) for updated recovery results and the separate first-frame surface placement test.

V2 ranked first on the 101 calibrated actions. It improved both sets over the matched V1 control, especially placement of the five named regions. The gap between V2 and V3 was only 0.04 percentage points. **V1 remains the default.** V2 misses many fast patches and its recovery events still include large position errors. V3's rotation test accepts some ambiguous matches.

## Reproduce the comparison

Follow the [Linux setup](../README.md#build-on-linux) and [space and data requirements](requirements.md). From the repository root, activate the Python environment and run the script with a fresh output directory. Choose an available CPU set and keep it fixed.

```bash
taskset -c 0,2,4,6 bash scripts/volume-v2.sh runs/volume-v2
# With an existing scored 107-trial voxel run
taskset -c 0,2,4,6 bash scripts/volume-v2.sh runs/volume-v2-reuse runs/voxel-v1
```

For one mode, use a completed voxel run at `runs/voxel-v1` or specify `--source`. Single-mode runs are independent, with separate timing measurements. The matrix runs the three modes against one reconstruction.

```bash
python -m sandbox.volume_bench --suite original --tracker v1 --out runs/v2-baseline
python -m sandbox.volume_bench --suite calibrated --tracker v2 --out runs/v2-calibrated
python -m sandbox.volume_bench --suite stress --tracker v3 --out runs/v3-stress
```

Choose `--stage replay`, `--stage score` or `--stage video` to run a single step. The default runs all three. Add `--no-recovery` during V2 replay to isolate template matching without expanded reacquisition and three-frame confirmation.

The full [script](../scripts/volume-v2.sh) checks action images, runs the matched benchmark, scores each mode, runs the recovery comparison and makes a movie. To regenerate the review from scored matrix outputs, set `run` to the chosen directory. Omit `--ablation` if no independent template run is available.

```bash
run=runs/volume-v2
python -m sandbox.volume_compare_video "$run/results" --jobs 3
python -m sandbox.volume_compare "$run/results" --assemble --ablation "$run/template"
python -m sandbox.verify_video "$run/results"
```

Open `results/review.html` beside `demo.mp4`. Search by recording, motion or warning. Filter by suite, mode, standing rejection, peak speed or worst marker-set P95. The selector changes the displayed scores and keeps all modes visible in the movie. Each chapter runs at real speed. Circles mark patches, squares mark body regions and white crosses mark offline references. An outlined recovery indicates a tracker decision, which can be wrong.

| Movie time | Chapters |
| --- | --- |
| 0:00 | 107 original trials |
| 3:58.6 | 101 standing starts, transitions and original actions |
| 11:01.2 | 20 stress tests |
| 12:28.2 | Accuracy, drift, stress, latency and resource summaries |

## What changes in the tracker

The replay executable passes fresh voxels to [VolumeMarkers](../core/include/vvt/volume.hpp). Set `volume_markers.mode` to `v1`, `v2` or `v3`. Use `all` for matrix replay. The optional JSON fields `start_frame`, `standing_frames` and `recovery` default to 0, 0 and true. Native clients can pass `MarkerOptions{VolumeMode::V2, 30, true}` as the third constructor argument and start updates after background acquisition. Each sequence uses a new instance.

- **V1** keeps the original marker locations and estimates displacement with voxel IDs and color centroids. In calibrated comparisons V1 starts on the same standing pixels. Its stability check is diagnostic only.
- **V2** adds [local templates](../core/src/volume_fit.cpp). During the stand it estimates floor height, occupied extent and a horizontal axis from the upper cloud. It uses neutral offsets, local color density and support proximity to separate the five regions. Each region needs stable support in at least 20 of 30 frames. Rejection leaves the named regions lost for the action. Free patches remain independent. No pose graph, bone lengths, IK or simulator references enter tracking.
- Each marker preserves its initial geometry and a recent trusted template, each capped at 16 points with relative positions, normals, appearance and voxel IDs. It retains eight motion and confidence observations. The estimator blends median ID motion, velocity, centroid changes and robust local residuals. The search gate expands with speed and elapsed time. Confidence includes geometric and appearance agreement with both templates, matched support and motion consistency.
- A missed update coasts for up to 200 ms, then reports lost. After interruption the tracker compares candidates against the frozen seed. Three consecutive compatible observations trigger a one-frame `recovered` flag. The wire states remain `discovered`, `tracking`, `predicted` and `lost`. The first two count as measurements.
- **V3** attempts up to three rigid fits with outlier, residual, spread and angular gates. A rejected fit falls back to translation. Treat `rotation_valid` as an experimental fit diagnostic. On the uniform cylinder 40% of patch samples passed the gate despite unobservable axial spin. That condition is excluded from angle error. On original CMU patches, validity was 0.29% and median error among scored rotations was 18.6°.

## Inputs and denominators

The [original suite](volume-markers.md) retains six rigid trials, five interactions and all 96 CMU windows including 23 model warnings. V1 reproduced the saved 10 cm scores and sample counts in every trial for both applicable sets. All suites use four lossless 640 × 480 camera streams at 30 Hz, with two stereo pairs. Twelve background frames precede scoring and playback.

For the calibrated suite, frames 12–41 hold a neutral stance. Frames 42–71 smoothly interpolate component positions and shortest-path orientations in the simulator. The original action starts at 72. Its timestamps relative to action start, geometry and all 26,472 decoded images were verified against the source. Identities persist across both boundaries. The simulator holds accessories at their initial pose during the introduction. Standing and transition scores stay separate from the action.

The stress set includes six 6-second windows with standing starts. They use `05_02` dance, `13_01` sitting, `49_20` balance, `75_08` turning jumps, `87_05` cartwheels and `114_12` stretching. The other fourteen tests cover three background-colored occlusions of 3, 9 and 18 frames, three identical-object encounters, two spinning cylinders, three camera faults and three image degradations. Camera faults begin after selection. Missing views contribute empty visibility masks and retain all scheduled frames. Random loss removes 10% of post-seed camera images using seed 42. Motion blur, noise and texture changes reuse sliding-box settings. Clean touch, separation and textured-spin renders are supplemental controls excluded from the 228 trials.

Bind each patch once to its original material reference. Exclude its seed frame. Include unbound samples, predictions and losses as misses. A body marker scores from its first active frame. Only bound measurements contribute distance percentiles. Rigid trials have no body denominator. The two sets have equal weight in the calibrated ranking. Require improvement in both, with no original CMU score down more than two points against V1.

## Results

Each cell gives the percentage of patch and body samples within 10 cm, in that order. A longer lead-in can change both which patches are selected and how far they drift. Compare modes within a row.

| Scored actions | V1 | V2 | V3 |
| --- | ---: | ---: | ---: |
| Original 107 | 59.50 / 29.62 | 62.28 / 32.19 | 62.29 / 32.19 |
| Original CMU subset | 58.77 / 32.20 | 62.49 / 34.00 | 62.49 / 34.00 |
| Calibrated 101 | 44.96 / 24.61 | 50.25 / 61.93 | 50.18 / 61.92 |
| Stress 20 | 48.16 / 26.51 | 50.38 / 59.35 | 50.32 / 59.33 |

V2 accepted 100/101 standing starts. The failure on `38_03` remains in the denominator. The calibrated equal-weight means were 34.79%, 56.09% and 56.05%. At confidence ≥0.99 V2 had no calibrated action body samples, so a false percentage is undefined. At ≥0.80 it had only 142 such measurements and 14.1% were wrong.

### Why accuracy falls

On the 96 calibrated CMU recordings, V2 held 461 of 480 patches within tolerance at the end of standing. The other 19 were unbound. At the end of the transition only 325 were within tolerance, 131 had a measured error over 10 cm and five were predicted or lost. The final action frame had 203 hits. Patches inside tolerance at the transition boundary scored 65.0% through the action. Those already measured outside scored just 23.4%.

On the original CMU windows, patches moving below 0.5 m/s scored 73.3% and those at 3 m/s or faster scored 30.2%. At the latter speed the reference travels at least 10 cm per frame, larger than the 9 cm patch support radius. Prediction can compensate, but a poor estimate leaves other nearby surfaces inside the gate. This is consistent with drift under rapid motion and contact. A measured miss alone cannot distinguish switching surfaces from sliding along the original surface.

The separate 101-trial V2 replay with expanded recovery and confirmation disabled scored 49.44% on patches and 60.41% on regions. Enabling recovery raised these scores by 0.81 and 1.52 percentage points on the same inputs. Most of the gain over V1 therefore came from the other changes, which include standing placement and template matching.

V2 reported 186 patch and 101 body recovery events in the calibrated actions. Of those, 82.8% and 66.3% respectively missed the original target. On the sliding box V2 scored 71.9%, 52.8% and 51.7% at 100, 300 and 600 ms of occlusion, compared with V1's 77.1%, 67.2% and 42.2%. Recovery remains a development priority.

### Replay timing

Median of three per-run P95 measurements, in milliseconds. Each mode receives shared camera decode and reconstruction time plus its independently timed snapshot and marker update. Processing order rotates. CPU is average process time at 30 Hz in units of one logical core. Peak RSS includes the shared process. Timing includes standing and transition, excludes background, offline scoring and encoding, and measures replay on an i5-12450H with CPUs 0, 2, 4 and 6. Other jobs ran on separate cores during parts of the measurement. The script runs the stages sequentially to limit interference.

| V2 suite | Frames/run | Marker | Engine | Total | Worst total | Late by run | CPU | Peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| Original | 7,158 | 1.00 | 7.32 | 15.17 | 85.96 | 4 / 12 / 53 | 59.3% | 72.9 |
| Calibrated | 12,678 | 1.02 | 7.86 | 15.95 | 59.57 | 13 / 12 / 45 | 58.6% | 74.8 |
| Stress | 2,610 | 1.21 | 11.21 | 27.88 | 155.86 | 63 / 119 / 107 | 71.7% | 76.1 |

All modes exceeded the 25 ms total P95 target on stress tests. The sensor-noise trial was the slowest in the first pass. Frame misses use the 33.33 ms deadline. Live capture and VR delivery latency remain unmeasured.

## Output guide

- `results.md`, `comparison.csv`, `ranking.csv`, `trials.csv` and `timing.csv` summarize the matched runs. `controls.csv` pairs stress conditions with clean inputs.
- `failures.csv` ranks consecutive misses by duration and worst error. It includes the source recording, trial, phase, role, zero-based camera frame numbers and comparison movie time. The movie overlay numbers active frames from one, omitting 12 background frames.
- `cmu_speeds.csv` separates four speed bands and unknown speed. `cmu_drift.csv` separates transition and action checkpoints and groups trajectories by the final transition outcome.
- Under each suite and mode, inspect `phases.csv`, `samples.csv`, `tracks.csv`, `confidence.csv` and `speeds.csv`. Sustained failures and recoveries require three consecutive misses or hits. Drift measures change in position error from the first measurement. Jitter uses RMS step error below 0.01 m/s. A switch is a proximity estimate requiring a competing reference within 10 cm and at least 5 cm closer. Shared support uses more than half of the smaller support set. Confidence bins compare measured confidence with the fraction of correct measurements.

The data used in this project was obtained from mocap.cs.cmu.edu. The database was created with funding from NSF EIA-0196217.
