# V9 — Persistent material identity

V9 is selectable in C++ and the replay runner. The matched controls are V1 and V8. V1 remains the default. The implementation below covers the three motion estimates, protected history and an observability check. The staged experiments further down are a roadmap.

The [voxel motion pilot](volume-flow.md) tests two ideas for V9 using the saved V8 movement recordings. It runs offline and leaves the live tracker unchanged.

## Results on 369 trials

Each cell gives the percentage of automatic and named selections measured within 10 cm of a bound target. Diagnostic trials have automatic patches only. Unbound, predicted and lost points remain misses. The three clean stress controls are separate.

| Suite | Trials | V1 | V8 | V9 |
| --- | ---: | ---: | ---: | ---: |
| Original | 107 | 59.50 / 29.62 | 72.68 / 38.43 | 73.32 / 38.64 |
| Standing calibration | 101 | 44.96 / 24.61 | 59.83 / 77.04 | 60.91 / 77.43 |
| Stress | 20 | 48.16 / 26.51 | 57.14 / 64.44 | 57.13 / 63.54 |
| First-frame movement | 101 | 59.24 / 56.15 | 72.60 / 76.81 | 73.05 / 77.65 |
| Diagnostic | 40 | 43.83 | 85.11 | 85.23 |

V9 passed [55 of 83 checks](../benchmarks/v9/gates.csv). Both movement and calibrated scores improved, but missed their targets. The equal-weight score rose from 74.71% to 75.35% for movement and from 68.43% to 69.17% for standing calibration. Stress regressed for both sets. These are development results on reused synthetic sequences. The two movement pilots and the calibration trial informed the final settings, so this is not an independent generalization test.

The first full comparison applied strong camera corrections to broad interior selections. Calibrated hip accuracy on CMU recordings fell from 75.21% to 62.60%. An interior point can project onto different visible material in each camera. The revised run retained the usual camera weight for these points, raising that score to 75.49%. The final build was replayed on all 369 trials for three passes. V1 and V8 matched their archived sample counts, hits, 5 cm scores and return counts for every trial. All 505 first-frame picks matched the V8 records.

### Where V9 still fails

- Across 253,425 scored observations, correct measurements rose from 173,613 to 174,799. Incorrect bound measurements also rose, from 44,998 to 46,243. More markers stayed measured through thin support. The additional measurements include cases where the selected material was already lost.
- Movement drift recall improved from 60.11% to 61.85% on patches and from 85.39% to 93.13% on named points. Warning precision rose from 34.13% to 34.70% on patches and fell from 57.12% to 54.98% on named points. The last half-second improved for patches (60.95% to 61.61%) and regressed for named points (66.14% to 65.52%).
- Wrong admissions fell from 6,488 to 5,760. Correct admissions fell from 94,675 to 82,718. Pooled admission precision therefore slipped from 93.59% to 93.49%. On movement trials, named template updates during wrong measurements fell from 38 to zero. A protected trajectory promotion and a map update are separate events.
- Automatic false confirmations fell from 17 to 16, while total confirmations fell from 125 to 107. The false recovery rate rose from 13.60% to 14.95%. Fourteen of the 16 false confirmations had no bound target. Neither V8 nor V9 confirmed a named return, leaving that rate undefined.
- The stationary box retained 100%. The orbiting sphere rose from 78.65% to 100%, the tumbling prism from 90.11% to 90.34% and the six endurance clips from 90.79% to 91.25%. The rotating drum remained at 5.62%. The crossing trial fell from 87.87% to 84.94%. The six long CMU recordings regressed for both sets.

## Objective

Keep each virtual tracker attached to the material selected at the start, even through deformation, rotation, contact and temporary occlusion. Give automatic patches and named trackers equal weight. Both use the same local tracking logic. Body names identify selections for placement and reporting. The live tracker has no skeleton, anatomical distance rules or simulator labels.

## Why start with motion history?

Across the [369 V8 trials](../benchmarks/v8/outcomes.csv), 79,812 of 253,425 scored observations missed the 10 cm criterion. Of those misses, 44,998 (56.4%) were measured at an incorrect position. The other outcomes were 26,066 lost, 4,321 predicted and 4,427 unbound.

In the 101 movement tests, drift warnings flagged 6,852 of 9,165 wrong measurements. In [7,785 of those 9,165 cases](../benchmarks/v8/target_support.csv), at least four fresh voxels on the same simulated part lay within 9 cm of the intended point. This offline count shows how often a local search might still find useful evidence. It cannot tell us whether the original patch was uniquely identifiable.

For example, at [frame 167 of the swivel-chair movement test](../benchmarks/v8/swivel_left_knee.csv), the left knee was 84.62 cm off target. All 25 selected voxels failed the support check and the chair dominated the selection. Nine fresh voxels on the intended part were within 9 cm of the target. The drift warning was active and template learning had stopped. In the [V9 replay of that frame](../benchmarks/v9/swivel_left_knee.csv), the error was still 82.39 cm. The retained-ID estimate was available but neither the protected view nor the arrivals supplied another estimate. The drift warning froze promotion while all 27 selected voxels failed the support check.

In [V8's update path](../core/src/volume.cpp), a tentative measurement can still move the position, velocity and working support used by the next search while trusted map updates are frozen. The hypothesis to test is that this feedback keeps a tracker on a plausible but incorrect surface. A stricter rule for adding new voxels alone leaves that path open.

## How the tracker uses three motion estimates

All three estimates describe the displacement of the selected point. A marker can sit between voxels and need not share a voxel center. The live estimator never interpolates through a future frame.

1. **Surviving IDs** supply a median displacement. At least four compatible IDs and a majority must agree within 4.5 cm.
2. **Arriving voxels** are absent from the entire previous fresh cloud. Project offsets from the previous working view around the provisional point. Match by geometry and color in both directions. Each reciprocal pair votes for a marker position by subtracting the old offset from the new observation. Require at least three consistent votes and a majority within 4 cm. The new ID contributes to position immediately while trusted admission stays separate.
3. **Protected memory** predicts from a saved position and velocity for at most 200 ms. Register its frozen material view against the fresh cloud and require at least four pairs and a fit score above 0.42. No estimate is available when the protected view expires or lacks support.

The [transport estimator](../core/src/volume_transport.cpp) groups votes within 4 cm of each candidate. Ties favor the cluster closest to the provisional displacement. Two or more available sources with no agreement, or a consensus more than 6.5 cm from the provisional estimate, freeze learning. When fewer than two camera views support the estimate, agreement can move a provisional step 40% toward the consensus. Protected and consensus proposals also compete against local registration when the original fit is weak. These estimates share some input data. Agreement cannot establish identity by itself.

The immutable seed, provisional working observations and verified map remain separate. After initialization, a new motion snapshot requires two consecutive trusted measurements. Velocity uses the difference between trusted positions, with a reset after 150 ms. Uncertain measurements, missing frames and recovery quarantine break the promotion streak. Learned cells must also agree directly with the seed. Initial discovery is recorded separately from subsequent trusted map updates.

A continuing marker with supporting evidence can remain measured on a thin edge with three fresh voxels. A multiview match can look up to 2.2 cm beyond the usual radius for compatible support if only two or three core voxels remain. Neither rule applies to placement or recovery. On compact volumes with too little evidence near the bounding-box corners, V9 translates the anchor without integrating face rotation. This helps translation on a sphere but leaves unobservable spin unresolved.

## CPU results

Three passes on the Intel Core i5-12450H used logical CPUs 0, 2, 4 and 6. These are medians of per-pass P95 wall times in milliseconds. The worst frame is the maximum over the three passes. CPU is expressed relative to one logical core at 30 Hz. Peak RSS covers the shared replay process.

| Suite | Marker P95 | Engine P95 | Total P95 | Worst frame | Deadline misses by pass | CPU | Peak MiB |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| Original | 3.49 | 9.88 | 15.57 | 44.08 | 0 / 0 / 1 | 63.68% | 77.66 |
| Calibrated | 3.57 | 10.04 | 15.54 | 33.17 | 0 / 0 / 0 | 62.49% | 78.13 |
| Stress | 3.48 | 10.65 | 17.17 | 73.79 | 89 / 88 / 77 | 67.79% | 80.70 |
| Movement | 3.87 | 10.58 | 16.94 | 37.64 | 1 / 1 / 1 | 67.30% | 77.70 |
| Diagnostics | 2.87 | 5.70 | 11.30 | 34.23 | 0 / 0 / 1 | 48.09% | 73.76 |

V9 passed all 15 P95 latency checks. Both V8 and V9 missed 259 of 109,062 deadlines in this replay, including 254 in the sensor-noise case. V1 missed 203 deadlines with the same shared reconstruction. Compare modes using the [matched timing logs](../benchmarks/v9/timing.csv). System load and clock speeds can change between runs.

## Reproduce the comparison

Follow the [Linux setup](../README.md#build-on-linux). Run from the repository root with an activated Python environment and an unused output path. To reuse the existing camera streams on the measured host, run the following.

```sh
export CALIBRATED_INPUTS=runs/v2/cal
export STRESS_INPUTS=runs/v2/stress
export DIAGNOSTIC_INPUTS=runs/v6/diagnostic
JOBS=4 PASSES=3 taskset -c 0,2,4,6 bash scripts/volume-v9.sh runs/volume-v9 runs/voxel-v1
```

For a fresh build of all camera inputs, omit the exported paths and the last argument. Use the same available logical CPUs for every pass. After scoring, the runner renders and verifies the chaptered videos and writes local review pages in `results`, `surface` and `results/extra`. The [text archive](../benchmarks/v9/README.md) includes the trial results and diagnostics. To export another completed run use `python -m sandbox.volume_archive runs/volume-v9 --out runs/v9-text` with a fresh destination.

The V9 panel counts markers with each type of estimate, conflicts and cells added. The new Motion chapter shows availability over all action observations. The `motion` object in each replay marker contains vectors in metres, source availability, the number of agreeing sources, conflict status, age in seconds of the previous trusted snapshot and promotion status. A zero vector alone does not distinguish an absent estimate from stationary material.

## Proposed architecture

```text
Synchronized cameras
         ↓
Voxel reconstruction
         ↓
Local motion segmentation
         ↓
Independent virtual trackers
         ├── Immutable material references
         ├── Local 3D coordinate frame
         ├── Trusted voxel map
         ├── Provisional voxel candidates
         ├── Trusted motion history
         ├── Alternative motion hypotheses
         └── Camera correspondence
         ↓
Material identity validation
         ↓
Cooperative position proposals
         ↓
Validated position and confidence
```

## Implementation stages

| Stage | Priority | Experiment |
| --- | --- | --- |
| V9.1 | P0 | Maintain separate trusted and provisional positions, velocities and support. Search from both when a drift warning fires. Require repeated independent evidence before replacing trusted history. |
| V9.2 | P0 | Fit an independent local 3D frame for each tracker. Group nearby voxels by compatible motion and compare each group against the original material. Preserve alternatives at motion boundaries. |
| V9.3 | P0 | Estimate voxel membership from relative motion, geometry, normals, appearance, recent IDs and camera agreement. Let new voxels contribute to provisional motion while they accumulate evidence for admission. |
| V9.4 | P0 | Search for alternatives as soon as identity weakens. Keep up to four competing hypotheses per tracker. Require a clear, sustained advantage before confirming a return. |
| V9.5 | P1 | Test whether the observed geometry constrains rotation. Fall back to translation on ambiguous axes. Compare both estimates on spheres, cylinders and rounded boxes. |
| V9.6 | P1 | Use learned relations between trackers to propose search locations. Require local material evidence before adopting a proposal. Weaken relations when motion separates or support overlaps. |
| V9.7 | P1 | Calibrate confidence on separate training and evaluation subjects. Profile candidate search, registration and camera checks. Bound CPU work and memory per tracker. |

The current runner exposes the combined `v9` candidate. Separate `v9_1` through `v9_6` switches are still proposed. Keep bounded memory and the recovery quarantine. Require three consecutive compatible observations for a return, or five after a gap longer than 300 ms. Wait for five additional reliable measurements before reopening trusted memory.

## Acceptance targets

| Metric | V8 | V9 target |
| --- | ---: | ---: |
| Movement automatic accuracy | 72.60% | 80% |
| Movement named accuracy | 76.81% | 83% |
| Calibrated automatic accuracy | 59.83% | 70% |
| Calibrated named accuracy | 77.04% | 83% |
| Movement automatic drift recall | 60.11% | 80% |
| Movement named drift recall | 85.39% | 90% |
| Long rotating volumes, six endurance trials | 90.79% | ≥90% |
| Orbiting sphere | 78.65% | ≥98% |
| Incorrect voxel admissions, all suites | 6,488 | Below 4,000 |
| Automatic false recovery rate, all suites | 13.60% | Below 10% |
| Named false recovery rate, all suites | Undefined | Below 15% with confirmed returns |

Use the [V8 scoring rules](volume-v8.md). A hit requires a bound, measured position within 10 cm. Predicted, lost and unbound samples remain misses. Count incorrect admissions after initial seeding and exclude unknown material labels. Count unbound confirmations as false returns. V8 had 17 false returns in 125 automatic confirmations and no named confirmations. Require at least ten correct named recoveries across the benchmark before treating the named recovery rate as established.

Keep CPU-only operation with four 640 × 480 cameras at 30 Hz. The median of three pass P95 values must stay at or below 6 ms for markers, 15 ms for the engine and 25 ms for decode plus tracking. Report maximum latency, CPU, peak memory and the worst pass for missed 33.33 ms deadlines.

## Verification and follow-up experiments

1. Isolate V9.1 and V9.2 with independent switches. Replay the same voxel streams with V8, histories alone, local frames alone and both changes. Measure both tracker sets separately before adding stronger cooperation.
2. Add deterministic regressions for material switching, complete voxel ID replacement, incompatible motion groups, gradual drift, symmetric rotation and recovery after occlusion. Include a positive return case for each marker set. Keep these tests outside the 369-trial denominator.
3. Inspect the first divergence in `swivel`, the long cartwheel `long_87_05` and the sphere `orbit`. In V8, 89 of 95 wrong sphere measurements used a geometric anchor. Compare translation-only and rotation-aware anchors while protecting long-duration performance.
4. Repeat the 107 original, 101 calibrated, 20 stress, 101 first-frame movement and 40 diagnostic trials on identical camera inputs. Keep the three clean stress controls separate. Use three isolated timing passes on the same CPU allocation with rendering disabled during measurement.
5. Export trusted and provisional positions, candidate rejection reasons, voxel membership, available original-material support and recovery counts at each stage. Use simulator geometry only in offline scoring. Report lost time and correct returns alongside false recovery rates.
6. Generate chaptered V1/V8/V9 comparison videos and interactive reviews. Keep media, recordings and generated run directories out of Git. The [V8](../benchmarks/v8/README.md) and [V9](../benchmarks/v9/README.md) snapshots preserve selected text logs for comparison.
