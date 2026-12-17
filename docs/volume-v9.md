# V9 — Persistent material identity

V9 is a proposal. V8 remains the experimental control and V1 remains the default.

## Objective

Keep each virtual tracker attached to the material selected at the start, even through deformation, rotation, contact and temporary occlusion. Give automatic patches and named trackers equal weight. Both use the same local tracking logic. Body names identify selections for placement and reporting. The live tracker has no skeleton, anatomical distance rules or simulator labels.

## Why start with motion history?

Across the [369 V8 trials](../benchmarks/v8/outcomes.csv), 79,812 of 253,425 scored observations missed the 10 cm criterion. Of those misses, 44,998 (56.4%) were measured at an incorrect position. The other outcomes were 26,066 lost, 4,321 predicted and 4,427 unbound.

In the 101 movement tests, drift warnings flagged 6,852 of 9,165 wrong measurements. In [7,785 of those 9,165 cases](../benchmarks/v8/target_support.csv), at least four fresh voxels on the same simulated part lay within 9 cm of the intended point. This offline count shows how often a local search might still find useful evidence. It cannot tell us whether the original patch was uniquely identifiable.

For example, at [frame 167 of the swivel-chair movement test](../benchmarks/v8/swivel_left_knee.csv), the left knee was 84.62 cm off target. All 25 selected voxels failed the support check and the chair dominated the selection. Nine fresh voxels on the intended part were within 9 cm of the target. The drift warning was active and template learning had stopped.

In [V8's update path](../core/src/volume.cpp), a tentative measurement can still move the position, velocity and working support used by the next search while trusted map updates are frozen. The hypothesis to test is that this feedback keeps a tracker on a plausible but incorrect surface. A stricter rule for adding new voxels alone leaves that path open.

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

Preserve V8, the existing serialized states and the current default. Add selectable `v9_1` through `v9_6` experiments and a combined `v9` candidate. Keep bounded memory and the recovery quarantine. Require three consecutive compatible observations for a return, or five after a gap longer than 300 ms. Wait for five additional reliable measurements before reopening trusted memory.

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

## Verification and first development priority

1. Implement V9.1 and V9.2 together with independent switches. Replay the same voxel streams with V8, histories alone, local frames alone and both changes. Measure both tracker sets separately before adding stronger cooperation.
2. Add deterministic regressions for material switching, complete voxel ID replacement, incompatible motion groups, gradual drift, symmetric rotation and recovery after occlusion. Include a positive return case for each marker set. Keep these tests outside the 369-trial denominator.
3. Inspect the first divergence in `swivel`, the long cartwheel `long_87_05` and the sphere `orbit`. In V8, 89 of 95 wrong sphere measurements used a geometric anchor. Compare translation-only and rotation-aware anchors while protecting long-duration performance.
4. Repeat the 107 original, 101 calibrated, 20 stress, 101 first-frame movement and 40 diagnostic trials on identical camera inputs. Keep the three clean stress controls separate. Use three isolated timing passes on the same CPU allocation with rendering disabled during measurement.
5. Export trusted and provisional positions, candidate rejection reasons, voxel membership, available original-material support and recovery counts at each stage. Use simulator geometry only in offline scoring. Report lost time and correct returns alongside false recovery rates.
6. Generate chaptered V1/V8/V9 comparison videos and interactive reviews. Keep media, recordings and generated run directories out of Git. The [V8 snapshot](../benchmarks/v8/README.md) preserves the selected text logs for comparison.
