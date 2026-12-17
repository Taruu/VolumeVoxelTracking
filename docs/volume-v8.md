# V8 drift detection and long-term attachment

V8 is an opt-in comparison against V1 and [V7](volume-v7.md). It retains the standing calibration, first-frame surface selection and independent marker histories. No skeleton, skin weights or body-part constraints enter the engine. The default stays V1.

## Reproduce the comparison

Follow the [Linux setup](../README.md#build-on-linux), activate the Python environment and run the following from the repository root. Choose four logical CPU IDs available on your machine. The destination must be new.

```bash
export CALIBRATED_INPUTS=runs/v2/cal
export STRESS_INPUTS=runs/v2/stress
export DIAGNOSTIC_INPUTS=runs/v6/diagnostic
JOBS=4 PASSES=3 taskset -c 0,2,4,6 bash scripts/volume-v8.sh runs/volume-v8 runs/voxel-v1
```

Leave all three input variables unset and omit the final argument to build every input locally. The script runs the tests, verifies camera inputs, replays all modes together in rotating order, scores trajectories offline, encodes three chaptered movies and decodes each one for verification. A one-pass run is useful for debugging and fails the three-pass timing check. For a single suite use `python -m sandbox.volume_bench --suite original --tracker v8 --out runs/v8-single`. Native callers select `VolumeMode::V8` and supply synchronized camera observations alongside fresh voxels.

The 369 trials contain 107 original cases, 101 standing starts, 20 stress tests, 101 movement tests and 40 additional diagnostics. The three clean stress controls are separate. Each comparison uses identical camera recordings and the same reconstructed voxels. A hit requires a measured position within 10 cm of a bound target. Lost, predicted and unbound samples remain misses. Movement uses five automatic patches and five named voxel picks with the placement frame excluded. Calibration uses a standing interval and a simulated transition before each action.

## How V8 works

### Temporal drift alerts

Each tracker keeps a decaying peak of the V7 risk estimate and nine exponentially weighted averages. These cover the risk, original fit, raw confidence, accumulated suspicion, support count, centroid shift, view count, local motion agreement and registration residual. Previous averages carry 87% weight and the previous peak decays by 3% per observation. Interrupted tracks clear this evidence. A single high-quality match can no longer erase a history of weak ones.

The two logistic fits use the current risk, its peak, compactness, elapsed time and the averages. Fit labels come from measured, bound action samples of odd-numbered CMU subjects in the V7 movement and calibrated runs. Transition observations contribute history only. Reproduce the coefficients with `python -m sandbox.volume_temporal runs/v7`. The fitted data cover 24,753 automatic and 27,044 named measurements. The evaluation reports even-numbered CMU subjects separately. The six synthetic endurance tests are development cases and do not establish generalization to real cameras.

The live thresholds are 0.18 for automatic patches and 0.14 for named regions. Very poor seed matches and ambiguous low-identity matches can also trigger a warning. A warning measures risk of exceeding 10 cm error. Even a low risk cannot certify exact physical identity on surfaces with repeated texture.

### Learning and recovery

New observations can help locate the volume before they can enter memory. Existing multi-frame support, local compatibility, ambiguity, quarantine and protected-view checks still apply. New cells must be within the smaller of the selected radius and 9.5 cm. A point accepted only by a secondary reference also needs an appearance difference of at most 0.07 from the seed. Learning requires risk below 0.11. This can reject valid new cells as well as distractors, so the audit records both counts.

An interrupted local track with high accumulated suspicion on a broad surface needs stronger original-template evidence. The extra check also blocks weak single-view matches and close competing hypotheses. Valid candidates still need three consecutive observations, or five when the gap exceeds 300 ms. A confirmed return cannot immediately modify memory. These tests are shared by both marker sets.

### Rotating compact volumes

A compact scene with at least 96 fresh voxels and a dominant component can provide a second estimate of position. V8 fits an oriented bounding box using trimmed extents and up to three angular refinements. Each update estimates the slopes of visible faces about their individual means. The fit requires support in at least two directions and checks the span, displacement and angular increment. It samples at most 700 points and runs once per frame. A missing fit lasting over 2.5 seconds expires the reference.

Each initially supported marker stores its own coordinate in this frame. V8 uses the projected position only with at least four nearby appearance-compatible voxels and retains the normal local support and confirmation checks. This independent geometric estimate can replace a weak local proposal during recovery. When two or more camera views support the local estimate, agreement with the geometric estimate attenuates the drift risk. Learning at a projected anchor also requires agreement within 2.5 cm and original fit above 0.70. V8 suppresses orientation output on these frames because the local orientation was estimated at a different point.

This estimator assumes a compact, approximately rigid shape with observable faces. It cannot resolve symmetric axial spin, and a merged component can occasionally resemble one object. Large scenes and articulated recordings continue to rely on per-marker motion. Human motion is evaluated separately from compact object rotation.

## Reading the evidence

Open the review pages under `results` (228 standard), `surface` (101 first-frame movement) and `results/extra` (40 diagnostic). Each page uses the adjacent `demo.mp4`. Blue bars indicate estimated drift risk. Gold indicates drift and red indicates rollback. Green rings flag new map cells. Anchors counts patches with a locally supported geometric proposal, including unconfirmed proposals. Held counts return candidates blocked by the additional identity check.

- `precision.csv` separates every suite and marker set, subject splits, six long CMU stress windows and six 15–30 second endurance cases. The latter two subsets are already included in their parent suites.
- `precision_by_trial.csv` provides the same counts per recording and marker. `feet.csv` splits standing, transition and action. `samples.csv` contains the exact frame, support, risk, learning, return decisions and anchor residual in metres.
- Admission precision excludes initial seeding and unknown labels. The offline geometric label uses the same primitive and local distance allowance as V7. The test can miss sliding along the same surface.
- Drift recall divides flagged incorrect measurements by all bound incorrect measurements. Drift precision divides that same numerator by all flagged bound measurements. Both exclude predicted and lost frames.
- Incorrect returns include unbound confirmations. No returns gives an undefined false recovery rate. A rejected candidate frame is not a full recovery event.
- `gates.csv` retains the historical thresholds and adds matched V7 comparisons for recall, wrong cells, false returns and long sequences. `ranking.csv` assigns equal weight to automatic and named accuracy. `timing.csv` includes the median P95 across passes, worst latency, CPU, peak memory and late frames for each pass.

## Results on 369 matched trials

Each cell gives automatic and named accuracy within 10 cm, in percent. Diagnostics have automatic patches only. The V1 and V7 input hashes, chapter lists, 5 cm and 10 cm scores, loss rates, recovery counts and sample counts matched the earlier run per recording. All 505 surface selection records were byte-identical.

| Suite | Trials | V1 | V7 | V8 |
| --- | ---: | ---: | ---: | ---: |
| Original | 107 | 59.50 / 29.62 | 71.61 / 38.28 | 72.68 / 38.43 |
| Calibrated | 101 | 44.96 / 24.61 | 60.05 / 76.36 | 59.83 / 77.04 |
| Stress | 20 | 48.16 / 26.51 | 53.19 / 62.11 | 57.14 / 64.44 |
| Movement | 101 | 59.24 / 56.15 | 72.30 / 77.14 | 72.60 / 76.81 |
| Diagnostics | 40 | 43.83 | 43.24 | 85.11 |

### Long sequences and rotating surfaces

All six endurance trials improved. V8 scored between 89.28% and 91.72% on individual trials. The 20,220 post-selection observations averaged 90.79% within 10 cm, up from 23.20%. V8 confirmed 43 correct returns and no incorrect returns in this subset. The last half-second averaged 87.33% across the six clips, up from 8.67%.

The stationary box stayed at 100%, the sliding box rose from 68.09% to 79.33% and the tumbling prism rose from 17.08% to 90.11%. The rotating drum remained difficult at 5.62%. The orbiting sphere fell from 100% to 78.65%. Of its 95 incorrect measurements, 89 used a geometric anchor. The compact fit can assign an unreliable angular displacement on a round surface. A shape observability check is needed before promoting this approach.

On human motion, the six-second turning jumps (`long_75_08`) improved from 48.4% to 58.6% for named regions. The long cartwheel (`long_87_05`) fell from 25.3% to 21.8% for named regions and remained near 1% for automatic patches. Both V7 and V8 rejected the standing start in `38_03`. This trial remains in the calibrated score.

On the six long CMU windows, automatic accuracy fell from 52.28% to 51.63% and named accuracy rose from 68.74% to 71.46%. In the last half-second the automatic score fell from 44.44% to 44.00%, while named accuracy rose from 55.11% to 58.67%. Across all 101 calibrated actions, the left foot scored 92.97% and the right foot 94.42%, compared with 92.96% and 94.50% under V7.

### Drift alerts and learning

Each pair shows V7 → V8. The first three columns are percentages. New cells exclude initial seeding and unknown labels.

| Suite and set | Drift recall | Drift precision | Admission precision | Wrong cells | Correct cells |
| --- | ---: | ---: | ---: | ---: | ---: |
| Movement automatic | 54.15 → 60.11 | 37.80 → 34.13 | 96.76 → 97.30 | 826 → 577 | 24,634 → 20,833 |
| Movement named | 80.82 → 85.39 | 57.86 → 57.12 | 72.01 → 81.27 | 6,878 → 3,028 | 17,694 → 13,140 |
| Calibrated automatic | 71.05 → 81.19 | 47.77 → 44.42 | 96.82 → 99.34 | 595 → 82 | 18,088 → 12,330 |
| Calibrated named | 76.13 → 81.37 | 47.09 → 47.33 | 88.83 → 95.54 | 2,748 → 758 | 21,844 → 16,255 |
| Stress automatic | 64.01 → 73.30 | 40.14 → 42.30 | 97.89 → 99.43 | 116 → 14 | 5,387 → 2,425 |
| Stress named | 75.58 → 74.77 | 66.63 → 65.56 | 84.73 → 88.62 | 418 → 273 | 2,319 → 2,125 |
| Original automatic | 56.25 → 59.61 | 37.96 → 33.85 | 96.79 → 97.23 | 856 → 601 | 25,821 → 21,099 |
| Original named | 64.40 → 66.10 | 66.06 → 65.54 | 78.44 → 77.64 | 2,463 → 1,122 | 8,962 → 3,897 |
| Diagnostic automatic | 96.30 → 67.63 | 59.58 → 18.39 | 98.39 → 98.73 | 139 → 33 | 8,476 → 2,571 |

Among even-numbered CMU subjects held out of the fit, movement recall rose from 59.53% to 65.93% for patches and from 86.36% to 90.64% for named regions. Their warning precision fell from 41.49% to 40.50% and from 56.10% to 54.90%. On calibrated clips, recall rose from 75.55% to 82.20% and from 90.66% to 94.90%.

Across all five suites, wrong admissions fell from 2,532 to 1,307 on automatic patches and from 12,507 to 5,181 on named trackers. Correct admissions also fell, from 82,406 to 59,258 and from 50,819 to 35,417 respectively. Pooled automatic recall fell from 76.88% to 70.55%. The number of incorrect measurements that form its denominator changed from 33,013 to 19,700, with far fewer errors on the long rigid trials. Pooled named recall rose from 70.88% to 73.73%. These pooled counts weight longer recordings more heavily and are separate from the equal-weight ranking.

### Recovery

| Automatic patch returns | V7 wrong / confirmed | V8 wrong / confirmed | V8 unbound |
| --- | ---: | ---: | ---: |
| Original | 5 / 10 | 1 / 7 | 0 |
| Calibrated | 9 / 13 | 1 / 3 | 1 |
| Stress | 5 / 14 | 5 / 23 | 5 |
| Movement | 5 / 9 | 1 / 4 | 0 |
| Diagnostic | 8 / 15 | 9 / 88 | 9 |

Automatic false returns fell from 32 of 61 to 17 of 125. Fifteen V8 confirmations had no bound reference and count as failures. Correct returns declined on calibrated clips (4 → 2) and movement clips (4 → 3). The movement lost fraction rose from 11.33% to 11.92% for patches and from 5.58% to 5.81% for named regions.

V7 confirmed two named returns in the original suite, both incorrect. V8 confirmed no named returns anywhere. The controlled interruption test checks that a consistent returning selection can recover in both sets. The benchmark provides no estimate of V8 named recovery precision.

### CPU performance

Three passes on an Intel Core i5-12450H used logical CPUs 0, 2, 4 and 6. Timing ended before scoring or rendering. P95 columns are the median of three pass percentiles in milliseconds. Peak memory is for the shared replay process. CPU is expressed as a percentage of one core at 30 Hz.

| Suite | Marker P95 | Engine P95 | Total P95 | Max total | Late frames by pass | CPU | Peak MiB |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| Original | 2.87 | 8.73 | 14.36 | 44.69 | 2 / 4 / 5 | 58.9% | 77.4 |
| Calibrated | 3.09 | 9.18 | 14.63 | 44.38 | 1 / 2 / 1 | 59.2% | 78.0 |
| Stress | 2.88 | 9.25 | 14.28 | 93.07 | 41 / 33 / 50 | 60.5% | 80.6 |
| Movement | 3.15 | 9.12 | 14.84 | 34.07 | 0 / 0 / 1 | 60.3% | 77.6 |
| Diagnostics | 2.67 | 5.09 | 9.69 | 34.12 | 1 / 0 / 0 | 42.7% | 74.8 |

V8 passed 57 of 71 checks, including all 15 latency targets. It missed 141 of 109,062 deadlines. All 124 stress overruns came from the sensor-noise test. The 25% movement false recovery rate missed the strict below-25% threshold. Movement accuracy, final half-second accuracy, patch recall, some alert precision checks, long CMU automatic accuracy and right-foot retention also need work. V8 stays experimental.
