# V7 voxel admission, drift warnings and standing selection

V7 is an opt-in comparison against V1 and [V6](volume-v6.md). The default stays V1. Each tracker works from its own local geometry, colors, recent motion and synchronized camera observations. Standing selection uses offsets only during calibration. No part names, reference positions, bone lengths or inverse kinematics enter the motion estimate.

## Reproduce the experiment

Follow the [Linux setup](../README.md#build-on-linux). Use a new output directory. With a completed original voxel run and the three additional input directories from the previous comparison, run the following from the repository root.

```bash
export CALIBRATED_INPUTS=runs/v2/cal
export STRESS_INPUTS=runs/v2/stress
export DIAGNOSTIC_INPUTS=runs/v6/diagnostic
JOBS=4 PASSES=3 taskset -c 0,2,4,6 bash scripts/volume-v7.sh runs/volume-v7 runs/voxel-v1
```

Choose logical CPU IDs available on the host. For a fresh build of every input, leave the three environment variables unset and omit the second argument. Run a standalone trial suite using the existing CLI with `--tracker v7`. In C++, use `VolumeMode::V7` and supply synchronized frames and camera calibration to `VolumeMarkers::update`.

The historical 107 original trials, 101 standing starts, 20 stress trials and 101 movement tests retain their denominators. Forty synthetic diagnostics remain separate. The three extra clean controls support paired stress comparisons only. Automatic selections and one-time visible surface picks use their existing placement rules. The first movement frame has no scoring credit. Only bound measurements within 10 cm earn hits. Predicted, lost and unbound samples remain misses.

## What changed

### Standing acquisition

V6 discarded the top and bottom percentile of larger clouds. Sparse low surfaces could disappear from the floor estimate. A selection made several centimetres too high could then attach to denser neighboring material during the simulated transition.

V7 estimates the extrema from points with at least four fresh samples including themselves in a 7.5 cm neighborhood. For a seed within 1.5 selection radii of the floor it compares the colors of the entire lower band. The strongest match sets the initial appearance. At least four compatible points are needed for the centroid adjustment. This boundary selection uses the compact 34 cm context window and remains independent when the action begins. The same rule applies to any region near the lower boundary. A noisy or untextured boundary can still be ambiguous.

The calibration experiment runs four matched variants on every standing recording. It checks voxel exports against the saved inputs and verifies the state, position and support of the two unchanged controls frame by frame.

| Variant | Standing acquisition | Marker updates |
| --- | --- | --- |
| `v6` | Trimmed extrema | V6 |
| `v6_floor` | Supported extrema and lower-band selection | V6 |
| `v7_trim` | Trimmed extrema | V7 |
| `v7` | Supported extrema and lower-band selection | V7 |

### Persistent material

V7 reduces the initial context shell from 10.5 cm to 3.5 cm beyond the selection radius. A newly seen voxel can support a position without becoming a trusted cell. To enter memory after initialization, it must agree with the two preceding observation sets, pass the local compatibility test and match a protected view within 4.5 cm and the appearance threshold. Trusted auxiliary views can confirm only points inside the selection radius. Occlusion, ambiguity and long frame intervals reset the provisional observations.

Learning still requires three consecutive reliable measurements, independent evidence and a minimum verified core. A low-risk path admits corroborated observations with camera support and local agreement at a lower fit threshold. Ambiguity, drift alarms and recovery quarantine block learning. The old suspicion accumulator still tracks gradual disagreement. V7 requires a drift alarm as well as high suspicion for rollback during continuous tracking. Interrupted returns retain the rollback check.

### Drift decisions

The warning estimates the risk that a bound measured position exceeds 10 cm error. It cannot certify material identity on symmetric or visually similar surfaces. The published tracking confidence remains separate. Two regularized logistic fits account for the differences between automatic and configured regions. Their inputs are original fit, local agreement, supporting views, compactness, elapsed tracking time, raw confidence, accumulated suspicion, registration residual, motion groups, support count and centroid displacement. The risk thresholds are 0.27 for automatic patches and 0.25 for configured regions. Very poor seed matches and ambiguous low-identity matches can also trigger a warning.

The coefficients are fixed in the native build. To reproduce them from the prior V6 output run `python -m sandbox.volume_alarm runs/v6`. The fit uses measured action frames of odd-numbered CMU subjects from V6 movement and calibrated recordings. It excludes unbound observations, interactions, other suites and all even-numbered subjects. A 25-clip subset of odd subjects was used for development. The even-subject breakdown isolates data held out of the alarm fit. The full comparison includes training subjects and recordings used in earlier development.

## Review and audit

Open the three HTML files beside their chaptered movies. The review pages under `results`, `surface` and `results/extra` cover 228 standard trials, 101 movement tests and 40 new diagnostic trials respectively. The blue strip under a V7 measurement shows estimated drift risk. Gold marks a warning and red a rollback. Green rings show map insertions. The count labeled “Off ref.” records provisional points rejected by the protected-view check.

| File at the run root | Contents |
| --- | --- |
| `precision.csv` | Action samples, post-seed admissions, drift alarms and trusted updates per suite, marker set and subject split |
| `precision_by_trial.csv` | The same counts per recording and marker |
| `feet.csv` | Standing, transition and action scores for each foot, including the CMU subset |
| `calibration_controls.csv` | Matched counts per recording, phase, role and calibration variant |
| `ranking.csv`, `gates.csv` | Equal-weight ranking per suite and acceptance criteria |
| `timing.csv` | Median of the per-pass P95 values, maximum latency, deadline misses, process CPU and peak memory |

Admission precision divides correct admissions by all labeled post-seed admissions. The offline geometric membership test and its 10.5 cm context allowance are unchanged from V6. Unknown material, unbound targets and initial inserts are recorded separately. Material labels approximate the nearest visible primitive and local target neighborhood. Within-primitive sliding below that spatial tolerance is unresolved. The raw per-marker `samples.csv` files also include seed insertions, so compare post-seed learning using `precision.csv`.

Alarm precision divides detected wrong measurements by all alarms on bound measurements. Recall divides the same count by all wrong measurements. A smaller alarm count can increase precision while missing real drift. Report both, together with position accuracy and the share of trusted updates made during wrong measurements. Undefined rates stay blank. The original V6 milestone for incorrect updates uses the frozen V5.6 baseline of 897 automatic and 650 named updates on 32,585 samples per set. V7 also checks admission precision, alarm precision and wrong-update share against matched V6 movement and calibrated controls.

The `high_*` columns describe the subset of live warnings with risk at least 0.50. These columns are an offline sensitivity check. They do not change the live warning, learning gate or reported acceptance criteria.

## Results from 369 matched trials

All three modes used the same binary and input streams. The historical V1 and V6 controls reproduced their per-recording sample counts, 5 cm and 10 cm scores, loss rates and recovery counts. The three supplemental controls matched as well. All 505 first-frame selection records matched the prior run byte for byte.

Each cell gives the percentage of automatic and named samples within 10 cm, in that order. The diagnostics have automatic patches only.

| Suite | Trials | V1 | V6 | V7 |
| --- | ---: | ---: | ---: | ---: |
| Original | 107 | 59.50 / 29.62 | 71.77 / 38.79 | 71.61 / 38.28 |
| Calibrated | 101 | 44.96 / 24.61 | 59.88 / 65.45 | 60.05 / 76.36 |
| Stress | 20 | 48.16 / 26.51 | 52.41 / 59.06 | 53.19 / 62.11 |
| Movement | 101 | 59.24 / 56.15 | 72.60 / 76.38 | 72.30 / 77.14 |
| Diagnostic | 40 | 43.83 | 44.53 | 43.24 |

V7 kept 100% on the stationary box. The sliding box rose from 60.90% to 68.09%, still below V1 at 79.10%. The tumbling prism improved from 15.06% to 17.08% and the rotating drum stayed at 5.84%. The diagnostic lost fraction rose from 8.84% to 16.92%. A stricter material test can reduce coverage on long sequences.

During the final half-second of the movement tests, V7 achieved 60.90% and 66.46%. Of nine automatic recoveries, five returned to the wrong location. V6 had seven incorrect returns in 14. Neither version confirmed a named return, so its false recovery rate is undefined.

### What fixed the feet

Each action column includes 6,618 frames per foot. The four variants used byte-identical voxel exports. The V6 and V7 controls reproduced the main run's positions, states and supporting IDs on every active frame.

| Variant | Left transition | Left action | Right transition | Right action |
| --- | ---: | ---: | ---: | ---: |
| V6 | 93.93% | 55.03% | 97.52% | 84.07% |
| V6 with new placement | 98.71% | 92.93% | 99.01% | 94.45% |
| V7 with old placement | 94.32% | 58.57% | 97.59% | 82.99% |
| V7 | 98.68% | 92.96% | 99.01% | 94.50% |

The change in standing acquisition accounts for nearly all the foot gains. On the 96 CMU actions alone, left and right accuracy rose from 61.70% and 85.69% to 92.19% and 93.68%. On the 47 even-subject clips they rose from 55.82% and 85.92% to 94.04% and 94.43%. V6 and V7 accepted 100 starts. Both rejected `38_03` after zero frames of distinct fresh right-knee and right-foot support. Its action stays in the denominator.

### Precision and coverage

Each pair shows V6 → V7, in percent. Admission precision measures new cells. The last column measures the share of bound template updates made while over 10 cm from the target.

| Suite and set | Admission precision | Alarm precision | Alarm recall | Wrong update share |
| --- | ---: | ---: | ---: | ---: |
| Movement automatic | 80.57 → 96.76 | 34.55 → 37.80 | 63.17 → 54.15 | 11.22 → 8.55 |
| Movement named | 57.76 → 72.01 | 25.57 → 57.86 | 92.42 → 80.82 | 9.38 → 2.43 |
| Calibrated automatic | 82.03 → 96.82 | 48.56 → 47.77 | 63.50 → 71.05 | 12.43 → 12.44 |
| Calibrated named | 66.08 → 88.83 | 31.49 → 47.09 | 80.25 → 76.13 | 47.89 → 10.21 |

The movement patch tracker admitted 24,634 correct cells and 826 incorrect ones, compared with 23,091 and 5,570 for V6. Named trackers admitted more correct cells (7,019 → 17,694) and also more incorrect cells (5,132 → 6,878). More frequent learning increased absolute wrong updates from 227 to 351 for movement patches and from 41 to 44 for named trackers. Track counts as well as proportions.

On even-subject movement clips, admission precision rose from 87.46% to 97.13% for automatic patches and from 61.39% to 73.01% for named regions. Alarm precision rose from 32.37% to 41.49% and from 24.79% to 56.10%. Recall fell from 71.97% to 59.53% and from 97.24% to 86.36%. On even-subject calibrated clips, alarm precision rose from 45.75% to 46.43% and from 33.15% to 47.23%.

The gains vary by suite. Automatic alarm precision fell from 56.78% to 40.14% under stress and from 69.41% to 59.58% on diagnostics. Original named admission precision fell from 79.00% to 78.44%. Restricting movement alerts offline to risks of 0.50 or higher gives 52.29% and 72.91% precision at just 32.76% and 58.38% recall.

### Performance and promotion

Three passes used an Intel Core i5-12450H on logical CPUs 0, 2, 4 and 6. Rendering began after timing. P95 columns give the median of three per-pass P95 values in milliseconds. Peak memory covers the shared process. CPU is expressed as a percentage of one core at 30 Hz.

| Suite | Marker P95 | Engine P95 | Total P95 | Max total | Late frames by pass | CPU | Peak MiB |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| Original | 3.36 | 9.82 | 16.31 | 45.50 | 3 / 1 / 2 | 63.5% | 77.5 |
| Calibrated | 3.42 | 9.95 | 16.23 | 64.93 | 15 / 1 / 4 | 62.4% | 78.4 |
| Stress | 3.78 | 11.31 | 17.65 | 60.56 | 71 / 83 / 50 | 66.5% | 80.6 |
| Movement | 3.48 | 9.93 | 16.09 | 50.14 | 6 / 4 / 3 | 64.5% | 77.6 |
| Diagnostic | 3.09 | 5.76 | 11.84 | 53.95 | 2 / 0 / 0 | 47.0% | 74.6 |

V7 passed **43 of 53** checks, including all 15 latency thresholds. It missed 245 of 109,062 deadlines, including 202 on `noise`. The two movement targets, automatic movement gain, both final half-seconds, both recovery checks, automatic movement recall, calibrated automatic warning precision and calibrated automatic wrong-update share failed. V1 remains the default.
