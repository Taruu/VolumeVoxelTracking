# V9 benchmark logs

The [V9 report](../../docs/volume-v9.md) explains how each marker uses retained IDs, arriving material and a protected trajectory. The final candidate passed [55 of 83 checks](gates.csv). V1 remains the default. The [full test log](final-tests.log) covers 49 passing targets.

## Comparison

| Suite | Trials per mode | Scores | Other evidence |
| --- | ---: | --- | --- |
| Original | 107 | [Standard trials](results/trials.csv) | [CMU speed](results/cmu_speeds.csv) |
| Standing calibration | 101 | [Standard trials](results/trials.csv) | [Standing quality](results/standing_quality.csv), [feet by phase](feet.csv) |
| Stress | 20 | [Standard trials](results/trials.csv) | [Three clean controls](results/controls.csv), [noise profile](results/noise_profile.csv) |
| Movement | 101 | [Movement trials](surface/trials.csv) | [Picks](surface/picks.csv), [placements](surface/placements.csv) |
| Additional diagnostics | 40 | [Diagnostic trials](diagnostic.csv) | [Material](results/extra/material.csv), [drift](results/extra/drift_events.csv) |

The final V1, V8 and V9 comparison used a single binary with SHA-256 `5d98d97df30209eb56e6b48d927f8f42d210cf7e6d3912bdb535745e0f3a6a33`. Each mode used all 369 scored trials and the three additional stress controls. V1 and V8 matched their [previous results](../v8/README.md) per recording for sample counts, hits within 10 cm, 5 cm scores and recovery counts. The 505 movement selections were identical. The [input log](inputs.log) records the check of all 26,472 action images shared by original and calibrated human trials.

- [Ranking](ranking.csv) weights automatic and named scores equally within each suite. [Outcomes](outcomes.csv) partitions action observations into hits, wrong measurements, lost, predicted and unbound. The initial movement placement frame is excluded. Unbound takes precedence over the live state.
- [Motion](motion.csv) counts how often V9 obtained estimates from retained IDs, arrivals and a frozen view. These counts overlap. Agreement counts at least two votes within 4 cm of the same candidate. Conflicts also include agreement far from the provisional estimate. Promotion saves the protected motion history, including initial discovery. A trusted map update has its own admission checks.
- [Precision](precision.csv) and [per-marker details](precision_by_trial.csv) compare V8 and V9. Use only `split=all` for suite totals. Subject populations and long clips overlap their parent suites. Wrong admissions exclude initial seeding and unknown labels. Unbound returns count as false. An empty recovery rate means no confirmed returns.
- [Timing](timing.csv) reports the median of the three per-pass P95 values. [Trial timing](timing_by_trial.csv) includes 3,321 scored rows and 27 control rows. Filter to `control=False` for scored rows. A late frame exceeds 1/30 second. The [replay log](time.log) uses the source label `original` for both original and placed inputs. The timing tables distinguish these suites.
- [Standard failures](results/failures.csv) and [movement failures](surface/failures.csv) retain recording names and frame numbers. The [swivel-chair trajectory](swivel_left_knee.csv) covers the 245 scored frames for the left knee. Check frame 167 against the [V8 trajectory](../v8/swivel_left_knee.csv).
- The [earlier camera-weight experiment](pilot/ranking.csv) used stronger multiview corrections for broad interior selections. Its scores and [checks](pilot/gates.csv) are separate from the final comparison. Use the root-level tables for final results.

The two short movement probes in `pilot/pilot.log` and `pilot/pilot2.log` start with four rigid controls. The latter uses more conservative camera corrections during slow automatic motion, allows thin support and uses translation on rounded volumes. The separate `pilot/standing.log` checks the final camera weighting across calibrated actions. Columns are recording, automatic hits, named hits, sample count per set, then cumulative automatic hits, named hits and sample count per set. Rigid controls contribute no cumulative counts. These probes are development checks and add no scored trials.

The [movement encoding log](mov.log) includes a restart after 90 entries. The [movement chapter table](surface/chapters.csv) contains each recording once, plus five summaries.

## Reproduction and media

See [reproduction instructions](../../docs/volume-v9.md#reproduce-the-comparison) and the [archive exporter](../../sandbox/volume_archive.py). The [video verification log](verify.log) records the full decode, chapter and timestamp checks. The review directories are `runs/v9/results`, `runs/v9/surface` and `runs/v9/results/extra` on the measured host. Each contains a local `demo.mp4` and `review.html`. Video files, HTML, per-frame streams, camera inputs and motion recordings stay outside Git. Only text logs and tables are archived. The checkout path is shortened to `.` and line endings use LF.
