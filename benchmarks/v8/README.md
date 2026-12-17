# V8 benchmark logs

This snapshot covers the comparison recorded under `runs/v8` for [revision 4db135d](https://github.com/Taruu/VolumeVoxelTracking/commit/4db135d93c4c3f98c03c2ac02f92ebad7b932b6c). See the [V8 report and reproduction commands](../../docs/volume-v8.md) and the [V9 plan](../../docs/volume-v9.md).

V1, V7 and V8 used the same recordings. Each mode has 369 scored trials and three timed passes. The three clean stress controls are separate. The [test log](test-final.log) records 47 passing tests. V8 passed [57 of 71 benchmark checks](gates.csv), including all 15 latency checks. It missed 141 of 109,062 frame deadlines across the three passes.

| Suite | Trials per mode | Trial scores | Other evidence |
| --- | ---: | --- | --- |
| Original | 107 | [Standard trials](results/trials.csv) | [CMU speeds](results/cmu_speeds.csv) |
| Standing calibration | 101 | [Standard trials](results/trials.csv) | [Standing quality](results/standing_quality.csv), [feet by phase](feet.csv) |
| Stress | 20 | [Standard trials](results/trials.csv) | [Clean controls](results/controls.csv), [noise profile](results/noise_profile.csv) |
| First-frame movement (`placed`) | 101 | [Movement trials](surface/trials.csv) | [Placements](surface/placements.csv), [ranked failures](surface/failures.csv) |
| Additional diagnostics | 40 | [Diagnostic trials](diagnostic.csv) | [Material](results/extra/material.csv), [drift events](results/extra/drift_events.csv) |

## Reading the logs

- [Timing](timing.csv) reports the median of the three per-pass P95 values. [Trial timing](timing_by_trial.csv) summarizes the recorded frame times for each trial, tracker and pass. Filter to `control=False` for the 3,321 scored rows. The other 27 rows cover controls. A deadline miss means decode plus tracking exceeded 1/30 second. Pooled suite percentiles cannot be reconstructed by averaging trial percentiles.
- [Outcomes](outcomes.csv) counts mutually exclusive action outcomes from the frame logs. A hit is a measured, bound position within 10 cm. Unbound samples are counted first, regardless of tracking state. This matters because the raw lost-state count in [precision](precision.csv) can include unbound samples.
- [Precision](precision.csv) compares V7 and V8. Use `split=all` for suite totals. Subject groups and the long-motion subsets overlap those totals. The [per-tracker breakdown](precision_by_trial.csv) identifies individual recording and marker combinations. Automatic patches use `patch` and named regions use `body`. The 40 diagnostic trials have automatic patches only.
- [Ranking](ranking.csv) weights the two calibrated scores equally. [Standard failures](results/failures.csv) and [movement failures](surface/failures.csv) locate the worst errors. The adjacent episode, drift, recovery, confidence and assistance tables retain event details.
- [Timing progress](time.log), [scoring](scoring.log) and [diagnostic scoring](diagscore.log) preserve the run order. Both original and first-frame movement replay use the original input label in the progress log. Use the suite column in the timing tables to distinguish them. Encoding logs retain chapter filenames and retries.

## Movement diagnosis

[Target support](target_support.csv) counts V8 movement observations for which a bound target was wrong, lost or predicted. For each frame, the offline [material annotator](../../sandbox/volume_identity.py) assigns each fresh voxel the nearest sampled visible surface label within 5 cm. For the selected target, count voxels with its exact reference part within 5 cm and 9 cm of its current reference point. Each threshold column counts observations meeting the condition. The last two columns intersect the 9 cm threshold with zero correct selected support or with a drift warning.

At least four same-part voxels lay within 9 cm for 7,785 of 9,165 wrong measurements and 4,449 of 5,435 lost observations. These voxels may be indistinguishable from neighbors. The count estimates available support and does not guarantee a unique match.

[Swivel left knee](swivel_left_knee.csv) extracts all 245 scored frames for that V8 movement marker. At frame 167 the reference is part 5 (`left_thigh`) and the dominant selected part is 18 (`chair_1`). The reconstruction had nine same-part voxels within 9 cm and three within 5 cm. The tracker selected 25 incorrect support voxels. All material labels come from offline evaluation.

## Archive scope

The archive preserves the 11 text logs, shared summaries, suite reports and event tables. It adds four extracts from the saved replay data for trial timing, exclusive outcomes, target support and the swivel trajectory. Text uses LF endings with the workstation checkout path shortened to `.`. Large per-frame streams, duplicate trial tables, raw camera data, recordings, local review pages and videos remain outside Git.
