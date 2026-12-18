# Plan for persistent volume tracking

**Primary goal** — keep an independent virtual tracker attached to a chosen patch of a moving volume. The tracker should work on a person, a chair or an arbitrary rigid object. A local transform should describe the patch's translation and rotation without a human pose solver.

[V4 results and surface placement](volume-v4.md) · [V2 comparison and reproducible protocol](volume-v2.md) · [V1 baseline](volume-markers.md) · [Requirements and data](requirements.md) · [Original voxel tests](voxel-benchmark.md)

## V9 results and next tests

The [V9 experiment](volume-v9.md) uses three motion estimates and separate trusted history. The [matched run](../benchmarks/v9/README.md) improved both tracker sets on original, calibrated and first-frame movement trials. Both sets regressed on stress. V9 passed 55 of 83 checks. V1 remains the default.

1. Test the sparse support rule separately from the camera changes. Count both newly correct and newly incorrect measurements, especially at contact and separation.
2. Trace the named recovery candidates through each confirmation step. Require positive controls for occlusion, changing appearance and voxel replacement. An empty set of confirmed returns leaves precision unknown.
3. Compare protected trajectory promotion and map admission at matched correct-admission counts. Investigate gradual tangential drift during long sequences and disagreement between multiple local motion groups.
4. Repeat on new sequences before changing the default. Keep the 369 historical trials intact and measure noise-induced deadline misses separately.

## V8 findings and regression cases

[V8 results and reproduction](volume-v8.md) cover three passes over 369 trials. The long compact-object score rose from 23.20% to 90.79%. Movement drift recall increased for both sets and wrong admissions fell across all suites. V8 passed 57 of 71 checks. Keep V1 as the default.

1. Test orientation observability on spheres, cylinders and rounded boxes. The compact fit activated during 89 of 95 wrong samples on the orbiting sphere. Compare translation-only and rotation-aware anchors on identical inputs.
2. Recover named selections after interruption. V8 confirmed none in the benchmark. Measure candidate survival through local matching, the ambiguity check and final confirmation, with a positive control for each set.
3. Inspect long CMU patch losses on dance and balance. Compare the tighter learning radius with the temporal alarm separately at matched rates of correct admissions. Check the right foot and knee outcomes alongside both final half-seconds.
4. Evaluate drift precision at matched recall on new subjects. Calibrate compact rigid motion separately from articulated motion. Keep unbound returns visible and retain the current miss denominator.
5. Profile the worst noisy-camera frames. V8 met all P95 thresholds but the slowest decode-and-track frame took 93.07 ms.

## V7 history

[V7 results and reproduction](volume-v7.md) cover the same 369 trials and a separate four-way calibration replay. Locally supported standing selection raised action accuracy from 55.03% to 92.96% for the left foot and from 84.07% to 94.50% for the right. Admission and drift warning precision improved for both sets on first-frame movement. Automatic movement accuracy and recall declined. V7 passed 43 of 53 checks and stays opt-in.

1. Retain the standing improvement as an independent control. Test sparse lower surfaces, similar colors, isolated floor noise and the missing right-side support in `38_03`. Compare both knees alongside the feet.
2. Isolate the protected reference test from the more frequent template updates. Measure correct and incorrect cell counts at matched update frequency. Check the named movement admissions and the increase in incorrect automatic updates.
3. Separate alert quality from learning decisions. Compare precision at matched recall on new subjects. Test the fall in automatic recall on movement and the additional false alerts on stress trials before changing thresholds.
4. Investigate the diagnostic lost fraction, which grew from 8.84% to 16.92%. Replay long motion and occlusion with fixed voxel IDs and with replacement. Require positive evidence for correct returns. Zero named recoveries leave the error rate unknown.
5. Keep the two marker sets equally weighted. Retest the rotating drum and tumbling prism against an unchanged reconstruction control. Profile the noisy-camera case separately because it accounted for 202 of 245 late frames.

## V6 history

The [V6 study](volume-v6.md) separates identity loss, visibility, admission errors and false recovery. Compare both marker sets equally. Protect material memory before applying stronger prediction or peer rules. Keep experiments isolated from the default tracker until the promotion criteria pass.

V6 passed 29 of 39 checks. Its automatic movement accuracy reached 72.60% and its named accuracy reached 76.38%. Calibrated and stress named accuracy regressed by more than two points. These findings set the priorities for the next experiments.

1. Isolate standing height trimming from seed selection on the 101 paired calibrated recordings. Track the left foot through transition and action. Preserve the 38_03 rejection.
2. Separate reliable and unreliable learning. Report errors per bound update and correct updates retained. Check the drift detector on slow motion, knees and contact before changing its thresholds.
3. Examine the candidates rejected after 300 ms of occlusion, including hidden_300. Require correct returns alongside a lower false return rate.
4. Test rotation observability and voxel motion together on the prism, drum and contact sequences. Keep an unchanged reconstruction control. Investigate empty fresh clouds separately on 104_10.
5. Repeat the persistent peer experiment and held-out confidence fit on all suites before considering either for promotion. Profile noisy frame decoding separately.

## V5.6 history

[Five V5 stages](volume-v5.md) now cover private local maps, robust translation from spatial groups, competing motion hypotheses, multi-view correspondence and confidence calibration. Camera support produced the largest movement gain. Investigate false returns and lost samples before changing the default.

[V5.6](volume-v56.md) now checks emerging voxels against the local map and learns temporary distance ranges between measured trackers. The matched movement replay with sharing disabled separates these effects. Sharing raised both overall scores relative to that control. Relative to V5, named accuracy fell on chair interactions even though it improved across the 96 CMU clips. Keep V5.6 experimental.

Next, compare publishing a correction for one frame with feeding it into subsequent searches. Require repeated evidence before altering motion history. Test the rolling and stationary chair hip at frame 54 and the right knee at frame 78, then check every clip for regressions. Independently test spatially balanced sampling of the 96 observations in dense regions. Inspect false returns, switches and full trajectories alongside immediate corrections. Keep the 40 additional long-motion, bending, contact and camera tests as future work.

## Baseline and failure modes

The V1 [C++ marker update](../core/src/volume.cpp) combines persistent voxel ID displacement with two color-weighted centroid changes. It reports position, velocity, supporting IDs and state. Marker orientation remains invalid. The separate 15-node graph is a comparison experiment.

The following measurements come from the 96 CMU windows in the December 2026 run. Count predicted, lost and unbound samples as misses. All percentages use the 10 cm criterion unless stated otherwise.

| Measurement | First scored frame | Final 15 frames |
| --- | ---: | ---: |
| Five automatic patches | 95.6% | 47.1% |
| Five named regions | 43.8% | 26.6% |
| Left foot | 28.1% | 23.2% |
| Right foot | 22.9% | 9.9% |

- **Drift.** Patches start at frame 12 and first score at frame 13. A fixed reference follows the originally selected material point throughout the clip. Check whether a marker slides along a surface, switches component or loses support.
- **Acquisition.** On frame 12, the two foot selections shared more than half of the smaller support set in 49 of 96 windows. Regions initially within tolerance scored 60.3% over the clip. Those outside scored 10.4%. This association also reflects differences in motion difficulty.
- **Overconfidence.** Of 22,731 named-region samples with confidence at least 0.99, 13,625 missed the distance threshold. The V1 score saturates at 12 supporting voxels. Point count alone cannot identify the original patch.

Reproduce the breakdown with `samples.csv` grouped by trial, frame and role. Use frames 57–71 for the last half-second. For confidence and overlap, join each trial's `predictions.jsonl` by frame and marker ID. IDs 1–5 are patches, 6–10 are hip, left knee, right knee, left foot and right foot.

## Implemented and measured

The [228-trial matrix](volume-v2.md) combines 107 unchanged trials, 101 standing starts and 20 stress tests. Score each suite separately. The two marker sets have equal priority. V2 stores a persistent local template, updates translation and reports confirmed recovery. V3 tests a gated local rigid fit. Both meet the relative accuracy gate. V2 led the calibrated ranking with 56.09% against 34.79% for V1 and 56.05% for V3. V1 remains the compatibility default.

| Measure | Matched V1 | V2 | Milestone | Long term |
| --- | ---: | ---: | ---: | ---: |
| Original CMU patches | 58.77% | 62.49% | 70% | 85% |
| Calibrated body regions | 24.61% | 61.93% | 55% | 70% |
| Original CMU patches, final 15 frames | 47.08% | 51.88% | 60% | 80% |
| Stationary box | 100% | 100% | 100% | 100% |
| Tumbling prism | 11.5% | 11.9% | 40% | 75% |
| Standing acceptance | 91/101 diagnostic | 100/101 | 90% | 98% |
| Incorrect body measurements at ≥0.99 confidence, original CMU | 59.9% | 54.4% | <25% | <10% |

Calibrated V2 never reported ≥0.99 action confidence on the body set. Keep the sample count next to each conditional percentage. The milestone remains open. On the stress suite the median P95 for V2 reached 27.88 ms including decoding. The 25 ms target and the zero-miss 33.33 ms frame budget remain open.

## V4 follow-up

The [new comparison](volume-v4.md) implements the motion, ambiguity and recovery experiments below. It also measures all 101 human actions with one-time surface placement, separate from the original 228 trials. Keep both tests. They answer different questions about following a point and finding it from a standing pose.

The calibrated average rose from 56.09% to 60.80%. Fewer recovery attempts produced both fewer errors and fewer correct returns. V4 stays opt-in. The next experiment should separate search from acceptance by logging rejected candidates for offline scoring. Compare fixed confirmation against a velocity-dependent gate on held-out recordings, counting missed returns as well as wrong ones. Keep rotations disabled until both improve. Repeat the noise test with isolated decoding before changing the marker budget.

## V4 experiment checklist

1. **Keep the same patch through the transition.** Of 461 bound CMU patches, 131 had a measured error over 10 cm at the end of the introduction. Log the winning and second-best correspondence costs, the displacement supported by persistent IDs and the centroid correction. Compare V2 against a version that freezes the recent template when multiple plausible matches disagree. Keep the fixed reference and forbid action resets. Check the last frame of standing, the final transition frame and the last 15 action frames separately.
2. **Reduce false recovery.** Start with `hidden_100`, `hidden_300`, `hidden_600`, the identical-object tests and the left knee in `ride` at frames 73–317. Check the original template against competing surfaces and require consistent motion as well as consistent position. Report the full time until three correct measurements, all missed recoveries and the number of incorrect recovery events. Compare with `--no-recovery` on identical cameras. Never use an offline reference to accept a match.
3. **Handle fast movement and contact.** The original CMU score above 3 m/s rose only from 29.0% to 30.2% on bound patches. Test multiple local velocity predictions and limit long-range centroid corrections. Inspect `87_05`, `75_08` and `kick` alongside the stationary box. Test changes separately for both sets and monitor shared support and error in each confidence bin.
4. **Investigate stress latency.** Profile camera decode and reconstruction in `noise` against `slide` with the same CPU allocation. All three modes miss deadlines. Keep separate marker, engine, total, worst frame and peak-memory measurements. Target 6, 15 and 25 ms P95 respectively, with no sets over 33.33 ms.
5. **Revisit rotation after position and recovery improve.** A uniform cylinder spuriously passed the V3 rotation gate on 40% of patch samples. Reject rotations with multiple indistinguishable hypotheses. Check angular error together with coverage on a textured control and the tumbling prism. Retain the translation estimate when orientation is uncertain.

Repeat the full matrix three times for timing. To qualify, both calibrated action scores must improve over matched V1 and neither original CMU score may regress by more than two percentage points. Rank by the simple mean of calibrated patch and region accuracy. Recheck new recordings before claiming generalization. The [live protocol](fbt-720p30.md) requires hardware timestamps for capture and VR delivery.
