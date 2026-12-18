# Repository review at 14279f2

**Keep V9 experimental.** The main problem is confidently following the wrong surface. Start by measuring where the correct candidate disappears, then change how candidates are generated and validated. Reducing the confirmation count would do nothing for the observed named returns. For frame deadlines, investigate noisy input decoding and foreground extraction first.

This review covers reconstruction, marker tracking, replay, simulation, scoring, comparison, caching, tests and reproducibility. The detailed experiments focus on V9, the current research candidate. The earlier articulated solver, webcam and movie workflows received less scrutiny. There is no live-camera latency or real-world accuracy claim here.

## What the evidence supports

A fresh Release build produced the archived [replay hash](../../benchmarks/v9/README.md). All 49 CTest targets passed, including the Python suite. All 28 generic smoke jobs completed and met the core timing limit. Only 9 met every experimental goal. The standalone benchmark passed all three worker settings on empty images. It cannot establish motion accuracy or the four-camera deadline under noise.

I matched the saved V8/V9 action samples by suite, trial, frame and role, excluding the three controls. I also reran the original slide and drum, stress noise and placed swivel on CPUs 0, 2, 4 and 6. The complete marker records for V1, V8 and V9 agreed with the saved runs on all 516 active frames per mode after removing timing fields. The full three-pass matrix and movies were not regenerated. Free workspace disk was 3.6 GiB and the existing V9 output alone was 3.8 GiB. Additional experiments used temporary builds and saved inputs.

| Across 253,425 action samples per mode | V8 | V9 | Change |
|---|---:|---:|---:|
| Bound measurement within 10 cm | 173,613 | 174,799 | +1,186 |
| Bound measurement outside 10 cm | 44,998 | 46,243 | +1,245 |
| Lost | 26,066 | 23,806 | −2,260 |
| Predicted | 4,321 | 4,150 | −171 |
| Unbound | 4,427 | 4,427 | 0 |
| Hits among bound measurements | 79.42% | 79.08% | −0.34 pp |

[Outcome totals](../../benchmarks/v9/outcomes.csv) show the net change. The matched rows explain it. Where V8 was lost or predicted and V9 measured, **1,491 were hits and 3,644 were wrong**. V9 also corrected 2,895 V8 wrong measurements and turned 2,453 hits into wrong measurements. These are sample counts. Consecutive frames and repeated recordings are correlated.

The [movement trials](../../benchmarks/v9/surface/trials.csv) gained 272 named hits. Three chair variants of recording 13_01 contributed 202 of them. Across the 96 numeric CMU trials alone, the equal-set gain was 0.43 percentage points for movement and 0.34 for calibrated starts. Exploratory 95% intervals were −0.32 to +1.26 and −0.31 to +1.05 respectively. I grouped [per-marker hits](../../benchmarks/v9/precision_by_trial.csv) by the 43 subject IDs, resampled 43 subjects with replacement 10,000 times per suite with seed 42, then divided the paired hit difference by the resampled sample count. Both sets have equal denominators here. These intervals describe variation among reused subjects. A new locked evaluation set is still needed.

## High priority

### 1. Drift warnings rarely have a protected estimate to fall back on

[Transport](../../core/src/volume_transport.cpp#L17) stops projecting trusted motion after 200 ms. [Refinement](../../core/src/volume_fit.cpp#L343) only tries the protected alternative on interruption, conflict or weak initial fit. [Acceptance](../../core/src/volume.cpp#L392) can keep a marker tracking with sufficient support and a positive score, which includes inertia. Even during a drift warning, the accepted support becomes the [working view](../../core/src/volume.cpp#L440) and the position, velocity and history advance. [Compatibility](../../core/src/volume_cooperation.cpp#L8) also accepts matches against that provisional view.

Of 34,320 V9 wrong action measurements with the drift flag, **33,461 had trusted age above 200 ms** and only 292 had a valid protected estimate. In movement alone, 18 of 7,095 had one. This measures availability during an error, not causation. In the [swivel left knee trace](../../benchmarks/v9/swivel_left_knee.csv), the last promotion before failure was frame 125, the protected estimate disappeared at 131, the error crossed 10 cm at 139 and the warning fired at 140. By 167, all 27 supporting voxels failed the reference check and error reached 82.39 cm.

**Fix.** Keep the short motion horizon. Continue matching the frozen descriptor after that horizon without extrapolating stale velocity. Start a competing search on sustained uncertainty while there is still support. Keep the candidate's position, velocity and support separate from the last trusted state. Allow a weak candidate to continue internally, publish uncertainty, and require repeated evidence before it replaces trusted history. Compare false tracks, lost time and hits together. Rejecting every warning would also suppress 39,869 correct measurements.

**Regression.** Replay swivel frames 120–170, a gradual slide onto a same-color distractor, and a clean rotating box. Log the first drift flag, last promotion, each candidate's source, support, fit and final decision.

### 2. Named recovery fails before the confirmation counter

I instrumented the first failing predicate in [refine](../../core/src/volume_fit.cpp#L418) for named markers in all 36 placed trials containing bound lost or predicted samples. Marker outputs remained identical to V9 after excluding timings. Attempts are per marker and frame, not independent episodes. A marker that has never acquired a seed can be lost without attempting recovery.

| First result of an interrupted named search | Count |
|---|---:|
| Original fit below the gap-dependent threshold | 1,946 |
| Insufficient original pairs after the score tests | 2 |
| Ambiguous winner | 62 |
| Too far from the prior | 36 |
| Passed refinement | 6 |
| Total | 2,052 |

All six survivors hit the [later return veto](../../core/src/volume.cpp#L399). Zero entered confirmation. The exported `return_rejected` field counts only that later veto, so a chart of six rejected frames misses most of the story. See [trial counts](named-recovery.csv).

There is also a concrete scoring defect in [candidate evaluation](../../core/src/volume_fit.cpp#L317). A displaced candidate gets a new local cloud at lines 334–340, but the retained-reference bonus at line 324 always uses the initial candidate's `nearby`. A strong alternative outside that neighborhood can be penalized. This can change the winner. Its contribution to the aggregate failure rate is unmeasured.

**Fix.** Pass the candidate's cloud into `propose` for every fit. Store rejection reasons at each exit. In offline scoring, record whether any candidate was within 10 cm and whether it survived ranking, support and confirmation. If none was close, improve search coverage. If a good one lost, inspect its score and margin. Add a moving named marker with complete ID replacement, a distractor and a known return. Keep the existing static positive return test. Report returns per eligible interruption as well as precision among confirmations.

### 3. The confidence evaluation leaks subjects across the split

[Calibration](../../sandbox/volume_confidence.py#L16) parses the trial name, and [the report](../../sandbox/volume_v6_report.py#L36) treats every row outside training as held out. The [interaction catalog](../../sandbox/voxel_scenes.py#L271) maps `swivel`, `ride` and `fixed` to 13_01 and `push` to 81_06. Both subjects are in training. The push variant even uses the same motion window. This affects the confidence audit, not the replay's access to labels or the arithmetic of the headline hit counts.

| V9 confidence calibration error, lower is better | Published held-out set | Even numeric CMU subjects only |
|---|---:|---:|
| Patch, published confidence | 10.87% | 6.38% |
| Patch, offline refit | 9.39% | 4.15% |
| Named, published confidence | 12.80% | 11.37% |
| Named, offline refit | 3.36% | 3.43% |

I kept the same odd-subject fit, tracking-state filter and ten bins, then removed all five interactions from evaluation. The remaining counts were 11,613 patch and 12,905 named samples. Compare the [archived audit](../../benchmarks/v9/surface/confidence_audit.csv).

**Fix.** Store canonical subject, recording hash and window in each manifest. Split by subject before deriving variants, keep interactions as a separate report, and assert that evaluation subjects and recording hashes do not overlap training. Reserve new subjects for the next promotion decision. Recheck peer behavior after any confidence change because [peer selection](../../core/src/volume_cooperation.cpp#L51) consumes confidence.

### 4. Pooled timing hides a repeatable deadline failure

[Timing aggregation](../../sandbox/volume_compare.py#L34) correctly computes the stated median of pass P95s. The [gates](../../sandbox/volume_v6_report.py#L485) only test pooled suite percentiles. V9 passed all 15 timing checks while [noise](../../benchmarks/v9/timing_by_trial.csv) missed **254 of 270 frames**, accounting for 254 of 259 misses overall. Median trial P95 was 56.02 ms total and 16.99 ms for the algorithm including markers. Placed swivel also reached 7.15 ms marker P95 against the 6 ms suite target.

The [archived scored pass](../../benchmarks/v9/results/noise_profile.csv) shows 42.03 ms decode P95 versus 4.97 ms on slide. The V9 marker stage took 1.83 ms on noise. [Replay](../../apps/replay.cpp#L252) already decodes cameras concurrently. The comparison reconstructs once and adds one variant's measured update to shared time. That is a useful estimate, and a single-mode run is the appropriate deployment check.

I ran a separate V9-only sensitivity test on the same 90 noisy frames, changing only the foreground/change threshold. Each setting had one pass. P95 columns are independent.

| Threshold | Foreground tiles | Disparity candidates | Filter P95 | Algorithm P95 | Total P95 | Late | Hits / 445 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 16 | 83,608 | 43,042,922 | 5.52 ms | 12.49 ms | 41.05 ms | 11 | 356 |
| 28 | 17,518 | 11,192,480 | 0.87 ms | 4.66 ms | 36.54 ms | 8 | 356 |
| 40 | 6,375 | 10,777,084 | 0.82 ms | 4.71 ms | 37.12 ms | 11 | 445 |

Timing varied substantially from the archive. Automatic starting points also changed. At 40 all five bound, versus four at 16. The hit change cannot establish better tracking of the same points.

**Fix.** Preserve end-to-end FFV1 timing. Add a bounded predecoded input run to isolate compute, and report decode, filter, stereo, association, marker and total times per trial for every pass. Add a per-trial deadline check and a separate strict exit status after saving reports. Test a threshold derived from background noise with independent limits for foreground and cache invalidation. Check low contrast, thin limbs, stillness and dropouts before adopting it. A global increase to 40 is unjustified.

## Other correctness and benchmark issues

### 5. Three-voxel continuation increases wrong measurements

I disabled only the [three-point exception](../../core/src/volume.cpp#L395) in a temporary build, leaving the support shell enabled. I replayed all 52 trials with a three-support tracking row in the saved V9 samples, including transition frames. I scored action states against saved targets with the original first-frame exclusions. No seed logic changed.

| Change with exception disabled | Hits | Wrong | Lost | Predicted |
|---|---:|---:|---:|---:|
| Original | −35 | −217 | +214 | +38 |
| Calibrated | −51 | −298 | +314 | +35 |
| Stress | −11 | −31 | +46 | −4 |
| Movement | −20 | −89 | +98 | +11 |
| Diagnostic | −28 | 0 | +16 | +12 |
| Total | **−145** | **−635** | **+688** | **+92** |

[Per-trial differences](three-voxel-ablation.csv) include downstream effects. On `admission_4` the exception saved 26 hits without adding wrong measurements. Keep the branch selectable. Test requiring both multiview support and consistent motion, or treating weak support as a provisional path. Track how many wrong runs continue beyond the first weak frame.

### 6. Initial binding and material learning need separate metrics

[Binding](../../sandbox/volume_score.py#L38) freezes automatic targets on the first frame within 5 cm of a visible surface. Fourteen of 16 false automatic returns had no bound target. Ten came from P2 in just `obstruction_2` and `camera_1`. The two bound false returns were both P4 in `drop10`. Keep the overall penalty. Also show bound-only false returns (2/93), unbound returns and acquisition failures. Improve [automatic initialization](../../core/src/volume.cpp#L69) by ranking supported, multiview-consistent seeds before maximizing spread. Use labels only to evaluate them.

[Precision](../../sandbox/volume_precision.py#L40) excludes seed inserts. [Material summaries](../../sandbox/volume_v6_report.py#L143) and [trial scoring](../../sandbox/volume_identity.py#L86) include them under the same field names. The three material tables sum to 13,748 wrong admissions versus 5,760 post-seed in the gate. Original named markers alone show 8,623 versus 942. Use one reducer with separate seed and update counts. Also label state counts separately from mutually exclusive outcomes. For example, original patch loss is 3,823 by state but 3,556 after unbound takes precedence.

All 2,594 wrong post-seed admissions on placed named points occurred during position hits. The knees contributed 1,880. A near-joint point can be within tolerance and collect adjacent material. [Placed scoring](../../sandbox/volume_score.py#L266) follows one selected primitive, while unplaced knees allow thigh and shin. Preserve that distinction. Log wrong-part versus out-of-radius failures and compare a motion-consistent core against the wider search support. Merely freezing learning on wrong positions cannot address these admissions.

### 7. Cached geometry and long gaps can count as continuing evidence

[Tile reuse](../../core/src/stereo.cpp#L167) copies earlier observations. [Association](../../core/src/tracking.cpp#L437) stamps them with current time and [snapshot](../../core/src/engine.cpp#L208) reports zero age. On still frames 13 and 14, all 61 foreground tiles were reused, stereo sampled zero points and P1 promoted twice. The images were checked for change, but there were no new disparity estimates. Track last stereo solve separately from last image validation. Allow cache reuse for position and require independent solves for confirmation or learning. Test a slow sub-threshold slide and a chroma change at constant luminance.

A separate C++ probe used the existing `patchCloud()` fixture with V9 at 0, 0.033, 0.066 and 0.899 seconds. The first automatic marker immediately promoted again after the 833 ms gap, with no recovery. [Elapsed time](../../core/src/volume.cpp#L151) caps prediction and [clears some history](../../core/src/volume.cpp#L463), but an omitted update leaves the reliability streak intact. Define the maximum continuous interval. Reset streaks, pending confirmations, old image flow and stale ID votes on discontinuity. Test an omitted interval against explicit empty updates.

### 8. The drum misses both initialization and rotation

The [drum](../../sandbox/voxel_scenes.py#L26) rotates around X. Its first cloud contained 680 points in one group and a trimmed Y span of 0.750 m. The [envelope](../../core/src/volume_continuity.cpp#L43) rejects spans over 0.69 m. With no first fit, `last` remains negative infinity and later fits return immediately. [Anchors](../../core/src/volume.cpp#L552) can only initialize on the first frame. The replay produced zero rigid proposals, two unbound patches and 25/445 hits. The separate Y-axis spin tests exercise axial symmetry.

Test delayed acquisition with a validated transform back to the original anchor. Estimate the cylinder axis separately from twist, and only infer twist with texture evidence. Include scaled cylinders on both sides of the cutoff. The [spin generator](../../sandbox/volume_stress.py#L70) also makes `spin_clean` byte-identical to `spin_texture` in all four camera files and rig metadata. It is excluded from scoring and unused as the paired reference. Remove the redundant work or explicitly designate it a determinism control.

## Engineering and polish

- **Keep** the replay/truth boundary, checked input hashes, byte comparison of reconstructed clouds, explicit misses, bounded memory, rotating variant order and archived negative results. First-frame movement uses simulator-assisted placement. Label it clearly wherever it appears beside automatic acquisition.
- **Protect reproducibility.** All 107 original truth datasets here are eligible for [generic cache eviction](../../sandbox/runner.py#L53). No eviction was needed at inspection. Public videos survive, but rescoring still needs private geometry and masks. Pin referenced datasets or separate the disposable cache. Hash truth, scoring config and scorer revision. The [volume cache key](../../sandbox/volume_inputs.py#L257) omits imported renderer dependencies. The [resume path](../../sandbox/volume_runs.py#L18) skips completed passes without verifying those inputs.
- **Fix generic scoring separately.** [Assignment](../../sandbox/evaluation.py#L58) lets predicted tracks compete with measurements, then counts a winning prediction as a gap. With one target, a prediction at 0 cm and a measurement at 1 cm, the result is a gap and a false positive. If measured availability is the goal, assign measurements first and predictions only to remaining targets. Add a two-object crossing test. V9 marker scoring uses fixed targets and is unaffected.
- **Make results easier to interpret.** The [83 checks](../../benchmarks/v9/gates.csv) include historical thresholds, stricter versions of the same metric and undefined rates. Keep historical checks visible, label insufficient evidence, and separate promotion requirements from diagnostics. Report the worst trial alongside pooled latency. Expose a scoring-only workflow with optional movies and resume support in [the main script](../../scripts/volume-v6.sh#L16).
- **Reduce coupling incrementally.** Extract candidate generation, scoring, acceptance, recovery and memory commit from the 500-line update. Resolve version presets once instead of branching on historical stages throughout the algorithm. Keep a shared list of supported modes for [replay](../../apps/replay.cpp#L123) and [the matrix](../../sandbox/volume_matrix.py#L18), or test that they agree. Preserve the four matched replay fixtures while refactoring. Add automated Release and scalar tests before large changes.

## Suggested order of work

1. Correct the subject split and metric definitions. Add per-trial timing checks and log rejection reasons. Verify unchanged predictions and reconcile every summary against its sample rows.
2. Fix candidate-local scoring and discontinuities. Compare three-point continuation on, off and provisional. Prioritize `swivel`, `drop10`, `long_75_08`, `long_87_05`, `admission_4` and a positive moving named return. Keep the stationary, orbit and endurance controls.
3. Test earlier alternative search, verified material support and rotation observability independently. Run the separate noise experiment with fixed physical targets and automatic acquisition reported separately.
4. Freeze settings, run the matched three-pass matrix, and evaluate untouched recordings separately. Use the existing [V9 targets](../volume-v9.md#acceptance-targets) for promotion. Preserve V1 as the public default pending a decision on the accuracy, wrong-output and latency tradeoffs.
