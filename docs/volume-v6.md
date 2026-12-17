# V6 material tracking

V6 is an opt-in CPU experiment. V1 remains the default. The task is to follow an independently selected piece of material through motion, changes of viewpoint and interruptions. All camera observations come from two synchronized stereo pairs at 640 × 480 and 30 Hz. There is no body model in the tracking code.

## Reproduce the comparison

Follow the [build instructions](../README.md#build-on-linux), activate the Python environment and run from the project root. Choose a fresh output directory. The optional second argument reuses the 107 original camera recordings and voxel exports. Omit it to generate those inputs too. Choose CPU IDs available on the host.

```sh
JOBS=4 PASSES=3 taskset -c 0,2,4,6 bash scripts/volume-v6.sh runs/volume-v6 runs/voxel-v1
```

The script generates the additional inputs, checks the calibrated action trajectories, replays all modes together, scores them offline, audits confidence and runs separate association and cooperation experiments. It encodes and decodes each film after the timed passes. A one-pass smoke run cannot satisfy the timing gate. Interrupted replays can resume with the same arguments to `python -m sandbox.volume_runs` and the same executable, affinity and inputs. Replay checks the public files, first-pass voxel exports and checkpointed predictions. Keep the whole output and camera cache outside version control.

To try a stage on an existing source, use a fresh destination.

```sh
python -m sandbox.volume_bench --suite original --tracker v6_1 \
    --source runs/voxel-v1 --out runs/material-memory
```

| Mode | Cumulative changes |
| --- | --- |
| `v6_1` | Protect the seed, verify new material against two previous observations, gate updates and preserve a rollback checkpoint. Trim the extreme 1% at each end of the standing height distribution when there are at least 100 points. |
| `v6_2` | Use local motion groups, an oriented seed and bounded rigid registration. Reject degenerate or poorly textured solutions. |
| `v6_3` | Downweight ID motion when local agreement is weak or it conflicts with the expected step. The reconstruction experiment is switched separately. |
| `v6_4` | Consider up to four distinct recovery paths, compare trusted views and reject close runners-up. Require five compatible observations after a gap over 300 ms, otherwise three. |
| `v6_5` | Offer learned relative motion as another search candidate. Require local evidence to select a candidate. |
| `v6_6`, `v6` | Add bounded acceleration and a three-level camera search for hard matches. Check reverse flow and geometric conditioning. Set `volume_markers.camera_recovery` to false to disable camera checks during confirmation. |

These stages start with V5's spatial motion groups, camera assistance and confidence coefficients. The current published probability uses the existing fit. The V6 refit is evaluated separately to avoid feeding evaluation labels into this comparison. The four peer variants are `v6_independent`, `v6` (search), `v6_output` and `v6_persistent`. Output-only corrections keep internal history intact. Persistent corrections require repeated agreement. No distance rule refers to a named body part.

### Material ownership

Each marker samples spatial octants to retain up to 48 seed features. A map of up to 96 cells stores local geometry, color, ID, motion, reliability, count and time. Two provisional observation buffers of up to 128 features each test replacement IDs by local offset and appearance. New observations can support a measurement immediately. After initialization, learning requires three compatible observations and sustained agreement with the seed and motion evidence. A maximum of four seed or trusted snapshots is available for recovery. Snapshot admission is time and quality gated, so the four views can be similar.

A decaying risk score accumulates innovation, weak fit and ambiguity. Learning stops during uncertainty. A high risk or interrupted return can restore the previous map, recent template and color. The first five reliable post-recovery observations cannot reopen learning. Internal modes are trusted, uncertain, predicting, searching and confirming. Replay keeps the original marker states, adds a recovery event and exports separate measurement, identity and recovery evidence. The last two values are heuristic scores. They have no probability guarantee.

The cloud has a shared ordered spatial index. Local feature sets, search paths and rigid refinement work are bounded. The separately selectable `local_association` reconstruction option generates up to four previous voxels per observation. It uses component displacement and local velocity, prefers mutual matches and resolves competing residuals by cost. Each old ID can be used once. This option changes the reconstruction and stays off for the matched marker comparison. The separate experiment writes rejected appearance, range and contention counts alongside coverage, retention and local motion accuracy.

## Evaluation contract

| Suite | Trials | Scoring |
| --- | ---: | --- |
| Original | 107 | Historical windows, including 73 passing CMU clips and 23 with model warnings |
| Calibrated | 101 | Empty room, 30 standing frames, 30 transition frames, original action. Report phases separately. |
| Stress | 20 | Existing long actions, ambiguity, obstruction and camera faults. Three auxiliary controls stay outside the denominator. |
| Movement | 101 | Place five named markers on visible voxels once. Keep five automatic patches. Exclude placement for both sets. |
| Diagnostics | 40 | Five automatic patches on synthetic objects. Score this suite separately. |

The additional trials exercise six admission changes, six 15–30 second motions, six bending or twisting pairs, six contact sequences, six partial or full obstructions, four rotations, four misleading neighbor histories and two camera faults. ID changes and thinning affect marker inputs only, with IDs mapped back to the original cloud for validation. Some peer trials hide the neighboring object after a shared start. They do not inject reference motion into a sender.

Only measured positions within 10 cm earn hits. Predicted, lost and unbound samples remain misses. Reference poses, surface masks and primitive identities are private to simulation and offline evaluation. The report ranks candidates by the mean of the two percentages within each suite. Promotion requires gains in both movement scores, both calibrated scores above V1, retention of the original CMU comparison, no standard regression beyond two points against V5.6 and all remaining gates in `gates.csv`.

### Reading the output

- Open `results/review.html`, `surface/review.html` and `results/extra/review.html` beside their respective `demo.mp4` files. White crosses mark references. Blue points are support and green rings are new cells. Blue lines show V6 suggestions, gold lines V5.6 corrections. A gold bar marks a drift alarm and a red bar a rollback. Candidate, rejected and admitted counts cover different stages and need not sum to a constant.
- `ranking.csv`, `gates.csv` and `timing.csv` at the run root cover the full comparison. The older `results/ranking.csv` applies only the historical V1 accuracy comparison. `diagnostic.csv` contains per-case diagnostic results.
- Each mode has `samples.csv` and `frames.csv` keyed by trial and original zero-based frame. Recovery duration ends on the third consecutive hit after sustained failure. An explicit recovery event is scored separately at its confirmation frame. The original drift metric is displacement from initial error. Accumulated step error sums residual step lengths only across adjacent valid measurements.
- `material.csv` separates incorrect positions, missed samples, incorrect updates and voxel admissions. A supporting voxel gets the nearest visible primitive label within 5 cm. It must also lie in the target neighborhood. Map admission permits an additional 10.5 cm context shell. Unbound targets and unlabeled points stay unknown. This is a geometric proxy for material identity. It cannot resolve texture sliding within the same neighborhood. Changes in dominant primitive and reference-marker proximity switches are distinct measures.
- `drift_events.csv` lists the first alert in each run of incorrect measured positions. `conditions.csv` and `condition_summary.csv` stratify V6 by role, speed, local visible reference samples, rotation speed of the reference primitive and proximity within 3 cm of another oriented bounding box. Proximity includes adjacent segments and does not establish collision. Error percentiles use available measurements. Accuracy keeps the full denominator.
- `surface/confidence_audit.csv` compares the published probabilities and offline fits. Odd CMU subjects train the fit. Even subjects and the interaction trials form the held-out group. `peers/policies.csv` compares all four movement policies. `peers/effects.csv` compares the proposal frame and the next 15 frames to a matched independent path. Earlier trajectory changes and overlapping windows preclude interpreting summed deltas as isolated causal gains.
- `profile.csv` breaks down the first scored replay. Registration and recovery time measure refinement on uninterrupted and interrupted paths respectively. Cooperation time is apportioned across markers once per frame. Use the root timing table for the median of per-pass P95 values, peak process memory, worst observed latency and counts above 33.33 ms.

## Measured results on 17 December 2026

The run passed 29 of 39 checks. All timing P95 thresholds passed. The movement targets, named gain, calibrated and stress named retention, both final half-seconds, patch drift recall and both recovery checks failed. Zero named recovery events give an undefined rate, which cannot pass. All 329 historical trials reproduced the saved V1 and V5.6 sample counts, 5 cm and 10 cm scores, loss rates and recovery counts. The three auxiliary stress controls also matched.

Each cell shows automatic then named accuracy in percent. The 40 diagnostics have no named markers.

| Trials | V1 | V5.6 | V6 |
| --- | ---: | ---: | ---: |
| 107 original | 59.50 / 29.62 | 71.04 / 37.88 | 71.77 / 38.79 |
| 101 calibrated | 44.96 / 24.61 | 58.80 / 72.24 | 59.88 / 65.45 |
| 20 stress | 48.16 / 26.51 | 51.31 / 61.44 | 52.41 / 59.06 |
| 101 movement | 59.24 / 56.15 | 72.04 / 76.39 | 72.60 / 76.38 |
| 40 diagnostics | 43.83 | 44.12 | 44.53 |

### Where the gains went

- On movement, V6 gained 183 automatic hits and lost one named hit out of 32,585 samples per set. The equal-weight mean rose from 74.21% to 74.49%. The 611 extra named hits on chair interactions offset 588 fewer on CMU and 24 fewer on props. On the 73 model-passing CMU clips V6 achieved 78.65% / 79.63%, versus 51.63% / 65.35% on the 23 warnings. Last-half-second accuracy reached 61.11% / 65.81%.
- Erroneous movement measurements fell from 10,960 to 9,880. Bound losses rose from 4,014 to 4,911, predictions from 1,005 to 1,006 and unbound samples stayed at 826. The net gain was 182 hits. Wrong template updates fell from 1,547 to 268 (82.7%), but correct updates also fell from 12,339 to 2,193. Among updates at bound positions, the error share only fell from 11.14% to 10.89%. Most of the reduction comes from suppressing learning.
- Movement drift alarms caught 63.17% / 92.42% of wrong measurements. Their precision was 34.55% / 25.57%. V5.6 confirmed 20 correct and 37 wrong returns. V6 confirmed seven correct and seven wrong, all automatic. It remains unsafe to relax the recovery gate on this evidence.
- V6 accepted 100 of 101 standing starts. In `38_03` the right knee and right foot had no fresh distinct standing support. The offline `standing_quality.csv` checks for four support points and less than 25% within-set overlap in at least 20 standing frames. This check is diagnostic. Live acceptance uses stability. The largest calibrated CMU action loss was the left foot, down from 4,600 to 3,554 hits in 5,760 frames. This adds 711 incorrect measurements, 293 lost and 42 predicted samples. The result warrants an isolated height-trimming and seed-placement test.
- The held-out confidence refit reduced expected calibration error from 9.73 to 7.40 points for patches and 11.36 to 6.51 for named measurements. The Brier scores fell from 0.131 to 0.125 and 0.107 to 0.098 respectively. Deploying the fit would change sender eligibility and requires another paired replay.
- The stationary box held at 100%. The tumbling prism fell from 16.18% to 15.06% and the drum stayed at 5.84%. Neither emitted valid V6 orientation. Two drum patches had no initial reference. At reference rotations of at least 180°/s, movement reached 49.2% / 61.1%, versus 88.5% / 88.1% below 30°/s.
- On the 40 new trials V6 improved the endurance score from 24.5% to 25.5% and camera faults from 61.8% to 66.5%. Rotation fell from 14.7% to 11.6% and obstruction from 58.2% to 56.7%. The overall diagnostic score is sample weighted, so the six long trials contribute heavily.
- The separate mutual association trial improved correct moving steps on 10 of 11 inputs. On `kick` this rose from 22.3% to 30.2% and on `drum` from 22.9% to 30.3%. On `tumble` it fell from 49.8% to 45.5%. On `slide` ID retention fell from 83.8% to 70.9% while moving-step accuracy rose from 48.0% to 54.1%. Test downstream marker accuracy on the changed reconstruction before adopting it.

### V6 timing

Three replays used the same i5-12450H logical CPUs 0, 2, 4 and 6. All timed passes finished before rendering. Some first-pass scoring ran on separate cores on the same host. The last two passes had no concurrent scoring. Timing includes shared decode and reconstruction once plus each mode's own marker work. Memory is process peak across modes. CPU is expressed relative to one core at 30 Hz.

| Suite | Marker P95 ms | Engine P95 ms | Total P95 ms | Max total ms | Late frames by pass | CPU % | Peak MiB |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| Original | 2.96 | 8.53 | 12.42 | 72.64 | 8 / 0 / 0 | 56.9 | 78.0 |
| Calibrated | 2.97 | 8.77 | 12.69 | 41.97 | 6 / 0 / 0 | 56.2 | 77.2 |
| Stress | 3.14 | 10.01 | 14.14 | 66.65 | 90 / 32 / 29 | 61.5 | 79.7 |
| Movement | 3.07 | 8.69 | 12.80 | 49.17 | 7 / 0 / 0 | 59.6 | 76.5 |
| Diagnostics | 2.72 | 5.16 | 8.96 | 48.02 | 2 / 0 / 0 | 42.9 | 73.2 |

The noisy-camera clip accounted for 148 of 151 stress deadline misses. In 150 of those 151 late frames, total time outside the engine exceeded engine time. The replay has no hard deadline guarantee. Inspect input decoding separately from marker optimization.

### Matched regression windows

The script also runs `sandbox.volume_regressions` and exports `regressions.csv`. Every stage checks its voxel stream byte for byte against the reference replay. The full V6.6 stage reproduced the V6 outcome counts in every selected window. Counts below are measured hits. The first automatic placement frame is excluded even when it falls inside a listed window.

| Window | Target | Samples | V5.6 | V6.1 | V6.2 | V6.3 | V6.4 | V6.5 | V6 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| kick 45–49 | All patches | 25 | 17 | 14 | 16 | 19 | 19 | 14 | 15 |
| ride 54–257 | Hip | 204 | 60 | 139 | 138 | 180 | 180 | 180 | 179 |
| fixed 54–78 | Hip | 25 | 0 | 0 | 0 | 25 | 25 | 25 | 25 |
| swivel 37–257 | Right knee | 221 | 0 | 29 | 30 | 50 | 50 | 50 | 50 |
| 38_03 12–41 | All named | 150 | 90 | 68 | 68 | 68 | 68 | 68 | 68 |
| 104_10 62–70 | All named | 45 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| long_87_05 72–251 | All named | 900 | 183 | 168 | 175 | 185 | 185 | 190 | 197 |
| spin_texture 12–101 | All patches | 445 | 33 | 34 | 33 | 32 | 28 | 34 | 28 |
| hidden_300 12–101 | All patches | 445 | 130 | 193 | 193 | 151 | 118 | 118 | 118 |
| 19_12 21–71 | Right knee | 51 | 44 | 17 | 34 | 19 | 19 | 19 | 19 |

The large gain on the rolling-chair hip precedes the peer stage. Over the whole movement clip the hip rose from 90 to 220 of 245. The right knee in `19_12` regresses before cooperation as well. In `104_10`, fresh voxel counts are zero for the entire nine-frame window. Visibility drops from 212 sampled points to zero. A tracker requiring fresh material cannot fix that interval alone. Disabling camera assistance during confirmation restored six patch hits on `spin_texture` and did not change the hit counts in the other nine windows.

### Cooperation on 101 first-frame movement tests

| Policy | Automatic hits | Named hits | Accuracy % | Applied corrections |
| --- | ---: | ---: | ---: | ---: |
| Independent | 23,657 | 24,890 | 72.60 / 76.38 | 0 |
| Search only | 23,657 | 24,890 | 72.60 / 76.38 | 0 |
| Output only | 23,675 | 24,914 | 72.66 / 76.46 | 640 |
| Repeated confirmation | 23,703 | 24,960 | 72.74 / 76.60 | 44 |

Search-only produced 742 proposal events. Across all 65,170 samples the state, hit flag and measured position error matched the independent control. Output-only added 42 hits and repeated confirmation added 116 over that control. A prior correction can change later observations, so the 116 hits cannot be assigned individually to the 44 corrections. These policy variants were compared only on movement. The main 369-trial result retains the preselected search-only policy.
