# Acquiring five trackers in a mixed voxel cloud

**The first pose now lands on the rider in all three chair trials.** On frame 12 the hip starts 5.8 cm from the reference, down from 33.7 cm. At least four nodes stay within 10 cm through frame 78. When the rider sits down, the right foot starts following the chair. This is now visible in the supporting voxel IDs.

## Replay the check

From the repository root with the [Linux environment](../README.md#build-on-linux) activated, use a completed [voxel replay](voxel-benchmark.md) and a fresh destination.

```sh
cmake --build --preset release
ctest --preset release
OPENBLAS_NUM_THREADS=1 taskset -c 0,2,4,6 python -m sandbox.voxel_body \
  --run runs/voxel-v1 --out runs/body-check --chair-background
```

The [optional runner](../sandbox/voxel_body.py) leaves the voxel run untouched. It checks camera hashes, replays the five interactions with the standing lower-body calibration and compares each complete voxel export byte for byte with the voxel-only run. It fails on a mismatch. After a change to association, produce a new voxel-only run first. Omit `--chair-background` to skip the extra matched control.

Private interaction geometry now includes the recording's knee and elbow centers. They rotate with the rider around the seat pivot. The scorer uses the exact knees, pelvis and foot centers. For the original cache it reconstructs the missing joints in memory from the pinned recordings and checks the motion settings and every rendered component against the cached frames. The engine receives only the camera input and tracking settings.

- Read `cases.csv` for the evaluation windows. Acquisition uses the full trial, starting at frame 12. `acquired_frame` is the third consecutive frame with four or more correct measurements. `held_frames` includes those three frames and ends at the first miss. An empty acquisition with zero hold means the trial never qualified.
- `roles.csv` gives measurement, prediction and loss rates, P95 error on measurements and RMS step error on consecutive measurements in each window. A swap flag counts a measured knee or foot pair whose summed error would fall by more than 5 cm if exchanged.
- Join `frames.csv` by trial and zero-based frame. `groups` counts fresh observations by group. The per-role group counts cover final support. `fresh` and `kept` bracket the plane filter. `reset` distinguishes initial acquisition, a gap and accepted recovery. `attempted` refers to recovery, including rejected attempts.
- In each trial's `poses.jsonl`, `start` is the selected seed or predicted position in metres before fitting, null when skipped. `weight` and `residual_m` describe the last link assignment. `support_ids` lists the final neighborhood after distance and color checks. One voxel can support multiple nodes. Look up these IDs in the matching frame of the original `voxels.jsonl`. Diagnostic runs are for accuracy only.
- The per-role `_surfaces` columns count supporting samples by nearest visible entity. The 5 cm tolerance and masks are the same as in the voxel benchmark. Unmatched samples have their own count.

## Camera results

The diagnostic build before acquisition changes (`fe880a506d90`) reproduced [every original count](virtual-body-tracking.md). Both that build and release `8d1ab960658f` matched all five saved voxel exports. Local results are under `runs/body-resume/reference` and `runs/body-resume/acquisition`. Correct means a measured point within 10 cm of its named reference. Predictions and losses count as misses. The last column counts frames with five measured and zero correct.

| Trial | Window | Measured before → after | Correct before → after | First streak | Held | Five wrong before → after |
| --- | --- | ---: | ---: | --- | ---: | ---: |
| Fixed | 96–200 | 422 → 525 | 0 → 118 / 525 | 12–14 | 67 | 2 → 0 |
| Ride | 96–200 | 512 → 525 | 0 → 279 / 525 | 12–14 | 67 | 92 → 0 |
| Swivel | 96–200 | 415 → 493 | 0 → 56 / 525 | 12–14 | 67 | 40 → 41 |
| Push | 12–71 | 139 → 139 | 18 → 18 / 300 | None | 0 | 0 → 0 |
| Kick | 12–71 | 162 → 241 | 23 → 134 / 300 | 13–15 | 20 | 0 → 0 |
| Fixed with chair in background | 96–200 | 525 → 525 | 525 → 525 / 525 | 12–14 | 225 | 0 → 0 |

For the matched fixed-chair control the renderer put the same chair in frames 0–11, including the nine background sets. All four decoded streams differed on those frames and were pixel-identical on every subsequent frame. The rig and active geometry were unchanged. Background calibration alone accounts for the large difference in this pair. Keep the earlier furniture controls as separate trials.

Across the five original windows, correct points rose from 41 to 605 of 2,175. Measured points rose from 1,650 to 1,923 and wrong measurements fell from 1,609 to 1,318. Swap flags fell from 142 to 59. Only the kick had any all-five correct frames in these windows, with 12 after acquisition changed. Keep the weak swivel and push results visible alongside the gains.

## What changed in acquisition

[The solver](../core/src/spheres.cpp) still fits the whole-cloud seed first. On initial acquisition or after a long gap, a partial graph with a positive extent offset along the exclusion direction can try alternatives if any node lacks support. It tests at most two groups and at most two fits per group. One uses that group's extent. The other shifts laterally to the centroid of the far end of the group along the exclusion direction. The calibration offset sets the depth of this band. This gives a second center even when the chair and rider share a group. The latter fit excludes points more than 5.2 cm outside the interpolated link radius to limit attraction to neighboring surfaces.

An alternative must support a majority and improve the whole-cloud support count. To rank fits, each octant around a supported node contributes its closest surface agreement. Each link takes the weaker endpoint's score discounted by its rest-length error. The whole-cloud result wins ties. The standing calibration, prediction, hip plane and recovery cooldown are unchanged. The solver uses no scene names or reference labels.

The chair trials selected the spatial subset. The kick selected a group, reducing initial hip error from 113.0 to 7.7 cm. The push kept the full extent. Its second group contains one lower leg and its upper body leans toward the box. Neither alternate center established a better supported fit. In an isolated test with saved snapshots, raising the reset plane from 0.62 to 1.25 root radii helped push but reduced catalog hits from 21,212 to 21,145 of 28,800 on the initial candidate implementation. The wider plane was dropped.

## Why voxel association stayed unchanged

The [correspondence investigation](voxel-issues.md) used the original camera inputs. For each prior point, the residual below is the distance from its group-translated prediction to the nearest fresh sample in that group before color or competition. The original 6.75 cm gate was unchanged.

- On `kick` 45 all 193 ball IDs survived. On 46, 115 predictions had a neighbor inside the gate, only 39 had a ball neighbor, and 55 transferred to the body. On 47 another 54 transferred. Group 2 disappeared on 48, losing all 123 prior ball IDs. On 49 the 38 previous ball samples were in group 1 and their median residual was 25.4 cm. None passed the distance gate.
- On `swivel` 81 the two groups had 680 and 29 samples. On 82 the larger group's ID disappeared. The other 29 had a median residual of 10.5 cm and none passed the gate. On 83 only 370 of 1,360 IDs survived. On 141, 34 of 50 switches came from chair samples in group 1. Fixed and ride had 8 and 9 switches on that frame.

Two experiments were run separately. Local velocity replaced the group displacement for previously fresh tracks with confidence at least 0.74 and capped displacement at 10 cm. A separate second pass paired unmatched previous and new samples across groups with a 4 cm gate, velocity capped at 8 cm and mutually best costs below 60% of the next cost in both directions. The table pools all five interactions, including dropped IDs. Voxel velocity also affects later stereo search, so the eligible counts can change.

| Experiment | Moving hits | Cell IoU | Coverage | ID retention | Switches | Association P95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 96,407 / 462,562 | 22.08% | 96.86% | 67.28% | 8,266 | 2.22 ms |
| Local velocity | 84,809 / 462,590 | 22.10% | 96.87% | 67.00% | 8,412 | 2.28 ms |
| Second pass | 97,340 / 461,920 | 22.08% | 96.84% | 68.26% | 8,354 | 2.48 ms |

Local velocity reduced moving hits on slide from 48.0% to 30.2%, drum from 22.9% to 18.0% and cross from 26.1% to 17.7%. All three had zero switches. The second pass preserved all three moving scores and recovered 279 of 709 IDs on swivel frame 82, but increased switches across the three chair clips from 8,041 to 8,139. It still scored 0/494 on moving ball samples. Neither experiment was adopted.

## Regression and timing checks

The [122-trial suite](tracking-recovery.md) ran with diagnostics off on the same inputs as `runs/cmu96-next`. The current run is `runs/body-resume/cmu`. The only trials with any changed sphere output were `54_14` and `90_04`. Catalog hits went from 21,210 to 21,211 of 28,800. The 73 passing windows held at 17,385 of 21,900. Across all trials, all-five accuracy rose from 61.00% to 61.02%, lost points fell by three, swap flags held at 348 and step error RMS held at 3.15 cm. Measured hip P95 rose from 40.22 to 40.28 cm. Knee P95 held at 27.69 cm left and 46.26 cm right. Foot P95 held at 14.18 cm left and 43.38 cm right.

With two workers, parallel decoding and CPU mask `0,2,4,6`, snapshot plus fit P95 was 0.48 ms. Decode through fit P95 was 13.33 ms. Eight of 122 trials exceeded 15 ms P95. Eight of 10,222 active frames exceeded 33.33 ms including decode, up from one in the saved comparison. No engine update alone exceeded that deadline.

The separate [resolution checks](fbt-720p30.md) used the ten cached trials per resolution from `runs/fbt-480p` and `runs/fbt-720p`. At each resolution all sphere outputs were identical to the original replay on the same inputs. These are isolated repeats with offline scoring stopped. An earlier overlapping run reached 37.71 ms P95 at 720p. File decode time varies with system load. Live capture-to-publication latency remains unmeasured.

| Resolution | Decode P95 | Engine and fit P95 | Total P95 | Trials above 15 ms P95 | Frames above 33.33 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| 480p | 8.36 ms | 6.47 ms | 13.96 ms | 1/10 | 0/1,380 |
| 720p | 20.57 ms | 9.88 ms | 29.43 ms | 10/10 | 22/1,380 |

## Next failure to inspect

Compare `fixed`, `ride` and `swivel` frames 78–83 before the turn. On frame 78, 11 right-foot support IDs mapped to the body, six to the chair and one to neither. On 79 the foot crossed the 10 cm threshold. On 80, 13 of 14 mapped to the chair and one was unmatched. By frame 83 the error was 24.2 cm. On `kick` 49, 70 of 72 right-knee support IDs mapped to the ball. These are approximate nearest-surface labels within 5 cm for offline analysis. Compare prior patch motion with assigned support before learning new colors at contact. Swivel still has 41 seated frames with five wrong measurements.
