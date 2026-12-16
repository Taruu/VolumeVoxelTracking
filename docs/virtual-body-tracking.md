# From voxel motion to five virtual body trackers

For the current voxel-first work, see the [current plan](volume-tracking-plan.md) and [independent marker results](volume-markers.md). The following notes describe the separate five-point graph experiment.

**Resume at frames 78–83, when the right foot starts following the chair.** The [acquisition replay and results](body-acquisition.md) cover steps 1–3 below. The new seed holds at least four correct points for 67 frames on all three chair trials. Use the supporting IDs and surface counts in `runs/body-resume/acquisition` for step 4. Keep `push` open as an acquisition failure. Both voxel association experiments and the relaxed hip plane were tested and left out.

The original solver centered the calibrated hip, knees and feet on the extent of the entire fresh cloud. A second object could move that starting pose more than a metre. The following tables describe that baseline.

## What the camera replays showed

I replayed the five interaction videos from [the voxel benchmark](voxel-benchmark.md) with the existing five-point calibration. All five voxel exports matched the original files byte for byte. The table counts measured points within 10 cm of the correct joint. Predictions and losses count as misses. The last column counts frames where **all five reported measurements and every one missed**.

| Scene | Frames inclusive | Measured | Correct | Earlier comparison | All five wrong |
| --- | --- | ---: | ---: | --- | ---: |
| Stationary chair `fixed` | 96–200 | 422/525 | 0/525 | Original `fixed` 525/525 | 2/105 |
| Rolling chair `ride` | 96–200 | 512/525 | 0/525 | Original `ride` 165/525 | 92/105 |
| Turn in place `swivel` | 96–200 | 415/525 | 0/525 | No original turn | 40/105 |
| Push box `push` | 12–71 | 139/300 | 18/300 | Body alone `81_06` 132/300 | 0/60 |
| Kick ball `kick` | 12–71 | 162/300 | 23/300 | Body alone `10_03` 148/300 | 0/60 |

The new chairs appear with the person after empty-room calibration. The [earlier controls](tracking-recovery.md) include furniture during calibration. Keep both protocols. To isolate the background effect, render a matched pair differing only in whether the same stationary chair is present during calibration.

### Where the error starts

Hip distance from the reference **before fitting** on frame 12, using the [initial seed calculation](../core/src/spheres.cpp) on three subsets of the same observations.

| Scene | Full cloud | Largest group | Body surface only, offline |
| --- | ---: | ---: | ---: |
| `kick` | 113.0 cm | 7.7 cm | 7.7 cm |
| `fixed` | 33.7 cm | 33.7 cm | 7.3 cm |
| `push` | 18.4 cm | 18.4 cm | 6.4 cm |

The ball has its own group. In `fixed`, 228 of the largest group's 680 samples match the chair. In `push`, 463 match the box. A largest-group rule would miss both cases. The last column uses the nearest sampled visible surface within 5 cm, excludes unmatched points and estimates how much better a cleaner seed could be. Labels are approximate near contact and available only for offline analysis.

## Work in this order

1. **Make the failure repeatable.** Preserve exact joint centers in the private [interaction truth](../sandbox/voxel_scenes.py), rotating them with the rider. Add an optional five-point replay alongside the unchanged voxel-only run. Join by trial and frame. Log seed position, group membership, counts before and after the hip plane, assigned weight, residual, final support and reset reason. Export supporting voxel IDs per node in diagnostic mode. Check the table above and identical voxel exports before changing the algorithm.
2. **Improve voxel correspondence first.** Trace `kick` 45–49 and `swivel` 81–83 and 141 using the [voxel issue list](voxel-issues.md). [Association](../core/src/tracking.cpp) searches within the previous group after translating it by the group center change. Compare this with a capped local velocity prediction on reliable tracks. Separately test a second pass for unmatched samples near a split or merge. Require a clear, unique match in both directions. Check translation on `slide`, rotation on `drum` and transfers on `cross`. Report moving hits including drops, coverage, ID retention and switches together.
3. **Choose a body candidate inside the volume.** Compare the current seed with a bounded set from separate groups and spatial subsets inside mixed groups. Rank by independent patches supporting linked nodes, calibrated lengths and surface error. Keep the whole-cloud fallback. Test a relaxed hip plane only during acquisition or recovery. Add [C++ fixtures](../tests/core.cpp) for a distant ball, a touching chair, clutter alone and one occluded foot. Check time to three consecutive frames with at least four correct points, then how long the fit holds.
4. **Use motion without locking onto furniture.** Today [FloatingSpheres](../core/src/spheres.cpp) uses fresh positions and colors, checks positive confidence and ignores voxel IDs. For each well-supported node, retain a small set of trusted IDs. Estimate their median displacement and downweight inconsistent or spatially concentrated patches. Blend this with prediction only when enough independent patches agree. Fall back to geometry after an ID break. Freeze appearance learning during ambiguity. Shared motion alone cannot separate a rider and seat.
5. **Catch plausible but wrong fits.** On `ride` frame 141 the hip has 142 supporting points and is 37.2 cm wrong. Four nearby samples can mark a node measured even when its link received little weight. Compare assigned support with neighborhood support over time. Retry a weak limb locally before resetting the graph. Preserve the [recovery cooldown](tracking-recovery.md). Test mirrored leg hypotheses at acquisition against `05_02` and `turn`, then hold role identities through crossings. Check inverted starts on `87_05` and recheck `82_03` and `81_06` for renewed loss.

## Polish what the user sees

- Calibrate the floor, limb lengths and tracker offsets in a neutral stance. Record stationary jitter, planted-foot drift and lift-off delay. Release a foot constraint promptly on lift or loss of contact. Include seated feet, kicks and jumps.
- Keep raw and published positions side by side. Try stronger smoothing at rest and less during rapid motion. Bound any extrapolation to the publication time, clear history after reacquisition and expose measured, predicted and lost states. Measure lag, overshoot, recovery jumps and missed movements together.
- [SpherePose](../core/include/vvt/spheres.hpp) has position and velocity. Treat orientation as a separate estimate. A single point cannot resolve twist. Require additional reliable directions and expose invalid orientation when evidence is insufficient.
- In the review movie show the camera, fresh voxels colored by supporting node, rejected samples, raw and filtered trackers and per-frame time. Link each flag to the trial, frame and movie time. Include quiet standing and successful motion alongside failures.

## Performance and release checks

The [122-trial body run](tracking-recovery.md) reached 75.1% correct points, 61.0% all-five frames, 348 swap flags and 3.15 cm step error RMS. Snapshot and fit took 0.48 ms P95 versus 13.43 ms including decode. Profile the slow frames before optimizing the fit. Reuse scratch buffers and cap alternative fits. Check that speed changes preserve measurements and identities.

Run each change separately on identical inputs, then combine the winners. Compare all 96 CMU windows and the 73 passing mannequin checks separately. Reserve unseen motions for validation. Report per-role P95 error, losses, swaps, all-five accuracy, false support and movement response. Reject apparent gains from dropping difficult samples.

Repeat release timings with diagnostics off, two workers and CPU mask `0,2,4,6`. Compare 480p and 720p. Follow the [30 Hz targets](fbt-720p30.md) of 10 ms preferred and ≤15 ms P95 per trial from decode through fit. Count missed 33.33 ms deadlines. Verify the 20 ms capture-to-publication P95 separately on live hardware.

## Reproduce the original diagnostic

For current builds use the [five-point runner](body-acquisition.md#replay-the-check). The manual check below used release replay `f1fada4e6473` and the saved runs. From the repository root in the activated environment run

```sh
work=$(mktemp -d)
scene=fixed
python -c 'import json,sys; print(json.dumps(dict(json.load(sys.stdin), fit_diagnostics=True)))' \
  < runs/cmu96-next/7m-90/81_06/2/tracking.json > "$work/fit.json"
build/release/replay "runs/voxel-v1/$scene/input" "$work/fit.json" persistent \
  "$work/poses.jsonl" "$work/voxels.jsonl"
cmp "$work/voxels.jsonl" "runs/voxel-v1/$scene/voxels.jsonl"
```

For scoring, use `runs/cmu96-next/7m-90/<source>/2/evaluation.json` in [lower-body role order](../sandbox/sphere_bench.py). Use the comparison sources above and `fixed` for `swivel`. For the turn apply `pivot + swivel(t).apply(reference - pivot)` around the seat center `chair_0`. I checked all 17 transformed body centers on every active frame against the new private geometry. Keep references, labels and future frames out of the engine. These diagnostic replays establish accuracy only.
