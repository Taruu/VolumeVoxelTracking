# Agent notes for the voxel benchmark

Start from [the benchmark guide](voxel-benchmark.md) and the saved run `runs/voxel-v1`. Reproduce the failed correspondences before tuning the sphere solver. The previous five-point scores cannot distinguish missing stereo evidence from a voxel assigned to the wrong moving object.

## First experiment

**Follow the ball through frames 45–49 of `kick`.** The body-only control is `10_03`. In the prop trial, 55 IDs moved from the ball to the body on frame 46 and another 54 on frame 47. At frame 48 the ball still had 38 matched fresh observations and full coverage at the 5 cm tolerance, but none of its 123 previous observations kept their IDs. The full clip's ball score of 89.8% on all steps hides **0 of 494** correct moving steps.

Inspect [group association and local voxel matching](../core/src/tracking.cpp). The fresh group counts change from 680 and 193 on frame 45 to 680 and 594 at contact, then one group on frame 48 and two on frame 49. Determine how many failures come from group reassignment, component merging, the search gate or surface ambiguity. The ball moves about 19 cm in the first step, while the nominal local gate is 6.75 cm around a group-translated prediction. Log the prediction residual before changing that gate. Compare against `cross`, `slide` and `drum`. Do not send masks, trajectories, named parts or expected motions to the engine.

| Movie time | Trial and frame | Evidence and follow-up |
| --- | --- | --- |
| 0:25.333 | `swivel` 82 | Before the turn, fresh groups change from 1 and 3 to 2 and 3. Coverage is 97.9% but no previous fresh ID survives. Check the transition into the seat. |
| 0:27.300 | `swivel` 141 | During rotation, 50 body/chair switches and 11.5% moving hits with 99.0% coverage. Compare `fixed` and `ride` at the same input frame. |
| 0:31.833 | `ride` 31 | Slowest engine update at 18.76 ms. Repeat with the same affinity and inspect stereo, voxel and association timing separately. |
| 0:40.767 | `fixed` 53 | Slowest decode plus tracking at 31.29 ms. Decoding took 22.10 ms. Isolate file I/O before attributing this to association. |
| 0:47.600 | `push` 12 onward | Full-trial moving hits dropped from 23.0% on `81_06` to 7.4% with the box. Body and box scored 7.3% and 7.5%. Check shared motion and competition for samples. |
| 0:50.733 | `kick` 46 | First contact. Inspect the two previous and three subsequent sets as well as the frame itself. |
| 1:19.267 | `104_10` 62 | 212 reference surface cells remain, but the fresh cloud is empty. At frame 70 there are no sampled reference cells. Inspect individual views and stereo overlap before diagnosing tracking loss. |
| 3:47.600 | `87_05` 12 onward | Cartwheel with 98.7% coverage, 42.8% ID retention and 7.3% moving hits. Check rapid rotations and inversion against the rigid cylinder. |

During seated frames 96–200, the swivel rider scored 19.3% on moving steps and the chair scored 15.8%. They switched identities 2,504 times in total across individual voxel IDs. The corresponding rolling-chair scores were 36.9% and 33.1%, with 1,813 switches. The fixed chair had no moving samples, and its moving score is undefined. These flags are inferred from the nearest rendered surface. Inspect ambiguous contact points before treating them as definite swaps.

## Reproduce from camera files

```sh
source .venv/bin/activate
run=runs/voxel-v1
work=$(mktemp -d)
build/release/replay "$run/kick/input" "$run/tracking.json" persistent \
  "$work/predictions.jsonl" "$work/voxels.jsonl"
cmp "$work/voxels.jsonl" "$run/kick/voxels.jsonl"
```

Compare raw snapshots only with the same engine build. Timing fields vary between replays. Line 47 of each JSONL file is frame 46. A snapshot entry stores ID, group, x, y, z, confidence, age and RGB. Follow the first field across fresh observations. A group can contain multiple moving surfaces. After a code change, run the full benchmark in another directory and compare input hashes, scores and timings.

## Interpreting generated flags

The cutoffs are investigation prompts. They are separate from the 30 Hz deadline.

- `empty_cloud` means visible sampled cells and zero fresh points. `no_visible_surface` means no sampled reference cells. A single visible camera does not establish stereo support.
- `coverage` means below 75% with a nonempty cloud. `off_surface` means less than 90% surface agreement.
- `id_loss` means fewer than 40% of previous fresh IDs remain fresh. `motion` means fewer than 20% moving hits with at least 20 eligible observations. `object_switch` means at least one apparent cross-object transfer.
- `engine_over_10ms` and `replay_over_15ms` mark individual updates. `engine_late` and `replay_late` use the 33.33 ms deadline.

For each experiment report the moving-hit numerator and denominator, exact cell overlap, coverage, ID retention, switches and time. A change that suppresses measurements can hide switches. Check the empty-cloud counts and the 73 passing CMU windows separately.
