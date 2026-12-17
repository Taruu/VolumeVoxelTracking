# V4 volume tracking and the movement test

V4 estimates position from local voxel geometry, appearance and motion. It preserves the identity of each selection independently. It uses no human skeleton, inverse kinematics or bone constraints. The five automatic patches and five named trackers have equal priority. V1 remains the default.

## Start the trackers on the recorded pose

The separate **surface movement test** asks how long a tracker follows a selected point. It reuses all 96 CMU windows and five interactions from the [original benchmark](volume-markers.md), including model warnings. It does not prepend a standing pose or transition.

1. After 12 empty-room frames, use the first recorded action frame (index 12) to emulate a person clicking a surface. Match fresh voxels to visible reference surfaces within the existing 5 cm tolerance. Restrict candidates to the pelvis, the corresponding thigh or shin for each knee, and the corresponding foot for each foot. Pick the closest eligible voxel to each reference location, breaking ties by voxel ID.
2. Give the engine the five IDs and support radii. Keep all five automatic selections. No pose, labels or future reference motion enter replay. In C++, set `MarkerOptions::regionVoxels` with one optional ID per region and zero standing frames. A missing ID disables that selection for the entire recording.
3. Initialize the marker at the exact voxel, skipping the initial centroid adjustment. The evaluator stores that point in the local coordinates of the selected component. As the component moves and rotates, the reference follows the same material point. This matters when a knee bends or the nearest visible hip surface is far from the joint.
4. Exclude placement from scoring for both sets. Start on frame 13 and count each predicted, lost or unbound sample as a miss. Each set has 32,585 scored samples across 101 actions. The full script compares every automatic marker output against the original replay.

This is assisted placement. Its scores measure movement after a known start. Use the standard suites for automatic acquisition or errors against joint centres. A hidden location may have no eligible surface. The closest eligible right knee voxel in `38_03` was 23.9 cm from the joint. Both feet had no visible match there, and the left foot was unavailable in `77_10`. A visible pick can also lack the four compatible voxels required for measurement.

### Movement results

Of 505 requested selections, 502 had visible voxels and 500 had enough support for an initial measurement in all three modes. The hip in `push` and left foot in `60_10` lacked support. Neither received a substitute pick.

| Mode | Patches within 10 cm | Named within 10 cm | Patches within 5 cm | Named within 5 cm | Last 0.5 s patches / named within 10 cm |
| --- | ---: | ---: | ---: | ---: | ---: |
| V1 | 59.24% | 56.15% | 34.94% | 35.68% | 45.98% / 46.81% |
| V2 | 62.22% | 61.51% | 36.65% | 40.08% | 51.12% / 53.97% |
| V4 | 66.36% | 70.36% | 42.19% | 43.48% | 56.29% / 62.85% |

The largest gains on the 96 CMU clips came from the feet. Left and right foot accuracy rose from 79.9% and 70.8% with V2 to 91.3% and 89.5% with V4. The knees stayed near 53% and the hip near 71%. The five automatic markers matched the original replay on every frame for each tracker mode.

Measured P95 drift fell from 43.90 to 24.90 cm for automatic patches and from 42.06 to 32.97 cm for named picks. Incorrect recoveries fell from 226 of 328 to 33 of 44 for patches and from 62 of 105 to 8 of 11 for named picks. The conditional error rate increased for both sets. Lost samples rose from 2.66% to 7.41% and from 2.73% to 4.59%, respectively.

## Changes to tracking

- The marker measures local color density at initialization. A compact patch uses 34 cm of surrounding context to avoid following distant objects of the same color. Broader patches use 60 cm and broader named regions use 90 cm. Small bounded centroid corrections limit sliding.
- V4 compares motion from persistent IDs, centroids and velocity. Each candidate gets 48% of its score from the frozen original template, 32% from recent trusted geometry and 20% from motion continuity. The recovery search considers up to 12 locations.
- When a second location over 7.5 cm away scores within 0.02 of the winner, V4 reduces confidence, freezes appearance and template updates, and refuses to confirm a recovery. Following an interruption, require three compatible observations with consecutive displacements at most 15 cm and displacement change at most 6.5 cm. Never refresh the recent template on confirmation.
- The evaluator logs candidate costs, ID motion, centroid correction, ambiguity and template updates in V4 `samples.csv`. An explicit recovery is wrong if its confirmed position misses the 10 cm criterion. Separate offline episodes begin at the first of three misses and end at the third consecutive hit. Open episodes remain unresolved at phase end. These definitions distinguish reported events from sustained returns.

## Standard comparison

The [unchanged protocol](volume-v2.md) covers 107 original trials, 101 standing starts and 20 stress trials. Three extra clean controls stay outside the totals. Each cell below shows the percentages within 10 cm for automatic patches and named regions, respectively. Solid objects contribute only to the patch set. Each mode used the same reconstructed voxels. V1 and V2 reproduced the prior accuracy results.

| Suite | V1 | V2 | V4 |
| --- | ---: | ---: | ---: |
| Original | 59.50 / 29.62 | 62.28 / 32.19 | 65.90 / 35.87 |
| Standing start, action only | 44.96 / 24.61 | 50.25 / 61.93 | 54.48 / 67.12 |
| Stress | 48.16 / 26.51 | 50.38 / 59.35 | 51.70 / 60.16 |

The calibrated average rose from 56.09% with V2 to 60.80% with V4. The calibrated control with expanded search and confirmation disabled reached 55.26% and 67.23% individually. That control scored slightly higher than full V4. The recovery gate still rejects useful returns.

| Calibrated actions | V2 patches | V4 patches | V2 named | V4 named |
| --- | ---: | ---: | ---: | ---: |
| Within 5 cm | 16.06% | 22.32% | 35.10% | 40.34% |
| Last half-second within 10 cm | 41.69% | 45.76% | 56.40% | 60.34% |
| Measured P95 drift | 39.47 cm | 24.85 cm | 37.20 cm | 31.20 cm |
| Lost | 1.61% | 4.27% | 2.75% | 4.47% |
| Wrong / reported recoveries | 154 / 186 | 39 / 53 | 67 / 101 | 8 / 14 |
| Unresolved / sustained failures | 293 / 583 | 279 / 509 | 225 / 514 | 208 / 442 |

Drift measures the change in the position error vector from the first measurement. It excludes missing observations. Check it alongside lost rates and accuracy. Correct calibrated returns also fell from 32 to 14 for patches and from 34 to 6 for named regions. On the original suite the fraction of reported recoveries that were wrong increased for both sets, even as the counts fell. In stress, all five V4 named recoveries were wrong and final half-second named accuracy dropped from 58.96% to 48.74%.

On the original 96 CMU clips, V4 reached 66.96% for patches and 37.11% for regions. Last half-second patch accuracy rose from 51.88% to 57.38%. Bound patches moving at least 3 m/s improved from 30.2% to 40.6%. The stationary control held 100%. The tumbling prism reached only 13.3%. These recordings were used during development. Validate on new recordings before promoting V4. Rotation remains a separate V3 experiment.

## Processing time

Timed replay used logical CPUs 0, 2, 4 and 6 on an Intel Core i5-12450H. The modes shared decode and reconstruction and rotated measurement order. Other work, including encoding, ran concurrently on separate logical CPUs during parts of the run. The standard run used a frozen executable before the optional first-frame pick interface was added. The movement run used the updated executable. The movement replay provides one timing observation per frame and is excluded from this table.

| V4 suite | Marker P95 | Engine P95 | Total P95 | Worst total | Late frames in worst pass | Mean CPU | Peak shared RSS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 1.15 ms | 8.69 ms | 19.48 ms | 104.25 ms | 64 / 7,158 | 62.1% | 72.8 MiB |
| Standing start | 1.24 ms | 9.29 ms | 20.15 ms | 99.93 ms | 100 / 12,678 | 66.9% | 72.8 MiB |
| Stress | 1.48 ms | 11.01 ms | 24.63 ms | 107.33 ms | 115 / 2,610 | 75.2% | 75.8 MiB |

P95 is the median of three per-pass percentiles. CPU is normalized to one logical core at 30 Hz. Total includes decoding. All three aggregate P95 targets passed, but individual frames exceeded 33.33 ms. In the scored pass, decode P95 rose from 17.33 ms on the clean sliding box to 43.33 ms on the noisy version. The latter missed 56 of 90 deadlines. This is offline replay, with no live camera or VR latency measurement.

## Reproduce both comparisons

Follow the [build instructions](../README.md#build-on-linux) and [dataset requirements](requirements.md). Activate the virtual environment. Pick a fresh directory and a fixed set of available logical CPUs.

```bash
taskset -c 0,2,4,6 bash scripts/volume-v4.sh runs/volume-v4
# Or reuse a scored voxel benchmark
taskset -c 0,2,4,6 bash scripts/volume-v4.sh runs/volume-v4-reuse runs/voxel-v1
```

For just the movement test on existing inputs, use the following commands. Add `--baseline runs/volume-v4/results` to the first command when the corresponding standard matrix is available.

```bash
python -m sandbox.volume_placement --source runs/voxel-v1 --out runs/new-surface
python -m sandbox.volume_placement_video runs/new-surface --jobs 4
python -m sandbox.verify_video runs/new-surface
```

For a single standard run, use `python -m sandbox.volume_bench --suite calibrated --tracker v4 --out runs/v4-single`. The [V2 commands](volume-v2.md) retain their defaults.

Open `surface/review.html` for the movement test and `results/review.html` for the 228 standard trials. Both include chaptered 1080p30 replays and outcome filters. Compare `comparison.csv`, `recovery.csv`, `episodes.csv` and `failures.csv` with the recorded frame numbers. Movement `placements.csv` lists each chosen voxel, distance from the desired location, initial state and support. Standard `timing.csv` covers three passes. `noise_profile.csv` breaks down the first pass on the matched sliding box. All generated data stays under the ignored `runs/` tree.
