# Voxel reconstruction and motion benchmark

**How much of a moving surface can the engine see, and can it keep the same voxel on that surface?** The first run reconstructed points close to most visible surfaces, yet only 21.7% of moving samples retained their ID and passed the displacement check. The difference is especially clear when a player kicks a ball or a rider turns in a chair.

This implements the [voxel tracking plan](voxel-tracking-plan.md). The [agent notes](voxel-issues.md) give exact frames, evidence and suggested follow-up tests. The saved local run is `runs/voxel-v1`. Videos and data are Git-ignored.

## Run it

Use the [Linux environment](../README.md#build-on-linux) and a fresh output directory. The first run downloads and verifies the same pinned motion assets as [CMU-96](cmu96.md). The baseline directory used about 3.2 GiB in addition to the simulator cache.

```sh
source .venv/bin/activate
bash scripts/voxel-bench.sh runs/voxel-first
```

For the recorded i5-12450H CPU allocation, build release and run these three stages separately. On another machine choose a suitable CPU set and keep it fixed across comparisons. The full command above uses the caller's CPU allocation.

```sh
source .venv/bin/activate
export OPENBLAS_NUM_THREADS=1
cmake --build --preset release
ctest --preset release
taskset -c 0,2,4,6 python -m sandbox.voxel_bench --out runs/voxel-next --stage replay
python -m sandbox.voxel_bench --out runs/voxel-next --stage score --jobs 4
python -m sandbox.voxel_bench --out runs/voxel-next --stage video --jobs 3
```

The replay stage renders or retrieves all inputs before timing any trial. It copies the public FFV1 files and calibration to each trial directory and hashes them. It runs one trial at a time with two tracking workers, four parallel decoders, empty selections and no sphere graph. Only camera files, the public rig and tracking settings reach [C++ replay](../apps/replay.cpp). The engine reconstructs the surface with 2.7 cm voxels and associates IDs across frames. Snapshot export runs outside the measured interval.

The score and video stages can be rerun independently. Keep the referenced `runs/cache` entries for rescoring. The movie reads the saved public inputs and the same run's display data. It requires no simulator cache. Use `--jobs` to control offline processes. It does not change the tracking worker count.

For the five interaction trials, the [optional body replay](body-acquisition.md#replay-the-check) checks that adding the calibrated graph leaves every exported voxel unchanged. It reports joint errors and the surfaces supporting each measurement. The extra fixed-chair control isolates the effect of background calibration.

## Watch the demo

`demo.mp4` runs at 30 Hz, 1920 × 1080, for 4 minutes 27.6 seconds. The left panel shows the actual left and right cameras of both pairs. The center draws fresh voxels in camera-derived colors. The top view connects consecutive observations of each ID. Green means a correct step, red means a retained ID missed the step check, and gray means unscored. The dropped count includes previous fresh IDs absent from the current fresh cloud. The moving-hit bar applies an additional test against a stationary prediction. Timing columns show the current frame and trial P95. The bars and flags use offline evaluation. No frames are skipped to simulate a deadline.

| Movie start | Trial | What changes |
| --- | --- | --- |
| 0:05 | Six rigid controls | Stationary and sliding boxes, tumbling prism, orbiting sphere, rotating cylinder and two crossing boxes |
| 0:23 | `swivel` | CMU 13_01 sits down, turns 360° in place and gets up. The seat, back and rider rotate around a fixed pedestal. |
| 0:31.2 | `ride` | The whole chair and rider roll 92 cm sideways and back. |
| 0:39.4 | `fixed` | The same recorded motion on a stationary chair |
| 0:47.6 | `push` | CMU 81_06 pushes a floor box. The two hands set its center and yaw. |
| 0:49.6 | `kick` | CMU 10_03 kicks a 22 cm ball. A low, fast foot swing sets the contact frame and direction. |
| 0:51.6 | CMU catalog | All 96 original two-second windows, including 23 with model warnings |
| 4:03.6 | Results | Reconstruction, motion failures and timing |

The room is 7 m square with stereo pairs 90° apart, four 640 × 480 streams and a 20 cm baseline. The first 12 sets are empty, including nine background calibration sets. Evaluation starts at frame 12. The seated interval is simulation time [3.2, 6.7) s, frames 96–200. Chair motion and prop trajectories are synthetic. The ball rolls with prescribed deceleration and the box follows the hands. Neither represents measured prop dynamics. Chair components and the rider appear together after the empty-room interval. This differs from the original CMU furniture controls, which can include a chair during calibration.

## How to read the scores

The [offline scorer](../sandbox/voxel_metrics.py) samples every fourth pixel along each image axis in the private instance masks. It intersects each labeled ray with its visible box, ellipsoid or cylinder. The same geometry is used for rendering and reference, so this measures performance in the simulator. The reference covers observed surfaces. Hidden interiors and physical solid volume are outside the measurement.

| Field | Definition |
| --- | --- |
| `fresh`, `occupied` | Positive-confidence observations of age zero, and their unique 2.7 cm world-grid cells. Stale voxels are excluded. |
| `iou_pct` | Exact intersection divided by union of occupied and sampled reference cells, pooled over frames. Quantization, sampling density and sparse reconstruction affect this score. |
| `surface_pct` | Fraction of fresh points within 5 cm of a sampled visible surface. Nearest surface assigns the reference component and object. |
| `coverage_pct` | Fraction of visible cells with a fresh point of the same object within 5 cm of the cell's first reference sample. A cell counts once per object across all views. |
| `retention_pct` | Fraction of previous fresh IDs still fresh. `incoming` counts current IDs absent in the previous fresh set, including returns. |
| `motion_pct` | Transform each previous surface-matched observation into its component's local coordinates, then into the next pose. The same ID must be fresh, on the same object and within 3 cm of that expected position. Lost IDs count as misses, including occlusions. |
| `moving_pct` | Restrict to expected displacement above 1 cm per frame. A hit must also have lower error than leaving the previous voxel stationary. |
| `switches` | Retained ID assigned to different entities in successive frames. Body parts belong to one person. Nearest-surface ambiguity at contact can produce apparent switches. |
| `mean_error_cm` | Mean displacement error for retained IDs with a previously matched source. Read alongside retention to account for dropped IDs. |

Empty denominators are blank. Groups pool counts before division. Per-entity rows use matched observations for the named object, with transitions attributed to the source object. An unmatched point has no entity. This benchmark measures one-step correspondence. It cannot certify long-term material identity.

## First run

Release replay `f1fada4e6473` processed 7,158 active camera sets and 5,926,888 fresh observations. No engine update or decode-plus-tracking set exceeded 33.33 ms.

| Group | Trials | Cell IoU | Surface agreement | Coverage | ID retention | Moving hits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All | 107 | 21.7% | 98.1% | 98.5% | 69.8% | 21.7% |
| Rigid shapes | 6 | 36.9% | 98.3% | 99.7% | 87.5% | 41.3% |
| Chair and rider | 3 | 23.0% | 95.7% | 97.2% | 68.2% | 22.5% |
| Body with moving prop | 2 | 16.4% | 99.0% | 95.2% | 57.1% | 13.9% |
| CMU catalog | 96 | 20.7% | 98.8% | 98.8% | 68.8% | 19.9% |
| CMU model pass | 73 | 20.6% | 98.8% | 98.9% | 70.6% | 21.3% |
| CMU model warnings | 23 | 21.2% | 98.7% | 98.5% | 62.9% | 16.3% |

Engine P95 was 6.26 ms, including voxel update at 1.92 ms P95 and association at 1.77 ms P95. These percentiles are measured separately. Decode plus tracking reached 13.69 ms P95 and 31.29 ms maximum. Twelve trials exceeded 15 ms P95 including decoding. File decoding does not measure live camera latency. Timing excludes simulation, snapshot export, scoring and video encoding.

## Inspect the saved data

- `manifest.json` records input hashes, source windows, settings, CPU allocation, binary hash and completion status. `tracking.json` is the configuration passed to replay.
- `cases.csv`, `groups.csv`, `frames.csv` and `entities.csv` report trial, pooled, per-frame and object results. Each trial also has per-frame `entities.csv`, `predictions.jsonl`, `voxels.jsonl` and the four AVIs in `input/`.
- `chapters.csv`, `issues.md` and `problems.csv` connect movie time to zero-based input frames. Each problem type is ranked separately. One frame can appear in several categories.
- The [simulation code](../sandbox/voxel_scenes.py) uses the pinned [CMU catalog](../configs/cmu96.json). The data was obtained from mocap.cs.cmu.edu. The database was created with funding from NSF EIA-0196217. The downloaded terms are stored at `runs/mocap/LICENSE.md`.
