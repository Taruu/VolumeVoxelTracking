# Five-tracker mocap benchmark

The `mocap` command measures **hip, left and right knees, and left and right feet** using a five-node solver. Four color images form two rectified stereo pairs per 30 Hz update. Each pair has a 20 cm baseline. The entire camera set shares a 33.33 ms frame interval.

Choose `--resolution 480p` for 640 × 480 or `--resolution 720p` for the original 1280 × 720 default. Both use the same horizontal field of view, so 480p includes more vertical coverage. Use separate directories and compare accuracy and timing side by side. The `--before` check intentionally requires identical inputs.

## Reproduce the comparison

From the repository root with the Python environment active, run the release build and the benchmark. This measurement used logical CPUs 0, 2, 4 and 6 on an Intel Core i5-12450H. Omit the affinity mask on hosts with a different CPU layout.

```sh
cmake --preset release
cmake --build --preset release
OPENBLAS_NUM_THREADS=1 taskset -c 0,2,4,6 python -m sandbox mocap \
  --layouts near-45 corners-90 --workers 0 1 2 --parallel-decode \
  --strict-budget --out runs/mocap-720p30
```

The first run downloads five checksum-verified BVH files plus their terms and renders the four views before timing. Cached runs are offline. Use `--motions kick jogstop` for the two quickest sequences. The command also accepts `side-90` and `opposite-180`. Use a separate output directory for each comparison. The bare command runs the near layout with automatic tracking and serial decoding.

Worker mode 0 starts with one tracking worker and adds a helper after a slow update. Modes 1 and 2 fix the tracking worker count. Each selected mode runs sequentially on identical camera files. The benchmark fails if the modes produce different tracker positions, states, appearance, support or other tracking data. It counts accuracy once per camera layout and recording. The optional `--parallel-decode` flag decodes the four FFV1 files concurrently before handing the synchronized set to the engine. The file readers and tracker run in separate stages.

## Real-speed video and engine comparisons

With the project's Python environment active, use a fresh directory for each build. These commands reproduce the demo on the i5-12450H using the same four logical CPUs as the benchmark above. Omit `taskset -c 0,2,4,6` on other CPU layouts and keep the allocation consistent across runs.

```sh
taskset -c 0,2,4,6 bash scripts/mocap-demo.sh runs/mocap-demo
# After an engine change
taskset -c 0,2,4,6 bash scripts/mocap-demo.sh runs/mocap-next --before runs/mocap-demo
```

The script rebuilds release and runs `sandbox mocap --layouts near-45 corners-90 --workers 2 --parallel-decode --video`. It keeps all ten trials in one 1080p30 `demo.mp4`. The two thumbnails show the left camera in each pair. The engine receives all four views. After a four-second opening, the movie plays 1,380 active sets at the original 30 Hz, followed by accuracy and performance summaries. This is a timed replay of simulated views driven by recorded movement. Playback speed stays fixed even if the engine misses a deadline.

The movie uses metrics from the first selected worker mode. Only after benchmarking does the renderer replay each trial into a temporary voxel file, checking that the tracking outputs match the timed run. The map shows fresh observations, connected estimates and white crosses for reference joints. Amber rings denote predictions. Lost points and their links disappear. To re-encode from a completed demo benchmark with the same binary and cached inputs, run `python -m sandbox.mocap_video runs/mocap-demo`.

| Metric in timing.csv and cases.csv | Work included |
| --- | --- |
| `sphere_p95_ms` | Read the persistent voxel snapshot and fit five points |
| `map_to_trackers_p95_ms` | Cluster stereo samples, update and associate voxels, then fit the points |
| `core_p95_ms` | Process four decoded images through all five tracker outputs |
| `engine_cpu_cores` | Mean process CPU time across engine threads divided by 33.33 ms |
| `core_late` | Active sets taking longer than the 30 Hz interval in the engine |

These intervals overlap. The benchmark sums the map and fit stages per frame before computing percentiles. Engine CPU load uses `engine_cpu_ms` from replay, excluding file decode, simulation, scoring, voxel export and movie rendering. A load of 0.32 means 32% of one logical CPU on average at 30 Hz. The video smooths load over the last 30 active sets within each clip. The existing `cpu_cores` field includes decoding.

`--before` compares completed demo-format runs with the same datasets, tracker settings, worker modes, decoding mode, CPU model and affinity. `deltas.csv` gives new minus previous values per trial and for all frames pooled by worker mode. Times are in milliseconds and changes to percentages are in percentage points. Keep the two manifests for their binary hashes. To compare without rendering, use the same `python -m sandbox mocap` options directly, omitting `--video`.

## Motion data and scoring

The source is [EntVista's cleaned CMU dataset](https://huggingface.co/datasets/EntVista/metrixel-cmu-mocap-clean/tree/6fb1a0e673f023f44684fd53aeb695e492aa36d5/data). The data used in this project was obtained from [mocap.cs.cmu.edu](https://mocap.cs.cmu.edu/). The database was created with funding from NSF EIA-0196217. The downloaded terms are stored in `runs/mocap/LICENSE.md`.

| CMU trial | Action | Source Hz | Start in recording | Active sets per layout |
| --- | --- | ---: | ---: | ---: |
| 05_02 | Dance and pirouette | 120 | 3.55 s | 156 |
| 13_01 | Sit on a high stool and stand up | 120 | 11.00 s | 246 |
| 75_08 | Turning jumps | 60 | 3.50 s | 174 |
| 10_03 | Soccer kick | 120 | 0.90 s | 63 |
| 104_10 | Jog to a stop | 120 | 1.00 s | 51 |

The renderer evaluates the BVH joint hierarchy, aligns the initial pelvis to the room, scales leg length to 86 cm and samples the motion without changing speed. Each clip starts with 0.4 seconds of empty room. Each trial resets the same standing calibration, including the two recordings that begin mid-stride. The estimator receives camera images and calibration only. The scorer compares world-space estimates to the pelvis center, recorded knee joints and rendered foot centers at the same timestamp. It applies no post-hoc time shift or pose alignment.

The 5 and 10 cm scores count predicted and lost samples as misses. Median and P95 distances include only directly supported measurements. The all-five score requires all five points to be measured within 10 cm on the same frame. Longer clips contribute more samples. Step error is the RMS change of the 3D error vector between consecutive supported frames. This includes motion lag and localization noise. The swap check counts left/right pair-frames where interchanging two measured estimates would improve summed error by over 5 cm.

## Results on this device

**Two tracking workers gave the lowest P95 at 8.81 ms.** The one-worker core also met the 20 ms budget on every recording. Concurrent decoding used additional CPU time outside the core. Automatic mode used a second tracking worker for 685 of 1,380 active sets.

Across 1,380 synchronized camera sets, 75.3% of the 6,900 expected measurements landed within 10 cm and 38.8% within 5 cm. All five met the 10 cm threshold together on 64.9% of frames. Direct support covered 88.3%, prediction 3.0% and loss 8.8%. The measured median was 5.49 cm and P95 was 26.62 cm. The left/right check flagged 3 pair-frames.

The near layout uses cameras at 1.35 m and 1.85 m above the floor, separated by 45° around the room center. The corner layout uses two adjacent high corners at 2.22 m with 90° separation. Both layouts use the same calibration and clips. The results below use automatic tracking.

| Layout | Motion | Within 10 cm | All five within 10 cm | Measured P95 error | Core P95 | With decode P95 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| near-45 | dance | 71.3% | 47.4% | 28.8 cm | 8.65 ms | 25.63 ms |
| near-45 | stool | 99.3% | 96.3% | 8.4 cm | 7.98 ms | 24.09 ms |
| near-45 | jumps | 74.7% | 59.8% | 27.6 cm | 8.79 ms | 27.39 ms |
| near-45 | kick | 0.3% | 0.0% | 98.7 cm | 8.03 ms | 22.86 ms |
| near-45 | jogstop | 31.8% | 15.7% | 17.7 cm | 13.97 ms | 30.98 ms |
| corners-90 | dance | 96.5% | 83.3% | 9.5 cm | 10.68 ms | 26.48 ms |
| corners-90 | stool | 97.5% | 91.5% | 8.5 cm | 10.11 ms | 23.24 ms |
| corners-90 | jumps | 76.2% | 63.2% | 24.8 cm | 13.23 ms | 30.38 ms |
| corners-90 | kick | 1.3% | 0.0% | 113.3 cm | 11.21 ms | 26.95 ms |
| corners-90 | jogstop | 26.3% | 15.7% | 42.3 cm | 11.86 ms | 28.87 ms |

The corner layout improved the pooled 10 cm score from 72.7% to 77.9%. The largest gain was on the pirouette. On the jog to a stop, the near layout lost one pair's view of the body for 13 of 51 frames. Both corner pairs retained a view throughout, but the percentage of accurate points still fell.

**The kick failed in both layouts.** All 63 active sets had some body pixels in both stereo pairs. In the first near-layout set, the right foot was already about 61 cm behind the pelvis. The standing initialization placed its estimate in front, with no measured support. Later the fit drifted toward the floor. A static standing seed is a poor match for this running start. These five short windows do not establish precision on other performers or general VR readiness.

All 30 worker and motion combinations passed the 20 ms core P95 check. Every worker mode returned identical tracking data. The times below pool individual frames across all ten conditions. CPU demand includes file decoding and is expressed as average core equivalents at 30 Hz.

| Tracking workers | Core P50 | Core P95 | Core max | Replay P50 | Replay P95 | Replay max | Replay over 33.33 ms | CPU cores |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Auto | 8.26 ms | 12.07 ms | 18.58 ms | 17.64 ms | 28.01 ms | 40.70 ms | 16 (1.2%) | 1.34 |
| One | 10.00 ms | 12.72 ms | 20.18 ms | 19.80 ms | 30.21 ms | 70.45 ms | 26 (1.9%) | 1.32 |
| Two | 7.05 ms | 8.81 ms | 13.11 ms | 17.14 ms | 26.11 ms | 43.83 ms | 8 (0.6%) | 1.38 |

A separate near-layout comparison on the same recordings used automatic tracking. Serial file decode with two available CPU cores took 46.39 ms P95 including tracking. Concurrent decode with four cores available took 26.22 ms. Both produced identical outputs. The CPU allowance also changed, so the difference covers both changes.

## Reading the outputs

- `manifest.json` records the release binary hash, CPU affinity, dataset revision, checksums, trajectory audits and pooled results.
- `cases.csv` contains per-recording and layout results. `timing.csv` pools individual frame times by worker mode. Both strict checks use **each trial's** P95, so a slow motion cannot hide in a pooled result.
- `--strict-processing` checks `total_p95_ms` ≤ 15 ms including file decode. The shares at or below 10 and 15 ms are `processing_goal_pct` and `processing_budget_pct`. See `processing_in_budget` for each trial and `trials_over_processing_budget` for the failure count. The separate `--strict-budget` check still tests core P95 ≤ 20 ms. Either requested check exits with code 2 on failure.
- The manifest records [the timing targets](fbt-720p30.md). Measured `capture_to_output_p95_ms` remains null because replay has no physical exposure or publication timestamps.
- `roles.csv` and `samples.csv` contain per-role summaries and individual errors. The first worker mode has the full `evaluation.json` with reference positions. Each mode saves its own tracking configuration and predictions.
- `queues.csv` models a serial FIFO and a consumer taking the newest complete set whenever it becomes free. Age runs from the nominal sample to simulated completion. `onset_to_output_mean_ms` assumes uniformly timed movement and immediate response on the first processed sample after movement. A gap of duration D contributes D/2 of mean sampling wait plus the age of its delivered set, weighted by D. Skips extend the gap. This model reuses recorded service times without rerunning tracking after skips. All simulated views have zero exposure skew.

Core time covers filtering, stereo, voxel clustering, persistent association and the five-sphere fit. Replay time adds file decode. The timing excludes rendering, telemetry export and scoring. These results measure processing on synthetic views of recorded movement. Physical exposure, USB delivery, driver buffering, motion onset to fitted response and VR output require separate measurement.
