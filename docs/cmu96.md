# Five virtual trackers across the CMU catalog

The [pinned EntVista CMU release](https://huggingface.co/datasets/EntVista/metrixel-cmu-mocap-clean/tree/6fb1a0e673f023f44684fd53aeb695e492aa36d5) contains 96 BVH recordings. This benchmark uses all 96 plus 26 controlled trials. The four simulated cameras feed the same C++ tracker as the [five-motion benchmark](mocap.md). Only the simulator and scorer see joint references.

For the next engine changes, see the [worst-case tracking handoff](tracking-handoff.md) for failing frames, focused replays and regression checks.

## Reproduce the demo

From the repository root, activate the Python environment described in the README. Use a fresh output directory for each engine build.

```sh
source .venv/bin/activate
bash scripts/cmu96.sh runs/cmu96-first
# After changing the engine
bash scripts/cmu96.sh runs/cmu96-next --before runs/cmu96-first
```

The script rebuilds release. The first run downloads roughly 100 MiB of motion data into `runs/mocap` and verifies the [checksums](../configs/cmu96.json). It renders all camera inputs before starting any timing, then runs the trials sequentially with two tracking workers and parallel FFV1 decoding. The movie uses a separate replay that must reproduce the tracking data of every timed set. Each movie chapter runs at the original 30 Hz, including frames that missed a deadline. Use `--resolution 720p` for larger images or `--jobs 2` to reduce concurrent input generation. Neither option changes the number of tracking workers.

For the results below, the timing process was pinned to logical CPUs 0, 2, 4 and 6 on an Intel Core i5-12450H. The following commands separate timing and video generation. Use the same affinity for before and after comparisons. Omit the affinity mask on other CPU layouts.

```sh
cmake --build --preset release
OPENBLAS_NUM_THREADS=1 taskset -c 0,2,4,6 python -m sandbox.cmu_suite --out runs/cmu96-v1
OPENBLAS_NUM_THREADS=1 python -m sandbox.mocap_video runs/cmu96-v1
```

- `demo.mp4` opens with the chair and box tests. The room trials and catalog follow. Use the embedded chapter names or `chapters.csv` to find an individual recording. To resume an interrupted movie, rerun the second Python command with the same binary and cached inputs.
- `catalog.csv` ranks the 96 recordings by accuracy, lowest first. `groups.csv` pools individual sets and tracker samples for the catalog, room layouts and seated intervals. Regenerate those files with `python -m sandbox.cmu_report runs/cmu96-v1`.
- `cases.csv`, `samples.csv` and `timing.csv` contain per-trial, per-point and overall metrics. `manifest.json` includes the release binary hash, camera settings, recording start offsets, trajectory checks and tracking settings. With `--before`, `deltas.csv` gives new minus previous values on matched trials.

## What was measured

Each catalog recording contributes the two-second window with the most total motion of the hands, feet, knees and head in source space. Selection uses only the recording. The pelvis path is centered once per window in the horizontal plane. No camera follows the body. The standing seed resets for each clip, including those beginning mid-stride or upside down. Each trial starts with 0.4 seconds of background calibration, excluded from timing and accuracy.

The catalog uses a 7 × 7 m room and 90° between stereo pairs. The room comparison repeats the same three motions in 4 × 4 m and 7 × 7 m rooms. The rigs sit 1.78 m and 3.20 m from the room center respectively, at heights of 1.55 m and 1.90 m. Each pair has a 20 cm baseline. Changing room size changes camera distance and apparent body size. Each cell below shows the percentage of expected tracker samples measured within 10 cm. Predictions and losses count as misses.

| Room | Separation | Chair ride, entire clip | Chair ride, seated interval | Pirouette | Running kick |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4 m | 45° | 67.6% | 25.1% | 81.0% | 1.3% |
| 4 m | 90° | 66.6% | 32.2% | 95.8% | 2.5% |
| 4 m | 180° | 40.4% | 14.7% | 98.6% | 0.6% |
| 7 m | 45° | 68.1% | 27.8% | 80.1% | 3.5% |
| 7 m | 90° | 69.3% | 31.4% | 96.4% | 2.9% |
| 7 m | 180° | 46.0% | 12.0% | 99.1% | 2.5% |

The seated interval is 3.2 to 6.7 seconds of simulation time, covering 105 sets. During CMU 13_01 the simulator translates the chair and every body part 92 cm sideways and back while the feet are raised. The movement is synthetic. The original recording is a high-stool sit and stand. The fixed-chair test keeps the same chair stationary. Other controls use the same motion with no seat, with and without shelves and boxes, or with an independently moving empty chair or box crossing the camera views. The furniture appears in the color and depth images and can hide body pixels. It has no body labels in the scoring masks.

In the 7 m room at 90°, the seated score was 100% on the fixed chair, 100% with the moving box and 99.4% with the independent chair. On the rolling chair all five points retained measurement support throughout the seated interval, yet only 31.4% were within 10 cm. The left knee was within tolerance on just 8 of 105 sets. This is a priority for testing incorrect associations even when the solver reports support.

## Timing and limitations

Across 10,222 active four-camera sets at 640 × 480, engine time was 4.50 ms median, 7.82 ms P95 and 14.32 ms maximum. Average engine CPU demand at 30 Hz was 0.20 logical cores. Clustering, association and fitting took 4.64 ms P95. Reading the snapshot and fitting five points took 0.43 ms P95. These stages overlap. The timings exclude movie production and scoring. Including file decode, P95 was 13.25 ms and three sets exceeded 33.33 ms. Camera transfer and live output latency were outside the benchmark.

The 96 short windows scored 69.8% within 10 cm. Across all 122 trials, including longer repeats, 71.2% of points and 58.9% of complete five-point sets were within 10 cm. The catalog retains 23 recordings outside the model's flexion or floor tolerances. The `model_check` column flags them. The 73 passing windows scored 76.7%. The mannequin can intersect the floor during inverted moves. Recordings describe a single skeleton, so named props, stairs and other performers in the original actions are absent unless explicitly simulated. These stress tests do not establish precision on real cameras.

The data used in this project was obtained from mocap.cs.cmu.edu. The database was created with funding from NSF EIA-0196217. The downloaded terms are stored at `runs/mocap/LICENSE.md`.
