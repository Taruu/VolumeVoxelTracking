# VolumeVoxelTracking

Track independent virtual markers on moving 3D surfaces using a local C++20 CPU engine. Four simulated cameras feed two stereo pairs. The engine reconstructs persistent voxels, and each marker follows nearby geometry and color. The Python lab renders inputs, measures tracking error and creates chaptered test videos.

**Current focus** — preserve the identity of a chosen surface patch through motion and occlusion. The [V9 experiment](docs/volume-v9.md) compares motion from surviving voxel IDs, new arrivals and protected material memory. See the [V9 benchmark logs](benchmarks/v9/README.md). V1 remains the default. The movement test places the hip, knees and feet on visible voxels in the first recorded pose. The articulated body solver remains a separate experiment.

The [V9 code and benchmark review](docs/review-v9/README.md) traces drift and recovery failures, checks the confidence evaluation and timing results, and proposes fixes in priority order. It includes per-trial results for named marker recovery and three-voxel tracking.

[V8 drift recall and endurance](docs/volume-v8.md) · [V7 admission, drift and foot tracking](docs/volume-v7.md) · [V6 material experiments](docs/volume-v6.md) · [Tracking plan](docs/volume-tracking-plan.md) · [Requirements, technology and datasets](docs/requirements.md) · [V5.6 cooperative tracking](docs/volume-v56.md) · [V5 results, private memory and neighbor tests](docs/volume-v5.md) · [V4 comparison and movement test](docs/volume-v4.md) · [Earlier V2/V3 comparison](docs/volume-v2.md)

## Build on Linux

Tested with Debian 12, GCC 12, CMake 3.25, OpenCV 4.6 in C++, FFmpeg 5 and Python 3.11. Install development packages with the system package manager, then create an isolated Python environment.

```sh
sudo apt install build-essential cmake libopencv-dev libavformat-dev libavcodec-dev libavutil-dev ffmpeg libgtest-dev nlohmann-json3-dev python3-venv ca-certificates fonts-lato
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
cmake --preset release -DPython3_EXECUTABLE="$PWD/.venv/bin/python"
cmake --build --preset release
ctest --preset release
```

The library target is `vvt`. Replay uses one OpenCV worker and can split the stereo pairs across two tracking workers. On x86-64, the 7×7 and 9×9 patch matchers use SSE2 with safe edge handling. Configure with `-DVVT_SCALAR=ON` to disable these intrinsics. The CPU experiments run offline once the dependencies and any requested motion recordings are available.

## Generate the test videos

With the Python environment activated, use a fresh output directory. The first run downloads and verifies the [96 CMU recordings](configs/cmu96.json), then renders the four camera views locally. Allow about 15 GiB for generated data and cache. See [dataset provenance and system requirements](docs/requirements.md).

```sh
bash scripts/test-videos.sh runs/test-videos
```

| Output under `runs/test-videos/` | Contents |
| --- | --- |
| `markers/demo.mp4` | 107 trials with four camera feeds, independent patches and regions, errors, CPU use and frame timing |
| `markers/review.html` | Searchable trials, loop controls and slow playback. Keep beside the marker movie and CSVs. |
| `voxels/demo.mp4` | Voxel reconstruction, persistent ID motion and coverage for the same 107 trials |
| `fullbody/demo.mp4` | Separate 17-trial comparison of voxel motion and the earlier 15-node body tracker |

For just the full-body comparison, run `python -m sandbox.fullbody_video --out runs/body-video`. To verify an existing movie and chapter index, run `python -m sandbox.verify_video runs/test-videos/markers`. All videos are 1080p30 replays. The timing overlay measures the camera decode and tracking pass. Generated media stays local and is ignored by Git.

## First run

```sh
python -m sandbox.demo
python -m sandbox run --suite smoke --resume
python -m sandbox run --suite baseline --out runs/v1
python -m sandbox run --suite camera-sweep --list
python -m sandbox run --suite camera-sweep --config configs/quick.json --out runs/quick-camera
python -m sandbox run --suite stress --cases count-10 --modes persistent hybrid --out runs/ten
build/release/benchmark
```

The demo writes `runs/demo/demo.mp4` from two camera feeds and the engine's current observations. The orange path follows the largest measured tracker. It uses no evaluation labels. The standalone benchmark measures the engine on empty 720p frames. Use replay for moving objects and end-to-end timings.

| Suite | Coverage |
| --- | --- |
| smoke | All seven methods, four small scenes, a comparison clip |
| baseline | Empty, still, moving and pillar controls at 360p plus a moving 720p case |
| regression | 25 motion, occlusion, shape and ambiguity cases at 360p |
| camera-sweep | Resolution, FPS, baseline, pair angle, FOV, distance, pair count and exposure skew |
| algorithm-sweep | Voxel size, sample count, tile size, search radius, ICP and refresh |
| robustness | Speed, texture, timing, illumination, noise, distortion, vibration, compression and calibration error |
| human | Four cameras, articulated turns, floor transitions, side roll, occlusion and timing skew |
| stress | 1–20 targets, 1080p60, 60-second stationary and repeated motion sequences |
| interactions | Three camera configurations across three seeds |
| full | All suites across all modes, deduplicated by simulation, tracking settings and method |

Use `--list` to inspect work before running, `--cases` to select exact case names, and `--modes` to restrict algorithms. Quote names containing brackets. The full suite is a long offline experiment. A job checkpoints after scoring. Resume an interrupted batch with the same commands and `--resume`. Changing the binary, sandbox sources or job list requires a fresh `--out` folder. Completed jobs retain settings, predictions and metrics even if their input videos are evicted. The default 8 GiB cache budget is enforced between jobs and excludes reports and the current render. Use one writer per cache, or pass separate `--cache` directories.

## Independent virtual volume trackers

Include [vvt/volume.hpp](core/include/vvt/volume.hpp) and call `VolumeMarkers::update(time, engine.snapshot())` after processing each camera set. Construct a new marker set for each sequence. Automatic patches and user-specified offsets move independently. V1 remains the default. V2 estimates positions and confirms recovery over three observations. V3 provides an experimental rotation estimate whose reliability depends on surface detail.

[V8](docs/volume-v8.md) uses recent evidence to detect drift, limits additions to the trusted material map and checks recovery candidates against prior uncertainty. On compact objects with visible faces it also tracks the selected point in a rotating coordinate frame. The six long rigid trials improved from 23.20% to 90.79% within 10 cm. Results on human motion were mixed. V8 remains opt-in via `VolumeMode::V8` or `--tracker v8`.

```bash
bash scripts/volume-v8.sh runs/volume-v8
```

This compares V1, V7 and V8 on 369 trials and writes three 1080p30 comparison videos and review pages. See the [reproduction guide](docs/volume-v8.md#reproduce-the-comparison) to reuse camera recordings.

[V9](docs/volume-v9.md) adds a separate trusted trajectory and a local material view for each marker. A new voxel can propose motion before it has earned a place in the map. Select `VolumeMode::V9` or `--tracker v9` for one run. The [matched comparison](docs/volume-v9.md#reproduce-the-comparison) uses V1, V8 and V9.

```sh
bash scripts/volume-v9.sh runs/volume-v9
```

[V7](docs/volume-v7.md) checks repeated observations against protected views before admitting new voxels. It estimates drift risk separately for automatic and named regions and uses locally supported surfaces for standing calibration. Choose `VolumeMode::V7` or `--tracker v7` to try it. V1 remains the default.

```bash
bash scripts/volume-v7.sh runs/volume-v7
```

The script compares V1, V6 and V7 on the same 369 trials. It also isolates the effect of standing selection on the 101 calibrated trials. Open `results/review.html`, `surface/review.html` and `results/extra/review.html` inside the run directory to browse the three comparison movies. The [reproduction guide](docs/volume-v7.md#reproduce-the-experiment) covers reusing camera inputs.

[V6](docs/volume-v6.md) adds protected memory, rotation-aware registration, longer recovery confirmation and peer-assisted search. Use `VolumeMode::V6` and pass synchronized views to `update(time, snapshot, &rig, &frames)`. The 369-trial comparison covers 228 standard trials, 101 first-frame placements and 40 additional diagnostics. The calibrated named markers regressed against V5.6, so V6 stays opt-in.

```sh
bash scripts/volume-v6.sh runs/volume-v6
```

Open `results/review.html`, `surface/review.html` and `results/extra/review.html` in the output directory. Each page links to a chaptered comparison and its audit tables. Use the root `gates.csv` for promotion decisions.

[V5.6](docs/volume-v56.md) adds two experimental features. Each tracker checks new voxels against its own material history. Trackers can also exchange trusted positions and learn temporary distance ranges from motion. On 96 first-pose CMU movement tests both sets improved over V5. The three chair interactions exposed regressions at the hip and knees. V1 remains the default.

```bash
bash scripts/volume-v56.sh runs/volume-v56
```

Open `surface/review.html` for the 101 movement clips and `results/review.html` for the 228 standard trials. Both pages compare V1, V5 and V5.6 and link to frame-level corrections. `surface/trajectories.csv` separates the effects of new voxel checks and cooperation for each marker.

For [V5](docs/volume-v5.md) use `VolumeMode::V5` and supply synchronized camera views to `update(time, snapshot, &rig, &frames)`. The first-frame movement test kept 71.14% of automatic patches and 77.23% of named picks within 10 cm. Recovery is still experimental. The optional neighbor test evaluates soft distance limits offline and leaves the independent tracker outputs intact.

```sh
bash scripts/volume-v5.sh runs/volume-v5
```

Open `surface/review.html` inside the chosen folder to compare V1, V4 and V5 from the first recorded pose. The same folder contains `stages.csv` for the individual changes, `confidence_audit.csv` and `neighbor_proposals.csv`. See `results/review.html` for the 228 standard trials. Both movies and all generated data stay outside Git.

Use `VolumeMode::V4` for the position and recovery experiment. On 101 standing starts, V4 kept 54.5% of automatic patches and 67.1% of named regions within 10 cm during the actions. The [V4 protocol](docs/volume-v4.md) also tests motion after picking the nearest visible voxel on each intended body part. This gives the tracker a one-time placement on the actual pose. Both marker sets start scoring on the following frame.

```sh
bash scripts/volume-v4.sh runs/volume-v4
```

Open `surface/review.html` for the 101 movement tests or `results/review.html` for the 228 standard trials. Each folder includes its own chaptered `demo.mp4`. Supply a completed voxel run as the optional second argument to reuse the original camera recordings.

The [matched V2 comparison](docs/volume-v2.md) covers 107 original trials, 101 standing starts and 20 stress tests. With standing calibration, V2 kept 50.3% of patch samples and 61.9% of named regions within 10 cm during the actions. V1 scored 45.0% and 24.6% on the same recordings.

Run the earlier V1/V2/V3 matrix from the activated environment. The optional second argument reuses a completed voxel benchmark.

```sh
bash scripts/volume-v2.sh runs/volume-v2
# Or reuse local inputs
bash scripts/volume-v2.sh runs/volume-v2-reuse runs/voxel-first
```

Open `results/review.html` inside the chosen directory. The 1080p30 comparison shows four camera feeds, three marker overlays, reference errors and measured CPU timings. All generated recordings, CSV files and movies stay under `runs/`.

Run `python -m sandbox.volume_bench --source runs/voxel-first --out runs/volume-first` after the voxel benchmark below. The [volume marker benchmark](docs/volume-markers.md) tracks five free patches plus five independent regions on the moving person. Open `review.html` to loop any CMU window or `demo.mp4` for the continuous four-camera replay with errors, CPU load and per-frame timings.

## Voxel volume and motion benchmark

Run `bash scripts/voxel-bench.sh runs/voxel-first` in the activated environment. The [voxel benchmark](docs/voxel-benchmark.md) replays four camera videos for 107 trials, including rigid objects, all 96 CMU windows, a seated turn in place, a rolling chair, a pushed box and a kicked ball. It scores surface coverage, occupied cells and persistent ID movement before any body fitting. Open `demo.mp4` for the chaptered review or `issues.md` for flagged frames.

## Articulated human-shaped model

Run `python -m sandbox.human_demo` for a 16-second replay showing both stereo pairs and the measured voxel map. The exported video is `runs/human/four-cameras.mp4`. Run `python -m sandbox run --suite human --out runs/dual-stereo --resume` for the eight four-camera tests. See [motion tests and measurement definitions](docs/human.md) for the distinction between reconstructed surfaces and independent tracker identities.

## Reproduce the feasibility run

```sh
source .venv/bin/activate
bash scripts/validate.sh
```

This builds the release targets, runs the checks, measures empty-frame processing with one, two and four OpenCV workers, then executes seven selected batches. The summary step checks that all jobs finished on the same binary and verifies each prediction file hash before writing `runs/validation/summary.csv`. To measure a modified engine use a new directory, for example `bash scripts/validate.sh runs/next`. The script reuses cached video inputs.

## Custom experiments

[Default parameters](configs/default.json) use two parallel stereo pairs, a 20 cm baseline, 75° separation, 76° horizontal FOV, 720p30, seed 42 and 3 cm voxels. [Sweeps](configs/sweeps.json) vary one parameter at a time. [Quick settings](configs/quick.json) shorten the base clip. A named case overrides base settings. An explicit `cases` mapping replaces the chosen suite's cases.

```json
{
  "simulation": {"width": 640, "height": 360, "seconds": 4, "depth": true},
  "tracking": {"samples": 200, "radius": 16},
  "modes": ["persistent", "hybrid"],
  "cases": {
    "rotation": {"scene": "rotate_y", "angle": 60},
    "cross": {"scene": "crossing", "baseline": 0.25},
    "delay": {"offset_ms": [0, 5, 0, 5]}
  }
}
```

Run with `python -m sandbox run --config my.json --out runs/custom --video`. To reproduce one job, pass its `reproduce.json` as the config. Each case can override any flat simulation or tracking key. Shape can be `box`, `sphere` or `cylinder`. Dimensions scale local axes, so use equal dimensions for a sphere. For specific camera placement set `rigs` to one entry per pair with `origin` (pair midpoint), `target`, optional `roll` in degrees and optional `baseline` in metres. Cameras within a pair share orientation. Use `tracking.selections` containing objects such as `{"center":[0,1.1,0],"radius":0.45}` to limit initialization to user-selected regions. Empty selections enable automatic initialization.

## Results and comparison

- `manifest.json` records configurations, CPU, build settings, version information, binary fingerprint and completion status. Each batch produces `results.csv`, `results.json` and `overview.png`.
- Each job stores `predictions.jsonl`, metrics, matched trajectory samples, a trajectory plot when measurements exist, and optional annotated video. Green crosses are truth and orange crosses are estimates.
- `--strict` returns exit code 2 for missed experimental goals. A normal run reports them without treating research results as harness failures. Empty or unsupported metrics stay blank. Use CTest for deterministic correctness checks.
- After rebuilding, run the same suite with `--out runs/v2`. Compare with `python -m sandbox compare --before runs/v1 --after runs/v2 > runs/deltas.csv`. Values are after minus before. Comparison rejects incomplete or incompatible batches.

## Core boundary

Include [vvt/tracker.hpp](core/include/vvt/tracker.hpp). Construct a `TrackingEngine` with calibrated `CameraRig` and `TrackingConfig`, then call `process(FrameSet)` in strictly increasing nominal time order. Supply one or two rectified pairs in left/right order. Each image has a borrowed 8-bit grayscale matrix and exposure time. Optionally supply an aligned 8-bit three-channel BGR matrix for color association. An empty matrix means a dropped frame. The first `background` sets must sample the empty room. Call `reset()` before another sequence. Call `snapshot()` after processing for diagnostic voxel IDs, group IDs, positions, ages and confidence.

World coordinates are right-handed with +Y up, camera axes right/down/forward, units metres and seconds. C++ orientations are rotation matrices relative to acquisition. The replay format uses XYZW quaternions. Read orientation only when `rotationValid` is set. Angular velocity is in radians per second. Predictions coast for a configurable interval, then become lost. A lost hypothesis remains eligible for reassociation for another second.

| Method | Measurements |
| --- | --- |
| rays | Single foreground centroid rays, least-squares intersection |
| full | StereoBM on full frames, foreground-filtered depth |
| crop | StereoBM on disparity-padded foreground bounds |
| cached | Dirty tile bounds, reusable per-tile observations and periodic refresh |
| sparse | Texture-aware block matching, projected sampling pitch and cached observations |
| persistent | Sparse measurements with motion priors, spatial hashing, voxel association and rigid alignment |
| hybrid | Persistent tracking with silhouette estimates for compatible single-group observations |

The first five methods are position controls. Their IDs are per-frame indices and they do not estimate orientation. Persistent and hybrid modes estimate velocity and relative rotation using spatial association, an alpha-beta filter, Kabsch alignment, optional ICP and local reference correction.

The replay executable accepts `build/release/replay INPUT TRACKING.json MODE OUTPUT.jsonl [VOXELS.jsonl]`. Each dataset has a public `input` folder with FFV1 grayscale or BGRA AVI files and `rig.json`. Its sibling `truth` folder contains true camera settings, per-frame and per-exposure object states, instance masks and optional optical depth maps. The Python evaluator is the only consumer of object labels. Rendering, scoring, snapshot export and report writing are outside measured update times.

The [C270 benchmark](docs/c270.md) measures delivery intervals and host decoding for one webcam. The tracker still uses replay. Live calibration, synchronized webcam input and VR output remain open.

## Dual-stereo body benchmark

For a [96-recording benchmark with room and furniture tests](docs/cmu96.md), run `bash scripts/cmu96.sh runs/cmu96-first` in the activated environment. It produces one chaptered video, engine-only timings and accuracy reports. The 122 trials include a rolling chair with a seated rider, independent moving objects, stationary clutter and six camera layouts.

Start with the [30 Hz tracking plan](docs/fbt-720p30.md). Aim for **10–15 ms to decode and track a four-camera set** and **20 ms from capture to virtual tracker output**. The second target needs hardware timestamps. The [five-tracker mocap benchmark](docs/mocap.md) measures the hip, both knees and both feet using four simulated cameras and recorded CMU motion.

For a 640 × 480 timing check, run

```sh
python -m sandbox mocap --resolution 480p --layouts near-45 corners-90 \
  --workers 2 --parallel-decode --strict-processing --out runs/fbt-480p
```

Use `--resolution 720p` and a separate output directory for the original resolution. The processing check exits with code 2 if any trial exceeds 15 ms P95 including FFV1 decoding. Reports are saved even when the check fails.

For one 66-second, 1080p30 demo covering five motions in two camera layouts, activate the Python environment and run the following from the repository root.

```sh
bash scripts/mocap-demo.sh runs/demo-v1
# After changing the engine
bash scripts/mocap-demo.sh runs/demo-v2 --before runs/demo-v1
```

Each run builds release, measures the two-worker engine, then writes `demo.mp4` in the chosen directory. The second run also writes `deltas.csv`. See [timing boundaries and comparison settings](docs/mocap.md#real-speed-video-and-engine-comparisons) for the CPU load and voxel-to-tracker measurements.

To benchmark all worker modes without generating video, run

```sh
python -m sandbox mocap --layouts near-45 corners-90 --workers 0 1 2 \
  --parallel-decode --strict-budget --out runs/mocap-720p30
```

The first run downloads five recordings and renders the inputs. The command checks each trial against a 20 ms core P95 budget and verifies that all worker modes return identical tracking results.

After building, run `bash scripts/performance.sh` to fetch the pinned CMU recordings and benchmark grayscale versus color at 18 and 30 fps. This produces the four-camera video in `runs/paired-30/color.mp4`, recorded movement scores, covered and uncovered bed trials, and five-, eight- and eleven-role measurements. See [the benchmark guide](docs/color-tracking.md) for reproduction and limitations.

The older core-only checks remain available for regressions. The general and paired benchmarks use `--strict-core` for the outer P95 limit of 60 ms and maximum of 80 ms. See [the threading and latency tasks](docs/optimization.md).
