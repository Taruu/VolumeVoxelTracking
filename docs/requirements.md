# Project requirements, technology and test data

## Tracking contract

The project tracks motion in a reconstructed 3D volume on a local CPU. The matched benchmark gives equal weight to five independent material patches and five regions near the hip, knees and feet. The [development plan](volume-tracking-plan.md) covers local six-degree-of-freedom tracking and recovery.

- Supply calibrated, rectified stereo images and strictly increasing timestamps. The benchmark uses two synchronized pairs and starts with an empty room. Coordinates are in metres with +Y up, time in seconds.
- The C++ engine receives camera pixels, calibration and tracking settings. Only the simulator and offline benchmark can use object labels, reference geometry and CMU joints. In the [movement test](volume-v4.md), the benchmark emulates a user selecting five visible voxels in the first pose. Replay receives only IDs and support radii for those selections. Each marker reports its own state and supporting voxel IDs. V1, V2, V4 and V5 publish positions only. V5 can also use synchronized grayscale views during marker updates. V3 validity is an experimental geometric test. Symmetric or untextured volumes can still produce spurious rotation estimates.
- Keep the measured replay separate from ground-truth scoring and video encoding. Report marker, engine, decode and total wall time, process CPU use, peak memory and missed 30 Hz deadlines. Hardware capture, synchronization and VR delivery are future integration work.
- Score the same fixed windows even when tracking fails. Keep predicted, lost and unbound markers in the denominator. Preserve the original material reference through occlusions. See [scoring details](volume-markers.md).

## V6 through V9 comparison requirements

The [V6 experiments](volume-v6.md) use the existing toolchain. Pass the original grayscale camera frames to enable image correspondence. Missing views must be empty and available views must share the rig dimensions and timestamp. V6 uses the original image, half resolution and quarter resolution. Orientation is meaningful only on frames with a valid rotation flag.

The 40 extra trials use deterministic synthetic primitives, textures, motion and camera faults. They require no new motion downloads. The 101 movement tests reuse the original camera inputs. Keep the 228 standard, 101 movement and 40 diagnostic trials separate when reporting accuracy. Use the same binary and logical CPUs across all three timed passes and defer video rendering until the measurements finish. Leave additional space for lossless camera streams, per-marker CSVs and three sets of 1080p video segments.

[V7](volume-v7.md) uses the same cameras, simulator, recordings and dependencies. Runtime drift estimates use fixed coefficients in C++. Reproducing the fit requires the V6 movement and standing `samples.csv` files and the existing Python environment with SciPy. Fit only on odd-numbered CMU subjects. Report even-numbered subjects separately. Keep simulator material labels and positional errors in offline evaluation. Use the measured executable for the four-way calibration replay so its two reference variants can be checked against the main run.

[V8](volume-v8.md) uses the same native libraries, camera inputs and scoring rules. Reproducing the temporal risk fit uses the V7 movement and calibrated sample tables and the existing Python environment. Inference uses the coefficients compiled into the C++ engine. Use consistent component IDs within each fresh cloud. The optional rotating frame checks for a dominant component, stable extents and multiple observed faces. Report the six CMU stress windows separately from the six synthetic endurance recordings.

[V9](volume-v9.md) uses the V8 input streams, dependencies and CPU settings. Keep voxel IDs unique within a frame. V9 retains the previous fresh ID set once per stream, a protected view of up to 48 features per marker, and a timestamped position and velocity. Arrival matching considers at most 48 old offsets and 48 fresh arrivals per marker. All live motion estimates use present and past samples only. The optional [interpolation pilot](volume-flow.md) requires a later frame and runs offline.

## Build and runtime

Use the [Linux installation commands](../README.md#build-on-linux) from the repository root. The following versions describe the tested setup. The Python package ranges are in [requirements.txt](../requirements.txt). Native libraries are installed separately.

| Component | Tested software | Purpose |
| --- | --- | --- |
| Host and build | Debian 12 x86-64, GCC 12, C++20, CMake 3.25, Make, Threads | Build the CPU library, replay executable and tests |
| Native vision | OpenCV 4.6 core, imgproc and calib3d | Stereo reconstruction, spatial association and rigid alignment |
| Replay | FFmpeg 5 libavformat, libavcodec and libavutil, nlohmann/json | Decode synchronized FFV1 AVI files and read calibration and settings |
| Python lab | Python 3.11, NumPy 1.24.2, SciPy 1.10.1, opencv-python-headless 4.11.0.86 | Simulate cameras, evaluate reference motion, score geometry and draw overlays |
| Reports and movies | Pillow 9.4.0, Matplotlib 3.6.3, FFmpeg with libx264, ffprobe | Text, plots, H.264 MP4 encoding, chapter and timestamp checks |
| Tests | GoogleTest, CTest, Python unittest | Native engine checks and offline harness tests |
| Review | Local browser with H.264 playback | Search trials, loop short windows and inspect slow motion |

The Python video renderer uses Lato when installed and falls back to Matplotlib's DejaVu Sans. On x86-64 the patch matcher supports SSE2. Use `-DVVT_SCALAR=ON` for a scalar build. The replay benchmark requires no GPU, physical camera or trained model.

The measured system used an Intel Core i5-12450H with logical CPUs 0, 2, 4 and 6 available to timed replay. It used two tracking workers and parallel decoding of the four cameras. Choose a suitable affinity on other machines and keep it consistent across comparisons. CPU percentages describe process time at 30 Hz relative to one logical core. They can exceed 100%.

Allow roughly 15 GiB for the original benchmark and cache. Reserve 30 GiB for a fresh [V2 matrix](volume-v2.md) including the additional lossless streams, repeated measurements, scoring and video segments. The complete script uses Linux CPU affinity, file locking, Bash and the existing dependencies above. On the development machine the motion files used 101 MiB, the voxel run 3.2 GiB and the marker run about 406 MiB. Cache size varies with the other experiments. For V4, allow another 5 GiB for the movement replay, comparison segments and associated tables. Both experiments reuse the same 96 recordings and five simulated interactions. There are no additional software or model dependencies.

The [V5 run](volume-v5.md) adds four intermediate movement variants. Reserve about 40 GiB for a fresh run including camera inputs and segments, depending on cache contents. The image matcher uses the existing OpenCV core types, a scalar implementation and optional SSE2. SciPy fits confidence offline. No new library or dataset is required. Four retained 640 × 480 grayscale images use about 1.17 MiB per V5 marker set. The stored 3D map has a limit of 48 cells per tracker in addition to the templates and current support.

[V5.6](volume-v56.md) uses the same four synchronized cameras at 640 × 480 and 30 Hz, CMU windows, simulated interactions and stress inputs. Each marker keeps up to 96 observations from the preceding local neighborhood for voxel confirmation. Cooperation uses one distance record per unordered marker pair, or 45 records with ten markers. Its cost grows quadratically with marker count. The movement run adds a fourth variant with cooperation disabled. No additional downloads or dependencies are required.

## Test data and provenance

The [CMU Graphics Lab Motion Capture Database](https://mocap.cs.cmu.edu/) supplies recorded motion. The lab uses the [pinned EntVista BVH conversion](https://huggingface.co/datasets/EntVista/metrixel-cmu-mocap-clean/tree/6fb1a0e673f023f44684fd53aeb695e492aa36d5). The [fetcher](../sandbox/mocap.py) checks SHA-256 digests for the license and recordings. [configs/cmu96.json](../configs/cmu96.json) pins the 96 filenames and checksums. The first run needs HTTPS access to the dataset. Subsequent runs reuse verified files in `runs/mocap/`. Read `runs/mocap/LICENSE.md` for the dataset terms. The repository license covers the project code.

The data used in this project was obtained from mocap.cs.cmu.edu. The database was created with funding from NSF EIA-0196217.

| Primary suite | Trials | Input and evaluation |
| --- | ---: | --- |
| Rigid controls | 6 | Stationary and sliding boxes, tumbling prism, orbiting sphere, rotating cylinder and crossing boxes |
| Interactions | 5 | Stationary, rolling and swiveling chairs, a box push and a ball kick. Prop and chair trajectories are simulated. |
| CMU-96 | 96 | One two-second window per recording, selected by maximum joint travel before tracking. Includes 73 model passes and 23 model warnings. |

The original benchmark totals 107 trials and 7,158 active frame sets. The camera images are rendered locally from the motion, geometry and materials. The fixed layout uses a 7 m square room, 90° between pairs, 20 cm stereo baselines, four 640 × 480 streams at 30 Hz and 2.7 cm voxels. Frame 12 follows 12 empty-room sets. The older [122-trial CMU suite](cmu96.md) also varies room size and camera angle. Its results use a separate graph-based tracking protocol.

## Generated files

Run [the test video script](../scripts/test-videos.sh) with the activated Python environment. It builds release, runs tests, creates a fresh voxel baseline, scores both marker sets, generates three movies and verifies each one. The independent [full-body comparison](../sandbox/fullbody_video.py) uses six rigid controls and eleven motion sequences with a 15-node graph. Its 17 chapters are separate from the primary accuracy scores.

Keep the simulator cache in `runs/cache/` for rescoring. Camera inputs, predictions, score tables, video segments, review pages and finished movies stay under `runs/` by default. Give each new run a fresh directory. Version control keeps generator source, settings, checksum lists, tests and documentation. Generated videos and downloaded motion recordings are ignored.


## Matched volume tests

Keep the original 107 inputs intact. The calibrated suite prepends a one-second stand and a one-second simulated transition after background acquisition for each of the 101 human trials. The 20 stress trials add six longer windows, complete occlusion, lookalikes, rotation, unavailable views and degraded images. Three supplemental clean renders are excluded from the scored total. See [the full protocol](volume-v2.md) for recording IDs and scoring.

Run three timing passes with unchanged processor affinity. Compare median P95 to 6 ms for markers, 15 ms for the full engine and 25 ms including decoding. Count every frame over 33.33 ms. The ranking averages both marker sets on calibrated actions. To qualify, a candidate must improve both calibrated scores and keep each original CMU score within two percentage points of V1 or higher.
