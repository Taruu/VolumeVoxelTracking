# Color, recorded motion and tracker performance

## First run

Build the release targets and activate the virtual environment as described in the README. Run these commands from the repository root.

```sh
bash scripts/performance.sh
```

This downloads the three public BVH clips and the accompanying license into the ignored `runs/mocap` directory. The loader pins a dataset revision and checks SHA-256 before use. After the first download the workflow works offline. It prepares inputs before timing, uses one replay worker by default and runs both 30 and 18 fps. Use `--refresh` to remeasure instead of reusing completed replays. The focused run is a separate five-node solver, not a rescore of the full graph.

For the other performance suites and an independent replay of any failed trial, use a fresh output directory.

```sh
bash scripts/validate.sh runs/perf-v2
python -m sandbox run --suite human --out runs/perf-v2/human --resume
python -m sandbox.budget --out runs/perf-v2 --recheck
```

Use a new path when comparing revisions. The standalone `sandbox run` and `sandbox.paired` commands accept `--strict-core` to exit with status 2 when either outer timing limit fails. The general `--strict` check also evaluates accuracy, availability and frame deadlines. The performance script runs all comparisons by default so timing failures remain visible in the reports.

## What is timed

Core time starts when the four decoded grayscale images and optional aligned color images are available. It includes foreground filtering, stereo for both pairs, voxel clustering, persistent association and, when enabled, the sphere update. Decode, JSON export, truth scoring, video drawing and display are excluded. The separate replay deadline includes decode. At 30 fps it is 33.33 ms. The frame budget and the motion-to-output threshold crossing test are different measurements.

| Core measurement | Interpretation |
| --- | --- |
| At most 15 ms | Target for real-time full-body tracking |
| Over 15 through 20 ms | Within the P95 processing budget |
| Over 20 and under 50 ms | Needs optimization |
| 50 ms or more | Poor for real-time full-body tracking |
| P95 over 60 ms or any frame over 80 ms | Trial fails the outer limits |

The tables report the frame percentages at target and in the poor range. P95 also has a band. The 60 and 80 ms boundaries are inclusive for a pass. CPU demand uses process CPU time per frame times the input rate and is a percentage of one logical CPU. The observed timings are specific to this machine and system load.

## Inputs and anatomy

The motion data came from the [CMU Graphics Lab Motion Capture Database](https://mocap.cs.cmu.edu/), created with funding from NSF EIA-0196217. The [EntVista Studio BVH release on Hugging Face](https://huggingface.co/datasets/EntVista/metrixel-cmu-mocap-clean) supplies cleaned motion including foot sliding corrections. See its [usage terms](https://huggingface.co/datasets/EntVista/metrixel-cmu-mocap-clean/blob/main/LICENSE.md). The repository keeps only links and checksums. The clips drive a synthetic articulated mannequin, with virtual cameras, surfaces, colors and room geometry.

| Clip | Source rate | Starting time in recording | Movement |
| --- | ---: | ---: | --- |
| 05_02 | 120 Hz | 3.55 s | Expressive arms and pirouette |
| 13_01 | 120 Hz | 11.00 s | Sit on a high stool and rise |
| 75_08 | 60 Hz | 3.50 s | Turning jumps |

The simulator evaluates the BVH hierarchy in channel order, transforms coordinates into the lab frame, scales leg length to 86 cm and interpolates world joint positions at each exposure. Knees and elbows are scored against the recorded joints. Feet, hands, head, hip and chest use the corresponding rendered part centers. The C++ replay receives only camera data and the calibration graph. It has no access to skeleton labels, masks or BVH files.

The [CDC range-of-motion study](https://archive.cdc.gov/www_cdc_gov/ncbddd/jointrom/index.html) informed the checks. The scripted limits of 140° knee flexion and 150° elbow flexion are engineering tolerances. The old floor script peaked at 172° knee flexion. The revised descent peaks at 124°. Walking solves each two-link leg from a pelvis and alternating foot targets. The jump uses a gravity-based flight arc. The audit samples at 60 Hz, checks the bend direction of scripted hinges, joint connections, floor clearance and angle ranges, and logs peak segment speed. All 11 trajectories passed. Recorded clips use unsigned flexion and allow up to 2 cm of surface overlap with the ground. The largest observed overlap was about 12 mm from the foot ellipsoid. These are geometric checks. The mannequin has no muscle dynamics, force balance, full collision solver or compliant mattress.

For future tests prioritize more participants, calibrated ground contact and varied starting poses from [AddBiomechanics](https://www.addbiomechanics.org/download_data.html) and the [Georgia Tech motion dataset](https://www.epic.gatech.edu/a-human-lower-limb-biomechanics-and-wearable-sensors-dataset-during-cyclic-and-non-cyclic-activities/). [BlanketSet](https://arxiv.org/abs/2210.03600) and [SLP](https://arxiv.org/abs/2008.08735) motivate separate covered and uncovered conditions. This experiment uses the same scripted supine heel slides and arm flexion twice. In one run a textured, opaque padded surface slides over the body and rises above the bent knees. It approximates the cover and does not model cloth mechanics. The cover has its own appearance and occludes target pixels. Its own pixels are excluded from truth visibility counts.

## Appearance and tracker selection

The public C++ frame keeps the grayscale image for stereo. Supply an aligned BGR image in `Frame::bgr` to enable color. Leave it empty for monochrome. The replay decoder supports grayscale and BGRA FFV1 files. Set `simulation.rgb` to render colored inputs and `tracking.use_color` to control the replay path. Both comparison modes read the same color files and compute identical luminance. The baseline ignores chroma. Its decode cost includes reading a color recording.

Each stereo match averages valid foreground pixels over a 3 × 3 patch in both eyes and quantizes each RGB component into 16 levels. Matching compares channel differences to reduce sensitivity to common brightness changes. Color adds a bounded matching cost to group association, voxel correspondence and sphere fitting. Each sphere updates its appearance from nearby compatible samples. A strongly conflicting color cannot provide direct support. Colors are learned from observations, with no supplied per-part color labels. Dark, similar or unstable colors can still confuse the tracker.

Replay records include nullable `rgb` fields on trackers and sphere estimates. The eighth voxel-record element is RGB or null. Color on a lost node is its last appearance. Check its state before using its position. The stick figure uses sample colors. Green and red markers in the voxel view indicate errors up to and over 10 cm respectively. White crosses show the evaluation targets.

The full graph has eight standard roles plus head and both hands, with four connecting shoulder and hip anchors. The same pass is scored on the original eight and the extended eleven roles. There is only one timing sample per frame. The five-point comparison actually solves just the hip, both knees and both feet, using the adjacent high corners. Its baseline gets pulled toward the upper body. The focused version uses a calibrated half-space anchored on the predicted hip and a smaller point association radius. The direction is fixed at calibration. Deep bends and large changes of orientation can still invalidate this assumption. For clips beginning on the bed, both versions use the same supine calibration.

## Measurements from the i5-12450H

The primary runs used two concurrent replay jobs, each with a single OpenCV worker. Some input preparation and validation overlapped with replay. The 30 fps color and monochrome runs used the color checkpoint. The focused follow-up and 18 fps tests used the later binary with the optional partial-graph filter. The other modes leave that filter off. The output files retain binary fingerprints. Failed timings were repeated serially and the initial results retained.

| Rate and profile | Core mean | P95 | Worst | At or below 15 ms | Accurate roles on recorded motions |
| --- | ---: | ---: | ---: | ---: | ---: |
| 30 fps, grayscale | 14.35 ms | 27.57 ms | 82.10 ms | 58.8% | 58.3% |
| 30 fps, color | 15.79 ms | 26.28 ms | 74.16 ms | 45.9% | 66.1% |
| 30 fps, focused five | 12.23 ms | 19.10 ms | 89.56 ms | 77.3% | 89.7% |
| 18 fps, grayscale | 14.05 ms | 26.62 ms | 89.63 ms | 60.4% | 49.2% |
| 18 fps, color | 15.94 ms | 29.30 ms | 87.37 ms | 50.1% | 55.8% |
| 18 fps, focused five | 10.36 ms | 16.41 ms | 31.74 ms | 93.7% | 79.0% |

Accuracy is the share of named tracker samples measured within 10 cm, including predictions and losses as misses. The five-point column uses fewer joints and one layout. Compare each configuration with its own baseline. At 30 fps the unrestricted five-node fit reached only 1.9% on recorded movement. Color improved the recorded eleven-role score by 7.7 percentage points. The head reached 83.9%, the left hand 33.1% and the right hand 30.6%. Three short recordings cannot establish general accuracy.

In the 1.7–4.9 s covered interval the 30 fps eleven-role color score fell from 91.8% uncovered to 0%. The system still reported direct support for 55.2% of those covered tracker samples, compared with 97.2% for grayscale. The tracker can latch onto fabric instead of the body. Under-cover positions are unreliable.

The 30 fps full-body color run met the outer limits in all four layouts and all eleven motions, yet 1,189 of 7,884 replay frames took longer than 33.33 ms including decode. On high steps and jumps, median simulated movement response for the foot sphere was 61 ms with immediate image availability and 87 ms with replay decoding and a serial queue. Hardware exposure, USB and VR display latency remain unmeasured.

## Files

- `runs/paired-30/color.mp4` shows all four cameras, the sampled voxel colors, the fitted skeleton and the accuracy and speed comparisons.
- `runs/paired-30/summary.csv` and `runs/paired-18/summary.csv` pool timings by profile. `stages.csv` contains each distinct replay with per-stage costs.
- `performance.csv` includes alternate scoring sets, `recorded_roles.csv` separates head and hand accuracy, and `color/motion.csv` contains individual response times. `runs/focused-30` and `runs/focused-18` hold the five-point follow-up replays.
- `runs/kinematics.csv` contains the trajectory audit. `runs/perf-v2/timing.csv` lists distinct runs and `isolated.csv` lists serial retests of failures.

See [tracking optimization tasks](optimization.md) for the next experiments.
