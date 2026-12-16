# Synthetic feasibility report

This document describes the earlier grayscale baseline at commit `401e895`. For current commands, timing limits and results, use [the color benchmark guide](color-tracking.md).

**Decision for the next iteration** — Continue synthetic development before buying hardware. Persistent voxel groups tracked simple textured objects within the position and total latency budgets. Orientation drift, occlusion recovery and grouping failures still limit use for body tracking. The synthetic measurements do not establish physical camera performance.

## Reproduction

Run `bash scripts/validate.sh` after the setup in the [README](../README.md). The reference run used a Linux x86-64 release build on an Intel Core i5-12450H, one OpenCV worker, four FFV1 grayscale inputs, two 20 cm baselines, a 75° pair angle, 76° horizontal FOV, 3 cm voxels and seed 42 unless varied. All runs used the same C++ core. The harness stores measurements in `runs/validation/summary.csv` with per-job inputs and outputs in the corresponding suite directory.

The validation script selects 179 replays across seven batches. They include 28 smoke tests across all seven methods, 50 motion tests across the two persistent methods, ten resolution and ten object-count tests, and 81 shortened camera, algorithm and robustness experiments. The larger `full` suite remains available for long-duration stress tests, multiple seeds and broader comparisons. This report covers the selected validation run. Timings are machine- and load-dependent observations from single passes.

## Ten targets at 720p30

The persistent method tracked ten translating boxes for 78 target-bearing frames (780 object measurements), with no identity switches or false positives. Rotations were constant in this test, so the orientation error measures spurious rotation. The nominal sequence lasted three seconds including the initial background interval.

| Metric | Measured | Proposed goal |
| --- | ---: | ---: |
| Median absolute position error | 2.12 cm | < 3 cm |
| P95 absolute position error | 4.35 cm | — |
| P95 displacement error | 2.76 cm | < 5 cm |
| Measured coverage | 100% | > 99% |
| P95 relative rotation error | 11.06° | < 10° |
| Valid rotation coverage | 98.72% | — |
| P95 engine time | 12.20 ms | < 10 ms |
| P95 decode plus engine time | 23.44 ms | < 33.33 ms |
| Deadline misses | 0 | — |
| CPU demand at 30 Hz | 0.57 cores | ≤ 1 core |
| Peak process memory | 68.88 MiB | < 256 MiB |

Filtering and matching were the largest engine stages at 5.65 and 4.87 ms P95 respectively. P95 values are calculated independently and cannot be summed. The engine skipped 94.4% of potential left-image tiles and performed about 4,276 sample searches per update.

With twenty objects, coverage dropped to 96.47% with five identity switches, 24 unmatched estimates, 6.08 cm P95 position error and 18.05 ms P95 engine time. Six objects also produced lower coverage than ten (97.86%). The scripted layout and overlap change with count. A single count comparison cannot isolate a scaling law.

## Camera selection

The following three-second 30 FPS runs use one moving textured box and the hybrid method. The method can exploit the foreground centroid when there is a single visible component.

| Resolution per camera | Median position | P95 position | P95 engine | P95 total |
| --- | ---: | ---: | ---: | ---: |
| 320×180 | 1.06 cm | 1.68 cm | 1.86 ms | 6.96 ms |
| 640×360 | 0.70 cm | 1.12 cm | 4.46 ms | 8.51 ms |
| 960×540 | 0.73 cm | 1.12 cm | 8.53 ms | 13.08 ms |
| 1280×720 | 0.74 cm | 1.15 cm | 12.11 ms | 18.63 ms |
| 1920×1080 | 0.69 cm | 1.14 cm | 33.55 ms | 48.69 ms |

Start tuning at **640×360**. Retain **720p30** for the ten-target performance check. Higher resolutions gave little single-object translation benefit for hybrid tracking. Persistent stereo alone improved from 4.10 cm P95 absolute error at 360p to 3.32 cm at 720p.

In the 1.6-second, 15 FPS quick camera sweep, the 640×360 two-pair reference gave 1.00 cm P95 position error. One pair yielded 9.60 cm. A 60° angle reached 1.02 cm, and 90° reached 1.03 cm. Keep the 75° default and test 60–90° across more seeds and occluders before deciding on a mount. The single-object test does not justify choosing an optimal baseline.

## Failure analysis

- Rotation of a textured box during simultaneous translation gave 6.93° P95 error in the 360p hybrid test. Textured spheres and cylinders exceeded 60°. The orientation validity check withheld rotation on a uniform sphere but cannot detect every unreliable fit.
- The crossing test kept both IDs. In the complete-occlusion scenario measured coverage dropped to 28.21%, with one ID switch. Re-entry reached 57.69%. The connected primitives produced only 50% coverage. These are priority regressions for association and recovery.
- At 15 FPS, increasing the object speed from 0.5 to 5 m/s increased P95 position error from 1.00 to 11.87 cm. A uniform box reached 20.15 cm with 18 unmatched estimates. Millimetre-scale camera motion also degraded measurements.
- The short algorithm sweep suggested keeping 100 samples and 3 cm voxels as a starting point. At 25 samples the straight translation clip accumulated 24.23° of spurious rotation at P95. The numbers are insufficient to establish a general optimum.
- In the empty-room microbenchmark, one, two and four OpenCV workers gave 6.13, 5.12 and 5.14 ms P95 respectively. CPU demand rose from 0.16 to 0.23 equivalent cores. Use one worker for comparable replay measurements until moving scenes justify a change.

## Interpretation

The evaluator matches estimates and actual positions one-to-one within 50 cm. Measured, predicted and missing frames are recorded separately. Position errors use measured matches only. Coverage includes occluded and out-of-view time while the target exists. Displacement subtracts the initial measured offset. Rotation uses the estimated acquisition frame as its reference, and the truth orientation at that association is used only for scoring. Ground-truth observability uses a simple texture classification. The first five methods are position controls, so interpret identity and velocity only for persistent and hybrid.

The engine receives borrowed raw buffers and calibration. Rendering is offline. The total update timer includes video decoding, which a future raw-frame adapter would replace. CPU demand is process CPU time per update multiplied by requested update rate. Memory uses the replay executable's Linux VmHWM, excluding the offline generator. Comparison videos, telemetry serialization, evaluation and graphics are outside the timed interval.

The room is an analytic grayscale simulation. Motion blur uses three samples and rolling shutter uses eight horizontal exposure bands. Distortion, timing offsets, calibration perturbations and vibration are controlled approximations. The system currently assumes rectified stereo within each pair. The lab tests sensitivity to imperfect inputs without providing hardware synchronization or live rectification.
