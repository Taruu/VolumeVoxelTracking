# V5 independent volume memory

V5 gives each marker its own bounded 3D map and uses synchronized image motion to refine the position estimate. A person, prop or rigid object goes through the same matching code. The marker has no joint names, skeletal constraints or reference trajectory. Rotation output stays disabled. V1 remains the default.

## Reproduce the experiments

Follow the [Linux setup](../README.md#build-on-linux) and [input requirements](requirements.md). Use a fresh output directory and keep the simulator cache for scoring. For the movement comparison on an existing scored voxel run, use these commands.

```bash
source .venv/bin/activate
export OPENBLAS_NUM_THREADS=1
python -m sandbox.volume_placement --candidate stages --source runs/voxel-v1 --out runs/new-v5
python -m sandbox.volume_placement_video runs/new-v5 --jobs 4
python -m sandbox.verify_video runs/new-v5
```

Open `runs/new-v5/review.html`. The movie shows V1, V4 and V5 on identical cameras and selections. **Cells / marker** is mean occupied memory size. **Flow** counts markers receiving support from at least two camera views. **Learning** counts markers that committed a trusted update on that frame. The V5 confidence shown is an average including zeros for predicted and lost markers. V1 and V4 have different confidence definitions.

Use `--candidate v5` for just the three movie modes. To reproduce the [standard 228 trials](volume-v4.md) plus all seven movement variants from scratch, use the wrapper below. Choose a CPU set available on your machine. The optional second argument reuses the original camera run. The default runs three standard timing passes. Set `PASSES=1` for a single pass.

```bash
taskset -c 0,2,4,6 bash scripts/volume-v5.sh runs/volume-v5
# Or reuse the original voxel data
PASSES=1 bash scripts/volume-v5.sh runs/volume-v5-reuse runs/voxel-v1
```

The wrapper produces independent `results/` and `surface/` directories with review pages, chaptered 1080p30 movies and score tables. All generated files stay local. For one tracker and suite, use `python -m sandbox.volume_bench --suite calibrated --tracker v5 --out runs/new-v5-cal`.

## What the tracker remembers

The [native API](../core/include/vvt/volume.hpp) accepts `MarkerOptions{VolumeMode::V5}`. Call `update(time, snapshot, &rig, &frames)` with the same synchronized images as the reconstruction engine. The optional camera arguments enable image matching. Without them the tracker uses 3D observations only. Empty images mark unavailable views. The marker set copies previous grayscale images once for all trackers. Instantiate a new set for a new recording.

The following stages are cumulative. Choose a stage with `MarkerOptions::stage` or the replay names below. Each marker estimates its own motion. Changing one named selection does not reassign any automatic marker.

| Stage | Replay name | Change |
| --- | --- | --- |
| 5.1 | `v5_1` | Keep a frozen 16-feature seed, a working observation and a trusted template. Maintain up to 48 local 3D cells per marker. |
| 5.2 | `v5_2` | Group local correspondences into eight spatial octants. Estimate a robust translation correction from agreeing groups. |
| 5.3 | `v5_3` | Carry up to three distinct position and velocity hypotheses. Require stronger evidence after longer interruptions. |
| 5.4 | `v5_4` | Match textured image patches in both temporal directions. Fit a correction to the 3D motion using consistent projections across views. |
| 5.5 | `v5` | Convert match quality to an estimated probability of a measured 10 cm hit. Motion and learning continue to use the raw evidence. |

- **Protected memory.** Cells store a material ID, local offset, appearance, a normal when available, relative motion, reliability, last observation time and observation count. The map retains temporarily invisible cells and evicts weak or stale ones when full. A risky match freezes trusted learning. Signals include weak seed fit, disagreement between the trusted and original templates, unexpected motion and disagreement among local groups. A trusted update requires three consecutive eligible measurements. Ambiguous, recovered and missing measurements cannot update the trusted template. These gates cannot guarantee identity on a uniform surface.
- **Recovery.** The immutable seed and trusted template score motion proposals. Three compatible observations are required before publishing a recovery. After a gap longer than 250 ms, the winning location also needs a continuing three-observation hypothesis. The engine can still confuse nearby similar surfaces. Read successful returns, unresolved failures and lost samples together.
- **Camera motion.** The [image matcher](../core/src/volume_camera.cpp) samples a 15 × 15 grayscale neighborhood around the previous marker projection. It uses a coarse search, local refinement, a subpixel estimate and a reverse check. At least two usable views must survive the residual test. Weak texture and unavailable views fall back to the voxel prediction. The correction is bounded and has less weight for compact volumes. The SSE2 path uses the same clipped absolute differences as the scalar fallback.
- **Confidence.** The [offline fitter](../sandbox/volume_confidence.py) uses a regularized logistic regression on measured surface samples from odd-numbered CMU subjects. Features include raw score, original fit, local agreement, view support, drift flags, estimated speed, context size and elapsed time. The evaluation split contains even-numbered subjects and the five interactions. The split holds out subjects for confidence fitting only. Development of the tracker used these benchmark recordings. Standing starts, rigid controls and new cameras may need separate calibration. Placement, standing acquisition and unmeasured samples are outside the confidence fit.

## Reading the results

The [first-frame placement protocol](volume-v4.md#start-the-trackers-on-the-recorded-pose) is unchanged. The five automatic patches and five named voxel picks each have 32,585 opportunities after placement. Each reference moves with its originally selected surface. The 101 movement actions reuse recordings from the original suite and have separate denominators.

- `stages.csv` contains all seven movement variants. Its generator checks every V5.4 and V5.5 marker output for equality except displayed confidence.
- `confidence_audit.csv` compares the raw and calibrated readouts on the fit and evaluation splits. Brier score is mean squared probability error. Expected calibration error is the sample-weighted absolute gap between confidence and hit rate across ten equal-width bins. Lower is better for each metric.
- `confidence_fit.csv` lists the refitted coefficients. Rebuild the audit with `python -m sandbox.volume_confidence runs/new-v5`. This never retrains the tracker during replay.
- Per-mode `samples.csv` records cell count, agreement, drift warning, protected updates, hypotheses, camera support and confidence. The `drift` flag is an online warning. The separate `drift_cm` field uses offline reference motion. Report it with lost rates because only measured points have a distance.

## Movement results

The 101 matched recordings use the first visible surface selections, with 500 initial measurements from 502 available named picks. Percentages include all misses. Drift P95 uses measured bound samples only.

| Stage | Patches within 10 cm | Named within 10 cm | Patches within 5 cm | Named within 5 cm | P95 drift patches / named |
| --- | ---: | ---: | ---: | ---: | ---: |
| V4 | 66.36% | 70.36% | 42.19% | 43.48% | 24.90 / 32.97 cm |
| V5.1 | 66.61% | 70.93% | 42.44% | 44.96% | 25.64 / 32.19 cm |
| V5.2 | 66.55% | 70.81% | 41.55% | 46.79% | 24.94 / 31.91 cm |
| V5.3 | 66.59% | 71.53% | 42.22% | 46.87% | 21.59 / 31.27 cm |
| V5.4 | 71.14% | 77.23% | 49.11% | 54.63% | 19.15 / 26.16 cm |
| V5.5 | 71.14% | 77.23% | 49.11% | 54.63% | 19.15 / 26.16 cm |

On the CMU subset, left and right knee accuracy rose from 52.8% and 53.1% to 61.8% and 66.5%. On all 101 actions, template updates outside 10 cm fell from 7,664 of 29,170 to 1,072 of 7,571 for automatic patches and from 7,533 of 30,135 to 643 of 6,671 for named trackers. V5 updates less often by design.

V5 made 16 correct and 25 incorrect patch recoveries versus 11 and 33 for V4. For named trackers V5 made only one correct return and six incorrect returns versus three and eight for V4. Lost patch samples rose from 7.41% to 9.22%. Named losses were 4.59% and 4.64%. A smaller number of recovery attempts can mask poor recovery precision.

The confidence fit used 26,542 measured samples. On the separate evaluation split, expected calibration error fell from 19.67 to 7.11 percentage points for automatic markers and 17.94 to 5.61 for named markers. Brier scores fell from 0.200 to 0.146 and 0.159 to 0.095 respectively. The 15,954 automatic and 17,134 named evaluation samples exclude missing observations. These figures describe confidence in measurements. The accuracy table above keeps every scored sample.

## Sharing positions between trackers

Run `python -m sandbox.volume_neighbors runs/new-v5` after scoring. It evaluates two one-step experiments without changing any official score. Each method reads existing V5 predictions and uses no body labels. Only the evaluator sees reference points and assigns reporting categories.

The [distance analysis](../sandbox/volume_neighbors.py) checks how often a perfect pair would move more than 10 cm away from its starting separation. Changes exceeded this band on 0.27% of same-side knee and foot samples, 3.18% for hip and knee, 54.71% between feet and 36.54% between automatic patches. A universal hard limit would frequently reject real movement.

1. **Shared motion.** For uncertain measurements, blend the estimate equally with the displacement of nearby reliable markers that recently moved together. This corrected 53 named misses but spoiled 37 hits. On automatic patches it corrected and spoiled 31 each.
2. **Soft distance.** Consider any pair initially 8–70 cm apart. Require repeated high-confidence observations consistent with that separation. Discard a link on contradictory trusted motion and decay it while unobserved. When one member is uncertain, use the other member to correct only the distance outside a 4 cm tolerance. Cap the correction at 4 cm. Skip large disagreements and missing measurements.

| Soft distance | Adjusted samples | Within 10 cm before | Within 10 cm after | Rescued | Spoiled |
| --- | ---: | ---: | ---: | ---: | ---: |
| Named | 1,278 | 31.61% | 41.16% | 139 | 17 |
| Automatic | 737 | 51.83% | 55.63% | 43 | 15 |

The gains apply to a small subset. Across all 32,585 opportunities in each set, the net difference amounts to 0.37 percentage points for named picks and 0.09 points for patches. A correction never feeds the next frame in this experiment. Test feedback, unlinked moving objects and identity errors before enabling it in the engine. See `pair_distances.csv` and `neighbor_proposals.csv` for details.

## Standard regression results

The 228-trial replay used V1, V4 and V5 on the same hashed camera inputs. Reconstruction was checked byte for byte against the prior voxel exports. The movement test separately reproduced all five automatic marker trajectories for each of those three modes.

| Suite | Trials | V4 patches / named within 10 cm | V5 patches / named within 10 cm |
| --- | ---: | ---: | ---: |
| Original | 107 | 65.90% / 35.87% | 70.51% / 37.90% |
| Standing start, action only | 101 | 54.48% / 67.12% | 58.58% / 72.19% |
| Stress | 20 | 51.70% / 60.16% | 52.77% / 61.48% |

V5's equal-weight standing-start average was 65.38% versus 60.80% for V4. The 96 original CMU windows alone scored 71.23% and 36.85% with V5 versus 66.96% and 37.11% with V4. Original named P95 drift increased from 55.88 to 59.59 cm across the 101 uncalibrated actions. In stress, final half-second named accuracy fell from 48.74% to 33.48%. The stationary control held 100% and the tumbling prism reached 16.0%.

This development run measured one pass on an i5-12450H using CPUs 1, 3, 5, 7, 8, 9, 10 and 11. Other work including rendering ran concurrently. Treat these figures as timing under load. V5 marker P95 was 3.10, 3.63 and 5.06 ms for the three suites respectively. Total P95 including decoding was 19.66, 36.80 and 62.95 ms. The latter two missed the 25 ms target. The test did not establish a sustained 30 Hz guarantee or a speed comparison with the earlier three-pass V4 measurements. The optimized camera matcher produced identical marker outputs to the scalar implementation in a separate replay of `05_02`.
