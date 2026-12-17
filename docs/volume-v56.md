# V5.6 cooperative volume tracking

V5.6 tests whether temporary relationships between surface patches can reduce drift. Each marker keeps its own map, motion estimate and identity. The same code handles arbitrary patches, first-frame voxel picks, calibrated regions and rigid objects. The engine receives no anatomical names, reference positions, joint lengths or future motion. V1 remains the default.

## Run the comparison

Follow the [Linux setup](../README.md#build-on-linux) and [input requirements](requirements.md). Choose an unused directory for outputs.

```bash
source .venv/bin/activate
PASSES=1 bash scripts/volume-v56.sh runs/new-v56 runs/voxel-v1
```

Omit the last argument to build the camera inputs from scratch. The wrapper defaults to three standard timing passes if `PASSES` is unset. It builds and tests the project, verifies matching inputs, scores all four groups, and renders and verifies two chaptered 1080p30 movies. All generated artifacts live under the ignored run directory.

For just movement on existing recordings, use a fresh output directory.

```bash
export OPENBLAS_NUM_THREADS=1
python -m sandbox.volume_placement --candidate v5_6 --source runs/voxel-v1 --out runs/new-movement
python -m sandbox.volume_placement_video runs/new-movement --jobs 4
python -m sandbox.verify_video runs/new-movement
```

The standard matrix accepts `--candidate v5_6`. Single runs of `sandbox.volume_bench` accept `--tracker v5_6` or `--tracker v5_local`. In C++, set `MarkerOptions.mode` to `VolumeMode::V5` and `stage` to 6. Set `cooperation=false` to keep the new voxel checks alone. V5 still defaults to stage 5.

## What changes inside a tracker

- **Current support.** After seeding, a fresh candidate within the usual selection must agree with local material in the stored map or working template. The extra check uses an 8.5 cm neighborhood and a color difference below 0.32. A compatible new ID can immediately support a measurement.
- **Trusted updates.** Compare local offsets and appearance against up to 96 observations from the preceding neighborhood. The same ID can move up to 5.5 cm locally. A replacement must match within 3.5 cm. Trusted updates require three reliable measurements and at least four confirmed core samples. Only confirmed observations may refresh the recent template, color or map after initialization. The original template stays fixed. Dense neighborhoods can exceed the observation limit.
- **Learning relationships.** After independent updates, inspect each unordered pair, including pairs across marker sets. Skip standing acquisition. Repeated independent measurements with confidence at least 0.80 can establish a distance between 8 and 70 cm. Maintain a running mean and mean absolute deviation with capped weight. Require strength at least three and deviation below 2.5 cm. Inconsistent trusted distances restart learning. Missing evidence decays strength, and gaps over half a second reset the relationship.
- **Using neighbors.** A stable pair tolerates 3.5 cm plus the learned deviation. A trusted sender can propose a shift for a weak measured marker below 0.65 confidence. Large disagreements of 22 cm or more are ignored. Average proposals from the same frame and cap the displacement at 4 cm. Require at least four compatible fresh voxels, at least three correspondences to each template and acceptable original and recent match scores. Lost, predicted, ambiguous, newly recovered and template-updating markers cannot receive a correction.
- **After correction.** Keep independent velocity, confidence and templates. Rebase support, offsets and position history for the next update. Prevent the corrected tracker from teaching distances or sending proposals for 100 ms. A change can affect later motion and matching even when it shifts the current position by less than a centimeter.

## Movement results

The five named picks target the nearest visible material at the hip, knees and feet in the first recorded frame. No standing sequence is inserted. Of 505 intended picks, 502 had visible support. The five automatic patches are seeded independently. Placement earns no credit. Each set has 32,585 scored samples, including misses for unavailable picks, predictions and losses.

| Variant | Patches ≤5 cm | Patches ≤10 cm | Named ≤5 cm | Named ≤10 cm | Wrong / reported recoveries, patches | Wrong / reported, named |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| V1 | 34.94% | 59.24% | 35.68% | 56.15% | — | — |
| V5 | 49.11% | 71.14% | 54.63% | 77.23% | 25 / 41 | 6 / 7 |
| V5.6 voxel checks alone | 48.96% | 71.49% | 54.39% | 76.01% | 31 / 53 | 3 / 4 |
| V5.6 with sharing | 49.34% | 72.04% | 54.61% | 76.39% | 31 / 50 | 6 / 7 |

Holding the voxel checks fixed, sharing gained 178 patch hits and 122 named hits across full trajectories. Relative to V5, the complete change gained 293 patch hits and lost 275 named hits. The equal-weight score rose by just 0.03 percentage points. The final half-second improved from 59.55% to 60.11% for patches and 67.56% to 68.50% for named picks.

| Movement subset | V5 patches | V5.6 patches | V5 named | V5.6 named |
| --- | ---: | ---: | ---: | ---: |
| 96 CMU clips | 71.23% | 72.12% | 77.46% | 78.29% |
| Three chairs | 69.66% | 71.43% | 77.82% | 63.84% |
| Push and kick | 76.10% | 72.03% | 62.37% | 63.39% |

The three chair trials each last 245 scored frames per marker. Both feet stayed within 10 cm throughout. The largest regressions were the hip in `ride` and `fixed`. In `ride`, V5 scored 211 hip hits, voxel checks alone scored 168 and sharing scored 90. The hip received one correction of 0.56 cm at frame 54. The immediate error moved from 12.36 to 12.42 cm. This illustrates why a one-frame audit can miss a large subsequent trajectory change.

## Standard results

Each cell gives the percentage of automatic patches and named regions measured within 10 cm, in that order. The original, calibrated and stress suites have separate denominators. Three additional matched stress controls are excluded from the 228 trials.

| Suite | Trials | V1 | V5 | V5.6 |
| --- | ---: | ---: | ---: | ---: |
| Original | 107 | 59.50 / 29.62 | 70.51 / 37.90 | 71.04 / 37.88 |
| Standing calibration, action only | 101 | 44.96 / 24.61 | 58.58 / 72.19 | 58.80 / 72.24 |
| Stress | 20 | 48.16 / 26.51 | 52.77 / 61.48 | 51.31 / 61.44 |

V5.6 accepted 100 of 101 standing starts and scored 65.52% with equal weight on calibrated patch and region accuracy. V5 scored 65.38%. In the original 96 CMU trials, V5.6 scored 71.67% and 37.08%, clearing the comparison gate against V1. On calibrated actions, wrong patch recoveries dropped from 39 of 47 events to 31 of 44. Wrong region recoveries rose from 6 of 7 to 10 of 12. The small gains, chair regressions and unreliable returns warrant keeping V5.6 opt-in.

### Timing under concurrent load

One pass on an Intel Core i5-12450H used logical CPUs 0, 2, 4 and 6 for standard replay. Scoring and rendering overlapped some measurements. The calibrated replay resumed after interruptions, using completed trials from the same binary and configuration. Per-recording V1 and V5 accuracy, sample counts, recovery counts and lost percentages matched the earlier run. The movement picks matched byte for byte.

| V5.6 suite | P95 marker / engine / total (ms) | Max total (ms) | Over 33.33 ms | CPU at 30 Hz | Shared peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 2.43 / 10.19 / 18.54 | 51.60 | 20 / 7,158 | 66.2% | 75.3 |
| Calibrated | 3.41 / 18.20 / 44.01 | 199.21 | 1,708 / 12,678 | 74.7% | 75.7 |
| Stress | 2.97 / 16.98 / 40.24 | 182.05 | 239 / 2,610 | 97.0% | 78.8 |

The marker stage met its 6 ms P95 target in every suite. The calibrated and stress runs exceeded the engine and total targets. Even V1 exceeded the total target in those suites. Use the wrapper's three passes on an otherwise idle machine before drawing latency conclusions. CPU is expressed as a percentage of one logical core. Memory covers the whole shared replay process.

## Review and diagnostics

Open `surface/review.html` for first-frame placement or `results/review.html` for the standard suites. Both play `demo.mp4` from their own folder. Gold lines indicate accepted corrections. The overlay counts active links, adjusted markers and local map insertions including replacements. Confidence stays at the independent value for that frame.

- `cooperation.csv` counts marker samples with links, proposals, corrections and voxel checks. A voxel can support more than one tracker. Counts are per tracker observation.
- `assists.csv` lists individual corrections with trial, frame, movie time, marker, sender IDs and offline error before and after the shift. Across the 101 movement clips, 68 corrections crossed into the 10 cm threshold and 23 crossed out. Corrections without a bound reference are excluded from those two counts.
- `surface/ablation.csv` compares V5, the new voxel checks alone and full V5.6. `surface/trajectories.csv` ranks changes by clip and marker over the whole action. Hit deltas include the effects of earlier corrections on later estimates.
- Each mode retains `samples.csv` with frame-level measurements. `provisional` counts current support without a matching recent observation, `rejected_voxels` counts candidates excluded by the extra local compatibility check, and `admitted` counts map insertions.
