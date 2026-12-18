# Moving a virtual point with surrounding voxels

These two offline experiments use the 101 V8 first-frame movement recordings. A virtual point can sit between voxels. Its initial location is the existing selection, so comparisons use the same material target. The experiment does not shift named surface selections to anatomical centers.

## Can arriving voxels carry the tracker?

Each previous voxel votes for a new marker position by adding its observed displacement to the previous marker position. This preserves the marker's offset from the voxel. Take up to 24 neighbors within 14.5 cm and find reciprocal matches among up to 56 fresh voxels within 24 cm of the predicted center. Compare position and color, reject inconsistent displacements and require at least three votes and a majority. Give closer, more color-consistent votes more weight.

The three independent variants start once and use their own motion histories. An unsupported step uses damped prediction internally and scores as a miss. These simple variants lack V8's protected map, camera checks and recovery. Each column covers 32,585 observations, excluding the placement frame and retaining unbound samples as misses.

| 30 Hz method | Automatic within 10 cm | Named within 10 cm |
| --- | ---: | ---: |
| Match surviving IDs only | 23.99% | 24.97% |
| Also accept IDs absent from the previous cloud | 29.07% | 30.92% |
| Also allow reassignment between existing IDs | 34.22% | 36.42% |
| V8 | 72.60% | 76.81% |
| V8 with a single-frame correction | 72.38% | 76.87% |

The correction starts at the previous measured V8 point. It requires a match using at least one newly arrived ID and agreement within 6 cm of the current V8 measurement. Average the two positions for this output only. V8 keeps its original state and history. This cost 72 automatic hits and gained 20 named hits. At 5 cm both sets regressed. Nearby arrivals help the simple estimator, but this blend fails the requirement to improve both sets.

## Can interpolating moving voxels fill a missing frame?

Take every other pair of adjacent intervals from the 30 Hz replay. Start from a measured V8 point at frame (t), estimate frame (t+1) and score against the saved target there. The interpolation method matches voxel geometry and color between (t) and (t+2), then moves the point by half the estimated displacement. If matching fails, use the same velocity prediction as the control. Only the scorer reads the middle target. The estimator ignores voxel IDs and the hidden cloud. The reconstruction was originally produced at 30 Hz, so this tests interpolation after reconstruction. It does not simulate a camera outage.

| Middle-frame estimate | Automatic within 5 cm | Named within 5 cm | Automatic within 10 cm | Named within 10 cm |
| --- | ---: | ---: | ---: | ---: |
| Hold last position | 50.24% | 49.55% | 77.51% | 75.84% |
| Predict from velocity | 59.22% | 55.53% | 83.85% | 80.98% |
| Interpolate matched voxels | 60.24% | 57.05% | 83.96% | 81.36% |

The three rows use the same 13,898 automatic and 15,002 named opportunities. They measure single-step estimates conditioned on a measured starting point. They cannot be compared directly with the full trajectory scores above. Interpolation used the following frame, adding 33.3 ms of lookahead at the missing timestamp. It gained 16 automatic and 58 named hits at 10 cm over velocity prediction.

Keep interpolation optional for delayed display or replay. For live tracking, test new arrivals as a second motion hypothesis. Compare them against the immutable material reference and an independent camera estimate before letting them change trusted history. This is especially important when two surfaces cross the same space.

## Reproduce

Use the [V8 reproduction steps](volume-v8.md) to create the scored movement run and retain its source clouds. From the repository root with the Python environment active, point the probe at the corresponding V8 folder.

```sh
OPENBLAS_NUM_THREADS=1 python -m sandbox.volume_flow runs/v8/surface/placed/v8 \
  --jobs 6 --out runs/v9-flow
python -m unittest discover -s tests -p 'test_volume*.py'
```

The [probe](../sandbox/volume_flow.py) writes `flow_summary.csv` and `flow_trials.csv`. The latter breaks down counts per recording, marker and method. `scored` counts estimates with a bound reference, which is the denominator for mean error only. Threshold percentages use all samples in their respective experiment. `with_new` counts updates using a previously absent ID. `supported` counts measured or matched steps, including successful cloud matches in the midpoint experiment.
