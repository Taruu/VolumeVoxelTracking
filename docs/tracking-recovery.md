# Recovery with a continuous voxel cloud

This covers the first recovery milestone in the tracking handoff. Both target clips had usable surfaces after the fit failed. In the baseline, the predicted hip plane rejected all 680 fresh points on frame 23 of `82_03` and all 1,145 on frame 40 of `81_06`. On frame 45 of `82_03` it passed 352 points, including at least 33 near each reference knee and foot, but the displaced graph assigned zero weight to every node. Here “near” means within the calibrated radius plus 5.2 cm. Only the offline analysis uses reference joints.

The [solver](../core/src/spheres.cpp) tries one additional fit when fewer than half the nodes have measurement support for 100 ms of fresh clouds. It waits at least 250 ms between attempts, including rejected ones. The candidate uses the calibrated graph centered on the cloud after trimming the outer 10% at each end of each axis. It retains learned appearances and discards velocity. Each fit applies its own plane. Acceptance requires higher total assigned weight, a measured majority and measurements at both ends of at least half the links. Initial acquisition and long-gap resets still use the full extent.

## Focused replay

Both windows have 60 active frames and 300 expected measurements. Recovery requires at least four correct measurements on each of three consecutive frames. The delay below runs from the first zero-hit frame to the first frame of that streak. Neither baseline reached a qualifying streak.

| 7 m, 90° | Hits before → after | All five lost before → after | First zero | Re-seed | First streak | Delay |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `82_03` | 8 → 132 | 44 → 0 | 15 | 21 | 28–30 | 13 frames |
| `81_06` | 9 → 132 | 30 → 0 | 16 | 25 | 52–54 | 36 frames |

Recovery can be temporary. The jump fell below four hits again at frame 40. The pushing pose scored only five right-foot hits in the entire window. At frame 40 its right foot had 55 nearby voxels after filtering but less than one unit of assigned weight and zero support.

## Full comparison

The two runs used the same cached inputs, calibration, scorer, two workers, parallel decoding and CPU mask `0,2,4,6` on the i5-12450H. The replay SHA-256 prefixes are `8aa44590d6a5` and `f1fada4e6473`. All 23 catalog windows with model warnings remain in the comparison. Predictions and losses count as misses.

| Metric | `cmu96-v1` | `cmu96-next` |
| --- | ---: | ---: |
| 96 catalog windows within 10 cm | 69.8% | 73.6% |
| 73 passing windows within 10 cm | 76.7% | 79.4% |
| 122 trials within 10 cm | 71.2% | 75.1% |
| All five within 10 cm | 58.9% | 61.0% |
| All five lost, frames | 456 | 65 |
| Lost points | 9.0% | 4.0% |
| Predicted points | 2.90% | 2.95% |
| Swap flags | 187 | 348 |
| Step error RMS | 2.57 cm | 3.15 cm |
| Engine P95 | 7.82 ms | 7.86 ms |
| Snapshot and fit P95 | 0.43 ms | 0.48 ms |
| Engine updates over 33.33 ms | 0 | 0 |
| Decode plus tracking P95 | 13.25 ms | 13.43 ms |
| Decode plus tracking updates over 33.33 ms | 3 | 1 |
| Trials over 15 ms P95 including decode | 13 | 8 |

Point accuracy improved in 29 trials. The other 93 had identical sphere outputs on every frame. No trial lost all-five hits. Of 1,963 additional hits, 528 came from improved accuracy on samples measured in both runs. The new fit also gained 1,445 hits on previously unmeasured samples and dropped 10 previously correct measurements.

In the 7 m room at 90°, `strike` improved from 2.9% to 47.3%, `38_03` from 9.3% to 39.7%, and `87_05` from 0% to 11.7%. In `running`, the 53 visible frames improved from 63 to 158 hits out of 265. Neither run scored any hits in the 29 frames without a visible pair.

### Remaining failures

- **Identity.** Of 161 additional swap flags, 152 were on pairs without two baseline measurements. The other nine were on `10_03` (eight) and `135_07` (one). On frame 66 of `10_03`, the two knee errors were 22 and 25 cm, and only 3 and 4 cm against the opposite references. The 4 m, 180° `strike` added 48 knee flags. In `82_03` the eight new foot flags span frames 58–65. The original 60 foot flags on `05_02` remain.
- **Sustained accuracy.** Six trials never achieved a three-frame streak with four correct points. These were `05_02`, `85_07`, `87_05` and the `strike` trials at 4 m with 45° and 180° and at 7 m with 180°. The lowest catalog scores were `88_09` (6.3%, model warning), `87_05` (11.7%) and `82_08` (14.7%).
- **Seated tracking.** Seated accuracy held steady in every layout. At 7 m and 90°, `ride` still scored 31.4% against 100% on `fixed`. The trigger cannot detect a wrong pose when most nodes retain support.
- **Error distribution.** All five roles gained correct hits. Among measured points, P95 error rose for the right knee (44.4 to 46.3 cm), left foot (13.8 to 14.2 cm) and right foot (41.6 to 43.4 cm). On the 44,933 samples measured by both runs, pooled P95 improved from 37.4 to 30.6 cm. The 2,619 newly measured samples had a P95 of 93.1 cm. Large jumps at recovery also raised step error.

## Inspect a replay

Set `"fit_diagnostics": true` in a copy of the tracking JSON for an untimed diagnostic replay. The `fit` object records fresh and retained counts, whether recovery was attempted, and the accepted reset reason. Each sphere includes its last assignment weight and its weighted mean absolute surface residual in metres, or `null` with no assignment. The normal support count and state reflect the final fitted position. Diagnostics describe the selected fit even when a candidate was rejected.

The saved comparison in `runs/cmu96-next` includes `demo.mp4`, `deltas.csv` and two additional offline exports. `recovery.csv` gives the first qualifying streak and the first one after a zero-hit frame, with empty cells for missing events. `fit-diagnostics.csv` contains both target traces. Its reference-neighborhood counts are computed offline, with post-filter counts omitted on reset frames. The diagnostic runs reproduced all timed sphere outputs for those two trials.
