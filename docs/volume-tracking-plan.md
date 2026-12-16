# Plan for persistent volume tracking

**Primary goal** — keep an independent virtual tracker attached to a chosen patch of a moving volume. The tracker should work on a person, a chair or an arbitrary rigid object. A local transform should describe the patch's translation and rotation without a human pose solver.

[Current implementation and results](volume-markers.md) · [Requirements and data](requirements.md) · [Original voxel tests](voxel-benchmark.md)

## Baseline and failure modes

The current [C++ marker update](../core/src/volume.cpp) combines persistent voxel ID displacement with two color-weighted centroid changes. It reports position, velocity, supporting IDs and state. Marker orientation remains invalid. The separate 15-node graph is a comparison experiment.

The following measurements come from the 96 CMU windows in the December 2026 run. Count predicted, lost and unbound samples as misses. All percentages use the 10 cm criterion unless stated otherwise.

| Measurement | First scored frame | Final 15 frames |
| --- | ---: | ---: |
| Five automatic patches | 95.6% | 47.1% |
| Five named regions | 43.8% | 26.6% |
| Left foot | 28.1% | 23.2% |
| Right foot | 22.9% | 9.9% |

- **Drift.** Patches start at frame 12 and first score at frame 13. A fixed reference follows the originally selected material point throughout the clip. Check whether a marker slides along a surface, switches component or loses support.
- **Acquisition.** On frame 12, the two foot selections shared more than half of the smaller support set in 49 of 96 windows. Regions initially within tolerance scored 60.3% over the clip. Those outside scored 10.4%. This association also reflects differences in motion difficulty.
- **Overconfidence.** Of 22,731 named-region samples with confidence at least 0.99, 13,625 missed the distance threshold. The current score saturates at 12 supporting voxels. Point count alone cannot identify the original patch.

Reproduce the breakdown with `samples.csv` grouped by trial, frame and role. Use frames 57–71 for the last half-second. For confidence and overlap, join each trial's `predictions.jsonl` by frame and marker ID. IDs 1–5 are patches, 6–10 are hip, left knee, right knee, left foot and right foot.

## Implementation order

1. **Estimate local rotation and translation.** Add a selectable registration mode to [VolumeMarkers](../core/include/vvt/volume.hpp). Keep current seeds fixed for the comparison. Predict from the last trusted motion. Match retained IDs first, then nearby points with compatible colors and normals. Use a robust weighted rigid fit and a bounded number of point-to-plane ICP updates. Reject outliers and test whether the geometry constrains rotation. Fall back to the existing translation estimate and mark rotation invalid on ambiguous or insufficient support. A uniformly colored cylinder can hide axial rotation.
2. **Preserve patch identity.** Store a bounded local template with positions relative to acquisition, surface normals, appearance, support history and the latest trusted transform. Compare evidence against the original patch as well as the previous frame. Freeze adaptation on poor matches. Measure accumulated error, memory per marker and time spent searching.
3. **Improve placement independently.** Rank automatic seeds by local support, texture, geometric distinctiveness and separation. Penalize duplicate support, while allowing real contact. Add optional manual 3D selection on the displayed cloud. Report manual and automatic trials separately. Keep the existing neutral offsets as a reproducible regional baseline.
4. **Recover after occlusion.** Combine inlier fraction, residuals, motion agreement and visibility into confidence. Keep predicted and lost states explicit. Expand the search around the predicted location, compare candidate templates and require consistent evidence before accepting a new measurement. Track false reacquisitions, identity switches and frames to recover.
5. **Validate each change.** Test known translation, rotation, planar and symmetric surfaces, ID churn, occlusion, crossing objects and recovery. Replay the six rigid tests first, then the five interactions and all 96 CMU windows. Compare one change at a time with the same input hashes, marker seeds and CPU allocation. Preserve the 23 model-warning windows. Recheck the voxel exports byte for byte and report P95, maximum and missed deadlines.

For the first experiment, keep a stationary box and the sliding box as regression controls. Use the tumbling prism to evaluate rotation and the cylinder to test whether the tracker recognizes ambiguity. Compare relative orientation error only on observable rotations and report the fraction marked invalid. Inspect `87_05` for motion drift and `push` for acquisition in clutter. Keep simulator geometry exclusively in offline scoring.

## Proposed targets

These are development goals for the new mode. The same benchmark informed the design, so evaluate on additional recordings before claiming generalization.

| Metric | Baseline | Goal |
| --- | ---: | ---: |
| CMU free patches within 10 cm | 58.8% | ≥85% |
| CMU named regions within 10 cm | 32.2% | ≥70% |
| Stationary box | 100% | 100% |
| Tumbling prism | 11.5% | ≥75% |
| Marker update P95 | 0.60 ms | ≤6 ms |
| Engine P95 including markers | 6.53 ms | ≤15 ms |
| Decode plus engine P95 | 13.16 ms | ≤25 ms |
| Sets exceeding 33.33 ms | 0 of 7,158 | 0 |

Keep the existing 10–15 ms decode-plus-engine objective as the preferred operating range. The 25 ms limit is a proposed upper bound for registration experiments. These timings exclude rendering, encoding, scoring and physical capture latency. The [live latency protocol](fbt-720p30.md) requires hardware timestamps.
