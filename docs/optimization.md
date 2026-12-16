# Full-body tracking performance tasks

## Acceptance criteria

Aim for **15 ms or less** from decoded images to available tracking positions. Treat **50 ms or more as poor** for real-time full-body tracking. Track P95 and the percentage of frames in both ranges. Keep P95 ≤ 60 ms and worst ≤ 80 ms as separate outer limits. A pass at those limits alone does not establish a good VR experience.

Test movement latency separately. Measure simulated movement to a new voxel observation, then to the corresponding sphere update. Include queue age, missed movements, early responses, and the total delay with and without decode. On hardware, add exposure, transfer, synchronization and VR output times.

## Current baseline

Across 407 distinct trials and 40,201 timed updates, 230 trials met the 15 ms P95 target. Another 175 had P95 between 15 and 50 ms, and two had P95 of 50 ms or more. Seven failed at least one outer limit. A serial recheck of all seven passed the outer limits, with only one meeting the target. The original measurements remain in `timing.csv`. The follow-up in `isolated.csv` used the final release build. Some initial tests ran concurrently and on the earlier color build, so this is not a controlled attribution of the slowdowns.

At 30 fps the full color pipeline spent a mean 7.21 ms on stereo, 5.08 ms on association, 1.47 ms on voxel clustering, 1.00 ms on filtering and 1.00 ms on the graph snapshot and fit. File decode added 10.40 ms. The high-step and jump test showed a 61 ms median motion response even with decoded input. Faster computation alone cannot remove the delay before a fitted joint crosses its reference level.

## Work in priority order

1. **Parallelize independent stereo pairs.** Benchmark one worker against two persistent workers using identical frames. Give each pair its own output buffer, diagnostics and cache. Merge in camera order before clustering. Avoid nesting extra OpenCV workers. Compare CPU demand, P50, P95, maximum and output identities. The current benchmark worker flag only runs independent trials concurrently. The engine still processes the pairs in sequence.
2. **Control queue age.** Compare serial decode against decoding the four cameras concurrently. Test a bounded queue of synchronized sets with a latest-complete-set policy. Log skipped sets, camera skew and age at output. Keep the lossless serial queue as the latency baseline.
3. **Reduce association and allocation cost.** Reuse spatial hash and point buffers, reserve memory for dense observations and evaluate a snapshot view for the solver. Profile the noisy scene and close-range quilt separately. Keep deterministic IDs and verify fresh versus stale observations.
4. **Reduce motion lag.** Compare bounded prediction against the current fit on turning jumps, pirouettes, landing and reversals. Score overshoot and wrong-side swaps alongside timing. Reject unsupported predictions when a marker disappears behind a blanket or leaves all views.
5. **Expand real motion coverage.** Keep the head and both hands in the eleven-role score. Compare the focused five-node graph with the same five roles extracted from the full model on identical layouts. Add more performers, natural walking, floor transfers, seated motion and actual covered movements. Reserve held-out subjects for the final comparison.

Run each candidate on the same host, build and recordings with no competing benchmarks. Report warm-up separately. Repeat matching trials and preserve outliers even if an isolated rerun passes. The empty-room worker sweep is a diagnostic only. It does not measure pair-level parallelism on moving subjects.
