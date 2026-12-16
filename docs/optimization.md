# Full-body tracking performance tasks

See the [720p30 five-tracker mocap benchmark](mocap.md) for measured precision, per-motion results and multi-core timing on the target four-camera setup.

## Acceptance criteria

For four-camera FBT at 30 Hz, aim for 10 ms and check **P95 ≤ 15 ms including decode** per trial. The live **20 ms P95** goal runs from the earliest mid-exposure in a set through publishing the virtual trackers. See the [timing plan and hardware checks](fbt-720p30.md).

Keep the historical core-only checks for regression comparisons. They measure decoded images through tracker positions, with a 15 ms goal, 20 ms P95 budget and 50 ms poor threshold. The separate outer limits are P95 ≤ 60 ms and worst ≤ 80 ms.

Test movement latency separately. Measure simulated movement to a new voxel observation, then to the corresponding sphere update. Include queue age, missed movements, early responses, and the total delay with and without decode. On hardware, add exposure, transfer, synchronization and VR output times.

## Historical baseline

Across 407 distinct trials and 40,201 timed updates, 230 trials met the 15 ms P95 target. Another 175 had P95 between 15 and 50 ms, and two had P95 of 50 ms or more. Seven failed at least one outer limit. A serial recheck of all seven passed the outer limits, with only one meeting the target. The original measurements remain in `timing.csv`. The follow-up in `isolated.csv` used the final release build. Some initial tests ran concurrently and on the earlier color build, so this is not a controlled attribution of the slowdowns.

At 30 fps the full color pipeline spent a mean 7.21 ms on stereo, 5.08 ms on association, 1.47 ms on voxel clustering, 1.00 ms on filtering and 1.00 ms on the graph snapshot and fit. File decode added 10.40 ms. The high-step and jump test showed a 61 ms median motion response even with decoded input. Faster computation alone cannot remove the delay before a fitted joint crosses its reference level.

## CPU optimization results

On the Core i5-12450H, 44 color trials at 512 × 384 and 30 fps supplied 7,884 active sets of four frames. Each set includes two stereo pairs, the voxel map, association and the eleven-role body fit. The serial comparison pinned both builds to logical CPU 2. OpenCV used one thread and the trials ran sequentially. Automatic mode had CPUs 2 and 4 available.

| Run | Mean core | P95 core | Worst core | P95 with file decode | Frames over 20 ms core |
| --- | ---: | ---: | ---: | ---: | ---: |
| Previous serial | 10.11 ms | 15.73 ms | 26.06 ms | 23.50 ms | 55 |
| Optimized serial | 4.61 ms | 6.76 ms | 9.78 ms | 14.44 ms | 0 |
| Automatic | 4.52 ms | 6.91 ms | 11.92 ms | 15.20 ms | 0 |
| Forced two workers | 4.75 ms | 7.57 ms | 26.68 ms | 17.22 ms | 9 |

Automatic mode stayed serial throughout this body test. The forced two-worker run overlapped low-priority rendering on separate cores for part of the test. Treat its timing as indicative. All three modes reproduced the original non-timing outputs, including tracker positions, states, colors and correspondence counts. The side-view blanket case went from 22.40 to 7.40 ms P95 in the serial comparison. Matching the original output preserves its errors too.

The 7×7 and 9×9 sparse matching paths use masked SSE2 sums with safe edge handling. Voxel association now reuses a compact hash index. Reference alignment searches neighboring cells within the original 45 mm gate and preserves ties in input order. The original sampling density and color model are unchanged.

The independent noise-9 stress case at 640 × 360 exceeded 33 ms P95 on one worker. An initial automatic run reached 27.77 ms. After optimizing its 9×9 patch, three automatic runs measured 16.27, 15.49 and 20.00 ms P95. The first expensive update can still exceed 20 ms. This short synthetic test has only 20 active frames.

### Choosing workers

Set `tracking.workers` to 0 for automatic operation (default), 1 to stay serial or 2 to split independent stereo pairs from startup. The caller counts as one worker. Automatic mode starts the second worker after filtering through association first exceeds 15 ms on an active frame. It stays available until reset. The trigger excludes the external sphere fit and decode. The reported core budget includes sphere fitting. Two-camera rigs and ray-only tracking remain serial.

Each pair owns its camera masks, cache, output and counters. The caller joins the helper before merging in camera order. Replay records `pair_workers` per frame. The `--workers` option in `sandbox.paired` still controls concurrent trials. The option below controls workers inside one engine.

Run after generating the paired color suite. Use an affinity mask appropriate to the host. The benchmark verifies all output fields except timing, worker count and memory. It stops on a discrepancy. `--strict-budget` exits with code 2 if any trial exceeds 20 ms P95.

```sh
OPENBLAS_NUM_THREADS=1 python -m sandbox.optimization --workers 0 --out runs/optimization/auto --strict-budget
OPENBLAS_NUM_THREADS=1 python -m sandbox.optimization --workers 1 --out runs/optimization/serial
OPENBLAS_NUM_THREADS=1 python -m sandbox.optimization --workers 2 --out runs/optimization/dual
python -m sandbox.optimization --legacy runs/perf-v2 --out runs/optimization/stress --workers 0
```

## Remaining work

1. **Control queue age.** Validate the mocap queue model with a live bounded queue. Log skipped sets, camera skew and age at output. Measure how skipped updates affect tracking precision.
2. **Reduce allocation cost.** Evaluate a snapshot view for the solver. Profile the noisy scene and close-range quilt separately. Keep deterministic IDs and verify fresh versus stale observations.
3. **Reduce motion lag.** Compare bounded prediction against the current fit on turning jumps, pirouettes, landing and reversals. Score overshoot and wrong-side swaps alongside timing. Reject unsupported predictions when a marker disappears behind a blanket or leaves all views.
4. **Expand real motion coverage.** Keep the head and both hands in the eleven-role score. Compare the focused five-node graph with the same five roles extracted from the full model on identical layouts. Add more performers, natural walking, floor transfers, seated motion and actual covered movements. Reserve held-out subjects for the final comparison.

Run each candidate on the same host, build and recordings with no competing benchmarks. Report warm-up separately. Repeat matching trials and preserve outliers even if an isolated rerun passes. The empty-room worker sweep is a diagnostic only. It does not measure pair-level parallelism on moving subjects.
