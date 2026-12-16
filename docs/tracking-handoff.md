# Agent handoff for worst-case five-point tracking

**Start by recovering a failed fit while the cameras still see the person.** Use `7m-90/82_03` and `7m-90/81_06`. Both pass the mannequin checks. All five points go lost for much of each clip even though the solver still receives fresh voxels. Reproduce this in a small C++ test before changing the solver. Keep the first change focused on recovery so its effect is measurable.

## Evidence to reproduce

The [CMU-96 benchmark](cmu96.md) at commit `e3566a8` provides the test plan. The saved run is `runs/cmu96-v1` on this machine, replay SHA-256 prefix `8aa44590d6a5`. It used four 640 × 480 simulated views at 30 Hz, two tracking workers and parallel file decoding. The generated run and motion assets are Git-ignored. Check local changes before editing and preserve unrelated work.

All rows below use the 7 m room at 90°. Times jump to the relevant chapter in `demo.mp4`. Scores count measured points within 10 cm of the correct joint. Predictions and losses count as misses.

| Trial | Video time | Score | Diagnostic evidence |
| --- | ---: | ---: | --- |
| `82_03` ledge jump | 5:18.7 | 2.7% | Three correct on frame 12, zero on frame 15. All five lost on 44 of 60 frames. |
| `81_06` pushing pose | 5:12.7 | 3.0% | Initial foot estimates below the floor. All five lost on 30 of 60 frames. The catalog renders the recorded body alone. Use `box` for the moving object. |
| `strike` running kick | 0:58.4 | 2.9% | Both pairs saw body pixels on 63/63 frames. Hip estimate fell to 0.20 m on frame 41 while the reference was 0.88 m. |
| `87_05` cartwheel | 5:28.7 | 0.0% | Starts inverted. Left foot was at 1.84 m on frame 12, estimate at 0.19 m. All five lost on 35 of 60 frames. |
| `05_02` pirouette | 2:40.7 | 34.7% | Swapping feet reduced summed error by over 5 cm on 60/60 frames. No knee swap flags or lost points. Longer `turn` scored 96.4% with zero flags. |
| `ride` rolling chair | 0:12.2 | 69.3% | Only 31.4% during the seated interval. On frames 140–154 all five points reported support and none were within 10 cm. |

Frame IDs are zero-based in `predictions.jsonl`. Active tracking begins at frame 12 after 0.4 s of calibration. Join `evaluation.json` by its explicit `frame` field. The six trials above were independently replayed with voxel export. Every active frame had at least 680 fresh, positive-confidence voxels before the partial-body filter. That count alone cannot establish that the correct limbs were reconstructed.

## Work in separate, testable changes

1. **Recover from persistent loss.** In [FloatingSpheres::update](../core/src/spheres.cpp), reset currently depends on initialization or a cloud gap over 0.55 s. A cloud with at least 15 usable points refreshes `lastCloud` before the hip-plane filter, even when every node fails. Log counts before and after the plane, assigned weight per node, residuals, support, state and reset reason on the failing frames. Check whether usable limb evidence survives. If the fit is stranded, test a bounded re-seed after sustained poor fit, with a cooldown and a requirement that the candidate improves the fit. Preserve working nodes during a single-foot dropout. Add a case beside `Spheres.TranslationOcclusionAndReentry` in [tests/core.cpp](../tests/core.cpp) with a continuous fresh cloud, a displaced subject and a distractor. Verify recovery, stable IDs and no false recovery on clutter alone.
2. **Acquire non-standing poses.** [Calibration](../sandbox/sphere_bench.py) supplies an upright graph. The solver translates it to the cloud extent and discards points above the predicted hip plane. Inspect the first 10 frames of `strike` and `87_05` before and after filtering. Compare the existing seed with a small number of geometry-derived alternatives when acquiring or recovering. Test relaxing the plane for those candidates only. Score with observed surfaces, link lengths and temporal consistency. Keep `Spheres.PartialGraphIgnoresUnselectedSurface` passing. Use `10_03` versus `strike` to test different starts of the same recording. Check `38_03` and `jumps360` for transfer.
3. **Separate rider and chair support.** Compare `fixed` and `ride` over simulation time **[3.2, 6.7) s**, frames 96–200. The fixed chair scored 100%. The rolling left knee passed only 8 of 105 frames. Check the direction of errors and which surfaces contribute support. Four nearby samples can currently mark a node measured. Test robust weighting of inconsistent surfaces and slower appearance updates during ambiguous fits. Shared velocity alone cannot distinguish the rider from the chair. Check `chair`, `box`, `clear` and `seat` independently. Repeat the ride in both rooms at 45°, 90° and 180°.
4. **Preserve left/right identity.** Compare `05_02` against `turn` at acquisition. They start at different recording offsets and each is independently oriented and centered. Test a mirrored leg assignment against the current candidate using multi-frame geometry and appearance. Verify with `82_08`, `61_10` and `balance`. Swap flags are offline evidence, never runtime instructions to relabel outputs.
5. **Keep visibility and simulator problems separate.** In `running`, the first zero-hit frame is 26, while the first frame with no visible stereo pair is 65. Score visible failures and gaps separately. Keep all 96 windows, including 23 with floor or joint-limit warnings. Compare the 73 passing windows separately. Fix simulator geometry in a separate experiment with a fresh baseline.

Keep the engine causal and graph-driven. No clip names, reference positions, masks, chair trajectories, fixed palette IDs or future frames in replay or the solver. Use the same calibration and scorer for before/after comparisons. Keep diagnostic export outside timed intervals.

## Fast iteration on the saved inputs

From the repository root, use the existing virtual environment and release build. If the saved run or cached inputs are absent, generate a baseline from the unchanged engine first using the full command below without `--before` and with a fresh baseline path. Keep the original run intact.

```bash
source .venv/bin/activate
cmake --build --preset release
ctest --preset release
OPENBLAS_NUM_THREADS=1 python - <<'PY'
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
from sandbox.common import read
from sandbox.evaluation import predictions
from sandbox.sphere_bench import LOWER, analyze
from sandbox.sphere_cases import CACHE

base = Path("runs/cmu96-v1")
manifest = read(base / "manifest.json")
for motion in "82_03 81_06 strike 87_05 05_02 ride fixed box chair turn balance".split():
    key = "7m-90/" + motion
    data = CACHE / manifest["inputs"][key]["dataset"]
    cfg = base / key / "2/tracking.json"
    with TemporaryDirectory() as tmp:
        out = Path(tmp)
        pred = out / "predictions.jsonl"
        subprocess.run(["build/release/replay", data / "input", cfg, "persistent", pred], check=True)
        s, _ = analyze(data, out, "7m-90", motion, 30, LOWER)
        lost = sum(r["t"] >= 0.4 and all(v["state"] == "lost" for v in r["spheres"].values())
                   for r in predictions(pred))
        frames = read(out / "evaluation.json")["frames"]
        hits = [f["within10"] for f in frames if 96 <= f["frame"] < 201]
        seated = f"{20 * sum(hits) / len(hits):.1f}%" if motion in ("ride", "fixed", "box", "chair") else "-"
        print(motion, f"hits={s['within10_pct']:.1f}%", "all lost", lost,
              "swap flags", s["swapped_pair_frames"], "seated", seated)
PY
```

For voxel diagnostics append `out / "voxels.jsonl"` after `pred` in the replay arguments and inspect it inside the temporary directory block. Each point stores ID, group, x, y, z, confidence, age and RGB. The scorer alone should read `truth`.

## Decide whether to keep a change

For the first recovery milestone, aim to halve the all-lost counts on `82_03` and `81_06` to at most 22 and 15 frames respectively **and** improve correct hits on both. Count frames to three consecutive sets with at least four correct points and report failures to recover. Marking wrong points as measured cannot satisfy the accuracy goal. For later changes, compare seated-only accuracy, all-five hits, per-role errors, loss, predictions and swap flags. Investigate any decline on the controls before accepting a gain.

Run the full comparison using a new output directory. The CPU mask matches the saved i5-12450H run. On a different machine regenerate both sides with the same CPU allocation.

```bash
OPENBLAS_NUM_THREADS=1 taskset -c 0,2,4,6 python -m sandbox.cmu_suite \
  --out runs/cmu96-next --before runs/cmu96-v1
OPENBLAS_NUM_THREADS=1 python -m sandbox.mocap_video runs/cmu96-next
```

Review `deltas.csv` (new minus old), `groups.csv`, `catalog.csv`, `roles.csv` and `cases.csv`. The catalog scored 69.8%, the passing subset 76.7%, and all 122 trials together 71.2% with 58.9% of frames correct on all five points. There were 187 swap flags. Report changes on the worst trials alongside these aggregates.

Check engine P95 against the 7.82 ms baseline, fit P95 against 0.43 ms, and count updates exceeding 33.33 ms (baseline zero). Report decode plus tracking separately. Its pooled P95 was 13.25 ms, with 13 trials above the 15 ms per-trial goal. Exclude video generation and scoring. Finish with the changed files, a before/after table, remaining failure clips and the new movie path.
