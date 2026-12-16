# Voxel volume and motion benchmark plan

**First run complete.** The [benchmark guide and measured results](voxel-benchmark.md) cover the 107 trials. The [agent notes](voxel-issues.md) identify replay frames for ID loss, object switches, visibility and slow updates. Start with the kicked ball and seated turn before changing the body solver.

**Next step.** The [virtual body tracking notes](virtual-body-tracking.md) connect the voxel results to the five-point solver. The stationary chair already disrupts acquisition on frame 12. Check the initial hip estimate as well as ID loss during motion.

## One end-to-end run

1. Render synchronized four-camera videos at 640 × 480 and 30 Hz, with 12 empty-room frames. Reuse identical cached inputs when available. Run the release C++ persistent tracker on the actual video files and public calibration only. Keep object labels, masks and motion references on the offline side. Do not initialize a body graph for the voxel test.
2. Keep the 96 original CMU windows, including model warnings. Add translating and rotating non-human solids, a multi-object interaction, a fixed seated control, a rolling chair and a seated rider turning through a full revolution in place. Add moving props to selected CMU motions with matching body-only controls. Label synthetic motion explicitly and score props separately from the body.
3. Export voxel snapshots outside engine timing. Score the reconstructed surface, visible coverage and occupied space. Follow persistent IDs between frames and compare their displacement with the motion of the same local surface point. Count dropped IDs, replacements and wrong-object associations. Report sparse or invisible cases explicitly. Never count coasting voxels as fresh measurements.
4. Measure engine, voxel update, association, and decode plus tracking separately. Exclude simulation, scoring, export and movie generation. Report P95, worst frames and missed 30 Hz deadlines. Save machine-readable per-frame and per-trial results and a ranked list of problems with replay locations for the next agent.
5. Produce a chaptered real-speed demo showing the camera inputs, reconstructed volume, measured motion, quality and timing. Document how to reproduce the benchmark, inspect a flagged frame, and distinguish a rendering issue from missing geometry, ID loss or slow tracking.

## Verification

Test the scorer on known motion, missing and stale voxels, ID changes, and distractors. Check the seated pivot and the prop trajectories. Verify that every scored snapshot belongs to the video frame it describes. Run the release tests and the complete benchmark on the saved CPU allocation. Check the final movie against its chapter index and review the largest quality and timing failures. This first run establishes a baseline, so retain poor trials and keep solver changes separate.

Keep the [recovery baseline](tracking-recovery.md) and voxel-only scores intact when comparing acquisition, chair separation and left/right identity changes.
