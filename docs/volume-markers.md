# V1 baseline for independent volume trackers

[V2 and V3 comparison](volume-v2.md) · [Development plan](volume-tracking-plan.md) · [Technology and data](requirements.md)

The primary test asks whether a marker stays on the same material point as a volume moves. The second test asks whether independent selections stay near the hip, knees and feet. Both read fresh stereo voxels. They share no joint graph, bone lengths, pose solver or body orientation estimate.

Open `runs/volume-96/review.html` beside `demo.mp4` for the searchable chapter list, slow playback and trial looping. The movie is a 1920 × 1080, 30 Hz replay of simulated views driven by recorded motion. It runs for 4 minutes 14.6 seconds with no dropped or repeated action frames. CPU measurements come from replay. Rendering the dashboard and encoding the movie happen separately.

| Movie time | Content |
| --- | --- |
| 0:00 | Six rigid controls with patch markers and a top view of per-voxel movement |
| 0:18 | Three chair tests with both marker sets |
| 0:42.6 | Box push and ball kick |
| 0:46.6 | All 96 two-second windows from the [CMU benchmark](cmu96.md), including 23 model warnings |
| 1:30.6 | `114_12` stretching, 100% of patches and 82% of regions within 10 cm |
| 3:42.6 | `87_05` cartwheels, 4.1% of patches within 10 cm |
| 3:58.6 | Accuracy summary followed by processing times and CPU use |

The CMU windows maximize motion in the source recordings, independently of the tracker. They cover 60 active frames per clip. The four 640 × 480 camera feeds are the actual inputs to replay. All trials use the [voxel suite](voxel-benchmark.md) in a 7 m room with two stereo pairs 90° apart. The first 12 empty-room frames are omitted from scoring and playback.

## What the markers measure

**A · Free patches.** On the first fresh cloud, select a supported point near the center, then spread four more over the visible volume. Each starts at a voxel location. During offline scoring only, bind each seed to the nearest sampled visible surface within 5 cm. Save the original marker position in that component's local coordinates, including its initial depth offset. Move this reference with the component for the rest of the trial. A patch never changes reference when surfaces cross. The seed frame has zero error by construction and is excluded. Unbound seeds count as misses on every subsequent frame.

**B · Independent regions.** Use five neutral offsets and radii at acquisition. The horizontal origin comes from the upper 42 cm of the cloud, with an 8 cm depth adjustment for this camera layout. Its height comes from the midpoint of the cloud's vertical extent. Each region fits its local surface independently. The offline scorer compares the five centers with the recorded hip, knee and foot references from the first active frame onwards. The rigid controls have no body references. A starting pose far from the neutral placement can give a wrong identity immediately.

[VolumeMarkers](../core/src/volume.cpp) combines persistent ID displacements with the change in nearby voxel positions in two neighborhoods. The wider one looks for similarly colored samples within 85 cm to pick up translation along flat surfaces. The narrower one keeps local detail. Comparing centroid offsets across frames avoids pulling an unmoving patch toward denser samples. A measurement needs at least four fresh, compatible voxels. With less support, the estimate coasts for up to 200 ms, then becomes lost. Regions can overlap and recover independently. No reference geometry, joint label or target trajectory enters the engine.

Numbers identify the five markers in each panel. White crosses mark offline references. Green means a measured center within 10 cm, red means a larger error, amber means prediction and gray means unbound. Lost measurements disappear. Percentages include predictions, losses and unbound samples as misses. Median and P95 distances use measured, bound samples only. The two sets have different targets and denominators. A high patch score alone says little about joint accuracy.

## Results

All 107 new voxel exports matched the saved voxel-only exports byte for byte. The measured marker update uses the same camera inputs and surface reconstruction. These scores describe development data used to tune the tracker.

| Group | Trials | Patches within 10 cm | Regions within 10 cm |
| --- | ---: | ---: | ---: |
| Rigid controls | 6 | 62.6% | — |
| Chairs | 3 | 64.4% | 13.1% |
| Props | 2 | 50.2% | 7.5% |
| CMU model pass | 73 | 65.0% | 34.7% |
| CMU model warning | 23 | 39.0% | 24.4% |
| **CMU combined** | **96** | **16,643 / 28,320 (58.8%)** | **9,273 / 28,800 (32.2%)** |

The stationary box scored 100%, the sliding box 79.1% and the orbiting sphere 97.1%. The rotating cylinder scored only 2.5% and the tumbling prism 11.5%. Translation is easier to recover than rotation of a similarly colored surface. Two cylinder seeds also failed the initial surface match. The wider color search raised CMU patch accuracy from 31.7% to 58.8% and region accuracy from 20.6% to 32.2% on the same windows.

Visible-cell coverage on CMU was 98.8%. All five free patches were correct together on 21.6% of scored frames. All five named regions were correct together on only 1.3%. The right foot was the weakest named region at 15.5%. For follow-up, inspect `87_05` for patch loss and `push` for acquisition in clutter. Separate improvements in rotation estimation from improvements in region placement.

On the i5-12450H using CPUs 0, 2, 4 and 6, the 7,158 active camera sets averaged 8.97 ms including decode. Engine P95 was 6.53 ms including the marker step (0.60 ms P95). With decode, P95 was 13.16 ms and the slowest set took 32.24 ms. No set exceeded 33.33 ms. At 30 Hz the engine used 19.6% of one logical CPU on average and the whole measured path used 55.2%. The display uses the last 30 active frames or all frames so far in a shorter history. These are aggregate process CPU times divided by the nominal playback interval. Hardware capture latency, logging, scoring and visualization are outside the timed path.

## Reproduce

Use the [Linux environment](../README.md#build-on-linux). Keep the completed voxel run and simulator cache for scoring. If needed, create the baseline with `bash scripts/voxel-bench.sh runs/voxel-v1`. Use a fresh output directory for each replay. Adjust CPU affinity for your machine.

```sh
source .venv/bin/activate
export OPENBLAS_NUM_THREADS=1
cmake --build --preset release
ctest --preset release
taskset -c 0,2,4,6 python -m sandbox.volume_bench --out runs/volume-next --stage replay
python -m sandbox.volume_bench --out runs/volume-next --stage score
python -m sandbox.volume_bench --out runs/volume-next --stage video --jobs 4
```

Omit `--stage` to run all stages in sequence. Use `--source` to select another complete voxel run. The replay verifies camera hashes and rejects changed voxel exports. The score stage joins trial names, times and frame numbers and checks supporting IDs against the fresh cloud. The video stage needs the source run and saved scores.

- `groups.csv`, `cases.csv` and `roles.csv` give pooled totals, individual trials and CMU marker breakdowns.
- `frames.csv` records timing, memory, coverage and current hits. `samples.csv` records per-marker state, support count, errors and movie time.
- Each trial stores marker positions and supporting voxel IDs in `predictions.jsonl`. Its `display.json` contains the offline reference overlays.
- `chapters.csv` lists movie offsets. Keep the video, HTML and CSV files together if moving the review.

The data used in this project was obtained from mocap.cs.cmu.edu. The database was created with funding from NSF EIA-0196217.
