#!/usr/bin/env bash
# Run from the repository root in the active Python environment.
set -euo pipefail
candidate=${VOLUME_CANDIDATE:-v3}
if [[ "$candidate" != v3 && "$candidate" != v4 && "$candidate" != v5 && "$candidate" != v5_6 ]]; then
    echo "Expected VOLUME_CANDIDATE=v3, v4, v5 or v5_6" >&2
    exit 2
fi
out=${1:-runs/volume-v2}
source_dir=${2:-"$out/voxels"}
jobs=${JOBS:-4}
passes=${PASSES:-3}
if (( $# > 2 )) || [[ -e "$out" ]]; then
    echo "Usage: bash scripts/volume-v2.sh [fresh-directory] [completed-voxel-run]" >&2
    exit 2
fi
export OPENBLAS_NUM_THREADS=1
cmake --preset release -DPython3_EXECUTABLE="$(command -v python)"
cmake --build --preset release
ctest --preset release

if (( $# < 2 )); then
    python -m sandbox.voxel_bench --stage replay --out "$source_dir"
    python -m sandbox.voxel_bench --stage score --out "$source_dir"
fi
for suite in calibrated stress; do
    python -m sandbox.volume_inputs --source "$source_dir" --out "$out/$suite" \
        --suite "$suite" --jobs "$jobs"
done
python -m sandbox.volume_checks "$source_dir" "$out/calibrated"

results="$out/results"
# Pin the entire script with taskset to choose the CPU allocation.
python -m sandbox.volume_matrix --original "$source_dir" --calibrated "$out/calibrated" \
    --stress "$out/stress" --out "$results" --candidate "$candidate" --passes "$passes"
middle=v2
if [[ "$candidate" == v5 ]]; then middle=v4; fi
if [[ "$candidate" == v5_6 ]]; then middle=v5; fi
for suite in original calibrated stress; do
    for tracker in v1 "$middle" "$candidate"; do
        python -m sandbox.volume_bench --stage score --out "$results/$suite/$tracker" --jobs "$jobs"
    done
done
if [[ "$candidate" == v5 || "$candidate" == v5_6 ]]; then
    placement=stages
    if [[ "$candidate" == v5_6 ]]; then placement=v5_6; fi
    python -m sandbox.volume_placement --candidate "$placement" --source "$source_dir" --out "$out/surface" --jobs "$jobs" --baseline "$results"
    if [[ "$candidate" == v5 ]]; then python -m sandbox.volume_neighbors "$out/surface"; fi
    python -m sandbox.volume_placement_video "$out/surface" --jobs "$jobs"
    python -m sandbox.verify_video "$out/surface"
    python -m sandbox.volume_compare_video "$results" --jobs "$jobs"
    python -m sandbox.volume_compare "$results" --assemble --passes "$passes"
    python -m sandbox.verify_video "$results"
    exit 0
fi
# V4 also measures the control in the same reconstruction on pass one.
if [[ "$candidate" == v4 ]]; then
    control="$results/calibrated/v4_raw"
else
    control="$out/template"
    python -m sandbox.volume_bench --stage replay --source "$out/calibrated" --out "$control" \
        --suite calibrated --tracker v2 --no-recovery
fi
python -m sandbox.volume_bench --stage score --out "$control" --jobs "$jobs"

python -m sandbox.volume_compare_video "$results" --jobs "$jobs"
python -m sandbox.volume_compare "$results" --assemble --passes "$passes" --ablation "$control"
python -m sandbox.verify_video "$results"

if [[ "$candidate" == v4 ]]; then
    # Keep known surface placement out of the calibration and stress denominators.
    python -m sandbox.volume_placement --source "$source_dir" --out "$out/surface" --jobs "$jobs" --baseline "$results"
    python -m sandbox.volume_placement_video "$out/surface" --jobs "$jobs"
    python -m sandbox.verify_video "$out/surface"
fi
