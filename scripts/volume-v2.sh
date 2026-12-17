#!/usr/bin/env bash
# Run from the repository root in the active Python environment.
set -euo pipefail
out=${1:-runs/volume-v2}
source_dir=${2:-"$out/voxels"}
jobs=${JOBS:-4}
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
    --stress "$out/stress" --out "$results"
for suite in original calibrated stress; do
    for tracker in v1 v2 v3; do
        python -m sandbox.volume_bench --stage score --out "$results/$suite/$tracker" --jobs "$jobs"
    done
done
# Isolate template matching from expanded recovery on the same calibrated inputs.
python -m sandbox.volume_bench --stage replay --source "$out/calibrated" --out "$out/template" \
    --suite calibrated --tracker v2 --no-recovery
python -m sandbox.volume_bench --stage score --out "$out/template" --jobs "$jobs"

python -m sandbox.volume_compare_video "$results" --jobs "$jobs"
python -m sandbox.volume_compare "$results" --assemble --ablation "$out/template"
python -m sandbox.verify_video "$results"
