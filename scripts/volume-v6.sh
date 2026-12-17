#!/usr/bin/env bash
# From the project root with the Python environment activated.
set -euo pipefail
out=${1:-runs/volume-v6}
source_dir=${2:-"$out/voxels"}
jobs=${JOBS:-4}
passes=${PASSES:-3}
if (( $# > 2 )) || [[ -e "$out" ]]; then
    echo "Usage: bash scripts/volume-v6.sh [fresh-directory] [completed-voxel-run]" >&2
    exit 2
fi
export OPENBLAS_NUM_THREADS=1
cmake --preset release -DPython3_EXECUTABLE="$(command -v python)"
cmake --build --preset release
ctest --preset release
binary=build/release/replay
if (( $# < 2 )); then
    python -m sandbox.voxel_bench --stage replay --out "$source_dir"
    python -m sandbox.voxel_bench --stage score --out "$source_dir"
fi
for suite in calibrated stress diagnostic; do
    python -m sandbox.volume_inputs --source "$source_dir" --out "$out/$suite" \
        --suite "$suite" --binary "$binary" --jobs "$jobs"
done
python -m sandbox.volume_checks "$source_dir" "$out/calibrated"
python -m sandbox.volume_runs --root "$out" --original "$source_dir" --binary "$binary" \
    --calibrated "$out/calibrated" --stress "$out/stress" --diagnostic "$out/diagnostic" --passes "$passes"
results="$out/results"
for suite in original calibrated stress diagnostic; do
    for tracker in v1 v5_6 v6; do
        python -m sandbox.volume_bench --stage score --out "$results/$suite/$tracker" --jobs "$jobs"
    done
done
python -m sandbox.volume_placement --stage score --source "$source_dir" --out "$out/surface" \
    --candidate v6 --jobs "$jobs" --baseline "$results"
python -m sandbox.volume_v6_report "$out" --passes "$passes"
python -m sandbox.volume_experiments "$out" --source "$source_dir" --binary "$binary" --jobs "$jobs"
python -m sandbox.volume_regressions "$out" --binary "$binary" --jobs "$jobs"
python -m sandbox.volume_compare_video "$results" --jobs "$jobs"
python -m sandbox.volume_compare "$results" --assemble --passes "$passes"
python -m sandbox.volume_placement_video "$out/surface" --jobs "$jobs"
python -m sandbox.volume_diagnostic_video "$results" --jobs "$jobs"
for folder in "$results" "$out/surface" "$results/extra"; do
    python -m sandbox.verify_video "$folder"
done
