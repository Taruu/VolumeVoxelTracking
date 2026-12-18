#!/usr/bin/env bash
# From the project root with the Python environment activated.
set -euo pipefail
candidate=${VOLUME_CANDIDATE:-v6}
case "$candidate" in
    v6) modes=(v1 v5_6 v6) ;;
    v7) modes=(v1 v6 v7) ;;
    v8) modes=(v1 v7 v8) ;;
    v9) modes=(v1 v8 v9) ;;
    *) echo "Choose v6, v7, v8 or v9" >&2; exit 2 ;;
esac
out=${1:-runs/volume-$candidate}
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
declare -A inputs=([calibrated]="${CALIBRATED_INPUTS:-}" [stress]="${STRESS_INPUTS:-}" [diagnostic]="${DIAGNOSTIC_INPUTS:-}")
for suite in calibrated stress diagnostic; do
    if [[ -n "${inputs[$suite]}" ]]; then continue; fi
    inputs[$suite]="$out/$suite"
    python -m sandbox.volume_inputs --source "$source_dir" --out "${inputs[$suite]}" \
        --suite "$suite" --binary "$binary" --jobs "$jobs"
done
python -m sandbox.volume_checks "$source_dir" "${inputs[calibrated]}"
python -m sandbox.volume_runs --candidate "$candidate" --root "$out" --original "$source_dir" --binary "$binary" \
    --calibrated "${inputs[calibrated]}" --stress "${inputs[stress]}" --diagnostic "${inputs[diagnostic]}" --passes "$passes"
results="$out/results"
for suite in original calibrated stress diagnostic; do
    for tracker in "${modes[@]}"; do
        python -m sandbox.volume_bench --stage score --out "$results/$suite/$tracker" --jobs "$jobs"
    done
done
python -m sandbox.volume_placement --stage score --source "$source_dir" --out "$out/surface" \
    --candidate "$candidate" --jobs "$jobs" --baseline "$results"
python -m sandbox.volume_v6_report "$out" --passes "$passes"
if [[ "$candidate" == v7 ]]; then
    python -m sandbox.volume_calibration_controls "$out" --binary "$binary" --jobs "$jobs"
elif [[ "$candidate" == v6 ]]; then
    python -m sandbox.volume_experiments "$out" --source "$source_dir" --binary "$binary" --jobs "$jobs"
    python -m sandbox.volume_regressions "$out" --binary "$binary" --jobs "$jobs"
fi
python -m sandbox.volume_compare_video "$results" --jobs "$jobs"
python -m sandbox.volume_compare "$results" --assemble --passes "$passes"
python -m sandbox.volume_placement_video "$out/surface" --jobs "$jobs"
python -m sandbox.volume_diagnostic_video "$results" --jobs "$jobs"
for folder in "$results" "$out/surface" "$results/extra"; do
    python -m sandbox.verify_video "$folder"
done
