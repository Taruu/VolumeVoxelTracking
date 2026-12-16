#!/usr/bin/env bash
# Run from the repository root with the Python environment activated.
set -euo pipefail
out=${1:-runs/voxel-v1}
if (( $# )); then shift; fi
export OPENBLAS_NUM_THREADS=1
cmake --preset release -DPython3_EXECUTABLE="$(command -v python)"
cmake --build --preset release
ctest --preset release
python -m sandbox.voxel_bench --out "$out" "$@"
