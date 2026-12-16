#!/usr/bin/env bash
# Run from the repository root with the Python environment activated.
set -euo pipefail
out=${1:-runs/cmu96-v1}
if (( $# )); then shift; fi
export OPENBLAS_NUM_THREADS=1
cmake --preset release -DPython3_EXECUTABLE="$(command -v python)"
cmake --build --preset release
python -m sandbox.cmu_suite --out "$out" --video "$@"
