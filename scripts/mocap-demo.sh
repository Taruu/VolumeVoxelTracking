#!/usr/bin/env bash
# Run from the repository root with the Python environment activated.
set -euo pipefail
out=${1:-runs/mocap-demo}
if [[ -e "$out" ]]; then
    echo "Choose a new output directory to keep the previous benchmark: $out" >&2
    exit 1
fi
if (( $# )); then shift; fi
export OPENBLAS_NUM_THREADS=1
cmake --preset release -DPython3_EXECUTABLE="$(command -v python)"
cmake --build --preset release
python -m sandbox mocap --layouts near-45 corners-90 --workers 2 \
    --parallel-decode --video --out "$out" "$@"
