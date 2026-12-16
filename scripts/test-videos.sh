#!/usr/bin/env bash
# From the repository root with the Python environment activated.
set -euo pipefail
out=${1:-runs/test-videos}
if (( $# > 1 )) || [[ -e "$out" ]]; then
    echo "Usage: bash scripts/test-videos.sh [fresh-output-directory]" >&2
    exit 2
fi
export OPENBLAS_NUM_THREADS=1
cmake --preset release -DPython3_EXECUTABLE="$(command -v python)"
cmake --build --preset release
ctest --preset release

# Score before replaying markers. Keep video encoding outside the timed runs.
python -m sandbox.voxel_bench --out "$out/voxels" --stage replay
python -m sandbox.voxel_bench --out "$out/voxels" --stage score
python -m sandbox.volume_bench --source "$out/voxels" --out "$out/markers"
python -m sandbox.voxel_bench --out "$out/voxels" --stage video
python -m sandbox.fullbody_video --out "$out/fullbody"
for run in markers voxels fullbody; do
    python -m sandbox.verify_video "$out/$run"
done
