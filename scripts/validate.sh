#!/usr/bin/env bash
# Run from the repository root with the Python environment activated.
set -euo pipefail
out=${1:-runs/validation}
cmake --preset release -DPython3_EXECUTABLE="$(command -v python)"
cmake --build --preset release
ctest --preset release
build/release/benchmark
python -m sandbox run --suite stress --cases count-1 count-3 count-6 count-10 count-20 --out "$out/counts" --resume
python -m sandbox run --suite camera-sweep --cases 'resolution-[320,180]' 'resolution-[640,360]' 'resolution-[960,540]' 'resolution-[1280,720]' 'resolution-[1920,1080]' --out "$out/resolution" --resume
python -m sandbox run --suite regression --modes persistent hybrid --out "$out/motion" --resume
python -m sandbox run --suite smoke --out "$out/smoke" --resume
for suite in camera-sweep algorithm-sweep robustness; do
    python -m sandbox run --suite "$suite" --config configs/quick.json --out "$out/quick-$suite" --resume
done
python scripts/summary.py "$out"
