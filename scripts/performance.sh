#!/usr/bin/env bash
# Run from the repository root in an activated virtual environment.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1
python -m sandbox.mocap
python -m sandbox.kinematics
for rate in 30 18; do
    python -m sandbox.sphere_cases --fps "$rate"
    python -m sandbox.paired --fps "$rate" "$@"
    python -m sandbox.paired --fps "$rate" --focus-only "$@"
    if [ "$rate" = 30 ]; then
        python -m sandbox.paired_report --fps "$rate" --video
    else
        python -m sandbox.paired_report --fps "$rate"
    fi
done
