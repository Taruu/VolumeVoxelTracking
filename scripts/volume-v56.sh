#!/usr/bin/env bash
# Run the three standard suites and the surface voxel admission and cooperation experiments.
set -euo pipefail
export VOLUME_CANDIDATE=v5_6
if (( $# == 0 )); then
    set -- runs/volume-v56
fi
exec bash "$(dirname "$0")/volume-v2.sh" "$@"
