#!/usr/bin/env bash
# Run the three standard suites and the staged surface experiments.
set -euo pipefail
export VOLUME_CANDIDATE=v5
if (( $# == 0 )); then
    set -- runs/volume-v5
fi
exec bash "$(dirname "$0")/volume-v2.sh" "$@"
