#!/usr/bin/env bash
# Same inputs and validation as the V2/V3 suite, with V4 and a recovery control.
set -euo pipefail
export VOLUME_CANDIDATE=v4
if (( $# == 0 )); then
    set -- runs/volume-v4
fi
exec bash "$(dirname "$0")/volume-v2.sh" "$@"
