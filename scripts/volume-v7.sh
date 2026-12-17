#!/usr/bin/env bash
# Keep the V6 controls and V7 candidate on the same input streams.
set -euo pipefail
export VOLUME_CANDIDATE=v7
exec bash "$(dirname "$0")/volume-v6.sh" "$@"
