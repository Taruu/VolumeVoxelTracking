#!/usr/bin/env bash
# Compare V8 with V1 and V7 using the shared 369-trial workflow.
set -euo pipefail
export VOLUME_CANDIDATE=v8
exec bash "$(dirname "$0")/volume-v6.sh" "$@"
