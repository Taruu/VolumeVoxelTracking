#!/usr/bin/env bash
# Compare V9 with V1 and V8 using the shared 369-trial workflow.
set -euo pipefail
export VOLUME_CANDIDATE=v9
exec bash "$(dirname "$0")/volume-v6.sh" "$@"
