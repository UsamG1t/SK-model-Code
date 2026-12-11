#!/bin/bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
BATCH=${1:-}
if [[ -z "$BATCH" ]]; then read -r BATCH < "$ROOT/results/polus_cuda_latest_profile_batch.txt"; fi
bash "$ROOT/polus/node/status.sh" "$BATCH"
for result_state in "$BATCH/profiles/"*.profile_state; do
    [[ ! -f "$result_state" ]] || printf '%s: %s\n' "$(basename "$result_state" .profile_state)" "$(cat "$result_state")"
done
