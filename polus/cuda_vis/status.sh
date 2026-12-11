#!/bin/bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
BATCH=${1:-}
if [[ -z "$BATCH" ]]; then read -r BATCH < "$ROOT/results/polus_cuda_vis_latest_batch.txt"; fi
exec bash "$ROOT/polus/node/status.sh" "$BATCH"
