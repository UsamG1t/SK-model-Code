#!/bin/bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
SCOPE=node_transfer_timing
if [[ "${1:-}" == --mpi-cuda ]];then SCOPE=cuda_mpi_tuning;shift;fi
BATCH=${1:-}
if [[ -z "$BATCH" ]];then read -r BATCH < "$ROOT/results/polus_${SCOPE}_latest_batch.txt";fi
exec bash "$ROOT/polus/node/status.sh" "$BATCH"
