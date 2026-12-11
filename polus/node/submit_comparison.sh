#!/bin/bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
NEW=0; RESUME=0; ARGS=()
while (($#)); do
    case "$1" in
        --new) NEW=1; shift;;
        --resume) RESUME=1; ARGS+=("$1" "$2"); shift 2;;
        *) ARGS+=("$1"); shift;;
    esac
done
(( !NEW || !RESUME )) || { echo 'error: --new conflicts with --resume' >&2; exit 1; }
POINTER="$ROOT/results/polus_comparison_latest_batch.txt"
if (( !NEW && !RESUME )) && [[ -s "$POINTER" ]]; then
    read -r BATCH < "$POINTER"
    [[ -d "$BATCH" ]] || { echo 'error: latest comparison directory missing; use --resume PATH or --new' >&2; exit 1; }
    ARGS=(--resume "$BATCH" ${ARGS[@]+"${ARGS[@]}"})
fi
exec bash "$ROOT/polus/node/submit.sh" --comparison ${ARGS[@]+"${ARGS[@]}"}
