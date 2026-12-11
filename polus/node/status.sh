#!/bin/bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
BATCH=${1:-}
if [[ -z "$BATCH" ]]; then read -r BATCH < "$ROOT/results/polus_node_latest_batch.txt"; fi
echo "Batch: $BATCH"
echo "Expected=$(( $(wc -l < "$BATCH/experiments.tsv")-1 )) accepted=$(( $(wc -l < "$BATCH/jobs.tsv")-1 ))"
if [[ -f "$BATCH/submission.state" ]]; then cat "$BATCH/submission.state"; fi
DONE=0; FAILED=0
for f in "$BATCH/status/"*.done; do [[ ! -f "$f" ]] || DONE=$((DONE+1)); done
for f in "$BATCH/status/"*.failed; do [[ ! -f "$f" ]] || FAILED=$((FAILED+1)); done
echo "done=$DONE failed=$FAILED"
if [[ -s "$BATCH/metadata/submission_pending.txt" ]]; then echo 'Unconfirmed bsub receipt:'; cat "$BATCH/metadata/submission_pending.txt"; fi
if [[ -f "$BATCH/submission.log" ]]; then tail -n 10 "$BATCH/submission.log"; fi
if command -v bjobs >/dev/null; then
    echo 'Global user queue (may include jobs from other batches):'
    bjobs -a -u "$(id -un)" || true
fi
echo 'For older completed jobs: bhist -l JOB_ID (IDs are in jobs.tsv).'
echo "Completed results: $BATCH/data; profiler diagnostics: $BATCH/profiles"
