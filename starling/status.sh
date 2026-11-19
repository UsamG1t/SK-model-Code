#!/bin/bash
# Диагностика постановки и уже принятых Slurm-заданий; расчёты не запускает.
#   starling/status.sh [BATCH_DIR]
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
BATCH=${1:-}
if [[ -z "$BATCH" && -f "$ROOT/results/starling_latest_batch.txt" ]]; then
    read -r BATCH < "$ROOT/results/starling_latest_batch.txt"
fi
if [[ -z "$BATCH" ]]; then
    for candidate in "$ROOT"/results/starling_mpi_*/; do
        [[ -d "$candidate" ]] || continue
        if [[ -z "$BATCH" || "$candidate" -nt "$BATCH" ]]; then BATCH=$candidate; fi
    done
fi
[[ -n "$BATCH" && -f "$BATCH/jobs.tsv" ]] || { echo "usage: $0 BATCH_DIR (directory with jobs.tsv)" >&2; exit 1; }
BATCH=$(realpath -- "$BATCH")
echo "Batch: $BATCH"
echo "Expected: $(( $(wc -l < "$BATCH/experiments.tsv") - 1 )); accepted JobIDs: $(( $(wc -l < "$BATCH/jobs.tsv") - 1 ))"
if [[ -f "$BATCH/submission.state" ]]; then
    printf 'Last recorded submission state: '; cat "$BATCH/submission.state"
fi
if [[ -f "$BATCH/submission.pid" ]]; then
    read -r PID < "$BATCH/submission.pid"
    if [[ "$PID" =~ ^[0-9]+$ ]] && kill -0 "$PID" 2>/dev/null; then
        echo "Recorded PID $PID is present (see state/log for completion)."
    else
        echo "Submission process is not present; accepted Slurm jobs have a separate lifecycle."
    fi
fi
if [[ -s "$BATCH/metadata/submission_pending.txt" ]]; then
    printf 'Unconfirmed sbatch receipt: '; cat "$BATCH/metadata/submission_pending.txt"
fi
DONE_COUNT=0
FAILED_COUNT=0
for file in "$BATCH"/status/*.done; do [[ ! -f "$file" ]] || DONE_COUNT=$((DONE_COUNT+1)); done
for file in "$BATCH"/status/*.failed; do [[ ! -f "$file" ]] || FAILED_COUNT=$((FAILED_COUNT+1)); done
echo "Local markers: done=$DONE_COUNT failed=$FAILED_COUNT"
echo "Solver results: $BATCH/data; errors: $BATCH/logs/*.err"
if [[ -f "$BATCH/submission.log" ]]; then
    echo "Last submission log lines:"
    tail -n 12 "$BATCH/submission.log"
fi
IDS=$(awk -F '\t' 'NR>1 {print $2}' "$BATCH/jobs.tsv" | paste -sd, -)
if [[ -z "$IDS" ]]; then
    echo "No accepted JobIDs were recorded. Inspect submission.log or the original terminal output."
    exit 0
fi
mkdir -p "$BATCH/metadata"
if command -v squeue >/dev/null; then
    echo "Current queue (empty queue does not establish how the jobs ended):"
    if squeue --jobs="$IDS" --format='%.18i %.45j %.12T %.10M %R' > "$BATCH/metadata/squeue_latest.txt" 2>&1; then
        cat "$BATCH/metadata/squeue_latest.txt"
    else
        cat "$BATCH/metadata/squeue_latest.txt" >&2
    fi
fi
NAME=$(basename -- "$BATCH")
SINCE=1970-01-01
if [[ "$NAME" =~ _([0-9]{4})([0-9]{2})([0-9]{2})_ ]]; then
    SINCE=${BASH_REMATCH[1]}-${BASH_REMATCH[2]}-${BASH_REMATCH[3]}
fi
if command -v sacct >/dev/null; then
    echo "Accounting since $SINCE (includes completed/failed jobs):"
    if sacct --starttime="$SINCE" --jobs="$IDS" --allocations \
        --format=JobID,JobName%45,State,ExitCode,Elapsed,NodeList > "$BATCH/metadata/sacct_latest.txt" 2>&1; then
        cat "$BATCH/metadata/sacct_latest.txt"
    else
        cat "$BATCH/metadata/sacct_latest.txt" >&2
        echo "Accounting is unavailable here; use job .err logs and scontrol show job JOB_ID while retained." >&2
    fi
else
    echo "sacct not available here. Run this script on the cluster for Slurm accounting."
fi
