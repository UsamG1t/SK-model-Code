#!/bin/bash
set -euo pipefail
[[ -n "${LSB_JOBID:-}" ]] || { echo 'error: submit through LSF' >&2; exit 1; }
BATCH=$1; CASE=$2
source "$BATCH/config.sh"
source "$BATCH/visualization_config.sh"
ROW=$(awk -F '\t' -v id="$CASE" 'NR>1&&$1==id{print;n++} END{if(n!=1)exit 1}' "$BATCH/experiments.tsv")
IFS=$'\t' read -r CASE KIND MODE N L P THREADS GPUS BLOCK REPEAT T K <<< "$ROW"
read -r HOST SLOTS EXTRA <<< "${LSB_MCPU_HOSTS:-}"
[[ "$SLOTS" == 20 && -n "$HOST" && -z "${EXTRA:-}" && ( -z "$TARGET_HOST" || "$HOST" == "$TARGET_HOST" ) ]] || {
    echo 'error: expected one full20-slot target node' >&2; exit 1;
}
[[ ! -e "$BATCH/status/$CASE.done" ]] || { echo 'error: visual case already completed' >&2; exit 1; }
failed() { local rc=$?; if ((rc)); then printf '%s %s\n' "$LSB_JOBID" "$rc" > "$BATCH/status/$CASE.failed"; fi; }
trap failed EXIT
[[ "$KIND" == visualization && "$MODE" == cuda_vis && "$P" == 1 && "$THREADS" == 1 && "$REPEAT" == 1 ]] || exit 1
PREFIX="$BATCH/data/$CASE"
META="$BATCH/metadata/$CASE.$LSB_JOBID.txt"
{
    date --iso-8601=seconds; hostname
    printf 'job_id=%s\ncase_id=%s\nhost=%s\nslots=%s\nCUDA_VISIBLE_DEVICES=%s\n' "$LSB_JOBID" "$CASE" "$HOST" "$SLOTS" "${CUDA_VISIBLE_DEVICES:-unset}"
    nvidia-smi -L
} > "$META" 2>&1
export OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 OMP_DYNAMIC=FALSE CUDA_BLOCK_THREADS="$BLOCK"
CMD=("$BATCH/bin/wave_cuda_vis" "$N" "$L" "$L" "$L" "$T" "$K" "$PREFIX" "$EVERY" "$STRIDE" "$GPUS")
{ printf 'command='; printf '%q ' "${CMD[@]}"; printf '\n'; } >> "$META"
"${CMD[@]}" > "$BATCH/raw/$CASE.$LSB_JOBID.txt"
grep -q '^RESULT prog=cuda_vis ' "$BATCH/raw/$CASE.$LSB_JOBID.txt"
for suffix in .txt _u.bin _err.bin; do [[ -s "$PREFIX$suffix" ]] || { echo 'error: visualization output missing' >&2; exit 1; }; done
sha256sum "$PREFIX.txt" "${PREFIX}_u.bin" "${PREFIX}_err.bin" > "$BATCH/metadata/$CASE.fields.sha256"
printf '%s\n' "$LSB_JOBID" > "$BATCH/status/$CASE.done"
