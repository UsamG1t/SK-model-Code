#!/bin/bash
#SBATCH --time=00:14:00
# РОВНО ОДИН расчёт. Повторы — отдельные задания из submit.sh.
set -euo pipefail
[[ -n "${SLURM_JOB_ID:-}" && -n "${SLURM_NTASKS:-}" ]] || { echo "error: this script must be submitted with sbatch" >&2; exit 1; }
[[ $# == 2 ]] || { echo "usage: sbatch ... job.sh BATCH_DIR CASE_ID" >&2; exit 1; }
BATCH=$1
CASE=$2
source "$BATCH/config.sh"
ROW=$(awk -F '\t' -v id="$CASE" 'NR>1 && $1==id {print; found++} END {if(found!=1) exit 1}' "$BATCH/experiments.tsv")
IFS=$'\t' read -r CASE MODE N L P THREADS NODES REPEAT T K <<< "$ROW"
[[ "$SLURM_NTASKS" == "$P" && "${SLURM_CPUS_PER_TASK:-1}" == 1 ]] || { echo "error: Slurm allocation differs from experiment" >&2; exit 1; }
[[ "${SLURM_JOB_NUM_NODES:-${SLURM_NNODES:-0}}" == "$NODES" ]] || { echo "error: Slurm node count differs from experiment" >&2; exit 1; }
[[ ! -f "$BATCH/status/$CASE.done" ]] || { echo "error: this experiment already completed" >&2; exit 1; }
failed() {
    rc=$?
    if (( rc != 0 )); then printf '%s %s\n' "$SLURM_JOB_ID" "$rc" > "$BATCH/status/$CASE.failed"; fi
}
trap failed EXIT
export OMP_NUM_THREADS=1
export OMP_DYNAMIC=FALSE
{
    printf 'job_id=%s\ncase_id=%s\nmode=%s\nN=%s\nL=%s\nprocs=%s\nrepeat=%s\n' "$SLURM_JOB_ID" "$CASE" "$MODE" "$N" "$L" "$P" "$REPEAT"
    printf 'nodes=%s\npartition=%s\n' "${SLURM_JOB_NODELIST:-unknown}" "${SLURM_JOB_PARTITION:-unknown}"
    printf 'mpi_launcher=%s\nmpi_type=%s\n' "$MPI_LAUNCHER" "$MPI_TYPE"
    date --iso-8601=seconds
    hostname
} > "$BATCH/metadata/$CASE.$SLURM_JOB_ID.txt"
case "$MODE" in
    seq) CMD=(srun --mpi=none --ntasks=1 --cpus-per-task=1 --cpu-bind=cores "$BATCH/bin/wave_seq") ;;
    mpi)
        if [[ "$MPI_LAUNCHER" == hydra ]]; then
            # Hydra запускает свои процессы через Slurm, не через ssh/fork на head.
            export HYDRA_LAUNCHER_EXTRA_ARGS="${HYDRA_LAUNCHER_EXTRA_ARGS:-} --cpu-bind=none"
            CMD=("$MPIEXEC" -rmk slurm -launcher slurm)
            if [[ -n "$HYDRA_BIND_TO" ]]; then CMD+=(-bind-to "$HYDRA_BIND_TO"); fi
            CMD+=(-n "$P" "$BATCH/bin/wave_mpi")
        else
            CMD=(srun --ntasks="$P" --cpus-per-task=1 --cpu-bind=cores)
            if [[ -n "$MPI_TYPE" ]]; then CMD+=(--mpi="$MPI_TYPE"); fi
            CMD+=("$BATCH/bin/wave_mpi")
        fi ;;
    *) echo "error: unsupported program: $MODE" >&2; exit 1 ;;
esac
RAW="$BATCH/raw/$CASE.$SLURM_JOB_ID.txt"
"${CMD[@]}" "$N" "$L" "$L" "$L" "$T" "$K" > "$RAW"
# Проверяем, что запущен именно требуемый расчёт. В частности, обнаруживаем
# ошибочную MPI-конфигурацию, при которой вместо P рангов получаются P singleton.
awk -v mode="$MODE" -v n="$N" -v l="$L" -v p="$P" -v t="$T" -v k="$K" '
function abs(x) {return x<0 ? -x : x}
function number(x) {return x ~ /^[+]?[0-9]+([.][0-9]*)?([eE][+-]?[0-9]+)?$/}
/^RESULT / {
    count++; line=$0
    for(i=2;i<=NF;i++) {split($i,a,"="); v[a[1]]=a[2]}
}
END {
    length_value=(l=="pi" ? atan2(0,-1) : l+0)
    if(count!=1 || v["prog"]!=mode || v["N"]!=n || v["procs"]!=p || v["threads"]!=1 || v["K"]!=k) exit 1
    if(abs(v["Lx"]-length_value)>0.00000051 || abs(v["Ly"]-length_value)>0.00000051 || abs(v["Lz"]-length_value)>0.00000051) exit 1
    if(!number(v["T"]) || abs(v["T"]-t)>abs(t)*0.00001) exit 1
    if(!number(v["time"]) || !number(v["err_max"]) || !number(v["err_final"])) exit 1
    print line
}' "$RAW" > "$BATCH/data/$CASE.tmp"
mv "$BATCH/data/$CASE.tmp" "$BATCH/data/$CASE.txt"
cat "$BATCH/data/$CASE.txt"
printf '%s\n' "$SLURM_JOB_ID" > "$BATCH/status/$CASE.done.tmp"
mv "$BATCH/status/$CASE.done.tmp" "$BATCH/status/$CASE.done"
