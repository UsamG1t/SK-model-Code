#!/bin/bash
# Ровно один расчёт визуализации; два размера области — два отдельных sbatch.
# Из каталога проекта: sbatch starling/mpi_omp_vis.job.sh 1 1 1
# Четыре MPI-процесса по четыре OpenMP-нити; ресурсы меняются опциями sbatch.
# Затем локально: .skmodel/bin/python scripts/visualize.py data/vis_mpi_omp_1_1_1_job<JOBID>
#SBATCH --job-name=wave_mpi_omp_vis
#SBATCH --time=00:14:00
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=4
#SBATCH --hint=nomultithread
#SBATCH --exclusive
#SBATCH --mem=8G
#SBATCH --output=results/mpi_omp_vis_%j.out
#SBATCH --error=results/mpi_omp_vis_%j.err
set -euo pipefail
[[ -n "${SLURM_JOB_ID:-}" && -n "${SLURM_NTASKS:-}" ]] || {
    echo "error: submit this script with sbatch" >&2; exit 1;
}
[[ $# == 3 ]] || { echo "usage: sbatch $0 Lx Ly Lz" >&2; exit 1; }
ROOT=$SLURM_SUBMIT_DIR
cd "$ROOT"
source "$ROOT/starling/config.sh"

# ---- Настраиваемые параметры визуализации ------------------------------------
N=${N:-128}
STRIDE=${STRIDE:-4}
PERIODS=${PERIODS:-1}
FRAMES=${FRAMES:-200}
EVERY=${EVERY:-2}
# -----------------------------------------------------------------------------
THREADS=${SLURM_CPUS_PER_TASK:-0}
[[ "$SLURM_NTASKS" =~ ^[1-9][0-9]*$ && "$THREADS" =~ ^[1-9][0-9]*$ ]] || {
    echo "error: need positive Slurm tasks and CPUs per task" >&2; exit 1;
}
K=$((FRAMES * EVERY))
LX=$1; LY=$2; LZ=$3
T=$(awk -v lx="$LX" -v ly="$LY" -v lz="$LZ" -v periods="$PERIODS" 'BEGIN {
    pi = atan2(0, -1)
    if (lx == "pi") lx = pi; if (ly == "pi") ly = pi; if (lz == "pi") lz = pi
    at = pi * sqrt(1 / lx^2 + 4 / ly^2 + 9 / lz^2)
    printf "%.17g", periods * 2 * pi / at }')
mkdir -p data
NAME="$ROOT/data/vis_mpi_omp_${LX}_${LY}_${LZ}_job${SLURM_JOB_ID}"
{
    printf 'job_id=%s\nnodes=%s\nprocs=%s\nthreads=%s\nlauncher=%s\n' \
        "$SLURM_JOB_ID" "${SLURM_JOB_NODELIST:-unknown}" "$SLURM_NTASKS" "$THREADS" "$MPI_LAUNCHER"
    date --iso-8601=seconds
    sha256sum ./wave_mpi_omp_vis
} > "$NAME.job.txt"
export OMP_NUM_THREADS="$THREADS" OMP_THREAD_LIMIT="$THREADS" OMP_DYNAMIC=FALSE
export OMP_PLACES=cores OMP_PROC_BIND=close
if [[ "$MPI_LAUNCHER" == hydra ]]; then
    export HYDRA_LAUNCHER_EXTRA_ARGS="${HYDRA_LAUNCHER_EXTRA_ARGS:-} --cpu-bind=none"
    if [[ " $HYDRA_LAUNCHER_EXTRA_ARGS " != *" --external-launcher "* ]]; then
        export HYDRA_LAUNCHER_EXTRA_ARGS="--external-launcher $HYDRA_LAUNCHER_EXTRA_ARGS"
    fi
    unset HYDRA_TOPO_DEBUG
    CMD=("$MPIEXEC" -rmk slurm -launcher slurm)
    CMD+=(-bind-to "core:$THREADS")
    CMD+=(-n "$SLURM_NTASKS" ./wave_mpi_omp_vis)
elif [[ "$MPI_LAUNCHER" == srun ]]; then
    CMD=(srun --ntasks="$SLURM_NTASKS" --cpus-per-task="$THREADS" --cpu-bind=cores)
    if [[ -n "$MPI_TYPE" ]]; then CMD+=(--mpi="$MPI_TYPE"); fi
    CMD+=(./wave_mpi_omp_vis)
else
    echo "error: MPI_LAUNCHER must be hydra or srun" >&2; exit 1
fi
{
    printf 'command='; printf '%q ' "${CMD[@]}"; printf '\n'
    printf 'OMP_PLACES=%s\nOMP_PROC_BIND=%s\nHYDRA_LAUNCHER_EXTRA_ARGS=%s\n' \
        "$OMP_PLACES" "$OMP_PROC_BIND" "${HYDRA_LAUNCHER_EXTRA_ARGS:-}"
} >> "$NAME.job.txt"
"${CMD[@]}" "$N" "$LX" "$LY" "$LZ" "$T" "$K" "$NAME" "$EVERY" "$STRIDE"
echo "Saved: $NAME.txt, ${NAME}_u.bin, ${NAME}_err.bin"
