#!/bin/bash
# Локальная визуализация MPI; на Скворце расчёт запускается через starling/mpi_vis.job.sh.
#   scripts/run_mpi_vis.sh [--compute-only|--render-only]
# Один расчёт на вариант области (D27); время mpi_vis не используется в таблицах.
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"

# ---- Настраиваемые параметры -------------------------------------------------
PROCS=${PROCS:-4}
N=${N:-128}
STRIDE=${STRIDE:-4}
PERIODS=${PERIODS:-1}
FRAMES=${FRAMES:-200}
EVERY=${EVERY:-2}
CASES=("1 1 1" "pi pi pi")
PYTHON=${PYTHON:-.skmodel/bin/python}
MPIEXEC=${MPIEXEC:-mpirun}
MPIEXEC_FLAGS=${MPIEXEC_FLAGS-"--use-hwthread-cpus --bind-to hwthread"}
# -----------------------------------------------------------------------------
MODE=${1:-all}
[[ $# -le 1 && "$MODE" =~ ^(all|--compute-only|--render-only)$ ]] || {
    echo "usage: $0 [--compute-only|--render-only]" >&2; exit 1;
}
read -r -a MPI_FLAGS <<< "$MPIEXEC_FLAGS"
if [[ "$MODE" != --render-only ]]; then
    [[ "$PROCS" =~ ^[1-9][0-9]*$ ]] && (( PROCS <= $(nproc) )) || {
        echo "error: PROCS must fit available logical CPUs" >&2; exit 1;
    }
    [[ -x ./wave_mpi_vis ]] || { echo "error: run make wave_mpi_vis" >&2; exit 1; }
fi
K=$((FRAMES * EVERY))
mkdir -p data
for LS in "${CASES[@]}"; do
    read -r LX LY LZ <<< "$LS"
    NAME=data/vis_mpi_${LX}_${LY}_${LZ}
    if [[ "$MODE" != --render-only ]]; then
        T=$(awk -v lx="$LX" -v ly="$LY" -v lz="$LZ" -v periods="$PERIODS" 'BEGIN {
            pi = atan2(0, -1)
            if (lx == "pi") lx = pi; if (ly == "pi") ly = pi; if (lz == "pi") lz = pi
            at = pi * sqrt(1 / lx^2 + 4 / ly^2 + 9 / lz^2)
            printf "%.17g", periods * 2 * pi / at }')
        "$MPIEXEC" "${MPI_FLAGS[@]}" -n "$PROCS" ./wave_mpi_vis \
            "$N" "$LX" "$LY" "$LZ" "$T" "$K" "$NAME" "$EVERY" "$STRIDE"
    fi
    if [[ "$MODE" != --compute-only ]]; then
        "$PYTHON" scripts/visualize.py "$NAME"
    fi
done
