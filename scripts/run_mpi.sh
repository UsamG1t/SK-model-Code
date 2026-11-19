#!/bin/bash
# Локальная табличная серия MPI: сетки × процессы × повторы (этап 3).
#   scripts/run_mpi.sh <метка> [сетки] [процессы] [повторы]
#   scripts/run_mpi.sh local "128 256 512" "1 2 4 8 12" 5
# MPIEXEC и MPIEXEC_FLAGS можно задать через окружение.
# По умолчанию Open MPI использует логические CPU, включая SMT, без oversubscribe.
# Вывод сохраняется в results/<метка>_mpi_<дата>.txt и ..._avg.txt.

set -euo pipefail

LABEL=${1:-local}
GRIDS=${2:-"128 256 512"}
PROCS=${3:-"1 2 4 8 12"}
REPEATS=${4:-5}
MPIEXEC=${MPIEXEC:-mpirun}
MPIEXEC_FLAGS=${MPIEXEC_FLAGS-"--use-hwthread-cpus --bind-to hwthread"}
read -r -a MPI_FLAGS <<< "$MPIEXEC_FLAGS"
T=0.02
K=20

# Если датчик питания есть, замеры разрешены только от сети (D39).
check_power() {
    local supply type online has_mains=0 on_mains=0
    for supply in /sys/class/power_supply/*; do
        if [[ -f "$supply/type" ]]; then
            read -r type < "$supply/type"
            if [[ "$type" == Mains ]]; then
                has_mains=1
                read -r online < "$supply/online"
                if [[ "$online" == 1 ]]; then on_mains=1; fi
            fi
        fi
    done
    if (( has_mains && !on_mains )); then
        echo "error: measurements require mains power (D39)" >&2
        return 1
    fi
}

if [[ ! "$REPEATS" =~ ^[1-9][0-9]*$ ]]; then
    echo "error: repeats must be a positive integer" >&2
    exit 1
fi
for NP in $PROCS; do
    if [[ ! "$NP" =~ ^[1-9][0-9]*$ ]] || (( NP > $(nproc) )); then
        echo "error: process counts must be positive and fit available logical CPUs" >&2
        exit 1
    fi
done
check_power
mkdir -p results
OUT=results/${LABEL}_mpi_$(date +%Y%m%d_%H%M%S).txt
echo "# host=$(hostname) date=$(date '+%F %T') prog=wave_mpi T=$T K=$K grids=\"$GRIDS\" procs=\"$PROCS\" repeats=$REPEATS" > "$OUT"
echo "# launcher=$MPIEXEC flags=\"$MPIEXEC_FLAGS\" logical_cpus=$(nproc)" >> "$OUT"
"$MPIEXEC" --version >> "$OUT" 2>&1

for L in 1 pi; do
    for N in $GRIDS; do
        for NP in $PROCS; do
            for ((r = 1; r <= REPEATS; r++)); do
                check_power
                "$MPIEXEC" "${MPI_FLAGS[@]}" -n "$NP" ./wave_mpi "$N" "$L" "$L" "$L" "$T" "$K" 2>&1 | tee -a "$OUT"
                check_power
            done
        done
    done
done
echo "saved: $OUT"
scripts/average.sh "$OUT"
