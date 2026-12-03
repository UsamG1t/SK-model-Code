#!/bin/bash
# Локальная табличная серия MPI + OpenMP: сетки × процессы × повторы (этап 4).
#   scripts/run_mpi_omp.sh <метка> [сетки] [процессы] [нити] [повторы]
#   scripts/run_mpi_omp.sh local "128 256 512" "1 2" 4 5
# MPIEXEC и MPIEXEC_FLAGS можно задать через окружение.
# По умолчанию Open MPI использует логические CPU, включая SMT, без oversubscribe.
# Вывод сохраняется в results/<метка>_mpi_omp_<дата>.txt и ..._avg.txt.

set -euo pipefail

LABEL=${1:-local}
GRIDS=${2:-"128 256 512"}
PROCS=${3:-"1 2"}
THREADS=${4:-4}
REPEATS=${5:-5}
MPIEXEC=${MPIEXEC:-mpirun}
MPIEXEC_FLAGS=${MPIEXEC_FLAGS-"--use-hwthread-cpus --map-by slot:PE=$THREADS --bind-to hwthread"}
read -r -a MPI_FLAGS <<< "$MPIEXEC_FLAGS"
CPU_COUNT=$(env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc)
T=0.02
K=20
export OMP_NUM_THREADS="$THREADS" OMP_THREAD_LIMIT="$THREADS" OMP_DYNAMIC=FALSE
export OMP_PLACES=threads OMP_PROC_BIND=close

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

if [[ ! "$THREADS" =~ ^[1-9][0-9]*$ ]]; then
    echo "error: threads must be a positive integer" >&2; exit 1
fi
if [[ ! "$REPEATS" =~ ^[1-9][0-9]*$ ]]; then
    echo "error: repeats must be a positive integer" >&2
    exit 1
fi
for NP in $PROCS; do
    if [[ ! "$NP" =~ ^[1-9][0-9]*$ ]] || (( NP * THREADS > CPU_COUNT )); then
        echo "error: processes * threads must fit available logical CPUs" >&2
        exit 1
    fi
done
check_power
mkdir -p results
OUT=results/${LABEL}_mpi_omp_$(date +%Y%m%d_%H%M%S).txt
echo "# host=$(hostname) date=$(date '+%F %T') prog=wave_mpi_omp threads=$THREADS T=$T K=$K grids=\"$GRIDS\" procs=\"$PROCS\" repeats=$REPEATS" > "$OUT"
echo "# launcher=$MPIEXEC flags=\"$MPIEXEC_FLAGS\" logical_cpus=$CPU_COUNT" >> "$OUT"
"$MPIEXEC" --version >> "$OUT" 2>&1

for L in 1 pi; do
    for N in $GRIDS; do
        for NP in $PROCS; do
            for ((r = 1; r <= REPEATS; r++)); do
                check_power
                "$MPIEXEC" "${MPI_FLAGS[@]}" -n "$NP" ./wave_mpi_omp "$N" "$L" "$L" "$L" "$T" "$K" 2>&1 | tee -a "$OUT"
                check_power
            done
        done
    done
done
echo "saved: $OUT"
scripts/average.sh "$OUT"
