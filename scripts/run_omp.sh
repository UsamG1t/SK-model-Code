#!/bin/bash
# Серия прогонов OpenMP-программы: каждая сетка × каждое число нитей × REPEATS повторов.
# Одинаковый на локальной машине и на Polus.
#
#   scripts/run_omp.sh <метка> [сетки] [нити] [повторы]
#   пример: scripts/run_omp.sh local "128 256 512" "1 2 4 6 8 12" 5
#
# Результат:
#   results/<метка>_omp_<дата-время>.txt      все запуски (строки RESULT)
#   results/<метка>_omp_<дата-время>_avg.txt  средние по повторам
#
# Параметры по решению D11: T = 0.02, K = 20 (tau = 0.001).

LABEL=${1:-local}
GRIDS=${2:-"128 256 512"}
THREADS=${3:-"1 2 4 8"}
REPEATS=${4:-5}
T=0.02
K=20

mkdir -p results
OUT=results/${LABEL}_omp_$(date +%Y%m%d_%H%M%S).txt
echo "# host=$(hostname) date=$(date '+%F %T') prog=wave_omp T=$T K=$K threads=\"$THREADS\" repeats=$REPEATS" > "$OUT"

for L in 1 pi; do
    for N in $GRIDS; do
        for NT in $THREADS; do
            for r in $(seq "$REPEATS"); do
                OMP_NUM_THREADS=$NT ./wave_omp "$N" "$L" "$L" "$L" "$T" "$K" | tee -a "$OUT"
            done
        done
    done
done
echo "saved: $OUT"

scripts/average.sh "$OUT"
