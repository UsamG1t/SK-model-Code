#!/bin/bash
# Серия прогонов последовательной программы. Одинаковый на локальной машине и на Polus.
# Каждая точка (L, N) запускается REPEATS раз; затем считается среднее (scripts/average.sh).
#
#   scripts/run_seq.sh <метка> [сетки] [повторы]
#   пример: scripts/run_seq.sh local "128 256 512" 5
#
# Результат:
#   results/<метка>_seq_<дата-время>.txt      все запуски (строки RESULT)
#   results/<метка>_seq_<дата-время>_avg.txt  средние по повторам
#
# Параметры по решению D11: T = 0.02, K = 20 (tau = 0.001).

LABEL=${1:-local}
GRIDS=${2:-"128 256 512"}
REPEATS=${3:-5}
T=0.02
K=20

mkdir -p results
OUT=results/${LABEL}_seq_$(date +%Y%m%d_%H%M%S).txt
echo "# host=$(hostname) date=$(date '+%F %T') prog=wave_seq T=$T K=$K repeats=$REPEATS" > "$OUT"

for L in 1 pi; do
    for N in $GRIDS; do
        for r in $(seq "$REPEATS"); do
            ./wave_seq "$N" "$L" "$L" "$L" "$T" "$K" | tee -a "$OUT"
        done
    done
done
echo "saved: $OUT"

scripts/average.sh "$OUT"
