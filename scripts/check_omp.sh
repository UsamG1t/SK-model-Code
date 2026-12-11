#!/bin/bash
# Проверка OpenMP-версии: погрешность wave_omp при разном числе нитей (в т.ч. нечётном)
# должна совпадать с wave_seq во всех напечатанных знаках.
#
#   scripts/check_omp.sh <метка> [нити]
# Результат: results/<метка>_check_omp_<дата-время>.txt; код выхода 1, если есть расхождения.

LABEL=${1:-local}
THREADS=${2:-"1 2 3 4 5 7 8"}

mkdir -p results
OUT=results/${LABEL}_check_omp_$(date +%Y%m%d_%H%M%S).txt
echo "# host=$(hostname) date=$(date '+%F %T') threads=\"$THREADS\"" > "$OUT"

fail=0
# Наборы аргументов: N Lx Ly Lz T K (в т.ч. N не делится на число нитей, разные L)
for ARGS in "64 1 1 1 0.2 80" "50 1 2 3 0.1 40" "128 pi pi pi 0.02 20"; do
    ref=$(./wave_seq $ARGS | grep -o 'err_max=[^ ]* err_final=[^ ]*')
    for NT in $THREADS; do
        got=$(OMP_NUM_THREADS=$NT ./wave_omp $ARGS | grep -o 'err_max=[^ ]* err_final=[^ ]*')
        if [ "$got" == "$ref" ]; then status=OK; else status=DIFF; fail=1; fi
        echo "CHECK args=\"$ARGS\" threads=$NT seq: $ref omp: $got $status" | tee -a "$OUT"
    done
done
echo "saved: $OUT"
exit $fail
