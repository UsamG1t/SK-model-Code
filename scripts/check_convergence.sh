#!/bin/bash
# Проверка второго порядка точности: при N -> 2N и tau -> tau/2 погрешность
# должна убывать примерно в 4 раза. T = 0.2 фиксировано, K растёт вместе с N.
# Результат: results/<метка>_convergence_<дата-время>.txt
#
#   scripts/check_convergence.sh <метка>

LABEL=${1:-local}
T=0.2

mkdir -p results
OUT=results/${LABEL}_convergence_$(date +%Y%m%d_%H%M%S).txt
echo "# host=$(hostname) date=$(date '+%F %T') T=$T, K = 40*N/32" > "$OUT"

# Размеры области: два табличных случая и случай с разными hx, hy, hz.
for LS in "1 1 1" "pi pi pi" "1 2 3"; do
    prev=""
    for N in 32 64 128 256; do
        K=$((40 * N / 32))
        line=$(./wave_seq "$N" $LS "$T" "$K")
        err=$(echo "$line" | sed 's/.*err_max=\([^ ]*\).*/\1/')
        ratio=$([ -n "$prev" ] && awk "BEGIN { printf \"%.3f\", $prev / $err }" || echo "-")
        echo "$line ratio=$ratio" | tee -a "$OUT"
        prev=$err
    done
done
echo "saved: $OUT"
