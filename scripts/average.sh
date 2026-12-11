#!/bin/bash
# Усреднение повторных запусков.
# Группирует строки RESULT с одинаковыми параметрами (всё, кроме time, err_max, err_final)
# и выводит среднее время. Погрешность от запуска к запуску не меняется (расчёт
# детерминирован) — если она вдруг различается, в колонке err_same будет "NO".
#
#   scripts/average.sh <файл_результатов>   →   <файл>_avg.txt

IN=$1
OUT=${IN%.txt}_avg.txt

awk '
/^RESULT/ {
    key = ""; time = ""; err = ""; errf = ""
    for (f = 2; f <= NF; f++) {
        split($f, kv, "=")
        if      (kv[1] == "time")      time = kv[2]
        else if (kv[1] == "err_max")   err  = kv[2]
        else if (kv[1] == "err_final") errf = kv[2]
        else    key = key " " $f
    }
    if (!(key in runs)) { order[++n] = key; err1[key] = err; errf1[key] = errf; same[key] = "yes" }
    runs[key]++
    sum[key] += time
    if (err != err1[key]) same[key] = "NO"
}
END {
    for (i = 1; i <= n; i++) {
        k = order[i]
        printf "AVG%s runs=%d time_avg=%.4f err_max=%s err_final=%s err_same=%s\n",
               k, runs[k], sum[k] / runs[k], err1[k], errf1[k], same[k]
    }
}' "$IN" | tee "$OUT"
echo "saved: $OUT"
