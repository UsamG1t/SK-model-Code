#!/bin/bash
# Визуализация OpenMP: расчёт с сохранением данных и построение GIF.
# Для каждого размера области: ./wave_omp_vis → data/vis_omp_<имя>_*.bin, .txt → scripts/visualize.py → GIF.
#
#   OMP_NUM_THREADS=4 scripts/run_omp_vis.sh
#
# Один прогон на вариант: расчёт детерминирован, повторы дают те же значения (O18).

# ---- Настраиваемые параметры -------------------------------------------------
THREADS=${OMP_NUM_THREADS:-4}  # число нитей OpenMP
N=128            # сетка расчёта (интервалов по оси)
STRIDE=4         # сохранять каждый STRIDE-й узел: (N/STRIDE + 1)^3 = 33^3 ≈ 36 тыс. точек
PERIODS=1        # сколько периодов колебания 2π/a_t моделировать
FRAMES=200       # число кадров анимации (длительность = FRAMES / FPS в visualize.py)
EVERY=2          # шагов по времени на кадр; K = FRAMES * EVERY
CASES=("1 1 1" "pi pi pi")   # размеры области Lx Ly Lz
PYTHON=.skmodel/bin/python
# ------------------------------------------------------------------------------

K=$((FRAMES * EVERY))
mkdir -p data

for LS in "${CASES[@]}"; do
    read -r LX LY LZ <<< "$LS"
    # T = PERIODS * 2π / a_t,  a_t = π sqrt(1/Lx² + 4/Ly² + 9/Lz²)
    T=$(awk -v lx="$LX" -v ly="$LY" -v lz="$LZ" -v periods="$PERIODS" 'BEGIN {
        pi = atan2(0, -1)
        if (lx == "pi") lx = pi; if (ly == "pi") ly = pi; if (lz == "pi") lz = pi
        at = pi * sqrt(1 / lx^2 + 4 / ly^2 + 9 / lz^2)
        printf "%.17g", periods * 2 * pi / at }')
    NAME=data/vis_omp_${LX}_${LY}_${LZ}
    OMP_NUM_THREADS="$THREADS" OMP_DYNAMIC=FALSE ./wave_omp_vis "$N" $LS "$T" "$K" "$NAME" "$EVERY" "$STRIDE" || exit 1
    "$PYTHON" scripts/visualize.py "$NAME" || exit 1
done
