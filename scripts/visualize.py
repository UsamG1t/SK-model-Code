"""GIF-анимации u и погрешности u - u_a по данным CPU/CUDA-копий для визуализации.

    python scripts/visualize.py data/vis_1_1_1     →   data/vis_1_1_1_u.gif, data/vis_1_1_1_err.gif

Читает <префикс>.txt (параметры), <префикс>_u.bin и <префикс>_err.bin (кадры float32).
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

# ---- Настраиваемые параметры -------------------------------------------------
FPS = 20               # кадров в секунду; длительность = число кадров / FPS
CMAP = "coolwarm"      # цветовая карта: синий < 0 < красный
ALPHA_MIN = 0.02       # прозрачность точек со значением около 0 (почти невидимы)
ALPHA_MAX = 0.7        # прозрачность точек с максимальным |значением|
POINT_SIZE = 8         # размер точки
MARK_STEP = 4          # непрозрачные «шарики»: каждая MARK_STEP-я точка по каждой оси (0 — без шариков)
MARK_SIZE = 18         # размер шарика
MARK_EDGE = "0.25"     # цвет обводки шарика (серый)
MARK_EDGE_WIDTH = 0.4  # толщина обводки
FIGSIZE = (6, 5)       # размер картинки, дюймы
DPI = 80               # пикселей на дюйм
ELEV = 25              # угол камеры по вертикали, градусы
AZIM_START = -60       # начальный угол камеры по горизонтали, градусы
AZIM_TURN = 90         # на сколько градусов камера повернётся за анимацию (0 — неподвижна)
# ------------------------------------------------------------------------------


def read_header(path):
    """Файл key=value → словарь; layers — список целых."""
    h = {}
    for line in open(path):
        key, value = line.strip().split("=", 1)
        h[key] = value
    h["layers"] = [int(n) for n in h["layers"].split()]
    return h


def animate(frames, h, vmax, title, out_path):
    """frames: массив (кадры, P, P, P); цвет и прозрачность точки — по значению."""
    if vmax == 0:
        vmax = 1.0  # постоянное нулевое поле не должно давать деление на ноль
    P = int(h["P"])
    Lx, Ly, Lz = float(h["Lx"]), float(h["Ly"]), float(h["Lz"])
    tau = float(h["tau"])
    x, y, z = np.meshgrid(np.linspace(0, Lx, P), np.linspace(0, Ly, P),
                          np.linspace(0, Lz, P), indexing="ij")
    # Узлы для шариков: каждая MARK_STEP-я точка по каждой оси, со сдвигом на полшага —
    # только внутри области (на гранях x, z значение всегда 0, шарики там были бы белыми)
    marks = np.zeros((P, P, P), dtype=bool)
    if MARK_STEP > 0:
        s = slice(MARK_STEP // 2, None, MARK_STEP)
        marks[s, s, s] = True
    marks = marks.ravel()
    x, y, z = x.ravel(), y.ravel(), z.ravel()

    cmap = plt.get_cmap(CMAP)
    norm = plt.Normalize(-vmax, vmax)

    fig = plt.figure(figsize=FIGSIZE, dpi=DPI)
    ax = fig.add_subplot(projection="3d")
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, shrink=0.7, pad=0.12)

    def draw(m):
        values = frames[m].ravel()
        colors = cmap(norm(values))
        colors[:, 3] = ALPHA_MIN + (ALPHA_MAX - ALPHA_MIN) * np.minimum(np.abs(values) / vmax, 1)
        ax.clear()
        ax.computed_zorder = False   # слои рисуются в порядке zorder: облако, затем шарики поверх
        ax.scatter(x, y, z, c=colors, s=POINT_SIZE, depthshade=False, edgecolors="none", zorder=1)
        # Шарики: тот же цвет, без прозрачности, с обводкой
        ax.scatter(x[marks], y[marks], z[marks], c=cmap(norm(values[marks])), s=MARK_SIZE,
                   depthshade=False, edgecolors=MARK_EDGE, linewidths=MARK_EDGE_WIDTH, zorder=2)
        ax.set_xlim(0, Lx); ax.set_ylim(0, Ly); ax.set_zlim(0, Lz)
        ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")
        ax.view_init(elev=ELEV, azim=AZIM_START + AZIM_TURN * m / len(frames))
        ax.set_title(f"{title}   t = {h['layers'][m] * tau:.4f}")

    FuncAnimation(fig, draw, frames=len(frames)).save(out_path, writer=PillowWriter(fps=FPS))
    plt.close(fig)
    print("saved:", out_path)


def main():
    if len(sys.argv) not in (2, 3):
        sys.exit("usage: visualize.py INPUT_PREFIX [OUTPUT_PREFIX]")
    prefix = sys.argv[1]
    output = sys.argv[2] if len(sys.argv) == 3 else prefix
    h = read_header(prefix + ".txt")
    shape = (int(h["frames"]),) + (int(h["P"]),) * 3
    u = np.fromfile(prefix + "_u.bin", dtype=np.float32).reshape(shape)
    err = np.fromfile(prefix + "_err.bin", dtype=np.float32).reshape(shape)

    L = f"Lx={float(h['Lx']):.3g} Ly={float(h['Ly']):.3g} Lz={float(h['Lz']):.3g}"
    source = f"OpenMP, threads={h['threads']}\n" if h.get("prog") == "omp_vis" else ""
    if h.get("prog") == "mpi_vis":
        source = f"MPI, procs={h['procs']}\n"
    if h.get("prog") == "mpi_omp_vis":
        source = f"MPI + OpenMP, procs={h['procs']}, threads={h['threads']}\n"
    if h.get("prog") == "cuda_vis":
        source = f"CUDA, GPUs={h['gpus']}\n"
    animate(u, h, 1.0, f"{source}u, {L}", output + "_u.gif")
    # Шкала погрешности — максимум |u - u_a| за весь расчёт, одна на все кадры.
    animate(err, h, float(np.abs(err).max()), f"{source}u - u_a, {L}", output + "_err.gif")


if __name__ == "__main__":
    main()
