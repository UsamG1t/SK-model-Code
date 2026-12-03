# Параметры серии MPI на Скворце. Все настройки находятся здесь.
GRIDS=(128 256 512)
LENGTHS=(1 pi)
PROCS=(1 4 8 16 32)       
HYBRID_PROCS=(1 2 4 8)   # PDF, таблица 3; выбирается submit.sh --hybrid
HYBRID_THREADS=4         # OpenMP-нитей в каждом MPI-процессе
REPEATS=5
T=0.02
K=20
INCLUDE_SEQ=1            # свежая последовательная база: ещё 30 заданий

TIME_LIMIT=00:14:00      # каждый отдельный запуск, не вся серия
PARTITION=""            # пусто — раздел по умолчанию; доступные разделы: sinfo
ACCOUNT=""              # заполнить, если требуется политикой кластера
QOS=""
MAX_NODES=1             # дефолт: серия на одном узле; 2 — отдельная межузловая серия
CORES_PER_NODE=48        # по информации архитектора; логические SMT-потоки не используем
MEM_PER_NODE=8G
EXCLUSIVE=1             # запрос отдельного узла, чтобы эксперименты не мешали друг другу
SUBMIT_DELAY=0.2         # пауза между обращениями sbatch, секунды

CXX=${CXX:-g++}
MPICXX=${MPICXX:-mpicxx}
MPI_LAUNCHER=hydra       # hydra: MPICH через Slurm; альтернатива — srun
MPIEXEC=${MPIEXEC:-mpiexec}
HYDRA_BIND_TO=core       # пусто — без явной привязки Hydra
MPI_TYPE=""             # только для srun: пусто — MpiDefault; иначе pmi2/pmix по сборке MPI
