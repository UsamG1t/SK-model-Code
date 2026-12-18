# Кластерные настройки новой серии 2026-12-16; прежний node/config.sh не заменяется.
PILOT_N=832
BLOCKS=(128 256 512)
REPEATS=5
T=0.02
K=40
QUEUE=short
# Один и тот же проверенный узел для сопоставимости. Пусто — любой узел LSF.
TARGET_HOST=polus-c4-ib.bmc.hpc.cs.msu.ru
MAX_INFLIGHT=4
MAX_QUEUED_CORES=200
POLL_SECONDS=15
SUBMIT_DELAY=0.2
MPI_MODULE=SpectrumMPI/10.1.0
CXX=${CXX:-g++}
NVCC=${NVCC:-nvcc}
MPICXX=${MPICXX:-mpicxx}
MPIEXEC=${MPIEXEC:-mpirun}
CUDA_ARCH=sm_60
