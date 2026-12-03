#!/bin/bash
# Запускается на head: только сведения о среде и компиляция, без расчётов.
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
source "$ROOT/starling/config.sh"
for cmd in make "$CXX" "$MPICXX" mpichversion sha256sum; do
    command -v "$cmd" >/dev/null || { echo "error: command not found: $cmd; activate the cluster MPICH toolchain" >&2; exit 1; }
done
cd "$ROOT"
mkdir -p results
BUILD=$(mktemp -d "$ROOT/results/starling_build_$(date +%Y%m%d_%H%M%S)_XXXXXX")
mkdir -p "$BUILD/bin"
{
    date --iso-8601=seconds
    hostname
    "$CXX" --version
    "$MPICXX" -show
    mpichversion
    if command -v sinfo >/dev/null; then sinfo -o '%P %a %l %D %c'; fi
    if command -v srun >/dev/null; then srun --mpi=list; fi
} > "$BUILD/environment.txt" 2>&1
# -B обязателен: старый исполняемый файл мог быть собран локально с Open MPI.
make -B CXX="$CXX" MPICXX="$MPICXX" CXXFLAGS="-O3 -std=c++11 -Wall" OMPFLAGS="-fopenmp" wave_seq wave_mpi wave_mpi_omp 2>&1 | tee "$BUILD/build.txt"
cp -p wave_seq wave_mpi wave_mpi_omp "$BUILD/bin/"
sha256sum src/wave_seq.cpp src/wave_mpi.cpp src/wave_mpi_omp.cpp "$BUILD/bin/"* > "$BUILD/sha256.txt"
printf '%s\n' "$BUILD" > "$ROOT/results/starling_latest_build.txt"
echo "Built on $(hostname): $BUILD"
echo "Environment: $BUILD/environment.txt"
echo "Submit: starling/submit.sh"
echo "Hybrid: starling/submit.sh --hybrid"
