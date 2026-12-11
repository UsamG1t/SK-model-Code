#!/bin/bash
# Сборка обычного CUDA-решателя и свежего GNU CPU-эталона на frontend Полюса.
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
NVCC=${NVCC:-nvcc}
CXX=${CXX:-g++}
CUDA_ARCH=${CUDA_ARCH:-sm_60}
command -v "$NVCC" >/dev/null
command -v "$CXX" >/dev/null
mkdir -p results
BUILD=$(mktemp -d "$ROOT/results/polus_cuda_build_$(date +%Y%m%d_%H%M%S)_XXXXXX")
mkdir -p "$BUILD/bin" "$BUILD/src"
cp src/wave_seq.cpp src/wave_cuda.cu "$BUILD/src/"
{
    date --iso-8601=seconds
    hostname
    "$NVCC" --version
    "$CXX" --version
} > "$BUILD/environment.txt" 2>&1
CPU=("$CXX" -O3 -std=c++11 -Wall "$BUILD/src/wave_seq.cpp" -o "$BUILD/bin/wave_seq")
GPU=("$NVCC" -O3 -std=c++11 -arch="$CUDA_ARCH" -ccbin "$CXX" -Xcompiler=-Wall
     "$BUILD/src/wave_cuda.cu" -o "$BUILD/bin/wave_cuda")
{ printf '%q ' "${CPU[@]}"; printf '\n'; printf '%q ' "${GPU[@]}"; printf '\n'; } > "$BUILD/commands.txt"
"${CPU[@]}" 2>&1 | tee "$BUILD/cpu_build.txt"
"${GPU[@]}" 2>&1 | tee "$BUILD/cuda_build.txt"
sha256sum "$BUILD/src/"* "$BUILD/bin/"* > "$BUILD/sha256.txt"
printf '%s\n' "$BUILD" > results/polus_cuda_latest_build.txt
# Только запрос команд обёртки для будущего сравнения MPI; текущая сборка GNU/CUDA
# уже завершена, модуль в дочерней оболочке не меняет её окружение.
(
    set +eu
    if ! type module >/dev/null 2>&1; then
        for init in /etc/profile.d/modules.sh /usr/share/Modules/init/bash; do
            if [[ -r "$init" ]]; then source "$init"; break; fi
        done
    fi
    if type module >/dev/null 2>&1 && module load SpectrumMPI; then
        mpicxx --showme
        OMPI_CXX=g++ mpicxx --showme
    else
        echo "GNU MPI wrapper remains unverified; CUDA/seq build does not depend on MPI"
    fi
) > "$BUILD/mpi_gnu_wrapper.txt" 2>&1 || true
echo "Built: $BUILD"
echo "Short checks: bsub < polus/check_cuda.lsf"
