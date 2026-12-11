#!/bin/bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$ROOT"
source polus/node/config.sh
if ! type module >/dev/null 2>&1; then
    set +u
    for init in /etc/profile.d/modules.sh /usr/share/Modules/init/bash; do
        if [[ -r "$init" ]]; then source "$init"; break; fi
    done
    set -u
fi
module load "$MPI_MODULE"
export OMPI_CXX="$CXX"
mkdir -p results
BUILD=$(mktemp -d "$ROOT/results/polus_node_build_$(date +%Y%m%d_%H%M%S)_XXXXXX")
mkdir -p "$BUILD/bin" "$BUILD/src"
cp src/wave_{seq,omp,mpi,mpi_omp}.cpp src/wave_cuda.cu src/node_affinity.cpp "$BUILD/src/"
{
    date --iso-8601=seconds; hostname
    "$CXX" --version
    "$NVCC" --version
    module list
    "$MPICXX" --showme
    "$MPIEXEC" --version
} > "$BUILD/environment.txt" 2>&1
compile() {
    printf '%q ' "$@" >> "$BUILD/commands.txt"; printf '\n' >> "$BUILD/commands.txt"
    "$@" 2>&1 | tee -a "$BUILD/build.txt"
}
for mode in seq omp; do
    FLAGS=(-O3 -std=c++11 -Wall)
    if [[ "$mode" == omp ]]; then FLAGS+=(-fopenmp); fi
    compile "$CXX" "${FLAGS[@]}" "$BUILD/src/wave_$mode.cpp" -o "$BUILD/bin/wave_$mode"
done
for mode in mpi mpi_omp; do
    FLAGS=(-O3 -std=c++11 -Wall -DOMPI_SKIP_MPICXX=1)
    if [[ "$mode" == mpi_omp ]]; then FLAGS+=(-fopenmp); fi
    compile "$MPICXX" "${FLAGS[@]}" "$BUILD/src/wave_$mode.cpp" -o "$BUILD/bin/wave_$mode"
done
compile "$NVCC" -O3 -std=c++11 -arch="$CUDA_ARCH" -ccbin "$CXX" -Xcompiler=-Wall "$BUILD/src/wave_cuda.cu" -o "$BUILD/bin/wave_cuda"
compile "$CXX" -O2 -std=c++11 -Wall -fopenmp "$BUILD/src/node_affinity.cpp" -o "$BUILD/bin/affinity_omp"
compile "$MPICXX" -O2 -std=c++11 -Wall -fopenmp -DOMPI_SKIP_MPICXX=1 -DNODE_MPI "$BUILD/src/node_affinity.cpp" -o "$BUILD/bin/affinity_mpi"
sha256sum "$BUILD/src/"* "$BUILD/bin/"* > "$BUILD/sha256.txt"
printf '%s\n' "$BUILD" > results/polus_node_latest_build.txt
echo "Built: $BUILD"
