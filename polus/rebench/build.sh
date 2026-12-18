#!/bin/bash
# Frontend compilation only. MPI+CUDA is compiled only by --mpi-cuda, last step.
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$ROOT"
source polus/rebench/cluster_config.sh
MODE=${1:-main}
[[ $# -le 1 && ( "$MODE" == main || "$MODE" == --mpi-cuda ) ]] || exit 1
if ! type module >/dev/null 2>&1; then
 set +u
 for init in /etc/profile.d/modules.sh /usr/share/Modules/init/bash;do
  if [[ -r "$init" ]];then source "$init";break;fi
 done
 set -u
fi
module load "$MPI_MODULE"
export OMPI_CXX="$CXX"
mkdir -p results
BUILD=$(mktemp -d "$ROOT/results/polus_rebench_build_$(date +%Y%m%d_%H%M%S)_XXXXXX")
mkdir -p "$BUILD/"{src,bin}
cp src/wave_cuda_vis_timed.cu src/wave_mpi_omp.cpp src/node_affinity.cpp "$BUILD/src/"
{ date --iso-8601=seconds;hostname;"$CXX" --version;"$NVCC" --version;"$MPICXX" --showme;module list; } > "$BUILD/environment.txt" 2>&1
compile(){ printf '%q ' "$@" >> "$BUILD/commands.txt";printf '\n' >> "$BUILD/commands.txt";"$@" 2>&1 | tee -a "$BUILD/build.txt"; }
compile "$MPICXX" -O3 -std=c++11 -Wall -fopenmp -DOMPI_SKIP_MPICXX=1 "$BUILD/src/wave_mpi_omp.cpp" -o "$BUILD/bin/wave_mpi_omp"
compile "$MPICXX" -O2 -std=c++11 -Wall -fopenmp -DOMPI_SKIP_MPICXX=1 -DNODE_MPI "$BUILD/src/node_affinity.cpp" -o "$BUILD/bin/affinity_mpi"
compile "$NVCC" -O3 -std=c++11 -arch="$CUDA_ARCH" -ccbin "$CXX" -Xcompiler=-Wall "$BUILD/src/wave_cuda_vis_timed.cu" -o "$BUILD/bin/wave_cuda_vis_timed"
if [[ "$MODE" == --mpi-cuda ]];then
 cp src/wave_cuda_mpi_timed.cu "$BUILD/src/"
 read -r -a MPI_COMPILE <<< "$("$MPICXX" --showme:compile)"
 read -r -a MPI_LINK <<< "$("$MPICXX" --showme:link)"
 # Wrapper emits host compiler/linker switches; translate those for NVCC 10.2.
 MPI_FLAGS=()
 for flag in "${MPI_COMPILE[@]}" "${MPI_LINK[@]}";do
  case "$flag" in
   -Wl,*) MPI_FLAGS+=("-Xlinker=${flag#-Wl,}");;
   -pthread|-f*|-W*) MPI_FLAGS+=("-Xcompiler=$flag");;
   *) MPI_FLAGS+=("$flag");;
  esac
 done
 compile "$NVCC" -O3 -std=c++11 -arch="$CUDA_ARCH" -ccbin "$CXX" -Xcompiler=-Wall -DOMPI_SKIP_MPICXX=1 \
  "$BUILD/src/wave_cuda_mpi_timed.cu" "${MPI_FLAGS[@]}" -o "$BUILD/bin/wave_cuda_mpi_timed"
fi
sha256sum "$BUILD/src/"* "$BUILD/bin/"* > "$BUILD/sha256.txt"
printf '%s\n' "$BUILD" > results/polus_rebench_latest_build.txt
echo "Built: $BUILD"
echo 'Next: polus/rebench/submit.sh (or --mpi-cuda after main experiments complete)'
