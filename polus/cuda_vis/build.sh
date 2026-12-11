#!/bin/bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$ROOT"
source polus/node/config.sh
mkdir -p results
BUILD=$(mktemp -d "$ROOT/results/polus_cuda_vis_build_$(date +%Y%m%d_%H%M%S)_XXXXXX")
mkdir -p "$BUILD/bin" "$BUILD/src"
cp src/wave_cuda_vis.cu src/wave_vis.cpp "$BUILD/src/"
{ date --iso-8601=seconds; hostname; "$CXX" --version; "$NVCC" --version; } > "$BUILD/environment.txt" 2>&1
CMD=("$NVCC" -O3 -std=c++11 -arch="$CUDA_ARCH" -ccbin "$CXX" -Xcompiler=-Wall "$BUILD/src/wave_cuda_vis.cu" -o "$BUILD/bin/wave_cuda_vis")
{ printf '%q ' "${CMD[@]}"; printf '\n'; } > "$BUILD/commands.txt"
"${CMD[@]}" 2>&1 | tee "$BUILD/build.txt"
sha256sum "$BUILD/src/"* "$BUILD/bin/"* > "$BUILD/sha256.txt"
printf '%s\n' "$BUILD" > results/polus_cuda_vis_latest_build.txt
echo "Visualization build: $BUILD"
