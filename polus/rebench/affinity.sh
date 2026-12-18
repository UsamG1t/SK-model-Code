#!/bin/bash
set -euo pipefail
MODE=$1;THREADS=$2;shift 2
source "$(dirname -- "${BASH_SOURCE[0]}")/cpu_topology.sh"
node_cpu_topology
unset OMP_PLACES OMP_PROC_BIND GOMP_CPU_AFFINITY
export OMP_NUM_THREADS="$THREADS" OMP_THREAD_LIMIT="$THREADS" OMP_DYNAMIC=FALSE
[[ "$THREADS" =~ ^[1-9][0-9]*$ ]] || exit 1
PHYSICAL_LIST=$(printf '%s\n' "$NODE_CPU_TOPOLOGY" | awk -F, '!seen[$2","$3]++{printf "%s ",$1}')
read -r -a PHYSICAL <<< "$PHYSICAL_LIST"
LOCAL_RANK=${OMPI_COMM_WORLD_LOCAL_RANK:-0}
[[ "$LOCAL_RANK" =~ ^[0-9]+$ ]] || exit 1
START=0
# Hybrid ranks inherit the node mask and select disjoint groups explicitly.
# This also permits a group to cross a socket boundary (20 cores / 5 x 4).
if (( NODE_CORES>THREADS ));then START=$((LOCAL_RANK*THREADS));fi
(( START+THREADS<=${#PHYSICAL[@]} )) || { echo 'error: insufficient physical cores' >&2;exit 1; }
SELECTED=("${PHYSICAL[@]:START:THREADS}")
LIST=$(printf '%s ' "${SELECTED[@]}")
(( ${#SELECTED[@]} == THREADS )) || exit 1
export NODE_ALLOWED_CPUS="${SELECTED[*]}" GOMP_CPU_AFFINITY="$LIST"
if [[ "$MODE" == cuda_mpi_timed ]];then
 # Select before exec/MPI_Init: even MPI's internal CUDA initialization sees the correct GPU.
 IFS=, read -r -a VISIBLE <<< "${CUDA_VISIBLE_DEVICES:-0,1}"
 if (( ${#VISIBLE[@]}>1 ));then
  (( LOCAL_RANK<${#VISIBLE[@]} )) || { echo 'error: insufficient visible GPUs' >&2;exit 1; }
  export CUDA_VISIBLE_DEVICES="${VISIBLE[LOCAL_RANK]}"
 fi
fi
RANK=${OMPI_COMM_WORLD_RANK:-0}
{
 printf 'rank=%s\nmode=%s\nthreads=%s\nallowed=%s\nselected_physical_cpus=%s\n' "$RANK" "$MODE" "$THREADS" "$ALLOWED" "$LIST"
 printf 'CUDA_VISIBLE_DEVICES=%s\n' "${CUDA_VISIBLE_DEVICES:-unset}"
 printf '%s\n' "$NODE_CPU_TOPOLOGY"
} > "${NODE_META_PREFIX}.rank${RANK}.txt"
exec taskset -c "$(IFS=,;echo "${SELECTED[*]}")" "$@"
