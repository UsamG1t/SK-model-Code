#!/bin/bash
# Устанавливается до загрузки libgomp (в родительском Bash/в каждом MPI-ранге).
set -euo pipefail
MODE=$1; THREADS=$2; shift 2
source "$(dirname -- "${BASH_SOURCE[0]}")/cpu_topology.sh"
node_cpu_topology
unset OMP_PLACES OMP_PROC_BIND GOMP_CPU_AFFINITY
export OMP_NUM_THREADS="$THREADS" OMP_THREAD_LIMIT="$THREADS" OMP_DYNAMIC=FALSE
if [[ "$MODE" == seq ]]; then
    (( THREADS == 1 )) || exit 1
    LIST=${CPUS[0]}
elif [[ "$MODE" == omp && "$THREADS" == 20 ]]; then
    LIST=$(printf '%s\n' "$NODE_CPU_TOPOLOGY" | awk -F, '!seen[$2","$3]++ {printf "%s ",$1}')
    read -r -a SELECTED <<< "$LIST"
    (( ${#SELECTED[@]} == 20 )) || { echo "error: need 20 available physical cores" >&2; exit 1; }
elif [[ "$MODE" == omp ]]; then
    (( THREADS == 160 && ${#CPUS[@]} == 160 && NODE_CORES == 20 )) || { echo "error: need 160 allowed online CPUs on 20 cores" >&2; exit 1; }
    LIST="${CPUS[*]}"
elif [[ "$MODE" == mpi || "$MODE" == mpi_omp ]]; then
    (( NODE_CORES == 1 )) || { echo "error: MPI rank mask spans physical cores" >&2; exit 1; }
    if [[ "$MODE" == mpi ]]; then
        (( THREADS == 1 )) || { echo 'error: pure MPI requires one thread per rank' >&2; exit 1; }
    else
        (( THREADS == 8 && ${#CPUS[@]} == 8 )) || { echo 'error: hybrid rank needs 8 allowed online CPUs on one core' >&2; exit 1; }
    fi
    LIST="${CPUS[*]}"
else echo "error: unsupported CPU mode" >&2; exit 1
fi
export GOMP_CPU_AFFINITY="$LIST"
RANK=${OMPI_COMM_WORLD_RANK:-0}
{
    printf 'rank=%s\nmode=%s\nthreads=%s\nallowed=%s\nonline_allowed=%s\nGOMP_CPU_AFFINITY=%s\n' "$RANK" "$MODE" "$THREADS" "$ALLOWED" "${CPUS[*]}" "$LIST"
} > "${NODE_META_PREFIX}.rank${RANK}.txt"
if [[ "$MODE" == seq || "$MODE" == mpi ]]; then
    exec taskset -c "${CPUS[0]}" "$@"
fi
exec "$@"
