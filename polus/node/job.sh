#!/bin/bash
set -euo pipefail
[[ -n "${LSB_JOBID:-}" ]] || { echo "error: submit through LSF" >&2; exit 1; }
BATCH=$1; CASE=$2
source "$BATCH/config.sh"
ROW=$(awk -F '\t' -v id="$CASE" 'NR>1 && $1==id {print; n++} END{if(n!=1)exit 1}' "$BATCH/experiments.tsv")
IFS=$'\t' read -r CASE KIND MODE N L P THREADS GPUS BLOCK REPEAT T K <<< "$ROW"
SCOPE=$(awk -F '\t' '$1=="scope"{print $2}' "$BATCH/series.tsv")
if grep -q $'^required_smt\t8$' "$BATCH/series.tsv"; then NODE_REQUIRED_SMT=8; fi
if [[ "$SCOPE" == node_comparison ]]; then NODE_REQUIRED_SMT=0; fi
read -r HOST SLOTS EXTRA <<< "${LSB_MCPU_HOSTS:-}"
[[ -n "$HOST" && "$SLOTS" == 20 && -z "${EXTRA:-}" ]] || { echo "error: need one 20-slot node" >&2; exit 1; }
[[ -z "$TARGET_HOST" || "$HOST" == "$TARGET_HOST" ]] || { echo "error: unexpected physical host" >&2; exit 1; }
[[ ! -f "$BATCH/status/$CASE.done" ]] || { echo "error: already complete" >&2; exit 1; }
failed() { local rc=$?; if ((rc!=0)); then printf '%s %s\n' "$LSB_JOBID" "$rc" > "$BATCH/status/$CASE.failed"; fi; }
trap failed EXIT
META="$BATCH/metadata/$CASE.$LSB_JOBID"
{
    date --iso-8601=seconds; hostname
    printf 'job_id=%s\ncase_id=%s\nhost=%s\nslots=%s\nkind=%s\nmode=%s\n' "$LSB_JOBID" "$CASE" "$HOST" "$SLOTS" "$KIND" "$MODE"
    printf 'CUDA_VISIBLE_DEVICES=%s\n' "${CUDA_VISIBLE_DEVICES:-unset}"
    printf 'LSB_JOB_SMT_MODE=%s\nrequired_smt=%s\n' "${LSB_JOB_SMT_MODE:-unset}" "${NODE_REQUIRED_SMT:-0}"
    printf 'scope=%s\n' "$SCOPE"
    bash --version | head -n 1
    lscpu -p=CPU,CORE,SOCKET
    nvidia-smi -L
} > "$META.txt" 2>&1
unset OMP_PLACES OMP_PROC_BIND GOMP_CPU_AFFINITY
export OMP_NUM_THREADS="$THREADS" OMP_THREAD_LIMIT="$THREADS" OMP_DYNAMIC=FALSE
ARGS=("$N" "$L" "$L" "$L" "$T" "$K")
if [[ "$MODE" != cuda || "$SCOPE" == node_comparison ]]; then
    source "$BATCH/cpu_topology.sh"
    node_cpu_topology
    printf '%s\n' "$NODE_CPU_TOPOLOGY" > "$META.cpu_topology.csv"
    REPORTED_SMT=$(ppc64_cpu --smt 2>&1) || REPORTED_SMT=UNAVAILABLE
    printf 'reported_smt=%s\nonline_allowed_cpus=%s\nonline_cores=%s\nonline_sockets=%s\n' \
        "$REPORTED_SMT" "${#CPUS[@]}" "$NODE_CORES" "$NODE_SOCKETS" >> "$META.txt"
    if [[ "$SCOPE" == node_comparison ]]; then
        (( NODE_CORES == 20 && NODE_SOCKETS == 2 && ${#CPUS[@]} >= 20 )) || {
            echo "error: need 20 allowed online physical cores on two sockets; see $META.txt" >&2; exit 1;
        }
    fi
    if [[ "${NODE_REQUIRED_SMT:-0}" == 8 ]]; then
        [[ "${LSB_JOB_SMT_MODE:-}" == 8 && "$REPORTED_SMT" == SMT=8 ]] && \
          (( ${#CPUS[@]} == 160 && NODE_CORES == 20 && NODE_SOCKETS == 2 )) && \
          printf '%s\n' "$NODE_CPU_TOPOLOGY" | awk -F, '{n[$2","$3]++} END{for(c in n)if(n[c]!=8)exit 1}' || {
            echo "error: LSF SMT8 request not effective or allocation incomplete; need 20 cores x 8 online CPUs (see $META.txt)" >&2
            exit 1
        }
    fi
fi
if [[ "$MODE" == cuda ]]; then
    export CUDA_BLOCK_THREADS="$BLOCK"
    CMD=("$BATCH/bin/wave_cuda" "${ARGS[@]}" "$GPUS")
else
    if [[ "$MODE" == mpi || "$MODE" == mpi_omp ]]; then
        if ! type module >/dev/null 2>&1; then
            set +u
            for init in /etc/profile.d/modules.sh /usr/share/Modules/init/bash; do
                if [[ -r "$init" ]]; then source "$init"; break; fi
            done
            set -u
        fi
        module load "$MPI_MODULE"
        LAUNCH=("$MPIEXEC" -np "$P" --map-by core --bind-to core bash "$BATCH/affinity.sh" "$MODE" "$THREADS")
        CHECK=("${LAUNCH[@]}" "$BATCH/bin/affinity_mpi" "$THREADS")
    else
        LAUNCH=(bash "$BATCH/affinity.sh" "$MODE" "$THREADS")
        CHECK=("${LAUNCH[@]}" "$BATCH/bin/affinity_omp" "$THREADS")
    fi
    NODE_META_PREFIX="$META.probe" "${CHECK[@]}" > "$META.affinity.txt" 2> "$META.affinity.err"
    grep -q '^AFFINITY_OK ' "$META.affinity.txt"
    CMD=("${LAUNCH[@]}" "$BATCH/bin/wave_$MODE" "${ARGS[@]}")
fi
{ printf 'command='; printf '%q ' "${CMD[@]}"; printf '\n'; } >> "$META.txt"
if [[ "$KIND" == profile || "$KIND" == profile_native || "$KIND" == profile_trace || "$KIND" == profile_metrics ]]; then
    PROFILE_MODE=${KIND#profile_}
    if [[ "$KIND" == profile ]]; then PROFILE_MODE=auto; fi
    PROFILE_MODE="$PROFILE_MODE" EXPECTED_GPUS="$GPUS" bash "$BATCH/profile.sh" "$BATCH/profiles/$CASE" "${CMD[@]}"
else
    RAW="$BATCH/raw/$CASE.$LSB_JOBID.txt"
    NODE_META_PREFIX="$META.app" "${CMD[@]}" > "$RAW"
    awk -v mode="$MODE" -v n="$N" -v l="$L" -v p="$P" -v th="$THREADS" -v g="$GPUS" -v b="$BLOCK" -v t="$T" -v k="$K" '
    function abs(x){return x<0?-x:x}
    function number(x){return x ~ /^[+]?[0-9]+([.][0-9]*)?([eE][+-]?[0-9]+)?$/}
    /^RESULT / {count++;line=$0;for(i=2;i<=NF;i++){split($i,a,"=");v[a[1]]=a[2]}}
    END {
      if(count!=1 || v["prog"]!=mode || v["N"]!=n || v["procs"]!=p || v["threads"]!=th || v["K"]!=k)exit 1
      len=(l=="pi" ? atan2(0,-1) : l+0)
      if(abs(v["Lx"]-len)>0.00000051 || abs(v["Ly"]-len)>0.00000051 || abs(v["Lz"]-len)>0.00000051 || abs(v["T"]-t)>t*0.00001)exit 1
      if(!number(v["time"]) || !number(v["err_max"]) || !number(v["err_final"]))exit 1
      if(mode=="cuda" && (v["gpus"]!=g || v["block_threads"]!=b || (g==1 && v["transport"]!="local") || (g==2 && v["transport"]!="pinned_host" && v["transport"]!="peer")))exit 1
      print line
    }' "$RAW" > "$BATCH/data/$CASE.tmp"
    mv "$BATCH/data/$CASE.tmp" "$BATCH/data/$CASE.txt"
fi
printf '%s\n' "$LSB_JOBID" > "$BATCH/status/$CASE.done"
