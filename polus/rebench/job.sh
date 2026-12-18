#!/bin/bash
set -euo pipefail
[[ -n "${LSB_JOBID:-}" ]] || { echo 'error: submit through LSF' >&2;exit 1; }
[[ $# == 2 ]] || exit 1
BATCH=$1;CASE=$2
source "$BATCH/config.sh"
source "$BATCH/rebench_config.sh"
ROW=$(awk -F '\t' -v id="$CASE" 'NR>1&&$1==id{print;n++}END{if(n!=1)exit 1}' "$BATCH/experiments.tsv")
IFS=$'\t' read -r CASE KIND MODE N L P THREADS GPUS BLOCK REPEAT DURATION STEPS <<< "$ROW"
read -r HOST SLOTS EXTRA <<< "${LSB_MCPU_HOSTS:-}"
[[ -n "$HOST" && "$SLOTS" == 20 && -z "${EXTRA:-}" ]] || { echo 'error: one full 20-slot node required' >&2;exit 1; }
[[ -z "$TARGET_HOST" || "$HOST" == "$TARGET_HOST" ]] || exit 1
[[ ! -f "$BATCH/status/$CASE.done" ]] || { echo 'error: already completed' >&2;exit 1; }
failed(){ local rc=$?;if ((rc));then printf '%s %s\n' "$LSB_JOBID" "$rc" > "$BATCH/status/$CASE.failed";fi; }
trap failed EXIT
META="$BATCH/metadata/$CASE.$LSB_JOBID"
{
 date --iso-8601=seconds;hostname
 printf 'job_id=%s\ncase_id=%s\nhost=%s\nslots=%s\nmode=%s\n' "$LSB_JOBID" "$CASE" "$HOST" "$SLOTS" "$MODE"
 printf 'CUDA_VISIBLE_DEVICES=%s\nLSB_JOB_SMT_MODE=%s\n' "${CUDA_VISIBLE_DEVICES:-unset}" "${LSB_JOB_SMT_MODE:-unset}"
 bash --version | head -n 1
 nvidia-smi -L
 nvidia-smi topo -m
} > "$META.txt" 2>&1
source "$BATCH/cpu_topology.sh"
node_cpu_topology
printf '%s\n' "$NODE_CPU_TOPOLOGY" > "$META.cpu_topology.csv"
printf 'online_cores=%s\nonline_sockets=%s\nonline_allowed_cpus=%s\n' "$NODE_CORES" "$NODE_SOCKETS" "${#CPUS[@]}" >> "$META.txt"
(( NODE_CORES==20 && NODE_SOCKETS==2 && ${#CPUS[@]}>=20 )) || { echo 'error: incomplete CPU node' >&2;exit 1; }
unset OMP_PLACES OMP_PROC_BIND GOMP_CPU_AFFINITY
export OMP_NUM_THREADS="$THREADS" OMP_THREAD_LIMIT="$THREADS" OMP_DYNAMIC=FALSE CUDA_BLOCK_THREADS="$BLOCK"
PARAMS=("$N" "$L" "$L" "$L" "$DURATION" "$STEPS")
PREFIX="$BATCH/fields/$CASE"
if [[ "$MODE" == mpi_omp || "$MODE" == cuda_mpi_timed ]];then
 if ! type module >/dev/null 2>&1;then
  set +u
  for init in /etc/profile.d/modules.sh /usr/share/Modules/init/bash;do if [[ -r "$init" ]];then source "$init";break;fi;done
  set -u
 fi
 module load "$MPI_MODULE"
 MAP=socket;BIND=core
 if [[ "$MODE" == mpi_omp ]];then MAP=slot;BIND=none;fi
 LAUNCH=("$MPIEXEC" -np "$P" --map-by "$MAP" --bind-to "$BIND" bash "$BATCH/affinity.sh" "$MODE" "$THREADS")
 NODE_META_PREFIX="$META.probe" "${LAUNCH[@]}" "$BATCH/bin/affinity_mpi" "$THREADS" > "$META.affinity.txt" 2> "$META.affinity.err"
 grep -q '^AFFINITY_OK ' "$META.affinity.txt"
 CMD=("${LAUNCH[@]}" "$BATCH/bin/wave_$MODE" "${PARAMS[@]}")
 if [[ "$MODE" == cuda_mpi_timed ]];then CMD+=("$PREFIX" "$EVERY" "$STRIDE" "$GPUS");fi
elif [[ "$MODE" == cuda_vis_timed ]];then
 CMD=("$BATCH/bin/wave_cuda_vis_timed" "${PARAMS[@]}" "$PREFIX" "$EVERY" "$STRIDE" "$GPUS")
else echo 'error: unsupported mode' >&2;exit 1;fi
{ printf 'command=';printf '%q ' "${CMD[@]}";printf '\n'; } >> "$META.txt"
RAW="$BATCH/raw/$CASE.$LSB_JOBID.txt"
NODE_META_PREFIX="$META.app" "${CMD[@]}" > "$RAW"
awk -v mode="$MODE" -v n="$N" -v l="$L" -v p="$P" -v th="$THREADS" -v g="$GPUS" -v b="$BLOCK" -v t="$DURATION" -v k="$STEPS" -v every="$EVERY" -v stride="$STRIDE" '
 function abs(x){return x<0?-x:x}
 function number(x){return x ~ /^[+]?[0-9]+([.][0-9]*)?([eE][+-]?[0-9]+)?$/}
 /^RESULT /{count++;line=$0;for(i=2;i<=NF;i++){split($i,a,"=");v[a[1]]=a[2]}}
 END{
  if(count!=1||v["prog"]!=mode||v["N"]!=n||v["procs"]!=p||v["threads"]!=th||v["K"]!=k)exit 1
  len=l=="pi"?atan2(0,-1):l+0
  if(abs(v["Lx"]-len)>0.00000051||abs(v["Ly"]-len)>0.00000051||abs(v["Lz"]-len)>0.00000051||abs(v["T"]-t)>1e-8)exit 1
  if(!number(v["time"])||!number(v["err_max"])||!number(v["err_final"]))exit 1
  if(mode!="mpi_omp"){
   if(v["gpus"]!=g||v["block_threads"]!=b||v["every"]!=every||v["stride"]!=stride||v["frames"]!=int(k/every)+1)exit 1
   if(!number(v["time_total"])||!number(v["time_io"])||abs(v["time_total"]-v["time_io"]-v["time"])>0.000000003)exit 1
  }
  print line
 }' "$RAW" > "$BATCH/data/$CASE.tmp"
if [[ "$MODE" != mpi_omp ]];then
 POINTS=$((N/STRIDE+1));FRAMES=$((STEPS/EVERY+1));BYTES=$((POINTS*POINTS*POINTS*FRAMES*4))
 [[ $(wc -c < "${PREFIX}_u.bin") == "$BYTES" && $(wc -c < "${PREFIX}_err.bin") == "$BYTES" ]] || exit 1
 sha256sum "$PREFIX.txt" "${PREFIX}_u.bin" "${PREFIX}_err.bin" > "$META.fields.sha256"
 printf 'frames=%s\npoints=%s\nbytes_per_field=%s\n' "$FRAMES" "$POINTS" "$BYTES" > "$META.fields.txt"
 if [[ "$KEEP_FIELDS" == first && "$REPEAT" != 1 ]];then rm -- "${PREFIX}_u.bin" "${PREFIX}_err.bin";fi
fi
mv "$BATCH/data/$CASE.tmp" "$BATCH/data/$CASE.txt"
printf '%s\n' "$LSB_JOBID" > "$BATCH/status/$CASE.done"
