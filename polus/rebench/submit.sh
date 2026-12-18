#!/bin/bash
# Frozen manifest; shared detached/throttled LSF controller, one experiment per job.
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
NEW=0;RESUME="";TUNING=0;ARGS=();DRY=0
while (($#));do
 case "$1" in
  --mpi-cuda) TUNING=1;shift;;
  --new) NEW=1;shift;;
  --resume) RESUME=$(realpath -- "$2");shift 2;;
  --dry-run) DRY=1;ARGS+=("$1");shift;;
  --foreground) ARGS+=("$1");shift;;
  --known-job) ARGS+=("$1" "$2");shift 2;;
  *) echo "usage: $0 [--mpi-cuda] [--new|--resume BATCH] [--dry-run] [--foreground]" >&2;exit 1;;
 esac
done
(( !NEW )) || [[ -z "$RESUME" ]] || exit 1
SCOPE=node_transfer_timing
if (( TUNING ));then SCOPE=cuda_mpi_tuning;fi
 if (( TUNING && !DRY ));then
  read -r MAIN < "$ROOT/results/polus_node_transfer_timing_latest_batch.txt"
  [[ $(find "$MAIN/status" -name '*.done' | wc -l) == 90 && $(find "$MAIN/status" -name '*.failed' | wc -l) == 0 ]] || {
   echo 'error: finish the main 90 experiments before MPI+CUDA tuning' >&2;exit 1;
  }
 fi
POINTER="$ROOT/results/polus_${SCOPE}_latest_batch.txt"
if (( !NEW )) && [[ -z "$RESUME" && -s "$POINTER" ]];then read -r RESUME < "$POINTER";fi
if [[ -z "$RESUME" ]];then
 source "$ROOT/polus/rebench/cluster_config.sh"
 source "$ROOT/polus/rebench/config.sh"
 [[ "${SIZES[*]}" == '128 256 512' && "${LENGTHS[*]}" == '1 pi' && "$REPEATS" == 5 && "$T" == 0.02 && "$K" == 40 && "$EVERY" == 2 && "$STRIDE" == 4 ]] || { echo 'error: rebench matrix differs from approved parameters' >&2;exit 1; }
 (( HYBRID_PROCS*HYBRID_THREADS==20 )) || exit 1
 [[ "$KEEP_FIELDS" == first || "$KEEP_FIELDS" == all ]] || exit 1
 read -r BUILD < "$ROOT/results/polus_rebench_latest_build.txt"
 for exe in wave_cuda_vis_timed wave_mpi_omp affinity_mpi;do [[ -x "$BUILD/bin/$exe" ]] || { echo "error: missing $exe; run build.sh" >&2;exit 1; };done
 if (( TUNING ));then [[ -x "$BUILD/bin/wave_cuda_mpi_timed" ]] || { echo 'error: run build.sh --mpi-cuda last' >&2;exit 1; };fi
 RESUME=$(mktemp -d "$ROOT/results/polus_${SCOPE}_$(date +%Y%m%d_%H%M%S)_XXXXXX")
 mkdir -p "$RESUME/"{src,bin,raw,data,logs,status,metadata,profiles,fields}
 cp -p "$BUILD/bin/"* "$RESUME/bin/";cp "$BUILD/src/"* "$RESUME/src/"
 cp "$BUILD/"{environment.txt,commands.txt,build.txt,sha256.txt} "$RESUME/metadata/"
 cp "$ROOT/polus/node/"{submit.sh,requested_slots.awk,cpu_topology.sh} "$RESUME/"
 cp "$ROOT/polus/rebench/cluster_config.sh" "$RESUME/config.sh"
 cp "$ROOT/polus/rebench/"{job.sh,affinity.sh} "$RESUME/"
 cp "$ROOT/polus/rebench/config.sh" "$RESUME/rebench_config.sh"
 printf 'case_id\tkind\tprog\tN\tL\tprocs\tthreads\tgpus\tblock\trepeat\tT\tK\n' > "$RESUME/experiments.tsv"
 add(){ printf '%s\ttiming\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$1" "$2" "$3" "$4" "$5" "$6" "$7" "$8" "$9" "$T" "$K" >> "$RESUME/experiments.tsv"; }
 if (( !TUNING ));then
  for l in "${LENGTHS[@]}";do for n in "${SIZES[@]}";do
   for ((r=1;r<=REPEATS;r++));do
    add "hybrid_N${n}_L${l}_R${r}" mpi_omp "$n" "$l" "$HYBRID_PROCS" "$HYBRID_THREADS" 0 0 "$r"
    for g in 1 2;do add "cuda_vis_timed_G${g}_N${n}_L${l}_R${r}" cuda_vis_timed "$n" "$l" 1 1 "$g" "$BLOCK" "$r";done
   done
  done;done
 else
  for g in 1 2;do
   blocks=(256);if (( g==2 ));then blocks=("${TUNING_BLOCKS[@]}");fi
   for b in "${blocks[@]}";do for ((r=1;r<=REPEATS;r++));do
    add "cuda_mpi_G${g}_B${b}_N${TUNING_N}_L${TUNING_L}_R${r}" cuda_mpi_timed "$TUNING_N" "$TUNING_L" "$g" 1 "$g" "$b" "$r"
   done;done
  done
 fi
 printf 'scope\t%s\nexpected_cases\t%s\nrepeats\t%s\n' "$SCOPE" "$(( $(wc -l < "$RESUME/experiments.tsv")-1 ))" "$REPEATS" > "$RESUME/series.tsv"
 printf 'case_id\tjob_id\n' > "$RESUME/jobs.tsv"
 printf 'job_id\trequested_slots\n' > "$RESUME/metadata/known_jobs.tsv"
 sha256sum "$RESUME/experiments.tsv" > "$RESUME/metadata/manifest.sha256"
 sha256sum "$RESUME/"{config.sh,rebench_config.sh,submit.sh,job.sh,affinity.sh,cpu_topology.sh,requested_slots.awk,series.tsv,experiments.tsv} > "$RESUME/metadata/rebench_scripts.sha256"
fi
[[ -d "$RESUME" ]] || exit 1
[[ $(awk -F '\t' '$1=="scope"{print $2}' "$RESUME/series.tsv") == "$SCOPE" ]] || { echo 'error: scope mismatch; use --mpi-cuda for tuning series' >&2;exit 1; }
exec bash "$ROOT/polus/node/submit.sh" --resume "$RESUME" ${ARGS[@]+"${ARGS[@]}"}
