#!/bin/bash
# Prepare four visual cases, then use the verified shared LSF controller.
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
NEW=0; RESUME=""; ARGS=()
while (($#)); do
    case "$1" in
        --new) NEW=1; shift;;
        --resume) RESUME=$(realpath -- "$2"); shift 2;;
        --dry-run|--foreground) ARGS+=("$1"); shift;;
        --known-job) ARGS+=("$1" "$2"); shift 2;;
        *) echo "usage: $0 [--new|--resume BATCH] [--dry-run] [--foreground] [--known-job ID:SLOTS]" >&2; exit 1;;
    esac
done
(( !NEW )) || [[ -z "$RESUME" ]] || { echo 'error: --new conflicts with --resume' >&2; exit 1; }
POINTER="$ROOT/results/polus_cuda_vis_latest_batch.txt"
if (( !NEW )) && [[ -z "$RESUME" && -s "$POINTER" ]]; then read -r RESUME < "$POINTER"; fi
if [[ -z "$RESUME" ]]; then
    source "$ROOT/polus/node/config.sh"
    source "$ROOT/polus/cuda_vis/config.sh"
    [[ "$N" =~ ^[1-9][0-9]*$ && "$STRIDE" =~ ^[1-9][0-9]*$ && "$EVERY" =~ ^[1-9][0-9]*$ && "$K" =~ ^[1-9][0-9]*$ && "$PERIODS" =~ ^[1-9][0-9]*$ ]] || exit 1
    (( N>=2 && N%STRIDE==0 && K>=2 )) || { echo 'error: invalid visual grid/stride/K' >&2; exit 1; }
    [[ "${GPU_COUNTS[*]}" == '1 2' && "${LENGTHS[*]}" == '1 pi' && "$BLOCK_THREADS" == 256 ]] || {
        echo 'error: expected four visual cases: GPU1/2, L1/pi, block256' >&2; exit 1;
    }
    read -r BUILD < "$ROOT/results/polus_cuda_vis_latest_build.txt"
    [[ -x "$BUILD/bin/wave_cuda_vis" ]] || { echo 'error: build visualization first' >&2; exit 1; }
    RESUME=$(mktemp -d "$ROOT/results/polus_cuda_vis_$(date +%Y%m%d_%H%M%S)_XXXXXX")
    mkdir -p "$RESUME/"{bin,src,data,raw,logs,status,metadata,profiles}
    cp -p "$BUILD/bin/"* "$RESUME/bin/"; cp "$BUILD/src/"* "$RESUME/src/"
    cp "$BUILD/"{environment.txt,commands.txt,build.txt,sha256.txt} "$RESUME/metadata/"
    cp "$ROOT/polus/node/"{config.sh,submit.sh,requested_slots.awk} "$RESUME/"
    cp "$ROOT/polus/cuda_vis/job.sh" "$RESUME/job.sh"
    cp "$ROOT/polus/cuda_vis/config.sh" "$RESUME/visualization_config.sh"
    cp "$ROOT/scripts/visualize.py" "$RESUME/visualize.py"
    printf 'case_id\tkind\tprog\tN\tL\tprocs\tthreads\tgpus\tblock\trepeat\tT\tK\n' > "$RESUME/experiments.tsv"
    for length in "${LENGTHS[@]}"; do
        duration=$(awk -v l="$length" -v periods="$PERIODS" 'BEGIN{pi=atan2(0,-1);if(l=="pi")l=pi;at=pi*sqrt(14/(l*l));printf "%.17g",periods*2*pi/at}')
        for gpu in "${GPU_COUNTS[@]}"; do
            printf 'cuda_vis_G%s_L%s\tvisualization\tcuda_vis\t%s\t%s\t1\t1\t%s\t%s\t1\t%s\t%s\n' \
                "$gpu" "$length" "$N" "$length" "$gpu" "$BLOCK_THREADS" "$duration" "$K" >> "$RESUME/experiments.tsv"
        done
    done
    printf 'case_id\tjob_id\n' > "$RESUME/jobs.tsv"
    printf 'job_id\trequested_slots\n' > "$RESUME/metadata/known_jobs.tsv"
    printf 'expected_cases\t4\nrepeats\t1\nscope\tcuda_visualization\n' > "$RESUME/series.tsv"
    printf 'N\t%s\nstride\t%s\nevery\t%s\nK\t%s\nperiods\t%s\n' "$N" "$STRIDE" "$EVERY" "$K" "$PERIODS" >> "$RESUME/series.tsv"
    sha256sum "$RESUME/experiments.tsv" > "$RESUME/metadata/manifest.sha256"
    sha256sum "$RESUME/"{config.sh,visualization_config.sh,submit.sh,job.sh,requested_slots.awk,series.tsv,experiments.tsv,visualize.py} > "$RESUME/metadata/visualization_scripts.sha256"
fi
[[ -d "$RESUME" ]] || { echo 'error: visualization batch directory missing' >&2; exit 1; }
exec bash "$ROOT/polus/node/submit.sh" --resume "$RESUME" ${ARGS[@]+"${ARGS[@]}"}
