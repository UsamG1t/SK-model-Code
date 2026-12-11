#!/bin/bash
# Diagnostic modes are distinct from the five ordinary timing repeats.
set -euo pipefail
OUT=$1; shift
MODE=${PROFILE_MODE:-auto}
GPUS=${EXPECTED_GPUS:-${!#}}
[[ "$GPUS" == 1 || "$GPUS" == 2 ]] || { echo 'error: expected GPU count' >&2; exit 1; }
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
VALIDATOR="$HERE/validate_profile.awk"
SAMPLER=""
stop_sampler() {
    if [[ -n "$SAMPLER" ]]; then
        kill "$SAMPLER" 2>/dev/null || true
        wait "$SAMPLER" 2>/dev/null || true
        SAMPLER=""
    fi
}
trap stop_sampler EXIT
check() { awk -v kind="$1" -v expected_gpus="$GPUS" -f "$VALIDATOR" "$2" > "$OUT.$1.validation.txt"; }
result_ok() {
    awk -v g="$GPUS" '
      /^RESULT /{n++;for(i=2;i<=NF;i++){split($i,a,"=");v[a[1]]=a[2]}}
      END{exit(n!=1 || v["prog"]!="cuda" || v["gpus"]!=g)}' "$1"
}
{
    date --iso-8601=seconds
    printf 'mode=%s\nexpected_gpus=%s\n' "$MODE" "$GPUS"
    printf 'command=';printf '%q ' "$@";printf '\n'
    if [[ -r /proc/driver/nvidia/params ]]; then
        awk '/RmProfilingAdminOnly/{print}' /proc/driver/nvidia/params
    fi
} > "$OUT.diagnostic.txt"
if [[ "$MODE" == native ]]; then
    nvidia-smi --query-gpu=timestamp,index,utilization.gpu,utilization.memory,memory.used,memory.total \
        --format=csv -lms 200 > "$OUT.telemetry.csv" 2> "$OUT.telemetry.err" &
    SAMPLER=$!
    date --iso-8601=ns >> "$OUT.diagnostic.txt"
    "$@" > "$OUT.native.txt" 2> "$OUT.native.err"
    date --iso-8601=ns >> "$OUT.diagnostic.txt"
    stop_sampler
    result_ok "$OUT.native.txt" || { echo 'error: missing/mismatched native RESULT' >&2; exit 1; }
    if check telemetry "$OUT.telemetry.csv"; then echo NATIVE_TELEMETRY > "$OUT.profile_state"
    else echo NATIVE_NO_TELEMETRY > "$OUT.profile_state"; fi
    exit 0
fi
[[ "$MODE" == auto || "$MODE" == trace || "$MODE" == metrics ]] || { echo 'error: unknown profile mode' >&2; exit 1; }
if ! command -v nvprof >/dev/null; then
    echo UNAVAILABLE > "$OUT.profile_state";echo 'nvprof missing' > "$OUT.profile.err";exit 0
fi
export NVPROF_TMPDIR="$OUT.nvprof_tmp"
mkdir -p "$NVPROF_TMPDIR"
nvprof --version >> "$OUT.diagnostic.txt" 2>&1 || true
metrics() {
    nvprof --query-metrics > "$OUT.metrics_available.txt" 2>&1 || true
    # Single step invocation/context, aggregate CSV, counters separate from trace.
    if nvprof --replay-mode application --kernels '::step:2' \
        --metrics achieved_occupancy,dram_read_throughput,dram_write_throughput \
        --csv --log-file "$OUT.metrics.csv" "$@" > "$OUT.profile.txt" 2> "$OUT.profile.err"; then
        result_ok "$OUT.profile.txt" && check metrics "$OUT.metrics.csv"
    else return 1; fi
}
trace() {
    if nvprof --normalized-time-unit ms --print-gpu-trace --print-api-trace --csv \
        --log-file "$OUT.trace.csv" "$@" > "$OUT.trace.txt" 2> "$OUT.trace.err"; then
        result_ok "$OUT.trace.txt" && check trace "$OUT.trace.csv"
    else return 1; fi
}
if [[ "$MODE" != trace ]] && metrics "$@"; then echo METRICS > "$OUT.profile_state"
elif [[ "$MODE" != metrics ]] && trace "$@"; then echo TRACE_ONLY > "$OUT.profile_state"
else echo UNAVAILABLE > "$OUT.profile_state"; fi
