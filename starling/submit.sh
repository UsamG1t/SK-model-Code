#!/bin/bash
# Один sbatch = один запуск одной программы. Внутри задания нет серии/повторов.
#   starling/submit.sh [--dry-run]
#   starling/submit.sh --hybrid [--dry-run]
#   starling/submit.sh --resume results/starling_mpi_<серия> [--dry-run]
# По умолчанию постановка отсоединяется от терминала; --foreground — явный режим ожидания.
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
DRY_RUN=0
FOREGROUND=0
STARTED_FILE=""
BATCH=""
HYBRID_REQUESTED=0
while (( $# )); do
    case "$1" in
        --dry-run) DRY_RUN=1; shift ;;
        --hybrid) HYBRID_REQUESTED=1; shift ;;
        --foreground) FOREGROUND=1; shift ;;
        --started-file) STARTED_FILE=$2; shift 2 ;;
        --resume) BATCH=$(realpath -- "$2"); shift 2 ;;
        *) echo "usage: $0 [--hybrid] [--dry-run] [--foreground] [--resume BATCH_DIR]" >&2; exit 1 ;;
    esac
done
if [[ -z "$BATCH" ]]; then
    source "$ROOT/starling/config.sh"
else
    source "$BATCH/config.sh"
fi
MODE=mpi
if [[ -n "$BATCH" ]]; then
    MODE=$(awk -F '\t' '$1=="mode" {print $2}' "$BATCH/series.tsv")
    if [[ -z "$MODE" ]]; then
        MODE=$(awk -F '\t' 'NR>1 && $2!="seq" {print $2; exit}' "$BATCH/experiments.tsv")
        MODE=${MODE:-mpi}  # совместимость с ранее созданными сериями
    fi
    [[ "$MODE" == mpi || "$MODE" == mpi_omp ]] || { echo "error: unsupported frozen batch mode" >&2; exit 1; }
    if (( HYBRID_REQUESTED )) && [[ "$MODE" != mpi_omp ]]; then
        echo "error: --hybrid cannot change the mode of an existing batch" >&2; exit 1
    fi
elif (( HYBRID_REQUESTED )); then
    MODE=mpi_omp
fi
THREADS=1
if [[ "$MODE" == mpi_omp ]]; then
    PROCS=("${HYBRID_PROCS[@]}")
    THREADS=$HYBRID_THREADS
fi
EXE=wave_$MODE
# Явно ограничиваем собственный запрос времени четырнадцатью минутами.
if [[ ! "$TIME_LIMIT" =~ ^([0-9]{2}):([0-9]{2}):([0-9]{2})$ ]]; then
    echo "error: TIME_LIMIT must be HH:MM:SS" >&2; exit 1
fi
SECONDS_REQUESTED=$((10#${BASH_REMATCH[1]} * 3600 + 10#${BASH_REMATCH[2]} * 60 + 10#${BASH_REMATCH[3]}))
if (( SECONDS_REQUESTED < 1 || SECONDS_REQUESTED > 840 )); then
    echo "error: per-job time limit must be at most 00:14:00" >&2; exit 1
fi
for value in "$REPEATS" "$MAX_NODES" "$CORES_PER_NODE" "$K" "$THREADS" "${GRIDS[@]}" "${PROCS[@]}"; do
    [[ "$value" =~ ^[1-9][0-9]*$ ]] || { echo "error: sizes/counts must be positive integers" >&2; exit 1; }
done
(( K >= 2 )) || { echo "error: K must be at least 2" >&2; exit 1; }
for N in "${GRIDS[@]}"; do
    (( N >= 2 )) || { echo "error: N must be at least 2" >&2; exit 1; }
done
if [[ "$MPI_LAUNCHER" != hydra && "$MPI_LAUNCHER" != srun ]]; then
    echo "error: MPI_LAUNCHER must be hydra or srun" >&2; exit 1
fi
if (( !DRY_RUN )); then command -v sbatch >/dev/null; fi

if [[ -z "$BATCH" ]]; then
    [[ -f "$ROOT/results/starling_latest_build.txt" ]] || { echo "error: run starling/build.sh on the cluster first" >&2; exit 1; }
    read -r BUILD < "$ROOT/results/starling_latest_build.txt"
    for exe in wave_seq "$EXE"; do
        [[ -x "$BUILD/bin/$exe" ]] || { echo "error: missing $BUILD/bin/$exe" >&2; exit 1; }
    done
    BATCH=$(mktemp -d "$ROOT/results/starling_${MODE}_$(date +%Y%m%d_%H%M%S)_XXXXXX")
    mkdir -p "$BATCH/"{bin,logs,raw,data,status,metadata}
    cp "$ROOT/starling/config.sh" "$ROOT/starling/job.sh" "$BATCH/"
    cp -p "$BUILD/bin/wave_seq" "$BUILD/bin/$EXE" "$BATCH/bin/"
    cp "$BUILD/environment.txt" "$BUILD/build.txt" "$BUILD/sha256.txt" "$BATCH/metadata/"
    printf 'case_id\tmode\tN\tL\tprocs\tthreads\tnodes\trepeat\tT\tK\n' > "$BATCH/experiments.tsv"
    for L in "${LENGTHS[@]}"; do
        [[ "$L" =~ ^([0-9]+([.][0-9]+)?|pi)$ ]] || { echo "error: lengths must be positive decimal numbers or pi" >&2; exit 1; }
        for N in "${GRIDS[@]}"; do
            if (( INCLUDE_SEQ )); then
                for ((r=1; r<=REPEATS; r++)); do
                    printf 'seq_N%s_L%s_P1_R%s\tseq\t%s\t%s\t1\t1\t1\t%s\t%s\t%s\n' "$N" "$L" "$r" "$N" "$L" "$r" "$T" "$K" >> "$BATCH/experiments.tsv"
                done
            fi
            for P in "${PROCS[@]}"; do
                NODES=$MAX_NODES
                if (( NODES > P )); then NODES=$P; fi
                if (( ((P + NODES - 1) / NODES) * THREADS > CORES_PER_NODE )); then
                    echo "error: P=$P, threads=$THREADS exceed physical-core capacity of $NODES nodes" >&2; exit 1
                fi
                for ((r=1; r<=REPEATS; r++)); do
                    CASE_ID="${MODE}_N${N}_L${L}_P${P}"
                    if [[ "$MODE" == mpi_omp ]]; then CASE_ID+="_T${THREADS}"; fi
                    CASE_ID+="_R${r}"
                    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$CASE_ID" "$MODE" "$N" "$L" "$P" "$THREADS" "$NODES" "$r" "$T" "$K" >> "$BATCH/experiments.tsv"
                done
            done
        done
    done
    printf 'case_id\tjob_id\n' > "$BATCH/jobs.tsv"
    printf 'repeats\t%s\nexpected_cases\t%s\n' "$REPEATS" "$(( $(wc -l < "$BATCH/experiments.tsv") - 1 ))" > "$BATCH/series.tsv"
    printf 'mode\t%s\n' "$MODE" >> "$BATCH/series.tsv"
fi
awk -F '\t' 'NR>1 {if(seen[$1]++) exit 1}' "$BATCH/experiments.tsv" || { echo "error: duplicate experiments in manifest" >&2; exit 1; }
printf '%s\n' "$BATCH" > "$ROOT/results/starling_latest_batch.txt"
echo "Batch directory: $BATCH"
echo "Experiments: $(( $(wc -l < "$BATCH/experiments.tsv") - 1 ))"

if (( !DRY_RUN && !FOREGROUND )); then
    for cmd in nohup setsid flock; do command -v "$cmd" >/dev/null; done
    STARTED_FILE=$(mktemp "$BATCH/metadata/submission_start_XXXXXX.pid")
    # Ни stdin, ни stdout/stderr, ни управляющий терминал SSH не используются.
    # nohup игнорирует SIGHUP; setsid создаёт отдельную сессию процесса постановки.
    nohup setsid bash "$ROOT/starling/submit.sh" --resume "$BATCH" --foreground \
        --started-file "$STARTED_FILE" </dev/null >> "$BATCH/submission.log" 2>&1 &
    LAUNCHER_PID=$!
    LAUNCHER_DONE=0
    for ((attempt=0; attempt<300; attempt++)); do
        if [[ -s "$STARTED_FILE" ]]; then
            read -r WORKER_PID < "$STARTED_FILE"
            echo "Submission worker confirmed: PID=$WORKER_PID (separate session, SIGHUP ignored)"
            echo "Progress/log: $BATCH/submission.log"
            echo "Status: $ROOT/starling/status.sh '$BATCH'"
            echo "COMPLETE in submission.state means every experiment has been accepted by sbatch."
            exit 0
        fi
        if (( !LAUNCHER_DONE )) && ! kill -0 "$LAUNCHER_PID" 2>/dev/null; then
            if wait "$LAUNCHER_PID"; then LAUNCHER_DONE=1; else
                echo "error: submission worker did not start; inspect $BATCH/submission.log" >&2
                exit 1
            fi
        fi
        sleep 0.1
    done
    echo "error: no startup acknowledgement; inspect $BATCH/submission.log before retrying" >&2
    exit 1
fi

if (( !DRY_RUN )); then
    # Один процесс постановки на серию, даже при повторном запуске --resume.
    command -v flock >/dev/null
    exec 9> "$BATCH/.submission.lock"
    flock -n 9 || { echo "error: a submission worker already holds this batch lock" >&2; exit 1; }
    PENDING="$BATCH/metadata/submission_pending.txt"
    if [[ -s "$PENDING" ]]; then
        read -r UNCONFIRMED_CASE < "$PENDING"
        if awk -F '\t' -v id="$UNCONFIRMED_CASE" 'NR>1 && $1==id {found=1} END {exit !found}' "$BATCH/jobs.tsv"; then
            : > "$PENDING"
        else
            echo "error: interrupted sbatch receipt for $UNCONFIRMED_CASE; inspect squeue/sacct before resubmitting" >&2
            exit 1
        fi
    fi
    SUBMISSION_STATE=RUNNING
    submission_state() {
        printf '%s pid=%s date=%s\n' "$SUBMISSION_STATE" "$$" "$(date --iso-8601=seconds)" > "$BATCH/submission.state.tmp"
        mv "$BATCH/submission.state.tmp" "$BATCH/submission.state"
    }
    submission_exit() {
        rc=$?
        if (( rc != 0 )) && [[ "$SUBMISSION_STATE" == RUNNING ]]; then SUBMISSION_STATE=FAILED; fi
        submission_state
    }
    trap submission_exit EXIT
    trap 'SUBMISSION_STATE=INTERRUPTED; exit 130' INT
    trap 'SUBMISSION_STATE=INTERRUPTED; exit 143' TERM
    printf '%s\n' "$$" > "$BATCH/submission.pid"
    submission_state
    if [[ -n "$STARTED_FILE" ]]; then printf '%s\n' "$$" > "$STARTED_FILE"; fi
fi
while IFS=$'\t' read -r CASE MODE N L P THREADS NODES REPEAT T K; do
    [[ "$CASE" == case_id ]] && continue
    # --resume ставит только ещё не принятые sbatch задания; работающие/завершённые не дублируются.
    if awk -F '\t' -v id="$CASE" 'NR>1 && $1==id {found=1} END {exit !found}' "$BATCH/jobs.tsv"; then continue; fi
    ARGS=(--parsable --job-name="wave_${CASE}" --time="$TIME_LIMIT"
          --nodes="$NODES" --ntasks="$P" --cpus-per-task="$THREADS" --hint=nomultithread
          --mem="$MEM_PER_NODE" --chdir="$BATCH" --export=ALL --no-requeue
          --output="$BATCH/logs/${CASE}.%j.out" --error="$BATCH/logs/${CASE}.%j.err")
    if [[ -n "$PARTITION" ]]; then ARGS+=(--partition="$PARTITION"); fi
    if [[ -n "$ACCOUNT" ]]; then ARGS+=(--account="$ACCOUNT"); fi
    if [[ -n "$QOS" ]]; then ARGS+=(--qos="$QOS"); fi
    if (( EXCLUSIVE )); then ARGS+=(--exclusive); fi
    if (( DRY_RUN )); then
        printf 'sbatch '; printf '%q ' "${ARGS[@]}" "$BATCH/job.sh" "$BATCH" "$CASE"; printf '\n'
        continue
    fi
    # При сбое сохраняем уже принятые JobID и прекращаем постановку. Автоповтора sbatch нет.
    printf '%s\n' "$CASE" > "$PENDING"
    if ! REPLY=$(sbatch "${ARGS[@]}" "$BATCH/job.sh" "$BATCH" "$CASE"); then
        : > "$PENDING"
        echo "error: submission stopped at $CASE; accepted jobs remain in $BATCH/jobs.tsv" >&2
        echo "Resume after fixing the cause: $0 --resume '$BATCH'" >&2
        exit 1
    fi
    JOB_ID=${REPLY%%;*}
    if [[ ! "$JOB_ID" =~ ^[0-9]+$ ]]; then
        printf '%s\n' "$REPLY" > "$BATCH/metadata/unrecognized_sbatch_${CASE}.txt"
        echo "error: unrecognized sbatch reply; inspect squeue before resubmitting $CASE" >&2; exit 1
    fi
    printf '%s\t%s\n' "$CASE" "$JOB_ID" >> "$BATCH/jobs.tsv"
    : > "$PENDING"
    echo "$CASE -> $JOB_ID"
    sleep "$SUBMIT_DELAY"
done < "$BATCH/experiments.tsv"
if (( DRY_RUN )); then
    echo "Dry run only. Submit this frozen batch: $0 --resume '$BATCH'"
else
    SUBMISSION_STATE=COMPLETE
    echo "Submitted. Queue: squeue -u \"\$USER\""
    echo "After completion, collect locally after copying the batch, or via Slurm:"
    echo "srun --time=00:14:00 --nodes=1 --ntasks=1 --cpus-per-task=1 --mpi=none python3 '$ROOT/starling/collect.py' '$BATCH'"
fi
