#!/bin/bash
# C4: один bsub на эксперимент. Контроллер работает на frontend без вычислений.
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
BATCH=""; DRY=0; FOREGROUND=0; STARTED=""; GPU_ONLY=0; PROFILE_ONLY=0; CPU_ONLY=0; COMPARISON=0; VISUALIZATION=0; CUSTOM=0
KNOWN_JOBS=()
while (($#)); do
    case "$1" in
        --resume) BATCH=$(realpath -- "$2"); shift 2;;
        --dry-run) DRY=1; shift;;
        --foreground) FOREGROUND=1; shift;;
        --started-file) STARTED=$2; shift 2;;
        --cuda-only) GPU_ONLY=1; shift;;
        --profile-only) GPU_ONLY=1; PROFILE_ONLY=1; shift;;
        --cpu-checks) CPU_ONLY=1; shift;;
        --comparison) COMPARISON=1; shift;;
        --known-job)
            [[ "$2" =~ ^[0-9]+:[1-9][0-9]*$ ]] || { echo 'error: --known-job JOBID:REQUESTED_SLOTS' >&2; exit 1; }
            KNOWN_JOBS+=("$2"); shift 2;;
        *) echo "usage: $0 [--cuda-only|--profile-only|--cpu-checks|--comparison] [--known-job JOBID:SLOTS] [--dry-run] [--foreground] [--resume BATCH]" >&2; exit 1;;
    esac
done
(( !CPU_ONLY || !GPU_ONLY )) || { echo 'error: CPU and GPU scopes conflict' >&2; exit 1; }
(( !COMPARISON || (!CPU_ONLY && !GPU_ONLY) )) || { echo 'error: comparison scope conflicts with pilot scope' >&2; exit 1; }
if [[ -z "$BATCH" ]]; then
    source "$ROOT/polus/node/config.sh"
    if (( COMPARISON )); then source "$ROOT/polus/node/comparison_config.sh"; fi
else
    source "$BATCH/config.sh"
    SCOPE=$(awk -F '\t' '$1=="scope"{print $2}' "$BATCH/series.tsv")
    if [[ "$SCOPE" == node_transfer_timing || "$SCOPE" == cuda_mpi_tuning ]]; then
        (( !GPU_ONLY && !CPU_ONLY && !COMPARISON )) || { echo 'error: custom series requires its own controller' >&2; exit 1; }
        CUSTOM=1
    elif [[ "$SCOPE" == cuda_visualization ]]; then
        (( !GPU_ONLY && !CPU_ONLY && !COMPARISON )) || { echo 'error: visualization requires its own controller' >&2; exit 1; }
        VISUALIZATION=1; GPU_ONLY=1
    elif [[ "$SCOPE" == node_comparison ]]; then
        (( !GPU_ONLY && !CPU_ONLY )) || { echo 'error: cannot resume comparison as pilot' >&2; exit 1; }
        COMPARISON=1
        source "$BATCH/comparison_config.sh"
    elif (( COMPARISON )); then echo 'error: --comparison requires comparison series' >&2; exit 1
    elif [[ "$SCOPE" == cpu_checks ]]; then
        (( !GPU_ONLY )) || { echo 'error: cannot resume CPU checks as GPU series' >&2; exit 1; }
        CPU_ONLY=1
    elif (( CPU_ONLY )); then echo 'error: --cpu-checks requires CPU check series' >&2; exit 1
    elif [[ "$SCOPE" == cuda_profiles ]]; then
        if (( GPU_ONLY && !PROFILE_ONLY )); then echo 'error: profile series requires profile controller' >&2; exit 1; fi
        GPU_ONLY=1; PROFILE_ONLY=1
    elif [[ "$SCOPE" == cuda_only ]]; then
        if (( PROFILE_ONLY )); then echo 'error: cannot resume timing series as profiles' >&2; exit 1; fi
        GPU_ONLY=1
    elif (( GPU_ONLY )); then echo 'error: cannot resume CPU series as CUDA-only' >&2; exit 1; fi
fi
for n in "$PILOT_N" "$REPEATS" "$K" "$MAX_INFLIGHT" "$MAX_QUEUED_CORES" "${BLOCKS[@]}"; do
    [[ "$n" =~ ^[1-9][0-9]*$ ]] || { echo "error: invalid positive count" >&2; exit 1; }
done
(( PILOT_N>=2 && K>=2 && MAX_QUEUED_CORES>=20 )) || exit 1
(( ${#BLOCKS[@]}>0 )) || exit 1
[[ "$POLL_SECONDS" =~ ^[0-9]+([.][0-9]+)?$ && "$SUBMIT_DELAY" =~ ^[0-9]+([.][0-9]+)?$ ]] || exit 1
for block in "${BLOCKS[@]}"; do [[ "$block" == 128 || "$block" == 256 || "$block" == 512 ]] || exit 1; done
if (( COMPARISON )); then
    [[ "${SIZES[*]}" == '128 256 512' && "${LENGTHS[*]}" == '1 pi' && "$REPEATS" == 5 && "$T" == 0.02 && "$K" == 40 && "$COMPARISON_BLOCK" == 256 ]] || {
        echo 'error: comparison configuration differs from D75 matrix' >&2; exit 1;
    }
fi
if [[ -z "$BATCH" ]]; then
    read -r BUILD < "$ROOT/results/polus_node_latest_build.txt"
    EXES=()
    if (( !CPU_ONLY )); then EXES+=(wave_cuda); fi
    if (( COMPARISON )); then EXES+=(wave_seq wave_omp wave_mpi affinity_omp affinity_mpi)
    elif (( !GPU_ONLY )); then EXES+=(wave_seq wave_omp wave_mpi wave_mpi_omp affinity_omp affinity_mpi); fi
    for exe in "${EXES[@]}"; do
        [[ -x "$BUILD/bin/$exe" ]] || { echo "error: missing node build $exe" >&2; exit 1; }
    done
    PREFIX=polus_cuda_pilot
    if (( GPU_ONLY )); then PREFIX=polus_cuda_gpu_pilot; fi
    if (( PROFILE_ONLY )); then PREFIX=polus_cuda_profiles; fi
    if (( CPU_ONLY )); then PREFIX=polus_cpu_checks; fi
    if (( COMPARISON )); then PREFIX=polus_comparison; fi
    BATCH=$(mktemp -d "$ROOT/results/${PREFIX}_$(date +%Y%m%d_%H%M%S)_XXXXXX")
    mkdir -p "$BATCH/"{bin,src,data,raw,logs,status,metadata,profiles}
    cp -p "$BUILD/bin/"* "$BATCH/bin/"
    cp "$BUILD/src/"* "$BATCH/src/"
    cp "$BUILD/"{environment.txt,commands.txt,build.txt,sha256.txt} "$BATCH/metadata/"
    cp "$ROOT/polus/node/"{config.sh,submit.sh,job.sh,affinity.sh,cpu_topology.sh,profile.sh,validate_profile.awk} "$BATCH/"
    if (( COMPARISON )); then cp "$ROOT/polus/node/"{comparison_config.sh,requested_slots.awk} "$BATCH/"; fi
    printf 'case_id\tkind\tprog\tN\tL\tprocs\tthreads\tgpus\tblock\trepeat\tT\tK\n' > "$BATCH/experiments.tsv"
    row() { printf '%s\t%s\t%s\t%s\t1\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$@" >> "$BATCH/experiments.tsv"; }
    # Шесть одиночных функциональных проверок. CPU Nmax — оценка лимита очереди,
    # она не является средней последовательной базой будущей таблицы.
    if (( !GPU_ONLY && !COMPARISON )); then
    row check_seq128 check seq 128 1 1 0 0 1 0.02 20
    row check_omp20 check omp 128 1 20 0 0 1 0.02 20
    row check_omp160 check omp 128 1 160 0 0 1 0.02 20
    row check_mpi20 check mpi 128 20 1 0 0 1 0.02 20
    row check_hybrid20x8 check mpi_omp 128 20 8 0 0 1 0.02 20
    row check_seq_limit check seq "$PILOT_N" 1 1 0 0 1 "$T" "$K"
    fi
    if (( COMPARISON )); then
        for n in "${SIZES[@]}"; do
            for length in "${LENGTHS[@]}"; do
                for mode in seq mpi omp cuda1 cuda2; do
                    prog=$mode; procs=1; threads=1; gpus=0; block=0
                    case "$mode" in
                        mpi) procs=20;;
                        omp) threads=20;;
                        cuda1|cuda2) prog=cuda; gpus=${mode#cuda}; block=$COMPARISON_BLOCK;;
                    esac
                    for ((r=1;r<=REPEATS;r++)); do
                        printf '%s\ttiming\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
                            "${mode}_N${n}_L${length}_R${r}" "$prog" "$n" "$length" "$procs" "$threads" "$gpus" "$block" "$r" "$T" "$K" >> "$BATCH/experiments.tsv"
                    done
                done
            done
        done
    elif (( CPU_ONLY )); then :
    elif (( PROFILE_ONLY )); then
        for diagnostic in native trace metrics; do
            for g in 1 2; do
                row "${diagnostic}_N${PILOT_N}_G${g}_B256" "profile_$diagnostic" cuda "$PILOT_N" 1 1 "$g" 256 1 "$T" "$K"
            done
        done
    else
    for b in "${BLOCKS[@]}"; do
        for g in 1 2; do
            for ((r=1;r<=REPEATS;r++)); do
                row "cuda_N${PILOT_N}_G${g}_B${b}_R${r}" timing cuda "$PILOT_N" 1 1 "$g" "$b" "$r" "$T" "$K"
            done
        done
    done
    for b in "${BLOCKS[@]}"; do
        for g in 1 2; do row "profile_N${PILOT_N}_G${g}_B${b}" profile cuda "$PILOT_N" 1 1 "$g" "$b" 1 "$T" "$K"; done
    done
    fi
    printf 'case_id\tjob_id\n' > "$BATCH/jobs.tsv"
    printf 'expected_cases\t%s\nrepeats\t%s\n' "$(( $(wc -l < "$BATCH/experiments.tsv")-1 ))" "$REPEATS" > "$BATCH/series.tsv"
    if (( GPU_ONLY )); then printf 'scope\tcuda_only\n' >> "$BATCH/series.tsv"; fi
    if (( PROFILE_ONLY )); then
        printf 'expected_cases\t6\nrepeats\t1\nscope\tcuda_profiles\n' > "$BATCH/series.tsv"
        sha256sum "$BATCH/"{config.sh,job.sh,profile.sh,validate_profile.awk,submit.sh} > "$BATCH/metadata/diagnostics.sha256"
    fi
    if (( CPU_ONLY )); then
        printf 'expected_cases\t6\nrepeats\t1\nscope\tcpu_checks\nrequired_smt\t8\n' > "$BATCH/series.tsv"
        sha256sum "$BATCH/"{config.sh,job.sh,affinity.sh,cpu_topology.sh,submit.sh,series.tsv} > "$BATCH/metadata/cpu_scripts.sha256"
    fi
    if (( COMPARISON )); then
        printf 'expected_cases\t150\nrepeats\t5\nscope\tnode_comparison\nrequired_smt\t0\n' > "$BATCH/series.tsv"
        sha256sum "$BATCH/"{config.sh,comparison_config.sh,submit.sh,job.sh,affinity.sh,cpu_topology.sh,requested_slots.awk,series.tsv,experiments.tsv} > "$BATCH/metadata/comparison_scripts.sha256"
    fi
    printf 'job_id\trequested_slots\n' > "$BATCH/metadata/known_jobs.tsv"
    for known in ${KNOWN_JOBS[@]+"${KNOWN_JOBS[@]}"}; do printf '%s\t%s\n' "${known%:*}" "${known#*:}" >> "$BATCH/metadata/known_jobs.tsv"; done
    sha256sum "$BATCH/experiments.tsv" > "$BATCH/metadata/manifest.sha256"
fi
awk -F '\t' 'NR>1{if(seen[$1]++)exit 1}' "$BATCH/experiments.tsv"
POINTER=polus_node_latest_batch.txt
if (( GPU_ONLY )); then POINTER=polus_cuda_latest_gpu_batch.txt; fi
if (( PROFILE_ONLY )); then POINTER=polus_cuda_latest_profile_batch.txt; fi
if (( CPU_ONLY )); then POINTER=polus_cpu_latest_check_batch.txt; fi
if (( COMPARISON )); then POINTER=polus_comparison_latest_batch.txt; fi
if (( VISUALIZATION )); then POINTER=polus_cuda_vis_latest_batch.txt; fi
if (( CUSTOM )); then POINTER="polus_${SCOPE}_latest_batch.txt"; fi
printf '%s\n' "$BATCH" > "$ROOT/results/$POINTER"
echo "Batch directory: $BATCH"
echo "Experiments: $(( $(wc -l < "$BATCH/experiments.tsv")-1 ))"
if (( !DRY && !FOREGROUND )); then
    for cmd in nohup setsid flock; do command -v "$cmd" >/dev/null; done
    ACK=$(mktemp "$BATCH/metadata/start_XXXXXX.pid")
    EXTRA_ARGS=()
    for known in ${KNOWN_JOBS[@]+"${KNOWN_JOBS[@]}"}; do EXTRA_ARGS+=(--known-job "$known"); done
    nohup setsid bash "$BATCH/submit.sh" --resume "$BATCH" --foreground --started-file "$ACK" ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} \
        </dev/null >> "$BATCH/submission.log" 2>&1 &
    PID=$!
    for ((a=0;a<300;a++)); do
        if [[ -s "$ACK" ]]; then
            echo "Submission worker confirmed: $(cat "$ACK")"
            echo "Log: $BATCH/submission.log"; exit 0
        fi
        kill -0 "$PID" 2>/dev/null || { echo "error: worker exited; inspect submission.log" >&2; exit 1; }
        sleep 0.1
    done
    echo "error: startup not acknowledged; inspect log before retry" >&2; exit 1
fi
PENDING="$BATCH/metadata/submission_pending.txt"
if (( !DRY )); then
    command -v bsub >/dev/null; command -v bjobs >/dev/null
    exec 9> "$BATCH/.submission.lock"; flock -n 9 || { echo "error: worker already active" >&2; exit 1; }
    KNOWN_FILE="$BATCH/metadata/known_jobs.tsv"
    if [[ ! -f "$KNOWN_FILE" ]]; then printf 'job_id\trequested_slots\n' > "$KNOWN_FILE"; fi
    for known in ${KNOWN_JOBS[@]+"${KNOWN_JOBS[@]}"}; do
        known_id=${known%:*}; known_slots=${known#*:}
        awk -F '\t' -v id="$known_id" -v slots="$known_slots" 'NR>1&&$1==id&&$2!=slots{exit 1}' "$KNOWN_FILE" || {
            echo 'error: conflicting requested slots for known job' >&2; exit 1;
        }
        if ! awk -F '\t' -v id="$known_id" 'NR>1&&$1==id{found=1} END{exit !found}' "$KNOWN_FILE"; then
            printf '%s\t%s\n' "$known_id" "$known_slots" >> "$KNOWN_FILE"
        fi
    done
    if [[ -s "$PENDING" ]]; then
        read -r CASE < "$PENDING"
        if awk -F '\t' -v id="$CASE" 'NR>1&&$1==id{n++} END{exit(n!=1)}' "$BATCH/jobs.tsv"; then : > "$PENDING"
        else echo "error: unconfirmed bsub receipt for $CASE; reconcile bjobs/bhist before retry" >&2; exit 1; fi
    fi
    STATE=RUNNING
    state() { printf '%s pid=%s date=%s\n' "$STATE" "$$" "$(date --iso-8601=seconds)" > "$BATCH/submission.state.tmp"; mv "$BATCH/submission.state.tmp" "$BATCH/submission.state"; }
    finish() { local rc=$?; if ((rc!=0)); then STATE=FAILED; fi; state; }
    trap finish EXIT
    trap 'exit 130' INT
    trap 'exit 143' TERM
    printf '%s\n' "$$" > "$BATCH/submission.pid"; state
    if [[ -n "$STARTED" ]]; then printf '%s\n' "$$" > "$STARTED"; fi
fi
while IFS=$'\t' read -r CASE KIND MODE N L P THREADS GPUS BLOCK REPEAT T K; do
    [[ "$CASE" == case_id ]] && continue
    if awk -F '\t' -v id="$CASE" 'NR>1&&$1==id{n++} END{exit(n!=1)}' "$BATCH/jobs.tsv"; then continue; fi
    NAME="p_${BATCH##*_}_${CASE}"
    ARGS=(-J "$NAME" -n 20 -R 'span[hosts=1]' -x -gpu 'num=2:mode=exclusive_process'
          -cwd "$BATCH" -o "$BATCH/logs/$CASE.%J.out" -e "$BATCH/logs/$CASE.%J.err")
    # LSF applies per-job SMT; do not run privileged ppc64_cpu --smt=... here.
    # Existing manual affinity stays in place; effective SMT/online CPUs are
    # checked on the execution host before the helper and the PDE.
    if (( COMPARISON || VISUALIZATION || CUSTOM )); then ARGS+=(-env 'all,~LSB_JOB_SMT_MODE,NODE_REQUIRED_SMT=0')
    elif [[ "$MODE" != cuda ]]; then ARGS+=(-env 'all,LSB_JOB_SMT_MODE=8,NODE_REQUIRED_SMT=8'); fi
    if [[ -n "$QUEUE" ]]; then ARGS+=(-q "$QUEUE"); fi
    if [[ -n "$TARGET_HOST" ]]; then ARGS+=(-m "$TARGET_HOST"); fi
    if (( DRY )); then printf 'bsub '; printf '%q ' "${ARGS[@]}" bash "$BATCH/job.sh" "$BATCH" "$CASE"; printf '\n'; continue; fi
    while true; do
        for failed in "$BATCH/status/"*.failed; do
            [[ ! -f "$failed" ]] || { echo "error: experiment failed: $failed; remaining submissions stopped" >&2; exit 1; }
        done
        QUEUE_RC=0
        LC_ALL=C bjobs -u "$(id -un)" -o 'jobid stat slots' -noheader \
            > "$BATCH/metadata/queue_latest.txt" 2> "$BATCH/metadata/queue_latest.err" || QUEUE_RC=$?
        # LSF может сообщать об отсутствии заданий в stdout/stderr и с разным rc.
        # Только целый ответ из этих строк считается пустой очередью: ошибка
        # сервера или неподдерживаемый формат не превращаются в нулевую загрузку.
        if awk '
            {gsub(/\r/,"");sub(/^[ \t]+/,"");sub(/[ \t]+$/,"")}
            NF {seen=1;if($0 !~ /^No (unfinished )?jobs? found[.!]?$/)bad=1}
            END {exit(!seen || bad)}' "$BATCH/metadata/queue_latest.txt" "$BATCH/metadata/queue_latest.err"; then
            ACTIVE=0; CORES=0
        else
            if (( QUEUE_RC!=0 )); then
                cat "$BATCH/metadata/queue_latest.txt" "$BATCH/metadata/queue_latest.err" >&2
                exit 1
            fi
            if (( COMPARISON || VISUALIZATION || CUSTOM )); then
                while read -r foreign_id foreign_state foreign_slots; do
                    [[ "$foreign_slots" == - && "$foreign_state" != DONE && "$foreign_state" != EXIT ]] || continue
                    [[ "$foreign_id" =~ ^[0-9]+$ ]] || { echo 'error: unsupported pending job identifier' >&2; exit 1; }
                    if awk -F '\t' -v id="$foreign_id" 'NR>1&&$2==id{found=1} END{exit !found}' "$BATCH/jobs.tsv" || \
                       awk -F '\t' -v id="$foreign_id" 'NR>1&&$1==id{found=1} END{exit !found}' "$KNOWN_FILE"; then continue; fi
                    DETAIL="$BATCH/metadata/queue_job_${foreign_id}.txt"
                    LC_ALL=C bjobs -l "$foreign_id" > "$DETAIL" 2> "$DETAIL.err" || {
                        echo "error: cannot read requested slots for job $foreign_id; inspect $DETAIL.err" >&2; exit 1;
                    }
                    REQUESTED=$(awk -v job="$foreign_id" -f "$BATCH/requested_slots.awk" "$DETAIL") || {
                        echo "error: cannot verify requested slots for job $foreign_id; inspect $DETAIL" >&2; exit 1;
                    }
                    printf '%s\t%s\n' "$foreign_id" "$REQUESTED" >> "$KNOWN_FILE"
                done < "$BATCH/metadata/queue_latest.txt"
            fi
            { printf 'job_id\trequested_slots\n';
              awk -F '\t' 'NR>1{print $2 "\t20"}' "$BATCH/jobs.tsv"
              tail -n +2 "$BATCH/metadata/known_jobs.tsv"
            } > "$BATCH/metadata/queue_known.tsv"
            if ! COUNTS=$(awk '
                FNR==NR {if(FNR>1)requested[$1]=$2;next}
                NF {
                    if(NF!=3 || $1!~/^[0-9]+(\[[0-9]+\])?$/){bad=1;next}
                    if($2=="DONE" || $2=="EXIT")next
                    slots=$3
                    # Только собственные -n20 или явно известные запросы
                    # внешних заданий (например, CPU inspection -n20).
                    if(slots=="-" && ($1 in requested))slots=requested[$1]
                    if(slots!~/^[0-9]+$/ || slots<=0){bad=1;next}
                    if(($1 in requested) && slots<requested[$1])slots=requested[$1]
                    n++;cores+=slots
                }
                END {if(bad)exit 1;print n+0,cores+0}' "$BATCH/metadata/queue_known.tsv" "$BATCH/metadata/queue_latest.txt"); then
                cat "$BATCH/metadata/queue_latest.txt" "$BATCH/metadata/queue_latest.err" >&2
                echo "error: bjobs slots unavailable; inspect queue snapshot" >&2; exit 1
            fi
            read -r ACTIVE CORES <<< "$COUNTS"
        fi
        if (( ACTIVE<MAX_INFLIGHT && CORES+20<=MAX_QUEUED_CORES )); then break; fi
        sleep "$POLL_SECONDS"
    done
    printf '%s\n' "$CASE" > "$PENDING"
    if ! REPLY=$(LC_ALL=C bsub "${ARGS[@]}" bash "$BATCH/job.sh" "$BATCH" "$CASE"); then
        echo "error: bsub failed; receipt may be ambiguous, inspect log/history before resume" >&2; exit 1
    fi
    if [[ "$REPLY" =~ Job\ \<([0-9]+)\> ]]; then JOBID=${BASH_REMATCH[1]}
    else printf '%s\n' "$REPLY" > "$BATCH/metadata/unrecognized_bsub.txt"; echo "error: unrecognized receipt" >&2; exit 1; fi
    printf '%s\t%s\n' "$CASE" "$JOBID" >> "$BATCH/jobs.tsv"
    : > "$PENDING"
    echo "$CASE -> $JOBID"
    sleep "$SUBMIT_DELAY"
done < "$BATCH/experiments.tsv"
if (( !DRY )); then STATE=COMPLETE; echo "COMPLETE: all jobs accepted; computations may still be pending/running."
else echo "Dry run. Submit frozen batch: $0 --resume '$BATCH'"; fi
