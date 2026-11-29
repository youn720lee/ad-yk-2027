# Sourced by experiment.sh. The full-run worker owns the lock and writes its status.
write_pipeline_status() {
    local tmp="$EXP/.pipeline.status.$$"
    printf '%s\t%s\t%s\t%s\n' "$1" "$pipeline_stage" "$2" "$pipeline_log" > "$tmp"
    mv -f -- "$tmp" "$EXP/pipeline.status"
}

pipeline_step() {
    pipeline_stage=$1
    shift
    write_pipeline_status RUNNING -
    printf '\n[진행 중] %s\n' "$pipeline_stage"
    "$@" 9>&-
}

finish_pipeline() {
    local code=$1
    if (( code == 0 )); then
        write_pipeline_status COMPLETED 0
        printf '\n[완료] 전체 실험 종료. 결과 파일: %s/comparison.csv\n' "$EXP"
    else
        write_pipeline_status FAILED "$code"
        printf '\n[실패] %s 단계에서 종료했습니다 (종료 코드 %s).\n' "$pipeline_stage" "$code" >&2
    fi
}

run_pipeline() {
    mkdir -p "$EXP"
    exec 9>"$EXP/pipeline.lock"
    flock -n 9 || { echo '실행 잠금을 얻지 못했습니다. experiment.sh status로 확인하세요.' >&2; return 1; }
    pipeline_log=${AD_YK_PIPELINE_LOG:--}
    pipeline_stage='실행 환경 확인'
    trap 'finish_pipeline "$?"' EXIT
    trap 'exit 143' TERM
    trap 'exit 130' INT
    pipeline_step '실행 환경 확인' check_environment
    pipeline_step 'Tianchi 데이터 전처리' prepare
    pipeline_step 'Tianchi SFT 학습' train sft
    pipeline_step 'Tianchi SFT + GRPO 학습' train grpo
    pipeline_step 'Tianchi SFT + Evidence-Aware GRPO 학습' train evidence-aware-grpo
    pipeline_step 'Tianchi SFT MMAD 평가' evaluate sft
    pipeline_step 'Tianchi SFT + GRPO MMAD 평가' evaluate grpo
    pipeline_step 'Tianchi SFT + Evidence-Aware GRPO MMAD 평가' evaluate evidence-aware-grpo
    pipeline_step 'MMAD 비교표 작성' compare
}

launch_and_follow() {
    local log worker code=0
    mkdir -p "$EXP/logs"
    log=$(mktemp "$EXP/logs/pipeline-XXXXXXXX.log")
    AD_YK_PIPELINE_LOG="$log" nohup bash "$P/experiment.sh" all </dev/null >"$log" 2>&1 &
    worker=$!
    printf '실행 로그: %s\n실험이 끝나면 이 화면도 자동으로 종료됩니다.\n' "$log"
    trap 'echo "로그 보기를 종료합니다. 실행 상태는 experiment.sh status로 확인하세요."; exit 130' INT
    tail -n +1 -f --pid="$worker" -- "$log"
    wait "$worker" || code=$?
    if (( code != 0 )); then
        printf '실험 프로세스 종료 코드: %s. 로그: %s\n' "$code" "$log" >&2
    fi
    return "$code"
}

pipeline_status() {
    local state stage code log
    if [[ ! -f "$EXP/pipeline.status" ]]; then
        if [[ -s "$EXP/comparison.csv" && -f "$EXP/pipeline.log" ]] &&
            tail -n 3 "$EXP/pipeline.log" | grep -Eq '^(Evidence minus plain GRPO:|Evidence-Aware GRPO − GRPO \(MMAD 평균\):)'; then
            printf '[완료 기록] 이전 실행의 최종 비교 결과를 확인했습니다. 결과 파일: %s/comparison.csv\n' "$EXP"
        else
            echo '[상태 미확인] 전체 실행 상태 기록이 없습니다. 이전 버전의 작업이나 개별 명령은 여기서 진행 여부를 확인할 수 없습니다.'
        fi
        return
    fi
    IFS=$'\t' read -r state stage code log < "$EXP/pipeline.status"
    case "$state" in
        COMPLETED) printf '[완료] 전체 실험 종료. 결과 파일: %s/comparison.csv\n' "$EXP" ;;
        FAILED) printf '[실패] %s (종료 코드 %s)\n' "$stage" "$code" ;;
        RUNNING)
            local lock_code=0
            flock -n -E 75 -s "$EXP/pipeline.lock" true || lock_code=$?
            case "$lock_code" in
                75) printf '[진행 중] %s\n' "$stage" ;;
                0)  printf '[중단 의심] 완료 기록 없이 실행 잠금이 풀렸습니다. 마지막 단계: %s\n' "$stage" ;;
                *)  printf '[상태 미확인] 실행 잠금을 검사할 수 없습니다. 마지막 단계: %s\n' "$stage" ;;
            esac ;;
        *) printf '[상태 미확인] 알 수 없는 상태 기록: %s\n' "$state"; return 1 ;;
    esac
    if [[ "$log" != - && -f "$log" ]]; then
        printf '로그: %s\n마지막 로그 기록 시간: %s\n' "$log" "$(date -r "$log" '+%F %T %Z')"
    fi
}
