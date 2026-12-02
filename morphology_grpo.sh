#!/usr/bin/env bash
set -euo pipefail

usage() {
    echo 'Usage: bash morphology_grpo.sh {prepare|check|train ARM|eval ARM|compare|run|all|status}'
    echo 'ARM: morphology-correctness-grpo | morphology-cycle-grpo'
}
case "${1:-help}" in help|-h|--help) usage; exit 0 ;; esac

P=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PIPELINE_ENTRY="$P/morphology_grpo.sh"
cd -- "${AD_YK_PROJECT_ROOT:-$P/../..}"
ROOT=$PWD
PY="$ROOT/.venv/bin/python"
MODEL="$ROOT/models/Qwen3-VL-8B-Instruct"
RAW="$ROOT/data/multidomain"
CAP=${MD_PER_SOURCE:-1000}
SEED=${MD_GRPO_SEED:-17}
STEPS=${MD_GRPO_STEPS:-128}
for value in "$CAP" "$SEED"; do
    [[ "$value" =~ ^(0|[1-9][0-9]*)$ ]] || { echo 'Expected a nonnegative integer cap and seed.' >&2; exit 2; }
done
[[ "$STEPS" =~ ^[1-9][0-9]*$ ]] || { echo 'Expected positive MD_GRPO_STEPS.' >&2; exit 2; }
SFT_EXP="$ROOT/runs/multidomain-sft-cap${CAP}-seed17-v1"
SFT="$SFT_EXP/sft/final"
DATA="$SFT_EXP/data/train.jsonl"
BASELINE="$ROOT/runs/mmad-full-qwen3vl8b-1shot-v1"
EXP="$ROOT/runs/morphology-grpo-cap${CAP}-steps${STEPS}-seed${SEED}-v1"
LEGACY="$ROOT/runs/multidomain-grpo-cap${CAP}-steps${STEPS}-seed${SEED}-v1"
ARMS=(morphology-correctness-grpo morphology-cycle-grpo)
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
source "$P/pipeline.sh"

check_environment() {
    [[ -x "$PY" && -f "$MODEL/config.json" ]] || { echo "Missing project .venv or Qwen model under $ROOT" >&2; return 1; }
    mkdir -p -- "$EXP/logs"
}

prepare_data() {
    "$PY" "$P/morphology_data.py" --data "$DATA" --image-root "$RAW" --sft "$SFT" \
        --seed "$SEED" --out "$EXP/data" 2>&1 | tee -a "$EXP/logs/prepare.log"
}

trainer() {
    local arm=$1
    shift
    "$PY" "$P/morphology_grpo.py" "$arm" --base "$MODEL" --sft "$SFT" --out "$EXP/$arm" \
        --data "$DATA" --image-root "$RAW" --morphology-data "$EXP/data/train.jsonl" \
        --seed "$SEED" --steps "$STEPS" --prompts-per-step 2 --group-size 8 --rollout-chunk 2 \
        --max-new-tokens 160 --max-pixels 1048576 --ppo-epochs 2 --lr 1e-6 --save-every 16 "$@"
}

check_inputs() {
    trainer "${ARMS[0]}" --check-data
    "$PY" "$P/multidomain_compare.py" --exp "$SFT_EXP" --baseline "$BASELINE" --check-sft
    "$PY" -c 'import torch; assert torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported(), "Select one CUDA GPU with bfloat16 support"; print("GPU:", torch.cuda.get_device_name(0))'
}

train_arm() {
    trainer "$1" 2>&1 | tee -a "$EXP/logs/train-$1.log"
}

comparison() {
    "$PY" "$P/multidomain_compare.py" --exp "$SFT_EXP" --baseline "$BASELINE" --morphology-exp "$EXP" "$@"
}

eval_arm() {
    local arm=$1 status=0
    comparison --check-arm "$arm" || status=$?
    case "$status" in
        0) echo "MMAD already complete and verified: $arm"; return ;;
        3) ;;
        *) return "$status" ;;
    esac
    "$PY" "$P/evaluate_adapter.py" --adapter "$EXP/$arm/final" --out "$EXP/mmad/$arm" \
        2>&1 | tee -a "$EXP/logs/mmad-$arm.log"
    comparison --record-arm "$arm"
}

compare() {
    if [[ -d "$LEGACY" ]]; then
        comparison --grpo-exp "$LEGACY"
    else
        comparison
    fi
}

pipeline_stages() {
    local arm
    pipeline_step '불량 영역과 비교 후보 준비' prepare_data
    pipeline_step '학습 데이터·SFT 체크포인트·MMAD 평가 기준 확인' check_inputs
    for arm in "${ARMS[@]}"; do
        pipeline_step "$arm 학습" train_arm "$arm"
    done
    for arm in "${ARMS[@]}"; do
        pipeline_step "$arm MMAD 39,670문항 평가" eval_arm "$arm"
    done
    pipeline_step 'MMAD 비교표 작성' compare
}

manual() {
    check_environment
    exec 8>"$EXP/pipeline.lock"
    flock -n 8 || { echo "Another stage is running. Check with: bash $PIPELINE_ENTRY status" >&2; return 1; }
    "$@"
}

case "$1" in
    run) launch_and_follow ;;
    all) run_pipeline ;;
    status) pipeline_status ;;
    prepare) manual prepare_data ;;
    check) manual check_inputs ;;
    train|eval)
        [[ $# == 2 && ( "$2" == "${ARMS[0]}" || "$2" == "${ARMS[1]}" ) ]] || { usage >&2; exit 2; }
        if [[ $1 == train ]]; then manual train_arm "$2"; else manual eval_arm "$2"; fi ;;
    compare) manual compare ;;
    *) usage >&2; exit 2 ;;
esac
