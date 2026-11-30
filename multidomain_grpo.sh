#!/usr/bin/env bash
set -euo pipefail

usage() {
    echo "Usage: bash multidomain_grpo.sh {check|train ARM|eval ARM|compare|run|all|status}"
    echo "ARM: grpo | response-level-box-grpo | evidence-aware-grpo"
    echo "run: start and follow the sequential 1-GPU experiment; status: check after reconnecting"
}
case "${1:-help}" in help|-h|--help) usage; exit 0 ;; esac
P=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PIPELINE_ENTRY="$P/multidomain_grpo.sh"
cd -- "${AD_YK_PROJECT_ROOT:-$P/../..}"
ROOT=$PWD
PY="$ROOT/.venv/bin/python"
MODEL="$ROOT/models/Qwen3-VL-8B-Instruct"
RAW="$ROOT/data/multidomain"
CAP=${MD_PER_SOURCE:-1000}
SEED=${MD_GRPO_SEED:-17}
STEPS=${MD_GRPO_STEPS:-128}
for value in "$CAP" "$SEED"; do
    [[ "$value" =~ ^(0|[1-9][0-9]*)$ ]] || { echo "Expected a nonnegative cap and seed." >&2; exit 2; }
done
[[ "$STEPS" =~ ^[1-9][0-9]*$ ]] || { echo "MD_GRPO_STEPS must be positive." >&2; exit 2; }
SFT_EXP="$ROOT/runs/multidomain-sft-cap${CAP}-seed17-v1"
SFT="$SFT_EXP/sft/final"
DATA="$SFT_EXP/data/train.jsonl"
BASELINE="$ROOT/runs/mmad-full-qwen3vl8b-1shot-v1"
EXP="$ROOT/runs/multidomain-grpo-cap${CAP}-steps${STEPS}-seed${SEED}-v1"
ARMS=(grpo response-level-box-grpo evidence-aware-grpo)
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
source "$P/pipeline.sh"

check_environment() {
    [[ -x "$PY" && -f "$MODEL/config.json" ]] || { echo "Missing project .venv or Qwen model under $ROOT" >&2; return 1; }
    mkdir -p -- "$EXP/logs"
}

check_inputs() {
    "$PY" "$P/multidomain_grpo_data.py" --data "$DATA" --image-root "$RAW" --sft "$SFT"
    "$PY" "$P/multidomain_compare.py" --exp "$SFT_EXP" --baseline "$BASELINE" --check-sft
    "$PY" -c 'import torch; assert torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported(), "Select exactly one CUDA GPU with bfloat16 support"; print("GPU:", torch.cuda.get_device_name(0))'
    printf 'Initial SFT: %s\nOutput: %s\nSteps per method: %s | seed: %s\n' "$SFT" "$EXP" "$STEPS" "$SEED"
}

validate_arm() {
    case "$1" in grpo|response-level-box-grpo|evidence-aware-grpo) return 0 ;; esac
    usage >&2
    return 2
}

train_arm() {
    local arm=$1
    "$PY" "$P/multidomain_grpo.py" "$arm" --base "$MODEL" --sft "$SFT" --out "$EXP/$arm" \
        --data "$DATA" --image-root "$RAW" --seed "$SEED" --steps "$STEPS" \
        --prompts-per-step 2 --group-size 8 --rollout-chunk 2 --max-new-tokens 160 \
        --max-pixels 1048576 --ppo-epochs 2 --lr 1e-6 --save-every 16 \
        2>&1 | tee -a "$EXP/logs/train-$arm.log"
}

eval_arm() {
    local arm=$1 status=0
    "$PY" "$P/multidomain_compare.py" --exp "$SFT_EXP" --baseline "$BASELINE" \
        --grpo-exp "$EXP" --check-arm "$arm" || status=$?
    case "$status" in
        0) echo "MMAD already complete and verified: $arm"; return ;;
        3) ;;
        *) return "$status" ;;
    esac
    "$PY" "$P/evaluate_adapter.py" --adapter "$EXP/$arm/final" --out "$EXP/mmad/$arm" \
        2>&1 | tee -a "$EXP/logs/mmad-$arm.log"
    "$PY" "$P/multidomain_compare.py" --exp "$SFT_EXP" --baseline "$BASELINE" \
        --grpo-exp "$EXP" --record-arm "$arm"
}

compare() {
    "$PY" "$P/multidomain_compare.py" --exp "$SFT_EXP" --baseline "$BASELINE" --grpo-exp "$EXP"
}

pipeline_stages() {
    local arm
    pipeline_step 'SFT 체크포인트·학습 데이터·MMAD 기준 확인' check_inputs
    for arm in "${ARMS[@]}"; do
        pipeline_step "$arm 학습" train_arm "$arm"
    done
    for arm in "${ARMS[@]}"; do
        pipeline_step "$arm MMAD 39,670문항 평가" eval_arm "$arm"
    done
    pipeline_step 'MMAD 비교표 작성' compare
}

train_checked() {
    check_inputs
    train_arm "$1"
}

manual() {
    check_environment
    exec 8>"$EXP/pipeline.lock"
    flock -n 8 || { echo "Another stage is running. Check with: bash $PIPELINE_ENTRY status" >&2; return 1; }
    "$@"
}

case "$1" in
    status) pipeline_status ;;
    run) launch_and_follow ;;
    all) run_pipeline ;;
    check) check_environment; check_inputs ;;
    train|eval)
        [[ $# -eq 2 ]] || { usage >&2; exit 2; }
        validate_arm "$2"
        if [[ $1 == train ]]; then manual train_checked "$2"; else manual eval_arm "$2"; fi ;;
    compare) manual compare ;;
    *) usage >&2; exit 2 ;;
esac
