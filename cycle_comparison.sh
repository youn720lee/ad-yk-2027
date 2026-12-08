#!/usr/bin/env bash
set -euo pipefail

usage() {
    echo 'Usage: bash cycle_comparison.sh {prepare|check|train ARM|eval ARM|compare|run|all|status}'
    echo 'Language diagnostics: review-prepare | review | score-draft | score-reviewed'
    echo 'Arms: morphology-correctness-grpo, morphology-annotation-grpo, morphology-cycle-grpo, cyclegrpo-box'
    echo 'Optional environment: MD_GRPO_LR (1e-6), MD_SAVE_EVERY (16), MD_ARMS (all four),'
    echo '  MD_STAGES (all|train|eval), MD_ORDER (stage|arm), MD_MORPHOLOGY_PAIRS (prepared pairs to reuse)'
}
case "${1:-help}" in help|-h|--help) usage; exit 0 ;; esac
P=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PIPELINE_ENTRY="$P/cycle_comparison.sh"
cd -- "${AD_YK_PROJECT_ROOT:-$P/../..}"
ROOT=$PWD
PY="$ROOT/.venv/bin/python"
CAP=${MD_PER_SOURCE:-1000}
SEED=${MD_GRPO_SEED:-17}
STEPS=${MD_GRPO_STEPS:-128}
LR=${MD_GRPO_LR:-1e-6}
SAVE_EVERY=${MD_SAVE_EVERY:-16}
STAGES=${MD_STAGES:-all}
ORDER=${MD_ORDER:-stage}
for value in "$CAP" "$SEED"; do
    [[ "$value" =~ ^(0|[1-9][0-9]*)$ ]] || { echo 'Expected nonnegative integer cap and seed.' >&2; exit 2; }
done
[[ "$STEPS" =~ ^[1-9][0-9]*$ ]] || { echo 'Expected positive training steps.' >&2; exit 2; }
[[ "$SAVE_EVERY" =~ ^[1-9][0-9]*$ ]] || { echo 'Expected a positive MD_SAVE_EVERY.' >&2; exit 2; }
# One spelling per value, because the learning rate becomes part of the folder name.
[[ "$LR" =~ ^[1-9](\.[0-9]*[1-9])?e-[1-9][0-9]?$ ]] || { echo 'Write MD_GRPO_LR like 1e-5 or 2.5e-6.' >&2; exit 2; }
case "$STAGES" in all|train|eval) ;; *) echo 'MD_STAGES must be all, train or eval.' >&2; exit 2 ;; esac
case "$ORDER" in stage|arm) ;; *) echo 'MD_ORDER must be stage or arm.' >&2; exit 2 ;; esac
SUFFIX="cap${CAP}-steps${STEPS}-seed${SEED}"
# The first comparison used 1e-6 and its folders carry no learning rate.
[[ "$LR" == 1e-6 ]] || SUFFIX+="-lr${LR}"
SUFFIX+="-v1"
SFT_EXP="$ROOT/runs/multidomain-sft-cap${CAP}-seed17-v1"
SFT="$SFT_EXP/sft/final"
DATA="$SFT_EXP/data/train.jsonl"
RAW="$ROOT/data/multidomain"
MODEL="$ROOT/models/Qwen3-VL-8B-Instruct"
BASELINE="$ROOT/runs/mmad-full-qwen3vl8b-1shot-v1"
MORPH="$ROOT/runs/morphology-grpo-$SUFFIX"
LEGACY="$ROOT/runs/multidomain-grpo-$SUFFIX"
EXP="$ROOT/runs/cycle-comparison-$SUFFIX"
ALL_ARMS=(morphology-correctness-grpo morphology-annotation-grpo morphology-cycle-grpo cyclegrpo-box)
# Methods may be separated by spaces or line breaks.
ARMS=()
while read -r -a words; do ARMS+=("${words[@]}"); done <<< "${MD_ARMS:-${ALL_ARMS[*]}}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
source "$P/pipeline.sh"

check_environment() {
    [[ -x "$PY" && -f "$MODEL/config.json" ]] || { echo "Missing .venv or Qwen model under $ROOT" >&2; return 1; }
    mkdir -p -- "$EXP/logs" "$MORPH"
}

# Serialize use of the shared crops, adapters and GPU with the earlier two-arm pipeline.
# If the previous run is active, let it complete and reuse its outputs.
lock_morphology() {
    exec 7>"$MORPH/pipeline.lock"
    if ! flock -n 7; then
        echo "Waiting for the previous morphology command to finish: $MORPH"
        flock -x 7
    fi
}

prepare_data() {
    local pairs current
    if [[ -n "${MD_MORPHOLOGY_PAIRS:-}" ]]; then
        # Train on exactly the pairs of an earlier run. The trainer follows the link and records their hash.
        pairs=$(cd -- "$MD_MORPHOLOGY_PAIRS" && pwd -P) || { echo "No such folder: $MD_MORPHOLOGY_PAIRS" >&2; return 1; }
        [[ -f "$pairs/train.jsonl" && -f "$pairs/counts.json" ]] || { echo "No prepared training pairs in $pairs" >&2; return 1; }
        if [[ -e "$MORPH/data" || -L "$MORPH/data" ]]; then
            current=$(cd -- "$MORPH/data" && pwd -P) || { echo "Broken link to training pairs: $MORPH/data" >&2; return 1; }
            [[ "$current" == "$pairs" ]] || { echo "$MORPH/data holds other training pairs than $pairs" >&2; return 1; }
        else
            ln -sT -- "$pairs" "$MORPH/data"
        fi
        echo "Training pairs of an earlier run: $pairs"
    elif [[ -f "$MORPH/data/train.jsonl" && -f "$MORPH/data/counts.json" ]]; then
        echo "Using previously prepared training pairs: $MORPH/data"
    else
        "$PY" "$P/morphology_data.py" --data "$DATA" --image-root "$RAW" --sft "$SFT" \
            --seed "$SEED" --out "$MORPH/data"
    fi
}

arm_root() {
    case "$1" in
        morphology-correctness-grpo|morphology-cycle-grpo) echo "$MORPH" ;;
        morphology-annotation-grpo|cyclegrpo-box) echo "$EXP" ;;
        *) usage >&2; return 2 ;;
    esac
}

trainer() {
    local arm=$1 root program
    shift
    root=$(arm_root "$arm")
    local extra=()
    if [[ "$root" == "$MORPH" ]]; then
        program=morphology_grpo.py
    else
        program=cycle_comparison.py
        extra=(--grounding-rollouts 2)
    fi
    "$PY" "$P/$program" "$arm" --base "$MODEL" --sft "$SFT" --out "$root/$arm" \
        --data "$DATA" --image-root "$RAW" --morphology-data "$MORPH/data/train.jsonl" \
        --seed "$SEED" --steps "$STEPS" --prompts-per-step 2 --group-size 8 --rollout-chunk 2 \
        --max-new-tokens 160 --max-pixels 1048576 --ppo-epochs 2 --lr "$LR" --save-every "$SAVE_EVERY" \
        "${extra[@]}" "$@"
}

check_inputs() {
    trainer cyclegrpo-box --check-data
    "$PY" "$P/multidomain_compare.py" --exp "$SFT_EXP" --baseline "$BASELINE" --check-sft
    "$PY" -c 'import torch; assert torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported(), "Select one bf16 GPU"; print("GPU:", torch.cuda.get_device_name(0))'
}

train_arm() {
    trainer "$1" 2>&1 | tee -a "$EXP/logs/train-$1.log"
}

mmad() {
    "$PY" "$P/cycle_compare.py" mmad --baseline "$BASELINE" --sft-exp "$SFT_EXP" \
        --morphology "$MORPH" --exp "$EXP" --legacy "$LEGACY" "$@"
}

eval_arm() {
    local arm=$1 root rc=0
    root=$(arm_root "$arm")
    mmad --check-arm "$arm" || rc=$?
    case "$rc" in 0) return 0 ;; 3) ;; *) return "$rc" ;; esac
    "$PY" "$P/evaluate_adapter.py" --adapter "$root/$arm/final" --out "$root/mmad/$arm" \
        2>&1 | tee -a "$EXP/logs/mmad-$arm.log"
    mmad --record-arm "$arm"
}

review_prepare() {
    "$PY" "$P/morphology_language_eval.py" prepare --data-dir "$SFT_EXP/data" --image-root "$RAW" \
        --out "$EXP/language" --per-source 32
}

language_scores() {
    local labels=$1 arm root revision current copy
    local parent="$EXP/language-results/$labels" results="$EXP/language-results/$labels"
    if [[ "$labels" == reviewed ]]; then
        exec 6<>"$EXP/language/review.lock"
        flock -ns 6 || { echo "Finish the active terminal review before scoring." >&2; return 1; }
        read -r revision _ < <(sha256sum -- "$EXP/language/review.tsv")
        results="$parent/versions/$revision"
    fi
    for arm in baseline sft "${ALL_ARMS[@]}"; do
        local adapter=()
        case "$arm" in
            sft) adapter=(--adapter "$SFT") ;;
            baseline) ;;
            *) root=$(arm_root "$arm"); adapter=(--adapter "$root/$arm/final") ;;
        esac
        "$PY" "$P/morphology_language_eval.py" score --cases "$EXP/language" --labels "$labels" \
            --base "$MODEL" "${adapter[@]}" --method "$arm" --out "$results/$arm"
    done
    "$PY" "$P/cycle_compare.py" language --labels "$labels" --root "$results" \
        --sft-exp "$SFT_EXP" --morphology "$MORPH" --exp "$EXP"
    if [[ "$labels" == reviewed ]]; then
        read -r current _ < <(sha256sum -- "$EXP/language/review.tsv")
        [[ "$current" == "$revision" ]] || { echo "Review changed during scoring; run score-reviewed again." >&2; return 1; }
        copy=$(mktemp "$parent/.comparison-XXXXXXXX.csv")
        cp -- "$results/comparison.csv" "$copy"
        mv -f -- "$copy" "$parent/comparison.csv"
    fi
}

pipeline_stages() {
    local arm
    pipeline_step '기존 두 실험의 진행 상태 확인' lock_morphology
    pipeline_step '학습 표본 확인' prepare_data
    pipeline_step '체크포인트·영역·MMAD 입력 검증' check_inputs
    if [[ "$ORDER" == arm ]]; then
        # Finish one method before starting the next, so its MMAD scores arrive first.
        for arm in "${ARMS[@]}"; do
            [[ "$STAGES" == eval ]] || pipeline_step "$arm 학습" train_arm "$arm"
            [[ "$STAGES" == train ]] || pipeline_step "$arm MMAD 평가" eval_arm "$arm"
        done
    else
        if [[ "$STAGES" != eval ]]; then
            for arm in "${ARMS[@]}"; do pipeline_step "$arm 학습" train_arm "$arm"; done
        fi
        if [[ "$STAGES" != train ]]; then
            for arm in "${ARMS[@]}"; do pipeline_step "$arm MMAD 평가" eval_arm "$arm"; done
        fi
    fi
    # The comparison table needs all four methods trained and evaluated.
    if [[ "$STAGES" == all && ${#ARMS[@]} == "${#ALL_ARMS[@]}" ]]; then
        pipeline_step 'MMAD 비교표 작성' mmad
    fi
}

manual() {
    check_environment
    exec 8>"$EXP/pipeline.lock"
    flock -n 8 || { echo "Already running. Check: bash $PIPELINE_ENTRY status" >&2; return 1; }
    lock_morphology
    "$@"
}

for arm in "${ARMS[@]}"; do arm_root "$arm" > /dev/null; done
[[ ${#ARMS[@]} -gt 0 && $(printf '%s\n' "${ARMS[@]}" | sort -u | wc -l) == "${#ARMS[@]}" ]] ||
    { echo 'MD_ARMS must name each method at most once.' >&2; exit 2; }

case "$1" in
    run) launch_and_follow ;;
    all) run_pipeline ;;
    status) pipeline_status ;;
    review-prepare) check_environment; review_prepare ;;
    review) check_environment; "$PY" "$P/morphology_language_eval.py" review --cases "$EXP/language" ;;
    score-draft) manual language_scores draft ;;
    score-reviewed) manual language_scores reviewed ;;
    prepare) manual prepare_data ;;
    check) manual check_inputs ;;
    train|eval)
        [[ $# == 2 ]] || { usage >&2; exit 2; }
        arm_root "$2" > /dev/null
        if [[ $1 == train ]]; then manual train_arm "$2"; else manual eval_arm "$2"; fi ;;
    compare) manual mmad ;;
    *) usage >&2; exit 2 ;;
esac
