#!/usr/bin/env bash
set -euo pipefail

usage() {
    echo "Usage: bash multidomain.sh {download [vision|realiad|mpdd]|prepare|sft|eval|compare|run|status|all}"
}
case "${1:-help}" in help|-h|--help) usage; exit 0 ;; esac
P=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PIPELINE_ENTRY="$P/multidomain.sh"
cd -- "${AD_YK_PROJECT_ROOT:-$P/../..}"
ROOT=$PWD
PY="$ROOT/.venv/bin/python"
MODEL="$ROOT/models/Qwen3-VL-8B-Instruct"
RAW="$ROOT/data/multidomain"
CAP=${MD_PER_SOURCE:-1000}
[[ "$CAP" =~ ^(0|[1-9][0-9]*)$ ]] || { echo 'MD_PER_SOURCE must be a nonnegative integer' >&2; exit 2; }
EXP="$ROOT/runs/multidomain-sft-cap${CAP}-seed17-v1"
BASELINE="$ROOT/runs/mmad-full-qwen3vl8b-1shot-v1"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
source "$P/pipeline.sh"

check_environment() {
    test -x "$PY" || { echo "Missing $PY" >&2; return 1; }
    mkdir -p "$EXP/logs"
}

download() {
    local args=()
    if [[ -n "${1:-}" ]]; then args+=(--source "$1"); fi
    "$PY" "$P/multidomain_data.py" download --raw "$RAW" "${args[@]}"
}

prepare() {
    "$PY" "$P/multidomain_data.py" prepare --raw "$RAW" --out "$EXP/data" --per-source "$CAP"
}

check_baseline() {
    "$PY" - "$P" "$BASELINE" "$MODEL" <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from evaluate_adapter import baseline_settings

baseline, model = map(Path, sys.argv[2:])
if not (model / "config.json").is_file() or not (baseline / "scores.csv").is_file():
    raise SystemExit("Missing local Qwen model or completed baseline scores.csv")
baseline_settings(baseline / "answers.sqlite", Path("scripts/mmad/evaluate_full_qwen.py"))
PY
}

sft() {
    check_baseline
    "$PY" "$P/multidomain_sft.py" --base "$MODEL" --image-root "$RAW" --data "$EXP/data/train.jsonl" \
        --out "$EXP/sft" 2>&1 | tee -a "$EXP/logs/sft.log"
}

evaluate() {
    "$PY" "$P/evaluate_adapter.py" --adapter "$EXP/sft/final" --out "$EXP/mmad/sft" \
        2>&1 | tee -a "$EXP/logs/mmad-sft.log"
}

compare() {
    local args=() tianchi="$ROOT/runs/tianchi-rsevi-ablation-v1/mmad/sft"
    if [[ -s "$tianchi/scores.csv" ]]; then args+=(--tianchi "$tianchi"); fi
    "$PY" "$P/multidomain_compare.py" --exp "$EXP" --baseline "$BASELINE" "${args[@]}"
}

pipeline_stages() {
    pipeline_step '기존 MMAD Baseline 확인' check_baseline
    pipeline_step 'VISION 다운로드' download vision
    pipeline_step 'Real-IAD 다운로드' download realiad
    pipeline_step 'MPDD 다운로드' download mpdd
    pipeline_step '외부 데이터 분할 및 MMAD 중복 검사' prepare
    pipeline_step 'Multi-domain SFT 학습' sft
    pipeline_step 'Multi-domain SFT MMAD 평가' evaluate
    pipeline_step 'MMAD 비교표 작성' compare
}

case "$1" in
    status) pipeline_status ;;
    run) launch_and_follow ;;
    all) run_pipeline ;;
    download) check_environment; download "${2:-}" ;;
    prepare) check_environment; prepare ;;
    sft) check_environment; sft ;;
    eval) check_environment; evaluate ;;
    compare) check_environment; compare ;;
    *) usage >&2; exit 2 ;;
esac
