#!/usr/bin/env bash
set -euo pipefail

usage() {
    echo "Usage: bash experiment.sh {run|status|all|prepare|sft|grpo|evidence-aware-grpo|eval METHOD|val METHOD|compare}"
    echo "run: start the full experiment and follow it until exit; status: show the latest recorded stage"
    echo "eval METHOD: sft, grpo, evidence-aware-grpo"
    echo "val METHOD: baseline, sft, grpo, evidence-aware-grpo"
}
case "${1:-help}" in
    help|-h|--help) usage; exit 0 ;;
esac

P=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PIPELINE_ENTRY="$P/experiment.sh"
cd -- "${AD_YK_PROJECT_ROOT:-$P/../..}"
ROOT=$PWD
PY="$ROOT/.venv/bin/python"
MODEL="$ROOT/models/Qwen3-VL-8B-Instruct"
EXP="$ROOT/runs/tianchi-rsevi-ablation-v1"
BASELINE_RESULT="$ROOT/runs/mmad-full-qwen3vl8b-1shot-v1"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
check_environment() {
    test -x "$PY" || { echo "Missing $PY" >&2; return 1; }
    mkdir -p "$EXP/logs" "$EXP/data"
}

prepare() {
    local original="${TIANCHI_TRAIN_MANIFEST:-}"
    if [[ -z "$original" ]]; then
        shopt -s nullglob
        local candidates=(runs/industrial-sft-*/data/train.jsonl)
        if [[ ${#candidates[@]} == 1 ]]; then
            original="${candidates[0]}"
        fi
    fi
    if [[ ! -f "$original" ]]; then
        "$PY" "$P/prepare.py" --project "$ROOT" --discover
        echo 'Set TIANCHI_TRAIN_MANIFEST to the train.jsonl of the original Tianchi SFT run.' >&2
        return 1
    fi
    "$PY" "$P/prepare.py" --project "$ROOT" --train "$original" \
        --out "$EXP/data/train.jsonl" --val-out "$EXP/data/val.jsonl"
}

# The training runner records its own hash and mode in every checkpoint.
# Translate its historical IDs only at the boundary, so existing jobs can resume.
method_name() {
    case "$1" in
        baseline|base) echo baseline ;;
        sft) echo sft ;;
        grpo|plain) echo grpo ;;
        evidence-aware-grpo|evidence) echo evidence-aware-grpo ;;
        *) echo "Unknown method '$1'. Run 'bash experiment.sh help'." >&2; return 2 ;;
    esac
}

runner_id() {
    case "$1" in
        baseline) echo base ;;
        sft) echo sft ;;
        grpo) echo plain ;;
        evidence-aware-grpo) echo evidence ;;
        *) return 2 ;;
    esac
}

method_directory() {
    local parent=$1 method=$2 previous
    previous=$(runner_id "$method")
    if [[ "$previous" != "$method" && -d "$parent/$previous" ]]; then
        if [[ -e "$parent/$method" && ! "$parent/$method" -ef "$parent/$previous" ]]; then
            echo "Two result directories for '$method': $parent/$method and $parent/$previous" >&2
            return 1
        fi
        echo "$parent/$previous"
    else
        echo "$parent/$method"
    fi
}

train() {
    local method=$1 runner out
    runner=$(runner_id "$method")
    out=$(method_directory "$EXP" "$method")
    local args=(--data "$EXP/data/train.jsonl" --base "$MODEL" --out "$out" --seed 17)
    if [[ "$method" != sft ]]; then
        args+=(--sft "$EXP/sft/final" --steps 128 --group-size 8 --prompts-per-step 2 --ppo-epochs 2)
    fi
    if [[ "$method" == evidence-aware-grpo ]]; then
        args+=(--judge vlm --judge-model "$MODEL")
    fi
    "$PY" "$P/train_policy.py" "$runner" "${args[@]}" 2>&1 | tee -a "$EXP/logs/$method.log"
}

evaluate() {
    local method=$1 adapter out
    if [[ "$method" == baseline ]]; then
        echo "The completed Qwen3-VL-8B-Instruct (Baseline) evaluation is read by 'compare'." >&2
        return 2
    fi
    adapter=$(method_directory "$EXP" "$method")
    out=$(method_directory "$EXP/mmad" "$method")
    "$PY" "$P/evaluate_adapter.py" --adapter "$adapter/final" --out "$out" \
        2>&1 | tee -a "$EXP/logs/mmad-$method.log"
}

validation() {
    local method=$1 adapter out
    local args=()
    if [[ "$method" != baseline ]]; then
        adapter=$(method_directory "$EXP" "$method")
        args+=(--adapter "$adapter/final")
    fi
    out=$(method_directory "$EXP/validation" "$method")
    "$PY" "$P/inspect_evidence.py" --base "$MODEL" "${args[@]}" \
        --data "$EXP/data/val.jsonl" --out "$out"
}

compare() {
    local standard_run evidence_aware_run
    standard_run=$(method_directory "$EXP/mmad" grpo)
    evidence_aware_run=$(method_directory "$EXP/mmad" evidence-aware-grpo)
    "$PY" - "$EXP" "$BASELINE_RESULT" "$standard_run" "$evidence_aware_run" <<'PY'
import sys
import sqlite3
from contextlib import closing
from pathlib import Path
import pandas as pd

exp, baseline_run, standard_run, evidence_aware_run = map(Path, sys.argv[1:])
baseline = "Qwen3-VL-8B-Instruct (Baseline)"
standard_grpo = "Tianchi SFT + GRPO"
evidence_aware_grpo = "Tianchi SFT + Evidence-Aware GRPO"
methods = {
    baseline: baseline_run,
    "Tianchi SFT": exp / "mmad" / "sft",
    standard_grpo: standard_run,
    evidence_aware_grpo: evidence_aware_run,
}
rows = {}
for method, folder in methods.items():
    path = folder / "scores.csv"
    if not path.is_file():
        raise SystemExit(f"Missing completed evaluation for {method}: {path}")
    average = pd.read_csv(path, index_col=0).loc["Average"].to_dict()
    uri = (folder / "answers.sqlite").resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        n, invalid, micro = db.execute(
            "SELECT COUNT(*), SUM(pred=''), 100.0*AVG(pred=gold) FROM answers"
        ).fetchone()
    if n != 39670:
        raise SystemExit(f"{method}: expected 39670 answers, found {n}")
    rows[method] = {**average, "Overall accuracy (%)": micro, "Invalid answers": invalid, "Questions": n}
table = pd.DataFrame.from_dict(rows, orient="index")
table.index.name = "Method"
score = "MMAD Average (%)"
difference = "MMAD Average Difference from Baseline (pp)"
table.rename(columns={"Average": score}, inplace=True)
table[difference] = table[score] - table.at[baseline, score]
table.to_csv(exp / "comparison.csv", float_format="%.6f")
summary = table[[score, difference]].rename(columns={difference: "Baseline 대비 MMAD 평균 차이 (%p)"})
print(summary.to_string(float_format=lambda value: f"{value:.2f}",
                        formatters={"Baseline 대비 MMAD 평균 차이 (%p)": "{:+.2f}".format}))
gap = table.at[evidence_aware_grpo, score] - table.at[standard_grpo, score]
print(f"Evidence-Aware GRPO − GRPO (MMAD 평균): {gap:+.2f}%p")
print(f"과제별 점수와 전체 정답률: {exp / 'comparison.csv'}")
PY
}

pipeline_stages() {
    pipeline_step 'Tianchi 데이터 전처리' prepare
    pipeline_step 'Tianchi SFT 학습' train sft
    pipeline_step 'Tianchi SFT + GRPO 학습' train grpo
    pipeline_step 'Tianchi SFT + Evidence-Aware GRPO 학습' train evidence-aware-grpo
    pipeline_step 'Tianchi SFT MMAD 평가' evaluate sft
    pipeline_step 'Tianchi SFT + GRPO MMAD 평가' evaluate grpo
    pipeline_step 'Tianchi SFT + Evidence-Aware GRPO MMAD 평가' evaluate evidence-aware-grpo
    pipeline_step 'MMAD 비교표 작성' compare
}

case "$1" in
    run|status|all) source "$P/pipeline.sh" ;;
    *) check_environment ;;
esac
case "$1" in
    prepare) prepare ;;
    sft|grpo|evidence-aware-grpo|plain|evidence)
        method=$(method_name "$1"); train "$method" ;;
    eval)
        method=$(method_name "${2:?Specify sft, grpo or evidence-aware-grpo}")
        evaluate "$method" ;;
    val)
        method=$(method_name "${2:?Specify baseline, sft, grpo or evidence-aware-grpo}")
        validation "$method" ;;
    compare) compare ;;
    all) run_pipeline ;;
    run) launch_and_follow ;;
    status) pipeline_status ;;
    *) usage >&2; exit 2 ;;
esac
