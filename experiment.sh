#!/usr/bin/env bash
set -euo pipefail

usage() {
    echo "Usage: bash experiment.sh {prepare|sft|plain|evidence|eval METHOD|val METHOD|compare|all}"
}
case "${1:-help}" in
    help|-h|--help) usage; exit 0 ;;
esac

P=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "${AD_YK_PROJECT_ROOT:-$P/../..}"
ROOT=$PWD
PY="$ROOT/.venv/bin/python"
MODEL="$ROOT/models/Qwen3-VL-8B-Instruct"
EXP="$ROOT/runs/tianchi-rsevi-ablation-v1"
BASE_RESULT="$ROOT/runs/mmad-full-qwen3vl8b-1shot-v1"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
test -x "$PY" || { echo "Missing $PY" >&2; exit 1; }
mkdir -p "$EXP/logs" "$EXP/data"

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

train() {
    local mode=$1
    local args=(--data "$EXP/data/train.jsonl" --base "$MODEL" --out "$EXP/$mode" --seed 17)
    if [[ "$mode" != sft ]]; then
        args+=(--sft "$EXP/sft/final" --steps 128 --group-size 8 --prompts-per-step 2 --ppo-epochs 2)
    fi
    if [[ "$mode" == evidence ]]; then
        args+=(--judge vlm --judge-model "$MODEL")
    fi
    "$PY" "$P/train_policy.py" "$mode" "${args[@]}" 2>&1 | tee -a "$EXP/logs/$mode.log"
}

evaluate() {
    local mode=$1
    case "$mode" in sft|plain|evidence) ;; *) echo "Expected sft, plain or evidence"; return 2;; esac
    "$PY" "$P/evaluate_adapter.py" --adapter "$EXP/$mode/final" --out "$EXP/mmad/$mode" \
        2>&1 | tee -a "$EXP/logs/mmad-$mode.log"
}

validation() {
    local mode=$1
    local args=()
    case "$mode" in
        base) ;;
        sft|plain|evidence) args+=(--adapter "$EXP/$mode/final");;
        *) echo "Expected base, sft, plain or evidence"; return 2;;
    esac
    "$PY" "$P/inspect_evidence.py" --base "$MODEL" "${args[@]}" \
        --data "$EXP/data/val.jsonl" --out "$EXP/validation/$mode"
}

compare() {
    "$PY" - "$EXP" "$BASE_RESULT" <<'PY'
import sys
import sqlite3
from contextlib import closing
from pathlib import Path
import pandas as pd

exp, base = map(Path, sys.argv[1:])
rows = {}
for mode in ("base", "sft", "plain", "evidence"):
    folder = base if mode == "base" else exp / "mmad" / mode
    path = folder / "scores.csv"
    if not path.is_file():
        raise SystemExit(f"Missing completed evaluation: {path}")
    average = pd.read_csv(path, index_col=0).loc["Average"].to_dict()
    uri = (folder / "answers.sqlite").resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        n, invalid, micro = db.execute(
            "SELECT COUNT(*), SUM(pred=''), 100.0*AVG(pred=gold) FROM answers"
        ).fetchone()
    if n != 39670:
        raise SystemExit(f"{mode}: expected 39670 answers, found {n}")
    rows[mode] = dict(average, micro=micro, invalid=invalid, N=n)
table = pd.DataFrame.from_dict(rows, orient="index")
table["delta_vs_base_pp"] = table["Average"] - table.at["base", "Average"]
table.to_csv(exp / "comparison.csv", float_format="%.6f")
print(table.round(2).to_string())
print(f"Evidence minus plain GRPO: {table.at['evidence', 'Average']-table.at['plain', 'Average']:+.2f} pp")
PY
}

case "${1:-help}" in
    prepare) prepare ;;
    sft|plain|evidence) train "$1" ;;
    eval) evaluate "${2:?Specify sft, plain or evidence}" ;;
    val) validation "${2:?Specify base, sft, plain or evidence}" ;;
    compare) compare ;;
    all)
        prepare
        for mode in sft plain evidence; do train "$mode"; done
        for mode in sft plain evidence; do evaluate "$mode"; done
        compare
        ;;
    *) usage >&2; exit 2 ;;
esac
