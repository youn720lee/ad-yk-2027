#!/usr/bin/env bash
# Track A: Mid-Layer Privileged Register Flow Matching (FlowReg) runner.
set -euo pipefail

usage() {
    echo 'Usage: bash flowreg.sh {prepare|oracle|train ARM|eval ARM|status}'
    echo '  prepare      build multi-task dataset (100% ref preservation, AD/DL/DC/DD, MMAD audit)'
    echo '  oracle       Step-0 zero-training upper-bound layer sweep on held-out val set (~10-15 min)'
    echo '  train ARM    train one controlled arm: static | mse | flow'
    echo '  eval ARM     run unchanged 39,670-question MMAD evaluation on best (or final) checkpoint'
    echo '  status       read-only summary of data, oracle sweep, training val curves and MMAD scores'
    echo 'Optional env: FLOWREG_EXP (runs/flowreg-v1), FLOWREG_LAYER (12), FLOWREG_K (24),'
    echo '  FLOWREG_STEPS (4), FLOWREG_SOLVER (euler), FLOWREG_LAMBDA (1.0), FLOWREG_EPOCHS (2),'
    echo '  FLOWREG_CKPT (best|final), FLOWREG_REALIAD_TRAIN (4000), FLOWREG_ORACLE_IMAGES (120)'
}
case "${1:-help}" in help|-h|--help) usage; exit 0 ;; esac

P=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "${AD_YK_PROJECT_ROOT:-$P/../..}"
ROOT=$PWD
PY="$ROOT/.venv/bin/python"
MODEL="$ROOT/models/Qwen3-VL-8B-Instruct"
RAW="$ROOT/data/multidomain"
MMAD_IMG="$ROOT/data/mmad/images"
EXP="${FLOWREG_EXP:-$ROOT/runs/flowreg-v1}"
LAYER="${FLOWREG_LAYER:-12}"
K="${FLOWREG_K:-24}"
ODE_STEPS="${FLOWREG_STEPS:-4}"
SOLVER="${FLOWREG_SOLVER:-euler}"
LAMBDA="${FLOWREG_LAMBDA:-1.0}"
EPOCHS="${FLOWREG_EPOCHS:-2}"
CKPT="${FLOWREG_CKPT:-best}"
REALIAD_TRAIN="${FLOWREG_REALIAD_TRAIN:-4000}"
ORACLE_IMAGES="${FLOWREG_ORACLE_IMAGES:-120}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false

check_env() {
    [[ -x "$PY" && -f "$MODEL/config.json" ]] || { echo "Missing .venv or Qwen3-VL-8B-Instruct under $ROOT" >&2; exit 1; }
    mkdir -p -- "$EXP/logs"
}

cmd_prepare() {
    check_env
    "$PY" "$P/flowreg_data.py" --raw "$RAW" --out "$EXP/data" --mmad-images "$MMAD_IMG" \
        --realiad-train "$REALIAD_TRAIN" --realiad-val 600 --mpdd-train 1000 --mpdd-val 137 \
        --vision-train 880 --vision-val 300 2>&1 | tee -a "$EXP/logs/prepare.log"
}

cmd_oracle() {
    check_env
    [[ -f "$EXP/data/val.jsonl" ]] || { echo "Run 'bash $P/flowreg.sh prepare' first." >&2; exit 1; }
    "$PY" "$P/flowreg_oracle_check.py" --base "$MODEL" --val-data "$EXP/data/val.jsonl" \
        --out "$EXP/oracle_sweep_K${K}.json" --layers "${FLOWREG_ORACLE_LAYERS:-4,8,12,16,20,24}" \
        --num-registers "$K" --max-images "$ORACLE_IMAGES" \
        2>&1 | tee -a "$EXP/logs/oracle-K${K}.log"
}

cmd_train() {
    local arm=${1:-}
    case "$arm" in static|mse|flow) ;; *) echo "Expected arm: static | mse | flow" >&2; exit 2 ;; esac
    check_env
    [[ -f "$EXP/data/train.jsonl" ]] || { echo "Run 'bash $P/flowreg.sh prepare' first." >&2; exit 1; }
    local out="$EXP/${arm}-L${LAYER}-K${K}"
    "$PY" "$P/flowreg_train.py" "$arm" --base "$MODEL" --data-dir "$EXP/data" --out "$out" \
        --layer-idx "$LAYER" --num-registers "$K" --ode-steps "$ODE_STEPS" --solver "$SOLVER" \
        --lambda-align "$LAMBDA" --epochs "$EPOCHS" --grad-accum 8 --lr "${FLOWREG_LR:-1e-4}" \
        --eval-every "${FLOWREG_EVAL_EVERY:-200}" \
        2>&1 | tee -a "$EXP/logs/train-${arm}-L${LAYER}-K${K}.log"
}

cmd_eval() {
    local arm=${1:-}
    case "$arm" in static|mse|flow) ;; *) echo "Expected arm: static | mse | flow" >&2; exit 2 ;; esac
    check_env
    local ckpt_dir="$EXP/${arm}-L${LAYER}-K${K}/${CKPT}"
    [[ -f "$ckpt_dir/flowreg_weights.pt" ]] || { echo "Missing checkpoint: $ckpt_dir" >&2; exit 1; }
    local out="$EXP/mmad/${arm}-L${LAYER}-K${K}-${CKPT}-S${ODE_STEPS}"
    "$PY" "$P/flowreg_eval.py" --flowreg "$ckpt_dir" --out "$out" \
        --ode-steps "$ODE_STEPS" --solver "$SOLVER" \
        2>&1 | tee -a "$EXP/logs/mmad-${arm}-L${LAYER}-K${K}-${CKPT}-S${ODE_STEPS}.log"
}

cmd_status() {
    echo "== FlowReg Experiment: $EXP =="
    if [[ -f "$EXP/data/counts.json" ]]; then
        echo "-- Data prepared: $EXP/data/counts.json --"
        "$PY" -c 'import json, sys; d=json.load(open(sys.argv[1])); print("train_img=%s val_img=%s train_mcqs=%s val_mcqs=%s mmad_checked=%s" % (d["train_images"], d["val_images"], d["train_mcqs"], d["val_mcqs"], d["mmad_files_checked"]))' "$EXP/data/counts.json"
    else
        echo "-- Data: not prepared --"
    fi
    for f in "$EXP"/oracle_sweep_*.json; do
        [[ -f "$f" ]] || continue
        echo "-- Oracle sweep: $f --"
        "$PY" -c 'import json, sys; d=json.load(open(sys.argv[1])); print("\n".join("  %-30s Macro=%.2f (AD=%.2f DL=%.2f DC=%.2f DD=%.2f)" % (k, v["Macro Avg"], v["Anomaly Detection"], v["Defect Localization"], v["Defect Classification"], v["Defect Description"]) for k, v in d["summary"].items()))' "$f"
    done
    for d in "$EXP"/static-* "$EXP"/mse-* "$EXP"/flow-*; do
        [[ -d "$d" ]] || continue
        echo "-- Arm: $(basename -- "$d") (final=$([[ -f "$d/final/flowreg_weights.pt" ]] && echo True || echo False)) --"
        for vf in "$d"/metrics/val-*.json; do
            [[ -f "$vf" ]] || continue
            "$PY" -c 'import json, sys; v=json.load(open(sys.argv[1])); print("  step %4d: Macro=%.2f | AD=%.2f DL=%.2f DC=%.2f DD=%.2f | norm(N/D)=%.3f/%.3f" % (v["step"], v["Macro Avg"], v["Anomaly Detection"], v["Defect Localization"], v["Defect Classification"], v["Defect Description"], v["transport_norm_normal"], v["transport_norm_defective"]))' "$vf"
        done
    done
    for s in "$EXP"/mmad/*/scores.csv; do
        [[ -f "$s" ]] || continue
        echo "-- MMAD: $(basename -- "$(dirname -- "$s")") --"
        cat -- "$s"
    done
}

case "$1" in
    prepare) cmd_prepare ;;
    oracle) cmd_oracle ;;
    train) cmd_train "${2:-}" ;;
    eval) cmd_eval "${2:-}" ;;
    status) cmd_status ;;
    *) usage >&2; exit 2 ;;
esac
