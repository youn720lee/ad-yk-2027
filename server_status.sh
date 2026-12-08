#!/usr/bin/env bash
# Read-only status report: pipeline state, running processes, the last log lines, training
# progress per arm, MMAD evaluation counts and the comparison tables. It starts nothing and
# changes nothing under runs/.
P=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "${AD_YK_PROJECT_ROOT:-$P/../..}" || exit 1
export MD_PER_SOURCE=${MD_PER_SOURCE:-1000} MD_GRPO_STEPS=${MD_GRPO_STEPS:-128} MD_GRPO_SEED=${MD_GRPO_SEED:-17}
export MD_GRPO_LR=${MD_GRPO_LR:-1e-6}
# Same folder names as cycle_comparison.sh: only runs away from 1e-6 carry the learning rate.
SUFFIX="cap${MD_PER_SOURCE}-steps${MD_GRPO_STEPS}-seed${MD_GRPO_SEED}"
[ "$MD_GRPO_LR" = 1e-6 ] || SUFFIX="$SUFFIX-lr$MD_GRPO_LR"
SUFFIX="$SUFFIX-v1"
OUT=runs/cycle-comparison-$SUFFIX
MORPH=runs/morphology-grpo-$SUFFIX

echo "== host / time =="; hostname; date '+%F %T %Z'
echo "== code =="; git -C "$P" rev-parse HEAD; GIT_OPTIONAL_LOCKS=0 git -C "$P" status --short | head -n 5
echo "== run =="; echo "$SUFFIX"
echo "== status: four-arm comparison =="; bash "$P/cycle_comparison.sh" status
if [ "$MD_GRPO_LR" = 1e-6 ]; then
    echo "== status: earlier two-arm run =="; bash "$P/morphology_grpo.sh" status
fi
echo "== processes =="
pgrep -af 'cycle_comparison[.]sh|morphology_grpo[.]sh|morphology_grpo[.]py|cycle_comparison[.]py|evaluate_adapter[.]py|morphology_language_eval[.]py' | cut -c1-180
echo "== gpu =="; nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader
for D in "$OUT" "$MORPH"; do
    [ -s "$D/pipeline.status" ] || continue
    echo "== last log lines: $D =="; cat "$D/pipeline.status"
    L=$(cut -f4 "$D/pipeline.status")
    [ -f "$L" ] && tail -c 12000 -- "$L" | tr '\r' '\n' | tail -n 12 | cut -c1-240
done
echo "== log files =="; ls -lt "$OUT/logs" 2>/dev/null | head -n 8

PYTHON=.venv/bin/python; [ -x "$PYTHON" ] || PYTHON=python3
"$PYTHON" "$P/server_status.py" --root "$PWD"
