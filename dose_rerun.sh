#!/usr/bin/env bash
# Larger-dose rerun of the three morphology rewards. It starts from the same SFT adapter and
# uses the same 896 training pairs, seed and rollout settings as the first comparison, but
# trains with learning rate 1e-5 instead of 1e-6 and makes three passes over the pairs
# (1,344 steps of two prompts) instead of stopping after 256 prompts. Results go to new
# folders whose names carry the step count and the learning rate.
set -euo pipefail

usage() {
    echo 'Usage: bash dose_rerun.sh {first|rest|status|analyze}'
    echo '  first    train region retrieval only, in the background'
    echo '  rest     evaluate region retrieval on MMAD, then train and evaluate the two controls'
    echo '  status   progress, reward by pass and how far each adapter moved from SFT (read-only)'
    echo '  analyze  paired comparison with SFT and with the first, smaller runs (read-only)'
    echo 'Optional environment: DOSE_LR (1e-5), DOSE_STEPS (1344), DOSE_SAVE_EVERY (112)'
}
case "${1:-help}" in
    first|rest|status|analyze) ;;
    help|-h|--help) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
esac
P=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "${AD_YK_PROJECT_ROOT:-$P/../..}"

# Set here on purpose: values left in the shell by earlier commands must not change this experiment.
export MD_PER_SOURCE=1000 MD_GRPO_SEED=17
export MD_GRPO_LR=${DOSE_LR:-1e-5} MD_GRPO_STEPS=${DOSE_STEPS:-1344} MD_SAVE_EVERY=${DOSE_SAVE_EVERY:-112}
FIRST="cap${MD_PER_SOURCE}-steps128-seed${MD_GRPO_SEED}-v1"
export MD_MORPHOLOGY_PAIRS="$PWD/runs/morphology-grpo-$FIRST/data"
SUFFIX="cap${MD_PER_SOURCE}-steps${MD_GRPO_STEPS}-seed${MD_GRPO_SEED}"
[[ "$MD_GRPO_LR" == 1e-6 ]] || SUFFIX+="-lr${MD_GRPO_LR}"
SUFFIX+="-v1"
# The first comparison is a finished result. Never run this experiment in its folders.
[[ "$SUFFIX" != "$FIRST" ]] || { echo 'These are the settings of the first comparison. Choose another dose.' >&2; exit 2; }
echo "Dose rerun: learning rate $MD_GRPO_LR, $MD_GRPO_STEPS steps of two prompts, a checkpoint every $MD_SAVE_EVERY steps."
echo "Folders: runs/morphology-grpo-$SUFFIX and runs/cycle-comparison-$SUFFIX"

case "$1" in
    first)
        export MD_ARMS=morphology-cycle-grpo MD_STAGES=train MD_ORDER=stage
        exec bash "$P/cycle_comparison.sh" run ;;
    rest)
        # Region retrieval comes first, so its MMAD scores are available before the controls finish.
        export MD_ARMS='morphology-cycle-grpo morphology-correctness-grpo morphology-annotation-grpo'
        export MD_STAGES=all MD_ORDER=arm
        exec bash "$P/cycle_comparison.sh" run ;;
    status)
        exec bash "$P/server_status.sh" ;;
    analyze)
        PYTHON=.venv/bin/python; [[ -x "$PYTHON" ]] || PYTHON=python3
        exec "$PYTHON" "$P/mmad_paired_analysis.py" --root "$PWD" --also "$SUFFIX" ;;
esac
