"""Run the shell launchers against a stand-in project whose Python only records its calls."""
import os
import shutil
import stat
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest


CODE = Path(__file__).resolve().parents[1]
FIRST = "cap1000-steps128-seed17-v1"
DOSE = "cap1000-steps1344-seed17-lr1e-5-v1"
CYCLE, CORRECTNESS, ANNOTATION, BOX = ("morphology-cycle-grpo", "morphology-correctness-grpo",
                                      "morphology-annotation-grpo", "cyclegrpo-box")
STAND_IN = r"""#!/usr/bin/env bash
# Records each call, then leaves behind what the launcher looks for next.
printf '%s\n' "$*" >> "$AD_YK_PROJECT_ROOT/calls.log"
[[ "$1" == -c ]] && exit 0
program=$(basename -- "$1"); shift
out= morph= exp= arm= check= data_only=
while (($#)); do
    case "$1" in
        --out) out=$2; shift ;;
        --morphology) morph=$2; shift ;;
        --exp) exp=$2; shift ;;
        --check-arm) check=1; arm=$2; shift ;;
        --record-arm) arm=$2; shift ;;
        --check-data) data_only=1 ;;
    esac
    shift
done
case "$program" in
    morphology_grpo.py|cycle_comparison.py)
        [[ -n "$data_only" ]] || { mkdir -p "$out/final" && : > "$out/final/adapter_model.safetensors"; } ;;
    evaluate_adapter.py) mkdir -p "$out" && : > "$out/scores.csv" ;;
    cycle_compare.py)
        if [[ -n "$check" ]]; then
            case "$arm" in morphology-correctness-grpo|morphology-cycle-grpo) root=$morph ;; *) root=$exp ;; esac
            [[ -f "$root/mmad/$arm/scores.csv" ]] || exit 3
        elif [[ -z "$arm" ]]; then
            echo Method > "$exp/comparison.csv"   # the final table of a complete run
        fi ;;
esac
exit 0
"""


@unittest.skipUnless(os.name == "posix" and shutil.which("flock"), "the launchers need bash with flock")
class LauncherTest(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.root = Path(self.temp.name).resolve()
        (self.root / "models" / "Qwen3-VL-8B-Instruct").mkdir(parents=True)
        (self.root / "models" / "Qwen3-VL-8B-Instruct" / "config.json").write_text("{}")
        python = self.root / ".venv" / "bin" / "python"
        python.parent.mkdir(parents=True)
        python.write_text(STAND_IN)
        python.chmod(python.stat().st_mode | stat.S_IXUSR)
        self.pairs = self.root / "runs" / ("morphology-grpo-" + FIRST) / "data"
        self.pairs.mkdir(parents=True)
        for name in ("train.jsonl", "counts.json"):
            (self.pairs / name).write_text("{}\n")

    def tearDown(self):
        self.temp.cleanup()

    def launch(self, script, *words, **settings):
        env = {k: v for k, v in os.environ.items() if not k.startswith(("MD_", "DOSE_"))}
        env.update(settings, AD_YK_PROJECT_ROOT=str(self.root))
        return subprocess.run(["bash", str(CODE / script), *words], env=env, capture_output=True, text=True,
                              check=False, timeout=120)

    def calls(self):
        log = self.root / "calls.log"
        return log.read_text().splitlines() if log.is_file() else []

    def stages(self):
        """The launcher's calls in order, as short labels."""
        labels = []
        for call in self.calls():
            words = call.split()
            program = Path(words[0]).name
            if program in ("morphology_grpo.py", "cycle_comparison.py") and "--check-data" not in words:
                labels.append("train " + words[1])
            elif program == "evaluate_adapter.py":
                labels.append("evaluate " + Path(words[words.index("--out") + 1]).name)
            elif program == "cycle_compare.py" and "--record-arm" in words:
                labels.append("record " + words[words.index("--record-arm") + 1])
            elif program == "cycle_compare.py" and "--check-arm" not in words and words[1] == "mmad":
                labels.append("compare")
        return labels

    def test_first_stage_trains_region_retrieval_alone_at_the_larger_dose(self):
        # Values left in the shell by the first comparison must not leak into the rerun.
        result = self.launch("dose_rerun.sh", "first", MD_GRPO_STEPS="128", MD_GRPO_LR="1e-6", MD_ARMS=BOX)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(self.stages(), ["train " + CYCLE])
        morph = self.root / "runs" / ("morphology-grpo-" + DOSE)
        training = next(call for call in self.calls() if "/morphology_grpo.py " + CYCLE in call)
        self.assertIn(f"--out {morph}/{CYCLE} ", training)
        self.assertIn(f"--morphology-data {morph}/data/train.jsonl ", training)
        self.assertIn("--seed 17 --steps 1344 --prompts-per-step 2 --group-size 8 ", training)
        self.assertIn("--ppo-epochs 2 --lr 1e-5 --save-every 112", training)
        self.assertTrue((morph / "data").is_symlink())
        self.assertEqual((morph / "data").resolve(), self.pairs)
        status = self.root / "runs" / ("cycle-comparison-" + DOSE) / "pipeline.status"
        self.assertTrue(status.read_text().startswith("COMPLETED\t"))
        self.assertIn("[완료] 선택한 단계 종료", result.stdout)
        self.assertFalse((self.root / "runs" / ("cycle-comparison-" + FIRST)).exists())

    def test_rest_evaluates_region_retrieval_before_training_the_controls(self):
        self.assertEqual(self.launch("dose_rerun.sh", "first").returncode, 0)
        (self.root / "calls.log").unlink()
        result = self.launch("dose_rerun.sh", "rest")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        expected = []
        for arm in (CYCLE, CORRECTNESS, ANNOTATION):
            expected += ["train " + arm, "evaluate " + arm, "record " + arm]
        self.assertEqual(self.stages(), expected)
        annotation = next(call for call in self.calls() if "/cycle_comparison.py " + ANNOTATION in call)
        self.assertIn(f"--out {self.root}/runs/cycle-comparison-{DOSE}/{ANNOTATION} ", annotation)
        self.assertIn("--lr 1e-5 --save-every 112 --grounding-rollouts 2", annotation)
        status = self.launch("dose_rerun.sh", "status")
        self.assertIn("[완료] 선택한 단계 종료", status.stdout)

    def test_default_run_is_the_first_comparison_unchanged(self):
        shutil.rmtree(self.pairs)   # nothing prepared yet, as on a first run
        result = self.launch("cycle_comparison.sh", "all")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        arms = [CORRECTNESS, ANNOTATION, CYCLE, BOX]
        expected = ["train " + arm for arm in arms]
        for arm in arms:
            expected += ["evaluate " + arm, "record " + arm]
        self.assertEqual(self.stages(), expected + ["compare"])
        training = next(call for call in self.calls() if "/morphology_grpo.py " + CYCLE in call)
        self.assertIn(f"--out {self.root}/runs/morphology-grpo-{FIRST}/{CYCLE} ", training)
        self.assertIn("--steps 128 ", training)
        self.assertIn("--lr 1e-6 --save-every 16", training)
        preparing = [call for call in self.calls() if "/morphology_data.py " in call]
        self.assertEqual(len(preparing), 1)
        self.assertIn(f"--out {self.root}/runs/morphology-grpo-{FIRST}/data", preparing[0])
        self.assertIn("[완료] 전체 실험 종료. 결과 파일:", result.stdout)
        self.assertIn("[완료] 전체 실험 종료. 결과 파일:", self.launch("cycle_comparison.sh", "status").stdout)

    def test_methods_may_be_listed_on_separate_lines(self):
        result = self.launch("cycle_comparison.sh", "all", MD_ARMS=f"{CYCLE}\n{CORRECTNESS}", MD_STAGES="train")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(self.stages(), ["train " + CYCLE, "train " + CORRECTNESS])

    def test_refuses_other_training_pairs_than_the_first_run(self):
        other = self.root / "runs" / ("morphology-grpo-" + DOSE) / "data"
        other.mkdir(parents=True)
        for name in ("train.jsonl", "counts.json"):
            (other / name).write_text("{}\n")
        result = self.launch("dose_rerun.sh", "first")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("holds other training pairs", result.stdout + result.stderr)
        self.assertEqual(self.stages(), [])
        status = self.root / "runs" / ("cycle-comparison-" + DOSE) / "pipeline.status"
        self.assertTrue(status.read_text().startswith("FAILED\t"))

    def test_rejects_settings_that_would_split_or_mix_runs(self):
        for settings in (dict(MD_GRPO_LR="1e-05"), dict(MD_GRPO_LR="0.00001"), dict(MD_ARMS="grpo"),
                         dict(MD_ARMS=f"{CYCLE} {CYCLE}"), dict(MD_STAGES="training"), dict(MD_SAVE_EVERY="0")):
            result = self.launch("cycle_comparison.sh", "status", **settings)
            self.assertEqual(result.returncode, 2, settings)
        self.assertEqual(self.launch("dose_rerun.sh", "train").returncode, 2)
        # The wrapper never runs in the folders of the finished first comparison.
        for word in ("first", "rest"):
            self.assertEqual(self.launch("dose_rerun.sh", word, DOSE_LR="1e-6", DOSE_STEPS="128").returncode, 2)
        self.assertEqual(self.calls(), [])
        self.assertFalse((self.root / "runs" / ("cycle-comparison-" + FIRST)).exists())


if __name__ == "__main__":
    unittest.main()
