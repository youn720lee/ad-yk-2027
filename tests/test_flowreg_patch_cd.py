"""Exercise the full Patch Contribution command with real CLI parsers, no GPU."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import flowreg_cd as cd
import flowreg_grpo as grpo
import flowreg_train as train
from tests.test_flowreg_cd import write


def recorded(args):
    transient = {"log_every", "workers", "prefetch", "micro_batch_images", "max_micro_tokens"}
    return {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
            if not k.startswith("_") and k not in transient}


class PatchCDTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.data = self.root / "data"
        self.out = self.root / "patch-contribution"
        self.source = self.root / "flow-L4-K24-FlowReg-Platonic-v5" / "run.json"
        self.hashes = {"train": "t", "val": "v"}
        write(self.data / "counts.json", dict(train_images=5180, manifest_sha256=self.hashes))
        self.old = recorded(train.options([
            "flow", "--platonic-flow", "--data-dir", str(self.data), "--out", str(self.source.parent),
            "--no-self-context-l0", "--no-cache-teacher", "--lambda-spatial", "0.21",
            "--seed", "33", "--think-prob", "0.6", "--eval-every", "100", "--grad-accum", "8",
        ]))
        self.old.pop("patch_contribution", None)  # v5 predates the flag
        write(self.source, dict(train_sha256="t", val_sha256="v", args=self.old))

    def test_replay_and_both_modes(self):
        calls = []
        cfg = dict(mode="flow", layer_idx=4, num_registers=24, num_blocks=4,
                   platonic_subspaces=True, use_l0_comparison=True, patch_contribution=True)

        def simulate(script, *args):
            argv = list(map(str, args))
            out = Path(argv[argv.index("--out") + 1])
            calls.append(out.relative_to(self.out).as_posix())
            if script == "flowreg_train.py":
                actual = recorded(train.options(argv))
                self.assertEqual(actual, dict(self.old, out=str(self.out / "A"), patch_contribution=True))
                write(out / "run.json", dict(train_sha256="t", val_sha256="v", args=actual))
                write(out / "final/flowreg_weights.pt", {})
                write(out / "best_direct/flowreg_weights.pt", {})
                write(out / "best_direct/flowreg_config.json", cfg)
                write(out / "best_direct/selection.json", dict(tag="best_direct", step=100))
                write(out / "best_direct/lora_adapter/adapter_config.json", {})
            elif script == "flowreg_grpo.py":
                self.assertNotIn("--shared-defect-evidence", argv)
                with patch.object(sys, "argv", [script, *argv]):
                    parsed = grpo.options()
                self.assertEqual(parsed.init_ckpt, (self.out / "A/best_direct").resolve())
                self.assertEqual(parsed.cascade_rl, out.name == "C")
                self.assertEqual(parsed.mixed_rl, out.name == "D")
                self.assertEqual((parsed.steps, parsed.max_unseen_images), (180, 0))
                write(out / "run.json", dict(train_sha256="t", val_sha256="v", args=recorded(parsed),
                                             init_weights_sha256="digest"))
                tags = {tag: dict(step=60, flowreg_weights_sha256="trained")
                        for tag in ("best_direct", "best_think")}
                write(out / "checkpoint_provenance.json", {"tags": tags, "init_weights_sha256": "digest"})
                for tag in tags:
                    write(out / tag / "flowreg_config.json", cfg)
            else:
                self.assertEqual(script, "flowreg_eval_fast.py")
                exp, mode = out.name.split("-")
                tag = "best_think" if mode == "thinking" else "best_direct"
                self.assertEqual(Path(argv[argv.index("--flowreg") + 1]), self.out / exp / tag)
                self.assertEqual("--thinking" in argv, mode == "thinking")
                for key, value in [("--template", "random"), ("--max-pixels", "1003520"), ("--per-source", "0")]:
                    self.assertEqual(argv[argv.index(key) + 1], value)
                write(out / "evaluation_receipt.json",
                      dict(completed_images=8366, completed_qas=39670, max_pixels=1003520,
                           template="random", thinking=mode == "thinking",
                           annotation_sha256="digest", flowreg_weights_sha256="trained"))

        with patch.object(sys, "argv", ["flowreg_cd.py", "--retrain-patch", "--decode", "both"]), \
                patch.object(cd, "ROOT", self.root), patch.object(cd, "OFFICIAL_MMAD_SHA256", "digest"), \
                patch.object(cd, "file_hash", return_value="digest"), patch.object(cd, "run", side_effect=simulate), \
                patch.object(cd, "compare") as compare:
            cd.main()
        self.assertEqual(calls, ["A", "C", "D", "mmad/C-direct", "mmad/D-direct",
                                 "mmad/C-thinking", "mmad/D-thinking"])
        self.assertEqual([call.args[1] for call in compare.call_args_list], ["direct", "thinking"])
        self.assertEqual(cd.read(self.source)["args"], self.old)

    def test_reject_changed_manifest_or_unknown_override_before_training(self):
        with patch.object(cd, "run") as run:
            with self.assertRaisesRegex(SystemExit, "manifests"):
                cd.retrain_stage1(self.source, self.out / "A", self.data, dict(self.hashes, train="changed"))
            write(self.source, dict(train_sha256="t", val_sha256="v", args=dict(self.old, unknown=True)))
            with self.assertRaisesRegex(SystemExit, "Unknown Stage 1 argument"):
                cd.retrain_stage1(self.source, self.out / "A", self.data, self.hashes)
            incomplete = dict(self.old)
            del incomplete["epochs"]
            write(self.source, dict(train_sha256="t", val_sha256="v", args=incomplete))
            with self.assertRaisesRegex(SystemExit, "epochs"):
                cd.retrain_stage1(self.source, self.out / "A", self.data, self.hashes)
            run.assert_not_called()

    def test_prevent_evaluating_a_legacy_checkpoint(self):
        write(self.out / "C/checkpoint_provenance.json", {"tags": {"best_direct": {"step": 60}}})
        write(self.out / "C/best_direct/flowreg_config.json", {"shared_defect_evidence": True})
        with patch.object(cd, "run") as run, self.assertRaisesRegex(SystemExit, "Wrong evidence"):
            cd.evaluate(self.out, "C", "direct", patch_contribution=True)
        run.assert_not_called()
