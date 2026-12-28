"""Exercise B300 run selection and command wiring without loading Qwen."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import flowreg_cd as cd
import flowreg_grpo as grpo


def write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content), encoding="utf-8")


class FlowRegCDTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.hashes = {"train": "t", "val": "v"}
        write(self.root / "data/counts.json", {"train_images": 5180, "manifest_sha256": self.hashes})
        root_patch = patch.object(cd, "ROOT", self.root)
        root_patch.start()
        self.addCleanup(root_patch.stop)

    def stage1(self, name, platonic=True):
        parent = self.root / name
        ckpt = parent / "best_direct"
        write(parent / "run.json", dict(train_sha256="t", val_sha256="v"))
        write(parent / "final/flowreg_weights.pt", {})
        write(ckpt / "flowreg_weights.pt", {})
        write(ckpt / "lora_adapter/adapter_config.json", {})
        write(ckpt / "flowreg_config.json", dict(mode="flow", layer_idx=4, num_registers=24,
                                                  num_blocks=4, platonic_subspaces=platonic))
        return ckpt.resolve()

    def test_unique_selection_ignores_stale_and_incompatible_checkpoints(self):
        self.stage1("old", platonic=False)
        stale = self.stage1("other-data")
        write(stale.parent / "run.json", dict(train_sha256="other", val_sha256="v"))
        good = self.stage1("A")
        self.assertEqual(cd.find_stage1(None, self.hashes), good)
        self.stage1("A2")
        with self.assertRaisesRegex(SystemExit, "Expected one"):
            cd.find_stage1(None, self.hashes)
        self.assertEqual(cd.find_stage1(good, self.hashes), good)

    def test_both_experiments_start_at_a_and_evaluate_separately(self):
        initial = self.stage1("A")
        calls = []

        def simulate(cmd, check):
            self.assertTrue(check)
            script = Path(cmd[2]).name
            argv = cmd[2:]
            out = Path(argv[argv.index("--out") + 1])
            if script == "flowreg_grpo.py":
                with patch.object(sys, "argv", argv):
                    args = grpo.options()
                self.assertEqual(args.init_ckpt, initial)
                self.assertTrue(args.shared_defect_evidence)
                self.assertEqual((args.steps, args.max_unseen_images), (180, 0))
                calls.append((out.name, args.cascade_rl, args.mixed_rl))
                write(out / "run.json", dict(init_weights_sha256="hash", args={"init_ckpt": str(initial)}))
                tags = {t: dict(step=60, flowreg_weights_sha256="trained") for t in ("best_direct", "best_think")}
                write(out / "checkpoint_provenance.json", {"tags": tags})
                for tag in tags:
                    write(out / tag / "flowreg_config.json", {"shared_defect_evidence": True})
            else:
                self.assertEqual(script, "flowreg_eval_fast.py")
                ckpt = Path(argv[argv.index("--flowreg") + 1])
                calls.append((ckpt.parent.name, ckpt.name, "--thinking" in argv))
                self.assertEqual(argv[argv.index("--template") + 1], "random")
                self.assertEqual(argv[argv.index("--per-source") + 1], "0")
                write(out / "evaluation_receipt.json",
                      dict(completed_images=8366, completed_qas=39670, max_pixels=1003520,
                           template="random", thinking="--thinking" in argv,
                           annotation_sha256="hash", flowreg_weights_sha256="trained"))

        with patch.object(sys, "argv", ["flowreg_cd.py", "--decode", "both"]), \
                patch.object(cd, "file_hash", return_value="hash"), \
                patch.object(cd, "OFFICIAL_MMAD_SHA256", "hash"), \
                patch.object(cd.subprocess, "run", side_effect=simulate), patch.object(cd, "compare") as compare:
            cd.main()
        self.assertEqual(calls, [("C", True, False), ("D", False, True),
                                 ("C", "best_direct", False), ("D", "best_direct", False),
                                 ("C", "best_think", True), ("D", "best_think", True)])
        self.assertEqual(compare.call_count, 2)
