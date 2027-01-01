"""Exercise the paired-scatter runner through the training parsers, without model or GPU access."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import flowreg_cd as cd
import flowreg_grpo as grpo
import flowreg_train as train
from tests.test_flowreg_cd import write
from tests.test_flowreg_patch_cd import recorded


class PairedRunnerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "paired-scatter"
        self.cfg = dict(mode="flow", layer_idx=4, num_registers=24, num_blocks=4, platonic_subspaces=True,
                        use_l0_comparison=True, patch_contribution=True, paired_scatter=True)
        self.a = self.out / "A/best_direct"
        data = self.root / "data"
        self.source = self.root / "flow-L4-K24-FlowReg-Platonic-v5/run.json"
        write(data / "counts.json", dict(train_images=5180, manifest_sha256={"train": "t", "val": "v"}))
        self.legacy = recorded(train.options(["flow", "--platonic-flow", "--data-dir", str(data),
                                              "--out", str(self.source.parent), "--eval-every", "150",
                                              "--think-prob", "0.42", "--no-self-context-l0", "--seed", "42"]))
        for name in ("patch_contribution", "paired_scatter", "patch_delta"):
            del self.legacy[name]
        write(self.source, dict(train_sha256="t", val_sha256="v", args=self.legacy))
        self.calls = []

    def simulate(self, script, *args):
        argv = list(map(str, args))
        out = Path(argv[argv.index("--out") + 1])
        self.calls.append(out.relative_to(self.out).as_posix())
        if script == "flowreg_train.py":
            self.assertIn("--paired-scatter", argv)
            actual = recorded(train.options(argv))
            delta = self.cfg.get("patch_delta", False)
            self.assertEqual("--patch-delta" in argv, delta)
            self.assertEqual(actual, dict(self.legacy, out=str(out), paired_scatter=True, patch_contribution=True,
                                          patch_delta=delta))
            write(out / "run.json", dict(train_sha256="t", val_sha256="v", args=actual))
            write(out / "final/flowreg_weights.pt", {})
            write(self.a / "flowreg_weights.pt", {})
            write(self.a / "flowreg_config.json", self.cfg)
            write(self.a / "selection.json", dict(tag="best_direct", step=1350))
            write(self.a / "lora_adapter/adapter_config.json", {})
        elif script == "flowreg_grpo.py":
            self.assertEqual(out, self.out / "C")
            self.assertEqual(argv, ["--cascade-rl", "--init-ckpt", str(self.a.resolve()),
                                    "--data-dir", str(self.root / "data"), "--out", str(out)])
            with patch.object(sys, "argv", [script, *argv]):
                parsed = grpo.options()
            self.assertTrue(parsed.paired_scatter and parsed.patch_contribution)
            write(out / "run.json", dict(train_sha256="t", val_sha256="v", args=recorded(parsed),
                                         init_weights_sha256="digest"))
            tags = {t: dict(step=s, flowreg_weights_sha256=t) for t, s in [("best_direct", 100), ("best_think", 180)]}
            write(out / "checkpoint_provenance.json", dict(tags=tags, init_weights_sha256="digest"))
            for tag in tags:
                write(out / tag / "flowreg_config.json", self.cfg)
                write(out / tag / "lora_adapter/adapter_config.json", {})
        else:
            self.assertEqual(script, "flowreg_eval_fast.py")
            thinking = out.name == "C-thinking"
            ckpt = self.out / "C" / ("best_think" if thinking else "best_direct")
            self.assertEqual(argv, ["--flowreg", str(ckpt), "--out", str(out), "--template", "random",
                                    "--max-pixels", "1003520", "--per-source", "0"] + (["--thinking"] if thinking else []))
            write(out / "evaluation_receipt.json",
                  dict(completed_images=8366, completed_qas=39670, max_pixels=1003520, mode="flowreg",
                       template="random", thinking=thinking, annotation_sha256="digest", adaptive_think_margin=0.,
                       flowreg_weights_sha256=ckpt.name, flowreg_path=str(ckpt.resolve())))

    def test_c_only_and_both_modes(self):
        self._run_both("--retrain-paired")

    def test_delta_only_c_and_both_modes(self):
        self.out = self.root / "patch-delta"
        self.a = self.out / "A/best_direct"
        self.cfg["patch_delta"] = True
        self._run_both("--retrain-delta")

    def _run_both(self, flag):
        rows = dict.fromkeys(range(39670), {"task": "Defect Classification", "gold": "A", "ref": "normal.jpg"})
        with patch.object(cd, "ROOT", self.root), patch.object(cd, "OFFICIAL_MMAD_SHA256", "digest"), \
                patch.object(cd, "file_hash", return_value="digest"), patch.object(cd, "run", side_effect=self.simulate), \
                patch.object(cd, "load_answers", return_value=rows) as load, patch.object(cd, "compare") as compare:
            for flags in (["--decode", "both"], []):
                self.calls.clear()
                with patch.object(sys, "argv", ["flowreg_cd.py", flag, *flags]):
                    cd.main()
                self.assertEqual(self.calls, ["A", "C", "mmad/C-direct", "mmad/C-thinking"])
            self.assertEqual(load.call_count, 4)
            compare.assert_not_called()
        self.assertEqual(cd.read(self.source)["args"], self.legacy)
        self.assertFalse((self.out / "D").exists())

    def test_reject_mismatched_reference_or_question(self):
        row = {"task": "Defect Localization", "gold": "C", "ref": "normal.jpg"}
        rows = dict.fromkeys(range(39670), row)
        for bad in ({**rows, 0: dict(row, ref="different.jpg")}, {**rows, 0: dict(row, gold="D")}, {}):
            with patch.object(cd, "load_answers", side_effect=[rows, bad]), self.assertRaisesRegex(SystemExit, "39,670"):
                cd.verify_decoding_inputs("direct", "thinking")

    def test_reject_legacy_configuration_or_missing_adapter(self):
        out = self.out / "C"
        write(out / "checkpoint_provenance.json", {"tags": {"best_direct": {"step": 100}}})
        for flag, message in [(False, "Wrong evidence"), (True, "LoRA")]:
            write(out / "best_direct/flowreg_config.json", dict(self.cfg, paired_scatter=flag))
            with patch.object(cd, "run") as run, self.assertRaisesRegex(SystemExit, message):
                cd.evaluate(self.out, "C", "direct", patch_contribution=True, paired_scatter=True)
            run.assert_not_called()
