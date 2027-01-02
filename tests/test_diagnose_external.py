"""Exercise the external-only diagnostic with temporary fixtures and no GPU or model files."""
from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

import diagnose_external as probe
import flowreg_grpo as g


class Tokenizer:
    eos_token_id = 12
    pad_token_id = 0
    tokens = [""] + list("ABCDE") + [" " + c for c in "ABCDE"] + [
        "<think>A short line is visible in the top right.</think>\nAnswer:", "",
    ]

    def encode(self, text, **kwargs):
        return [self.tokens.index(text)]

    def decode(self, ids, **kwargs):
        return "".join(self.tokens[i] for i in ids)


class Wrapper:
    flowreg = SimpleNamespace(config={"ode_steps": 4})

    def forward_with_registers(self, batch, logits_to_keep, **kwargs):
        assert not torch.is_grad_enabled()
        n = len(batch["input_ids"])
        scores = torch.zeros(n, logits_to_keep, 13)
        if logits_to_keep == 1:
            scores[:, 0, 1] = 3  # Direct chooses A.
        else:
            # The gold leading-space A is at completion index 1, immediately before EOS.
            scores[:, -3, 6] = 3
        return SimpleNamespace(logits=scores), None, None

    def generate(self, input_ids, **kwargs):
        assert not kwargs["do_sample"] and kwargs["max_new_tokens"] == 128
        return torch.cat((input_ids, torch.tensor([[11, 7, 12]] * len(input_ids))), dim=1)


def fake_rollouts(wrapper, proc, group, bare, **kwargs):
    assert kwargs["sde_eta"] == .07 and kwargs["group_size"] == 4 and kwargs["max_new_tokens"] == 80
    return [dict(
        task=item["mcq"]["task"], completions_cpu=[torch.tensor([11, 7, 12])] * 4,
        token_weights_cpu=[torch.tensor([.2, .55, .25])] * 4, correct_mean=0.,
        advantages=torch.tensor([-1., -.5, .5, 1.]), is_flat=False,
        think_inp_cpu=item["think_inputs"], r1_group=torch.ones(4, 1),
    ) for item in group]


class DiagnosticTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = self.root = Path(temp.name)
        self.source = Path(probe.__file__).parent
        self.run = root / probe.EXPERIMENT / "C"
        init = self.run.parent / "A/best_direct"
        init.mkdir(parents=True)
        (init / "flowreg_weights.pt").touch()
        (init / "flowreg_config.json").write_text(json.dumps(dict(
            patch_delta=True, paired_scatter=True, patch_contribution=True,
        )))
        argv = ["flowreg_grpo.py", "--init-ckpt", str(init), "--out", str(self.run), "--cascade-rl"]
        with patch.object(sys, "argv", argv):
            args = vars(g.options())
        (root / args["base"]).mkdir(parents=True)
        self.ckpt = self.run / "best_direct"
        adapter = self.ckpt / "lora_adapter"
        adapter.mkdir(parents=True)
        (adapter / "adapter_model.safetensors").touch()
        (adapter / "adapter_config.json").write_text("{}")
        weights = self.ckpt / "flowreg_weights.pt"
        weights.write_bytes(b"fixture")
        self.prov = self.run / "checkpoint_provenance.json"
        self.prov.write_text(json.dumps(dict(tags=dict(best_direct=dict(
            step=100, flowreg_weights_sha256=g.file_hash(weights),
        )))))
        data = root / "runs/flowreg-v3/data"
        data.mkdir()
        self.val = data / "val.jsonl"
        rows = [dict(source="fixture", defective=i >= 50, mcqs=[]) for i in range(120)]
        for task, count in zip(g.TASKS, [120, 70, 42, 67, 67, 104, 45]):
            for row in rows[:count]:
                row["mcqs"].append(dict(task=task, options={"A": "line", "B": "spot"}, answer="A"))
        self.val.write_text("".join(json.dumps(x) + "\n" for x in rows))
        sha = g.file_hash(self.val)
        (data / "counts.json").write_text(json.dumps({"manifest_sha256": {"val": sha}}))
        code = {k: g.file_hash(self.source / k) for k in probe.TRAINER_FILES}
        (self.run / "run.json").write_text(json.dumps(
            dict(args=args, code=code, val_sha256=sha), default=str
        ))

    def test_reject_mismatch_before_model_load(self):
        prov = json.loads(self.prov.read_text())
        prov["tags"]["best_direct"]["step"] = 50
        self.prov.write_text(json.dumps(prov))
        with self.assertRaisesRegex(RuntimeError, "Step 50"):
            probe.input_checks(self.root, self.source)
        prov["tags"]["best_direct"]["step"] = 100
        self.prov.write_text(json.dumps(prov))
        self.val.write_bytes(b"changed")
        with self.assertRaisesRegex(RuntimeError, "manifest"):
            probe.input_checks(self.root, self.source)
        (self.ckpt / "flowreg_weights.pt").write_bytes(b"changed")
        with self.assertRaisesRegex(RuntimeError, "Flow weights"):
            probe.input_checks(self.root, self.source)

    def test_fallback_and_flat(self):
        tok = Tokenizer()
        counts = Counter()
        bare = g.option_token_ids(tok, letters=tuple("ABCDE"))
        space = g.resolve_space_option_letter_ids(tok)
        mcq = dict(options={"A": "line", "B": "spot"}, task=g.TASKS[3], answer="A")
        group = fake_rollouts(None, None, [dict(mcq=mcq, think_inputs={})], bare,
                              sde_eta=.07, group_size=4, max_new_tokens=80)[0]
        group["completions_cpu"][0] = torch.tensor([7, 12])  # No closed rationale.
        group["is_flat"] = True
        group["advantages"].zero_()
        probe.attach(counts, group, mcq, g, tok, bare, space, probe.option_map(tok))
        out = probe.summary(counts)
        self.assertEqual((out["flat_groups"], out["fallback_wrong"], out["clear_answer"]), (1, 1, 3))
        self.assertIsNone(out["positive_given_active_wrong"])
        self.assertIsNone(out["signed_gold_fraction"])
        for v in ([.2, -.2], [.2, -.3], [.4, -.3]):
            probe.net_effect(counts, v, True)
        self.assertEqual([counts[f"net_gold_{key}_groups"] for key in ("positive", "negative", "neutral")], [1, 1, 1])

    def test_paired_command_and_new_reports(self):
        tok = Tokenizer()
        proc = SimpleNamespace(tokenizer=tok, batch_decode=lambda ids, **kw: [tok.decode(x) for x in ids])
        inputs = dict(input_ids=torch.tensor([[1]]), attention_mask=torch.tensor([[1]]))
        reports = self.run.parent / "diagnostics"
        with (patch.object(Path, "cwd", return_value=self.root),
              patch.object(sys, "argv", ["diagnose_external.py", "--check-only"]),
              patch.dict(probe.os.environ, {}),
              patch.object(probe, "load_model", return_value=(proc, Wrapper(), "cpu")) as load,
              patch.object(g, "preprocess_record_mcqs", return_value=[dict(inputs=inputs)] * 2),
              patch.object(g, "rollout_think_groups_batched", side_effect=fake_rollouts),
              redirect_stdout(StringIO())):
            probe.main()
            load.assert_not_called()
            self.assertFalse(reports.exists())
            sys.argv.pop()
            probe.main()
        path, = reports.glob("step100-*.json")
        report = json.loads(path.read_text())
        self.assertEqual(report["receipt"]["rollouts"], 2060)
        self.assertEqual(report["Direct"]["Macro Avg"], 100.)
        self.assertEqual(report["Thinking"]["Macro Avg"], 0.)
        task = "Defect Description"
        self.assertEqual(report["transitions"][task]["direct_only"], 67)
        stats = report["stochastic"][task]
        self.assertEqual(stats["wrong_positive"], 134)
        self.assertEqual(stats["positive_given_active_wrong"], .5)
        self.assertEqual(stats["net_gold_neutral_groups"], 67)
        self.assertGreater(stats["option_p_gold_mean_on_wrong"], .95)
        self.assertNotEqual(probe.save_report(self.root, report), path)
        self.assertEqual(json.loads(path.read_text()), report)


if __name__ == "__main__":
    unittest.main()
