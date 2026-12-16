"""CPU unit tests for FlowReg v3 (L0 comparison flow, 7-task training/val, 30B distiller helpers)."""
from collections import Counter
from pathlib import Path
import sys
import tempfile
import unittest

from PIL import Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flowreg_eval_fast import collate_left_padded
from flowreg_model import (
    FlowRegModule,
    FlowRegWrapper,
    _compute_l0_discrepancy,
)
from flowreg_oracle_check import TASKS, summarize_scores
from flowreg_train import format_step_line, format_val_block
from flowreg_v3_distill import (
    build_distillation_prompt,
    build_exact_ad_dl_mcqs,
    select_real_cohort,
    shuffle_mcq_options,
)
from tests.test_flowreg_eval_fast import _MaskAwareMockQwen3VL


class FlowRegV3Tests(unittest.TestCase):
    def test_l0_comparison_discrepancy_and_zero_init_and_roundtrip(self):
        torch.manual_seed(3)
        bsz, n_ref, n_qry, dim = 2, 16, 16, 32
        h_ref = torch.randn(bsz, n_ref, dim)
        # Item 0: shifted identical normal; Item 1: planted anomaly at query patch 5
        h_qry = torch.roll(h_ref, shifts=3, dims=1)
        h_qry[1, 5] = -h_ref[1, 5] * 8.0
        h_vis = torch.cat([h_ref, h_qry], dim=1)
        roles = torch.cat([
            torch.ones((bsz, n_ref), dtype=torch.long),
            torch.full((bsz, n_qry), 2, dtype=torch.long),
        ], dim=1)
        mask = torch.ones((bsz, n_ref + n_qry), dtype=torch.bool)

        delta_l0, sal_l0 = _compute_l0_discrepancy(h_vis, vis_roles=roles, vis_mask=mask)
        # Reference positions stay exact 0
        self.assertEqual(float(delta_l0[:, :n_ref].abs().max().item()), 0.0)
        # Normal shifted query has ~0 saliency everywhere
        self.assertLess(float(sal_l0[0, n_ref:].max().item()), 1e-4)
        # Defective query peaks sharply right at patch 5
        self.assertEqual(int(sal_l0[1, n_ref:].argmax().item()), 5)
        self.assertGreater(float(sal_l0[1, n_ref + 5].item()), 0.5)

        # Zero-init check + save/load roundtrip with use_l0_comparison=True
        mod = FlowRegModule(
            hidden_size=dim, num_registers=16, layer_idx=2, mode="flow",
            flow_dim=32, num_blocks=2, num_heads=4, ode_steps=2,
            use_l0_comparison=True,
        )
        x0 = torch.randn(bsz, 16, dim)
        t = torch.full((bsz,), 0.5)
        v0 = mod.velocity_net(x0, t, h_vis, vis_roles=roles, vis_mask=mask, h_vis_l0=h_vis)
        self.assertEqual(float(v0.abs().max().item()), 0.0)

        with tempfile.TemporaryDirectory() as tmp:
            mod.save_pretrained(Path(tmp))
            loaded = FlowRegModule.from_pretrained(Path(tmp))
            self.assertTrue(loaded.config["use_l0_comparison"])

    def test_v3_l0_comparison_wrapper_batched_matches_single_item(self):
        torch.manual_seed(29)
        base = _MaskAwareMockQwen3VL(vocab_size=64, hidden_size=32, num_layers=6).eval()
        mod = FlowRegModule(
            hidden_size=32, num_registers=8, layer_idx=2, mode="flow",
            flow_dim=32, num_blocks=2, num_heads=4, ode_steps=2,
            use_l0_comparison=True, placeholder_token_id=5,
        ).eval()
        # Nonzero weights so L0 comparison path actively contributes to logits
        with torch.no_grad():
            for p in mod.parameters():
                p.normal_(mean=0.0, std=0.05)

        wrapper = FlowRegWrapper(base, mod).eval()
        # Two variable-length paired-image sequences (ref span + query span + different prompt lengths)
        seq1 = torch.tensor([[1, 11, 10, 10, 10, 10, 12, 3, 11, 10, 10, 10, 10, 12, 20, 21, 22]])
        seq2 = torch.tensor([[1, 11, 10, 10, 10, 12, 3, 11, 10, 10, 10, 10, 10, 12, 30, 31, 32, 33, 34, 35]])
        items = [
            {"inputs": {"input_ids": seq1, "attention_mask": torch.ones_like(seq1)}},
            {"inputs": {"input_ids": seq2, "attention_mask": torch.ones_like(seq2)}},
        ]
        batch = collate_left_padded(items, pad_token_id=0)

        with torch.inference_mode():
            out_b, ctx_b, _ = wrapper.forward_with_registers(batch, use_cache=False, logits_to_keep=1)
            self.assertIn("h_vis_l0", ctx_b)
            for idx, it in enumerate(items):
                out_s, _, _ = wrapper.forward_with_registers(it["inputs"], use_cache=False, logits_to_keep=1)
                diff = (out_b.logits[idx, -1] - out_s.logits[0, -1]).abs().max().item()
                self.assertLess(diff, 1e-4)

        # Also verify gradient flow into L0 comparison projection when query differs from ref
        # (in real Qwen3-VL, ViT scatters distinct per-patch visual embeddings into image_token positions)
        def _inject_distinct_visual_patches(_m, _a, out):
            # Give query visual tokens (second image span) a distinct feature shift
            out = out.clone()
            out[:, 8:14, :] = out[:, 8:14, :] + 1.5
            return out

        h_vis_mock = base.embed_tokens.register_forward_hook(_inject_distinct_visual_patches)
        try:
            wrapper.train()
            out_t, ctx_t, _ = wrapper.forward_with_registers(
                items[0]["inputs"], teacher_target=torch.randn(1, 8, 32), use_cache=False, logits_to_keep=1
            )
            loss = out_t.logits.pow(2).mean() + ctx_t["align_loss"]
            loss.backward()
        finally:
            h_vis_mock.remove()
        self.assertIsNotNone(mod.velocity_net.cmp_proj[1].weight.grad)
        self.assertGreater(mod.velocity_net.cmp_proj[1].weight.grad.abs().sum().item(), 0.0)

    def test_7task_summary_and_logging_and_distiller_helpers(self):
        # 1. Verify all 7 MMAD tasks summarize & format cleanly
        records = [
            ("Anomaly Detection", False, True),
            ("Anomaly Detection", True, True),
            ("Defect Localization", True, True),
            ("Defect Classification", True, False),
            ("Defect Description", True, True),
            ("Defect Analysis", True, True),
            ("Object Analysis", False, True),
            ("Object Classification", False, True),
        ]
        sc = summarize_scores(records)
        self.assertEqual(len(TASKS), 7)
        self.assertAlmostEqual(sc["Anomaly Detection"], 100.0)
        self.assertAlmostEqual(sc["Defect Classification"], 0.0)
        self.assertAlmostEqual(sc["Defect Analysis"], 100.0)
        self.assertAlmostEqual(sc["Object Analysis"], 100.0)
        self.assertAlmostEqual(sc["Macro Avg"], 600.0 / 7.0, places=3)

        val_txt = format_val_block(150, 800, sc, sc, sc["Macro Avg"], True, 12.3)
        self.assertIn("Macro7", val_txt)
        self.assertIn("DA", val_txt)
        self.assertIn("OA", val_txt)
        step_txt = format_step_line(
            5, 800, 0, 2,
            dict(loss=0.8, qa_loss=0.5, align_loss=0.2, kl_loss=0.05, anti_loss=0.0,
                 erank=12.0, transport_norm=0.4, grad_norm=1.2, lr=1e-4, seconds=3.1),
            {t: 80.0 for t in TASKS}, 15.0, 200.0, "flow",
        )
        self.assertIn("DA: 80%", step_txt)
        self.assertIn("OA: 80%", step_txt)

        # 2. Verify distiller option shuffler balance & category preservation
        counts = Counter()
        for i in range(80):
            mcq = {"question": "What is the defect?", "options": {"A": "Crack", "B": "Dent", "C": "Stain", "D": "Pit"}, "answer": "A"}
            shuf = shuffle_mcq_options(mcq, f"item_{i}")
            self.assertEqual(shuf["options"][shuf["answer"]], "Crack")
            counts[shuf["answer"]] += 1
        self.assertEqual(set(counts.keys()), {"A", "B", "C", "D"})
        for k in ("A", "B", "C", "D"):
            self.assertGreaterEqual(counts[k], 10)

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "im.png"
            Image.new("RGB", (32, 32), (100, 100, 100)).save(p)
            rows = []
            for ci in range(5):
                for j in range(4):
                    rows.append(dict(
                        id=f"r_{ci}_{j}", source="realiad", category=f"cat_{ci}",
                        defective=(j % 2 == 0), defect_type="scratch" if j % 2 == 0 else None,
                        location="center" if j % 2 == 0 else None,
                        image=str(p), ref=str(p), synthetic=False, anomaly_regime="physical" if j % 2 == 0 else "normal",
                    ))
            # Add synthetic logical row that MUST be excluded
            rows.append(dict(
                id="syn_1", source="realiad", category="cat_0", defective=True,
                defect_type="missing component", image=str(p), ref=str(p), synthetic=True, anomaly_regime="logical",
            ))
            picked = select_real_cohort(rows, {"realiad": 10}, seed=17)
            self.assertEqual(len(picked), 10)
            self.assertTrue(all(not r["synthetic"] for r in picked))
            self.assertEqual(len({r["category"] for r in picked}), 5)

            ad_dl = build_exact_ad_dl_mcqs(rows[0], seed=17)
            self.assertEqual([m["task"] for m in ad_dl], ["Anomaly Detection", "Defect Localization"])
            prompt = build_distillation_prompt(rows[0], seed=17)
            self.assertIn("da_mcq", prompt)
            self.assertIn("oa_mcq", prompt)


if __name__ == "__main__":
    unittest.main()
