"""Unit tests for DC-targeted FlowReg upgrade:
  1. Symmetric Bidirectional Layer-0 Cross-Attention + Median-RMS Saliency
  2. Zero-Leak Option-Conditioned Layer-4 Cross-Attention + Dual-Focus Top-K Masking
  3. Bayes 25% Posterior DC Distractor Calibration + 1:1 Regime Contrast + Inverse-Sqrt Weights
  4. Batched vs. Single-Item Gradient Equivalence with Option-Margin + Candidate-KL Anchor
"""
from pathlib import Path
import random
import sys
import tempfile
from types import SimpleNamespace
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flowreg_debias_dc import (
    canonical_dc_concept,
    compute_dc_concept_weights,
    debias_dc_rows,
    summarize_dc_posteriors,
)
from flowreg_eval_fast import collate_left_padded
from flowreg_model import (
    CrossImageComparisonBlock,
    FlowRegModule,
    FlowRegWrapper,
    build_dual_focus_visual_mask,
)
from flowreg_train import (
    backward_micro_batch,
    compute_candidate_kl_loss,
    compute_option_margin_loss,
)
from tests.test_flowreg_eval_fast import _MaskAwareMockQwen3VL


class FlowRegV4DCTests(unittest.TestCase):
    def test_bidirectional_l0_zero_init_missing_part_signal_and_vision_safety(self):
        torch.manual_seed(7)
        bsz, n_ref, n_qry, dim = 2, 16, 16, 32
        base_feat = torch.randn(1, n_ref, dim)
        h_ref = base_feat.repeat(bsz, 1, 1)
        h_qry = base_feat.repeat(bsz, 1, 1)
        # Inject localized missing-part anomaly on Ref patch 3 and added anomaly on Query patch 11
        h_ref[0, 3, :] += 6.0
        h_qry[0, 11, :] -= 6.0
        h_vis = torch.cat([h_ref, h_qry], dim=1)

        roles = torch.zeros((bsz, n_ref + n_qry), dtype=torch.long)
        roles[0, :n_ref] = 1
        roles[0, n_ref:] = 2
        roles[1, n_ref:] = 2  # VISION single-image sample (no ref)
        mask = roles > 0

        block = CrossImageComparisonBlock(hidden_size=dim, out_dim=24, cmp_dim=16, num_heads=4, bidirectional=True)
        out0, sal0 = block.forward_with_saliency(h_vis, vis_roles=roles, vis_mask=mask)
        # Exact zero output at Step 0
        self.assertEqual(float(out0.abs().max().item()), 0.0)
        # Saliency still identifies localized discrepancy on paired sample 0 while VISION sample 1 stays exact 0
        self.assertGreater(float(sal0[0, :n_ref].max().item()), 0.0)
        self.assertGreater(float(sal0[0, n_ref:].max().item()), 0.0)
        self.assertEqual(float(sal0[1].abs().max().item()), 0.0)

        with torch.no_grad():
            block.out_proj.weight.normal_(0.0, 0.1)
            block.out_proj_ref.weight.normal_(0.0, 0.1)

        out1, sal1 = block.forward_with_saliency(h_vis, vis_roles=roles, vis_mask=mask)
        self.assertGreater(float(out1[0, :n_ref].abs().max().item()), 0.0)
        self.assertGreater(float(out1[0, n_ref:].abs().max().item()), 0.0)
        self.assertEqual(float(out1[1].abs().max().item()), 0.0)

        # Dual-focus mask selects exact top-k patches for focus half while global half sees all valid patches
        dual = build_dual_focus_visual_mask(mask, sal1, num_registers=8, topk=6)
        self.assertEqual(tuple(dual.shape), (2, 8, 32))
        self.assertTrue(torch.equal(dual[0, :4], mask[0].unsqueeze(0).expand(4, -1)))
        self.assertEqual(int(dual[0, 4].sum().item()), 6)
        # VISION single-image fallback keeps all valid patches active (never all-False!)
        self.assertTrue(torch.equal(dual[1, 4], mask[1]))

    def test_option_conditioned_flow_zero_answer_leak_and_batch_invariance(self):
        torch.manual_seed(19)
        base = _MaskAwareMockQwen3VL(vocab_size=64, hidden_size=32, num_layers=6).eval()
        mod = FlowRegModule(
            hidden_size=32,
            num_registers=8,
            layer_idx=2,
            mode="flow",
            flow_dim=32,
            num_blocks=2,
            num_heads=4,
            ode_steps=2,
            use_l0_comparison=True,
            bidirectional_l0=True,
            option_cross_attn=True,
            saliency_topk=4,
            placeholder_token_id=5,
        ).eval()
        with torch.no_grad():
            for p in mod.parameters():
                p.normal_(mean=0.0, std=0.05)

        wrapper = FlowRegWrapper(base, mod).eval()

        # 1. Changing candidate option tokens must steer transported Layer-4 registers!
        vis_prefix = [1, 11, 10, 10, 10, 10, 12, 3, 11, 10, 10, 10, 10, 12]
        seq_opt_a = torch.tensor([vis_prefix + [20, 21, 22, 23]])
        seq_opt_b = torch.tensor([vis_prefix + [30, 31, 32, 33]])
        with torch.inference_mode():
            _, ctx_a, _ = wrapper.forward_with_registers(
                {"input_ids": seq_opt_a, "attention_mask": torch.ones_like(seq_opt_a)}, use_cache=False
            )
            _, ctx_b, _ = wrapper.forward_with_registers(
                {"input_ids": seq_opt_b, "attention_mask": torch.ones_like(seq_opt_b)}, use_cache=False
            )
            reg_diff = (ctx_a["captured_reg_after"] - ctx_b["captured_reg_after"]).abs().max().item()
            self.assertGreater(reg_diff, 1e-3)

            # 2. Zero-leak guarantee: appending different answer/target tails with target_lengths=[3]
            #    must yield 100% bit-identical transported registers!
            seq_leak_1 = torch.tensor([vis_prefix + [20, 21, 22, 23, 50, 51, 52]])
            seq_leak_2 = torch.tensor([vis_prefix + [20, 21, 22, 23, 61, 62, 63]])
            _, ctx_l1, _ = wrapper.forward_with_registers(
                {"input_ids": seq_leak_1, "attention_mask": torch.ones_like(seq_leak_1)},
                target_lengths=[3], use_cache=False,
            )
            _, ctx_l2, _ = wrapper.forward_with_registers(
                {"input_ids": seq_leak_2, "attention_mask": torch.ones_like(seq_leak_2)},
                target_lengths=[3], use_cache=False,
            )
            leak_diff = (ctx_l1["captured_reg_after"] - ctx_l2["captured_reg_after"]).abs().max().item()
            self.assertEqual(leak_diff, 0.0)

            # 3. Batched left-padded forward matches individual single-item forward
            seq_short = torch.tensor([[1, 11, 10, 10, 10, 12, 3, 11, 10, 10, 10, 12, 25, 26]])
            items = [
                {"inputs": {"input_ids": seq_short, "attention_mask": torch.ones_like(seq_short)}},
                {"inputs": {"input_ids": seq_opt_b, "attention_mask": torch.ones_like(seq_opt_b)}},
            ]
            batch = collate_left_padded(items, pad_token_id=0)
            out_batch, _, _ = wrapper.forward_with_registers(batch, use_cache=False, logits_to_keep=1)
            for idx, it in enumerate(items):
                out_single, _, _ = wrapper.forward_with_registers(it["inputs"], use_cache=False, logits_to_keep=1)
                self.assertLess((out_batch.logits[idx, -1] - out_single.logits[0, -1]).abs().max().item(), 1e-4)

        # 4. Save/load roundtrip preserves all new flags
        with tempfile.TemporaryDirectory() as tmp:
            mod.save_pretrained(Path(tmp))
            loaded = FlowRegModule.from_pretrained(Path(tmp))
            self.assertTrue(loaded.config["bidirectional_l0"])
            self.assertTrue(loaded.config["option_cross_attn"])
            self.assertEqual(loaded.config["saliency_topk"], 4)

    def test_dc_bayes_posterior_debiasing_eliminates_scratch_shortcut(self):
        # Construct skewed dataset harsher than v3 (100 Scratch gold out of 430 = 23.3% gold share,
        # with >90% initial Scratch posterior & <10% Chipped edge posterior)
        rows = []
        for i in range(100):
            rows.append({
                "id": f"scr_{i}", "image": f"scr_{i}.png", "ref": "ref.png",
                "defective": True, "defect_type": "scratch",
                "rich_evidence": "Linear surface scratch on top metal face.",
                "mcqs": [{
                    "task": "Defect Classification",
                    "question": "What is the defect?",
                    "options": {"A": "Scratch", "B": "Chipped edge", "C": "Burn or scorch mark", "D": "Discoloration"},
                    "answer": "A",
                }],
            })
        other_specs = [
            ("missing", "Missing component", "A small connector pin is missing on the right."),
            ("assembly_opening", "Misalignment", "The lid is misaligned with a partial opening."),
            ("crack_break", "Chipped edge", "A chipped edge along the rim."),
            ("pit_hole", "Pit or pinhole", "Small circular pit on surface."),
            ("deformation", "Dent", "Localized inward dent on housing."),
            ("contamination", "Oil or liquid stain", "Dark greasy stain near corner."),
        ]
        for c_idx, (d_tag, gold_lbl, ev) in enumerate(other_specs):
            for j in range(55):
                rows.append({
                    "id": f"oth_{c_idx}_{j}", "image": f"oth_{c_idx}_{j}.png", "ref": "ref.png",
                    "defective": True, "defect_type": d_tag, "rich_evidence": ev,
                    "mcqs": [{
                        "task": "Defect Classification",
                        "question": "What is the defect?",
                        "options": {"A": gold_lbl, "B": "Burn or scorch mark", "C": "Rough / uneven finish", "D": "Peeling / delamination"},
                        "answer": "A",
                    }],
                })

        before = summarize_dc_posteriors(rows)
        self.assertGreater(before["scratch"][2], 85.0)  # severe positive shortcut before calibration

        debiased = debias_dc_rows(rows, seed=17, add_regime_contrast=True)
        self.assertEqual(len(debiased), len(rows))  # 0 new images added!
        after = summarize_dc_posteriors(debiased)

        # Scratch posterior must converge right around 25.0% uniform Bayes prior!
        self.assertGreaterEqual(after["scratch"][2], 22.0)
        self.assertLessEqual(after["scratch"][2], 28.0)

        # Inverse-sqrt concept weights down-weight dominant scratch and up-weight rarer classes
        w_map = compute_dc_concept_weights(debiased)
        self.assertEqual(canonical_dc_concept("Partial opening"), "assembly_opening")
        self.assertEqual(canonical_dc_concept("Logical anomaly"), "logical_compositional")
        self.assertLess(w_map["scratch"], 0.90)
        self.assertGreater(w_map["crack_break"], 1.10)

    def test_batched_option_margin_and_candidate_dc_kl_gradients_match_single_item(self):
        torch.manual_seed(53)
        base = _MaskAwareMockQwen3VL(vocab_size=64, hidden_size=32, num_layers=6).eval()
        for p in base.parameters():
            p.requires_grad_(False)
        for p in base.model.language_model.layers[5].parameters():
            p.requires_grad_(True)

        mod = FlowRegModule(
            hidden_size=32, num_registers=6, layer_idx=2, mode="flow",
            flow_dim=32, num_blocks=2, num_heads=4, ode_steps=2,
            noise_sigma=0.0, use_l0_comparison=True, bidirectional_l0=True,
            option_cross_attn=True, saliency_topk=4, placeholder_token_id=5,
        )
        with torch.no_grad():
            for p in mod.parameters():
                p.normal_(mean=0.0, std=0.04)

        wrapper = FlowRegWrapper(base, mod)
        trainable = [p for p in list(mod.parameters()) + list(base.parameters()) if p.requires_grad]
        letter_ids = {"A": 21, "B": 22, "C": 23, "D": 24}
        space_letter_ids = {"A": 31, "B": 32, "C": 33, "D": 34}

        # Direct unit check on loss helpers
        z = torch.zeros(64, requires_grad=True)
        m_loss = compute_option_margin_loss(z, {"A": "Scratch", "B": "Dent", "C": "Crack", "D": "Pit"}, "C", letter_ids, margin=0.6)
        self.assertIsNotNone(m_loss)
        self.assertGreater(float(m_loss.item()), 1.0)
        kl_c = compute_candidate_kl_loss(z, torch.randn(64), {"A": "Scratch", "B": "Dent"}, letter_ids, temp=2.0)
        self.assertIsNotNone(kl_c)
        self.assertGreaterEqual(float(kl_c.item()), 0.0)

        def _make_direct_qa(seq_list, task, ans, gold_txt, is_def=True):
            t_ids = torch.tensor([seq_list], dtype=torch.long)
            opts = {"A": "Scratch", "B": "Missing component", "C": "Misalignment", "D": "Crack"}
            opts[ans] = gold_txt
            return {
                "mcq_idx": 0,
                "record": {"id": "r0", "defective": is_def, "defect_type": "misalignment"},
                "mcq": {"task": task, "options": opts, "answer": ans},
                "task": task,
                "is_obj_task": task in ("Object Analysis", "Object Classification"),
                "is_defective": is_def,
                "is_logical": False,
                "is_think": False,
                "gold_id": letter_ids[ans],
                "target_1d": None,
                "ans_idx": -1,
                "inputs": {"input_ids": t_ids, "attention_mask": torch.ones_like(t_ids)},
            }

        qas = [
            _make_direct_qa([1, 11, 10, 10, 10, 10, 12, 3, 11, 10, 10, 10, 10, 12, 40, 41], "Anomaly Detection", "B", "Yes."),
            _make_direct_qa([1, 11, 10, 10, 10, 10, 12, 3, 11, 10, 10, 10, 10, 12, 42, 43, 44], "Defect Classification", "C", "Misalignment"),
            _make_direct_qa([1, 11, 10, 10, 10, 10, 12, 3, 11, 10, 10, 10, 10, 12, 45, 46], "Object Analysis", "A", "Glossy black"),
        ]
        t_inp = {"input_ids": torch.tensor([[1, 11, 10, 12, 20, 21, 22, 23, 24, 25]]),
                 "attention_mask": torch.ones((1, 10), dtype=torch.long), "_evidence_span_len": 6}
        prepared = [{"record": {"id": "r0", "image": "a.png", "defective": True}, "qa_items": qas,
                     "need_teacher": True, "teacher_inputs": t_inp, "preserve_prompt": None}]

        def _args(max_tok):
            return SimpleNamespace(
                mode="flow", grad_accum=1, max_micro_tokens=max_tok,
                stratified_fm=True, lambda_ev=0.35, lambda_kl=0.35,
                lambda_kl_dc=0.22, lambda_kl_ad=0.08, kl_dc_temp=2.0,
                lambda_opt_margin=0.35, opt_margin=0.60, dc_weight=1.35,
                _dc_concept_weights={"assembly_opening": 1.4, "scratch": 0.5},
                lambda_align=1.0, lambda_gate=0.0, lambda_ortho=0.0, lambda_disp=0.0,
                lambda_null=0.0, null_normal_flow=False,
            )

        for p in trainable:
            p.grad = None
        cache = {}
        st_b = backward_micro_batch(
            wrapper=wrapper, processor=None, prepared_records=prepared,
            trainable_params=trainable, letter_ids=letter_ids, space_letter_ids=space_letter_ids,
            pad_token_id=0, args=_args(36864), dispersion_bank=None,
            rng=random.Random(99), device=torch.device("cpu"), ad_norm_weight=1.35, teacher_cache=cache,
        )
        grads_b = [p.grad.detach().clone() for p in trainable]

        # Verify gradients flow through option cross-attn AND reverse L0 projection
        self.assertGreater(mod.velocity_net.q_token_in[1].weight.grad.abs().sum().item(), 0.0)
        self.assertGreater(mod.velocity_net.blocks[0].opt_q.weight.grad.abs().sum().item(), 0.0)
        self.assertGreater(mod.velocity_net.l0_compare.out_proj_ref.weight.grad.abs().sum().item(), 0.0)

        for p in trainable:
            p.grad = None
        st_s = backward_micro_batch(
            wrapper=wrapper, processor=None, prepared_records=prepared,
            trainable_params=trainable, letter_ids=letter_ids, space_letter_ids=space_letter_ids,
            pad_token_id=0, args=_args(1), dispersion_bank=None,
            rng=random.Random(99), device=torch.device("cpu"), ad_norm_weight=1.35, teacher_cache=cache,
        )
        grads_s = [p.grad.detach().clone() for p in trainable]

        self.assertAlmostEqual(st_b["qa_loss_sum"], st_s["qa_loss_sum"], places=4)
        self.assertAlmostEqual(st_b["kl_loss_sum"], st_s["kl_loss_sum"], places=4)
        for gb, gs in zip(grads_b, grads_s):
            self.assertLess(float((gb - gs).abs().max().item()), 1e-4)


if __name__ == "__main__":
    unittest.main()
