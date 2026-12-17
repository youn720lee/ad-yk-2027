"""CPU unit tests for Universal Task-Agnostic FlowReg Architecture & Trust-Region Objective."""
import copy
from pathlib import Path
import random
import sys
import tempfile
from types import SimpleNamespace
import unittest

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flowreg_eval_fast import collate_left_padded
from flowreg_model import (
    CrossImageComparisonBlock,
    FlowRegModule,
    FlowRegWrapper,
    build_dual_focus_visual_mask,
)
from flowreg_train import (
    backward_micro_batch,
    compute_universal_focal_ce,
    options,
)
from tests.test_flowreg_eval_fast import _MaskAwareMockQwen3VL


class FlowRegUniversalTests(unittest.TestCase):
    def test_symmetric_bidirectional_l0_and_multiscale_mask(self):
        torch.manual_seed(7)
        bsz, n_ref, n_qry, dim = 2, 10, 12, 32
        h_vis = torch.randn(bsz, n_ref + n_qry, dim)

        # Sample 0: paired (Ref role=1, Query role=2); Sample 1: single-image VISION (Query role=2 only)
        roles = torch.zeros((bsz, n_ref + n_qry), dtype=torch.long)
        roles[0, :n_ref] = 1
        roles[0, n_ref:] = 2
        roles[1, n_ref:] = 2
        mask = roles > 0

        block = CrossImageComparisonBlock(
            hidden_size=dim, out_dim=24, cmp_dim=16, num_heads=4, bidirectional=True
        )
        # Step 0 exact identity guarantee
        out0, sal0 = block.forward_with_saliency(h_vis, vis_roles=roles, vis_mask=mask)
        self.assertEqual(float(out0.abs().max().item()), 0.0)
        self.assertGreater(float(sal0[0, :n_ref].max().item()), 0.0)
        self.assertGreater(float(sal0[0, n_ref:].max().item()), 0.0)
        self.assertEqual(float(sal0[1].abs().max().item()), 0.0)

        with torch.no_grad():
            block.out_proj.weight.normal_(0.0, 0.1)
            block.out_proj_ref.weight.normal_(0.0, 0.1)

        out1, sal1 = block.forward_with_saliency(h_vis, vis_roles=roles, vis_mask=mask)
        # Both Ref->Query (missing structure) and Query->Ref (added structure) active on paired sample
        self.assertGreater(float(out1[0, :n_ref].abs().max().item()), 0.0)
        self.assertGreater(float(out1[0, n_ref:].abs().max().item()), 0.0)
        # Single-image sample stays strictly 0
        self.assertEqual(float(out1[1].abs().max().item()), 0.0)

        loss = out1.pow(2).sum()
        loss.backward()
        self.assertGreater(float(block.out_proj.weight.grad.abs().sum().item()), 0.0)
        self.assertGreater(float(block.out_proj_ref.weight.grad.abs().sum().item()), 0.0)

        # Multi-scale mask: K/2 global registers see all valid tokens; K/2 local registers see top-K tokens
        dual_mask = build_dual_focus_visual_mask(mask, sal1, num_registers=8, topk=5)
        self.assertEqual(tuple(dual_mask.shape), (bsz, 8, n_ref + n_qry))
        # Paired sample: first 4 registers see all 22 tokens; last 4 registers see exact top-5 tokens
        self.assertTrue(torch.equal(dual_mask[0, 0], mask[0]))
        self.assertEqual(int(dual_mask[0, 4].sum().item()), 5)
        # Single-image sample (sal == 0): cleanly falls back to full valid mask for all 8 registers
        for r_idx in range(8):
            self.assertTrue(torch.equal(dual_mask[1, r_idx], mask[1]))

    def test_prompt_conditioned_register_flow_zero_answer_leak_and_batch_invariance(self):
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
            prompt_cross_attn=True,
            saliency_topk=4,
            placeholder_token_id=5,
        ).eval()
        with torch.no_grad():
            for p in mod.parameters():
                p.normal_(mean=0.0, std=0.05)

        wrapper = FlowRegWrapper(base, mod).eval()

        # 1. Distinct user prompts steer Layer-4 register states differently
        seq_p1 = torch.tensor([[1, 11, 10, 10, 10, 12, 3, 11, 10, 10, 10, 10, 12, 20, 21, 22, 23]])
        seq_p2 = torch.tensor([[1, 11, 10, 10, 10, 12, 3, 11, 10, 10, 10, 10, 12, 35, 36, 37, 38]])
        with torch.inference_mode():
            _, ctx1, _ = wrapper.forward_with_registers(
                {"input_ids": seq_p1, "attention_mask": torch.ones_like(seq_p1)},
                use_cache=False,
                logits_to_keep=1,
            )
            _, ctx2, _ = wrapper.forward_with_registers(
                {"input_ids": seq_p2, "attention_mask": torch.ones_like(seq_p2)},
                use_cache=False,
                logits_to_keep=1,
            )
            reg_diff = (ctx1["captured_reg_after"] - ctx2["captured_reg_after"]).abs().max().item()
            self.assertGreater(reg_diff, 1e-4)

        # 2. Strict zero answer leakage when teacher-forced target tokens are masked by target_lengths
        ans_tail_a = torch.tensor([[41, 42, 43]])
        ans_tail_b = torch.tensor([[55, 56, 57]])
        seq_a = torch.cat([seq_p1, ans_tail_a], dim=1)
        seq_b = torch.cat([seq_p1, ans_tail_b], dim=1)
        with torch.inference_mode():
            _, ctx_a, _ = wrapper.forward_with_registers(
                {"input_ids": seq_a, "attention_mask": torch.ones_like(seq_a)},
                target_lengths=[3],
                use_cache=False,
                logits_to_keep=4,
            )
            _, ctx_b, _ = wrapper.forward_with_registers(
                {"input_ids": seq_b, "attention_mask": torch.ones_like(seq_b)},
                target_lengths=[3],
                use_cache=False,
                logits_to_keep=4,
            )
            leak = (ctx_a["captured_reg_after"] - ctx_b["captured_reg_after"]).abs().max().item()
            self.assertEqual(leak, 0.0)

        # 3. Left-padded multi-sample batch invariance vs single-item execution
        seq_short = torch.tensor([[1, 11, 10, 10, 10, 10, 10, 12, 28, 29]])
        items = [
            {"inputs": {"input_ids": seq_p1, "attention_mask": torch.ones_like(seq_p1)}},
            {"inputs": {"input_ids": seq_short, "attention_mask": torch.ones_like(seq_short)}},
        ]
        batch = collate_left_padded(items, pad_token_id=0)
        with torch.inference_mode():
            out_b, _, _ = wrapper.forward_with_registers(batch, use_cache=False, logits_to_keep=1)
            for idx, it in enumerate(items):
                out_s, _, _ = wrapper.forward_with_registers(it["inputs"], use_cache=False, logits_to_keep=1)
                diff = (out_b.logits[idx, -1] - out_s.logits[0, -1]).abs().max().item()
                self.assertLess(diff, 1e-4)

        # 4. Save/load roundtrip & legacy checkpoint compatibility
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            mod.save_pretrained(tmp_p)
            loaded = FlowRegModule.from_pretrained(tmp_p)
            self.assertTrue(loaded.config["bidirectional_l0"])
            self.assertTrue(loaded.config["prompt_cross_attn"])
            self.assertEqual(loaded.config["saliency_topk"], 4)

    def test_universal_objective_task_invariance_and_batched_gradient_equivalence(self):
        # 1. CLI defaults verify pure universal, task-agnostic configuration
        old_argv = sys.argv
        try:
            sys.argv = ["flowreg_train.py", "flow"]
            parsed = options()
        finally:
            sys.argv = old_argv
        self.assertTrue(parsed.uniform_loss)
        self.assertTrue(parsed.universal_kl)
        self.assertTrue(parsed.bidirectional_l0)
        self.assertTrue(parsed.prompt_cross_attn)
        self.assertEqual(parsed.saliency_topk, 128)
        self.assertEqual(parsed.think_prob, 0.0)
        self.assertAlmostEqual(parsed.focal_gamma, 0.75)
        self.assertAlmostEqual(parsed.lambda_kl, 0.20)

        # 2. Focal CE exact reduction to CE at gamma=0 and monotonic down-weighting for gamma>0
        logits = torch.tensor([0.2, 2.5, -0.4, 0.1], requires_grad=True)
        ce0, _ = compute_universal_focal_ce(logits, target_id=1, gamma=0.0)
        ref_ce = F.cross_entropy(logits.unsqueeze(0), torch.tensor([1]))
        self.assertAlmostEqual(float(ce0.item()), float(ref_ce.item()), places=6)
        focal_easy, _ = compute_universal_focal_ce(logits, target_id=1, gamma=0.75)
        focal_hard, _ = compute_universal_focal_ce(logits, target_id=2, gamma=0.75)
        ce_hard, _ = compute_universal_focal_ce(logits, target_id=2, gamma=0.0)
        self.assertLess(float(focal_easy.item() / ce0.item()), float(focal_hard.item() / ce_hard.item()))

        # 3. Task/class invariance proof: renaming task or defect_type changes ZERO loss or gradients
        torch.manual_seed(53)
        base = _MaskAwareMockQwen3VL(vocab_size=64, hidden_size=32, num_layers=6).eval()
        for p in base.parameters():
            p.requires_grad_(False)
        for p in base.model.language_model.layers[5].parameters():
            p.requires_grad_(True)

        mod = FlowRegModule(
            hidden_size=32,
            num_registers=6,
            layer_idx=2,
            mode="flow",
            flow_dim=32,
            num_blocks=2,
            num_heads=4,
            ode_steps=2,
            noise_sigma=0.0,
            use_l0_comparison=True,
            bidirectional_l0=True,
            prompt_cross_attn=True,
            saliency_topk=4,
            placeholder_token_id=5,
        )
        with torch.no_grad():
            for p in mod.parameters():
                p.normal_(mean=0.0, std=0.04)

        wrapper = FlowRegWrapper(base, mod)
        trainable = [p for p in list(mod.parameters()) + list(base.parameters()) if p.requires_grad]
        letter_ids = {"A": 21, "B": 22, "C": 23, "D": 24}
        space_letter_ids = {"A": 31, "B": 32, "C": 33, "D": 34}

        args = SimpleNamespace(
            mode="flow",
            grad_accum=2,
            max_micro_tokens=4096,
            stratified_fm=True,
            uniform_loss=True,
            universal_kl=True,
            focal_gamma=0.75,
            lambda_align=1.0,
            lambda_kl=0.20,
            lambda_ev=0.35,
            lambda_gate=0.0,
            lambda_null=0.0,
            lambda_ortho=0.0,
            lambda_disp=0.0,
            null_normal_flow=False,
            preserve_prob=0.0,
        )

        def _make_qa(seq_list, task_name, ans, is_def, defect_type="scratch"):
            t_ids = torch.tensor([seq_list], dtype=torch.long)
            return {
                "mcq_idx": 0,
                "record": {"id": f"rec_{is_def}", "defective": is_def, "defect_type": defect_type},
                "mcq": {"task": task_name, "options": {"A": "o1", "B": "o2", "C": "o3", "D": "o4"}, "answer": ans},
                "task": task_name,
                "is_obj_task": task_name in ("Object Analysis", "Object Classification"),
                "is_defective": is_def,
                "is_logical": False,
                "is_think": False,
                "gold_id": letter_ids[ans],
                "target_1d": None,
                "ans_idx": -1,
                "inputs": {"input_ids": t_ids, "attention_mask": torch.ones_like(t_ids)},
            }

        t_inp0 = {
            "input_ids": torch.tensor([[1, 11, 10, 12, 20, 21, 22, 23, 24, 25]]),
            "attention_mask": torch.ones((1, 10), dtype=torch.long),
            "_evidence_span_len": 6,
        }
        t_inp1 = {
            "input_ids": torch.tensor([[1, 11, 10, 12, 26, 27, 28, 29]]),
            "attention_mask": torch.ones((1, 8), dtype=torch.long),
            "_evidence_span_len": 4,
        }

        rec_a = {
            "record": {"id": "rec_True", "defective": True, "defect_type": "scratch"},
            "qa_items": [
                _make_qa([1, 11, 10, 10, 10, 12, 3, 11, 10, 10, 10, 10, 12, 40, 41], "Defect Classification", "C", True, "scratch"),
                _make_qa([1, 11, 10, 10, 10, 12, 3, 11, 10, 10, 10, 10, 12, 42, 43, 44], "Defect Localization", "B", True, "scratch"),
            ],
            "need_teacher": True,
            "teacher_inputs": t_inp0,
            "preserve_prompt": None,
        }
        # Identical tensors, but relabeled tasks & classes -> must yield bit-identical loss and gradients!
        rec_a_relabeled = copy.deepcopy(rec_a)
        rec_a_relabeled["record"]["defect_type"] = "unseen_logical_category"
        for q, new_task in zip(rec_a_relabeled["qa_items"], ("Object Analysis", "Anomaly Detection")):
            q["task"] = new_task
            q["mcq"]["task"] = new_task
            q["is_obj_task"] = new_task in ("Object Analysis", "Object Classification")
            q["is_defective"] = False

        for p in trainable:
            p.grad = None
        st_orig = backward_micro_batch(
            wrapper=wrapper, processor=None, prepared_records=[rec_a], trainable_params=trainable,
            letter_ids=letter_ids, space_letter_ids=space_letter_ids, pad_token_id=0,
            args=args, dispersion_bank=None, rng=random.Random(101), device="cpu",
        )
        grads_orig = [p.grad.detach().clone() for p in trainable]

        for p in trainable:
            p.grad = None
        st_relabeled = backward_micro_batch(
            wrapper=wrapper, processor=None, prepared_records=[rec_a_relabeled], trainable_params=trainable,
            letter_ids=letter_ids, space_letter_ids=space_letter_ids, pad_token_id=0,
            args=args, dispersion_bank=None, rng=random.Random(101), device="cpu",
        )
        grads_relabeled = [p.grad.detach().clone() for p in trainable]

        self.assertAlmostEqual(st_orig["loss_sum"], st_relabeled["loss_sum"], places=6)
        self.assertAlmostEqual(st_orig["qa_loss_sum"], st_relabeled["qa_loss_sum"], places=6)
        self.assertAlmostEqual(st_orig["kl_loss_sum"], st_relabeled["kl_loss_sum"], places=6)
        max_task_grad_diff = max((g1 - g2).abs().max().item() for g1, g2 in zip(grads_orig, grads_relabeled))
        self.assertEqual(max_task_grad_diff, 0.0)

        # 4. Multi-image batched execution == sequential single-image execution within < 1e-4
        rec_b = {
            "record": {"id": "rec_False", "defective": False, "defect_type": None},
            "qa_items": [
                _make_qa([1, 11, 10, 10, 10, 10, 10, 12, 45, 46], "Anomaly Detection", "A", False),
                _make_qa([1, 11, 10, 10, 10, 10, 10, 12, 47, 48, 49], "Object Classification", "D", False),
            ],
            "need_teacher": True,
            "teacher_inputs": t_inp1,
            "preserve_prompt": None,
        }

        for p in trainable:
            p.grad = None
        st_batched = backward_micro_batch(
            wrapper=wrapper, processor=None, prepared_records=[rec_a, rec_b], trainable_params=trainable,
            letter_ids=letter_ids, space_letter_ids=space_letter_ids, pad_token_id=0,
            args=args, dispersion_bank=None, rng=random.Random(202), device="cpu",
        )
        grads_batched = [p.grad.detach().clone() for p in trainable]

        for p in trainable:
            p.grad = None
        rng_seq = random.Random(202)
        st_s1 = backward_micro_batch(
            wrapper=wrapper, processor=None, prepared_records=[rec_a], trainable_params=trainable,
            letter_ids=letter_ids, space_letter_ids=space_letter_ids, pad_token_id=0,
            args=args, dispersion_bank=None, rng=rng_seq, device="cpu",
        )
        st_s2 = backward_micro_batch(
            wrapper=wrapper, processor=None, prepared_records=[rec_b], trainable_params=trainable,
            letter_ids=letter_ids, space_letter_ids=space_letter_ids, pad_token_id=0,
            args=args, dispersion_bank=None, rng=rng_seq, device="cpu",
        )
        grads_seq = [p.grad.detach().clone() for p in trainable]

        self.assertAlmostEqual(st_batched["qa_loss_sum"], st_s1["qa_loss_sum"] + st_s2["qa_loss_sum"], places=4)
        self.assertAlmostEqual(st_batched["kl_loss_sum"], st_s1["kl_loss_sum"] + st_s2["kl_loss_sum"], places=4)
        max_batch_grad_diff = max((gb - gs).abs().max().item() for gb, gs in zip(grads_batched, grads_seq))
        self.assertLess(max_batch_grad_diff, 1e-4)


if __name__ == "__main__":
    unittest.main()
