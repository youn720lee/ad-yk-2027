"""CPU unit tests for Robust-SNR L0, Radial Trust-Ball Register Flow, and Dual Trust-Region Objective."""
import copy
from pathlib import Path
import random
import sys
import tempfile
from types import SimpleNamespace
import unittest

from PIL import Image
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flowreg_eval_fast import collate_left_padded
from flowreg_model import (
    CrossImageComparisonBlock,
    FlowRegModule,
    FlowRegWrapper,
    LatentQueryReadout,
    apply_trust_ball_bound,
    build_dual_focus_visual_mask,
    build_teacher_inputs,
    compute_effective_rank,
)
from flowreg_train import (
    backward_micro_batch,
    build_corpus_option_stats,
    compute_mcq_prior_offsets,
    compute_universal_focal_ce,
    options,
)
from tests.test_flowreg_eval_fast import _MaskAwareMockQwen3VL


class FlowRegUniversalTests(unittest.TestCase):
    def test_robust_snr_l0_suppresses_global_pose_floor_and_preserves_local_anomaly(self):
        torch.manual_seed(11)
        bsz, n_ref, n_qry, dim = 2, 16, 16, 32
        ref_feats = torch.randn(n_ref, dim)
        # Sample 0: Mild multi-view background jitter everywhere + genuine orthogonal defect feature at patch 3!
        qry_defect = ref_feats + 0.08 * torch.randn(n_qry, dim)
        qry_defect[3] = -ref_feats[3] + 0.5 * torch.randn(dim)

        h_vis = torch.zeros((bsz, n_ref + n_qry, dim), dtype=torch.float32)
        h_vis[0, :n_ref] = ref_feats
        h_vis[0, n_ref:] = qry_defect
        h_vis[1, n_ref:] = ref_feats  # Single-image VISION sample

        roles = torch.zeros((bsz, n_ref + n_qry), dtype=torch.long)
        roles[0, :n_ref] = 1
        roles[0, n_ref:] = 2
        roles[1, n_ref:] = 2
        mask = roles > 0

        block_snr = CrossImageComparisonBlock(
            hidden_size=dim, out_dim=24, cmp_dim=32, num_heads=4, bidirectional=False, robust_snr=True
        )
        out0, sal0 = block_snr.forward_with_saliency(h_vis, vis_roles=roles, vis_mask=mask)
        # Step 0 exact zero-init identity
        self.assertEqual(float(out0.abs().max().item()), 0.0)
        # Single-image sample stays strictly 0
        self.assertEqual(float(sal0[1].abs().max().item()), 0.0)

        q_sal = sal0[0, n_ref:]
        spike = float(q_sal[3].item())
        bg_med = float(q_sal[torch.arange(n_qry) != 3].median().item())
        self.assertGreater(spike / max(1e-6, bg_med), 3.0)

        with torch.no_grad():
            block_snr.out_proj.weight.normal_(0.0, 0.1)
        out1 = block_snr(h_vis, vis_roles=roles, vis_mask=mask)
        self.assertEqual(float(out1[0, :n_ref].abs().max().item()), 0.0)
        self.assertGreater(float(out1[0, n_ref:].abs().max().item()), 0.0)
        self.assertEqual(float(out1[1].abs().max().item()), 0.0)
        out1.pow(2).sum().backward()
        self.assertGreater(float(block_snr.out_proj.weight.grad.abs().sum().item()), 0.0)

    def test_radial_trust_ball_bound_preserves_direction_and_erank(self):
        torch.manual_seed(23)
        h_r = torch.randn(2, 12, 32) * 0.85
        huge_delta = torch.randn(2, 12, 32) * 5.0  # Massive 5.0 norm (would cause attention-sink collapse!)

        pred, bounded = apply_trust_ball_bound(h_r, huge_delta, max_ratio=0.45)
        self.assertTrue(torch.allclose(pred, h_r + bounded, atol=1e-6))

        hr_rms = h_r.pow(2).mean(dim=(1, 2)).sqrt()
        bd_rms = bounded.pow(2).mean(dim=(1, 2)).sqrt()
        for b in range(2):
            # Strictly bounded below 0.45 * ||h_r||_rms
            self.assertLess(float(bd_rms[b].item()), 0.45 * float(hr_rms[b].item()) + 1e-6)
            # 100% direction-preserving (cosine similarity == 1.000000) and identical effective rank!
            cos = F.cosine_similarity(huge_delta[b].reshape(1, -1), bounded[b].reshape(1, -1)).item()
            self.assertAlmostEqual(cos, 1.0, places=5)
            self.assertAlmostEqual(
                compute_effective_rank(huge_delta[b : b + 1]),
                compute_effective_rank(bounded[b : b + 1]),
                places=4,
            )

        # Tiny near-zero delta passes through linearly without attenuation
        tiny_delta = torch.randn(2, 12, 32) * 1e-4
        _, tiny_bounded = apply_trust_ball_bound(h_r, tiny_delta, max_ratio=0.45)
        self.assertTrue(torch.allclose(tiny_delta, tiny_bounded, rtol=1e-3, atol=1e-6))

    def test_optional_geometry_l0_and_post_ode_readout_backward_compat(self):
        torch.manual_seed(7)
        bsz, n_ref, n_qry, dim = 2, 12, 12, 32
        base_grid = torch.randn(n_ref, dim)
        perm = torch.tensor([9, 10, 11, 3, 4, 5, 6, 7, 8, 0, 1, 2], dtype=torch.long)
        h_vis = torch.zeros((bsz, n_ref + n_qry, dim), dtype=torch.float32)
        h_vis[0, :n_ref] = base_grid
        h_vis[0, n_ref:] = base_grid[perm]
        h_vis[1, n_ref:] = base_grid
        roles = torch.zeros((bsz, n_ref + n_qry), dtype=torch.long)
        roles[0, :n_ref] = 1
        roles[0, n_ref:] = 2
        roles[1, n_ref:] = 2
        mask = roles > 0
        span_grids = [{"ref": (3, 4), "qry": (3, 4)}, {"ref": None, "qry": (3, 4)}]

        block = CrossImageComparisonBlock(
            hidden_size=dim, out_dim=24, cmp_dim=32, num_heads=4, bidirectional=True, spatial_geom=True
        )
        out0, sal0 = block.forward_with_saliency(h_vis, vis_roles=roles, vis_mask=mask, span_grids=span_grids)
        self.assertEqual(float(out0.abs().max().item()), 0.0)
        self.assertGreater(float(sal0[0, n_ref:].max().item()), 1e-2)
        dual_mask = build_dual_focus_visual_mask(mask, sal0, num_registers=8, topk=5)
        self.assertEqual(int(dual_mask[0, 4].sum().item()), 5)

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
            noise_sigma=0.0,
            use_l0_comparison=True,
            robust_snr_l0=True,
            max_transport_ratio=0.45,
            placeholder_token_id=5,
        ).eval()
        self.assertIsNone(mod.query_readout)
        with torch.no_grad():
            for p in mod.parameters():
                p.normal_(mean=0.0, std=0.5)  # Intentionally large weights to verify Trust-Ball clamp!

        wrapper = FlowRegWrapper(base, mod).eval()
        seq_p1 = torch.tensor([[1, 11, 10, 10, 10, 10, 12, 3, 11, 10, 10, 10, 10, 12, 20, 21, 22, 23]])
        seq_single = torch.tensor([[1, 11, 10, 10, 10, 10, 10, 10, 12, 28, 29]])
        items = [
            {"inputs": {"input_ids": seq_p1, "attention_mask": torch.ones_like(seq_p1)}},
            {"inputs": {"input_ids": seq_single, "attention_mask": torch.ones_like(seq_single)}},
        ]
        batch = collate_left_padded(items, pad_token_id=0)
        with torch.inference_mode():
            out_b, ctx_b, _ = wrapper.forward_with_registers(batch, use_cache=False, logits_to_keep=1)
            hr_rms0 = float(ctx_b["captured_reg_before"][0].pow(2).mean().sqrt().item())
            dr_rms0 = float(ctx_b["delta_tensor"][0].pow(2).mean().sqrt().item())
            self.assertLess(dr_rms0, 0.45 * hr_rms0 + 1e-5)
            for idx, it in enumerate(items):
                out_s, _, _ = wrapper.forward_with_registers(it["inputs"], use_cache=False, logits_to_keep=1)
                diff = (out_b.logits[idx, -1] - out_s.logits[0, -1]).abs().max().item()
                self.assertLess(diff, 1e-4)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            mod.save_pretrained(tmp_p)
            loaded = FlowRegModule.from_pretrained(tmp_p)
            self.assertTrue(loaded.config["robust_snr_l0"])
            self.assertAlmostEqual(loaded.config["max_transport_ratio"], 0.45)
            self.assertFalse(loaded.config["bidirectional_l0"])
            self.assertFalse(loaded.config["query_readout"])

    def test_dual_trust_region_defaults_multiscale_teacher_and_task_invariance(self):
        old_argv = sys.argv
        try:
            sys.argv = ["flowreg_train.py", "flow"]
            parsed = options()
        finally:
            sys.argv = old_argv
        self.assertTrue(parsed.uniform_loss)
        self.assertFalse(parsed.balance_ad_prior)
        self.assertTrue(parsed.universal_kl)
        self.assertTrue(parsed.robust_snr_l0)
        self.assertTrue(parsed.null_eq_flow)
        self.assertAlmostEqual(parsed.noise_sigma, 0.35)
        self.assertAlmostEqual(parsed.max_transport_ratio, 1.15)
        self.assertAlmostEqual(parsed.logit_adjust_tau, 1.0)
        self.assertAlmostEqual(parsed.logit_adjust_alpha, 8.0)
        self.assertFalse(parsed.bidirectional_l0)
        self.assertFalse(parsed.spatial_l0)
        self.assertFalse(parsed.query_readout)
        self.assertTrue(parsed.multi_scale_teacher)
        self.assertFalse(parsed.prompt_cross_attn)
        self.assertEqual(parsed.saliency_topk, 0)
        self.assertAlmostEqual(parsed.think_prob, 0.35)
        self.assertEqual(parsed.val_think_images, 0)
        self.assertAlmostEqual(parsed.focal_gamma, 0.0)
        self.assertAlmostEqual(parsed.lambda_prior_kl, 0.0)
        self.assertAlmostEqual(parsed.lambda_kl, 0.18)
        self.assertTrue(str(parsed.out).endswith("flow-L4-K24-SNRL0-NullFM-S35-TB115-LA-Th35-LoRA16"))

        # Multi-scale teacher includes BOTH full query and zoomed crop on defective images
        class _MiniTok:
            def encode(self, txt, add_special_tokens=False):
                return [7, 8, 9, 10]

        class _MiniProc:
            def __init__(self):
                self.tokenizer = _MiniTok()
                self.last_images = None
                self.last_text = None

            def apply_chat_template(self, chat, tokenize=False, add_generation_prompt=True):
                txts = [c["text"] for c in chat[0]["content"] if c["type"] == "text"]
                return " | ".join(txts)

            def __call__(self, text, images, return_tensors="pt"):
                self.last_text = text[0]
                self.last_images = images
                return {"input_ids": torch.tensor([[1, 2, 3]]), "attention_mask": torch.tensor([[1, 1, 1]])}

        with tempfile.TemporaryDirectory() as tmp:
            im_p = Path(tmp) / "q.png"
            Image.new("RGB", (64, 64), (120, 120, 120)).save(im_p)
            mp = _MiniProc()
            rec_def = {
                "image": str(im_p),
                "ref": str(im_p),
                "defective": True,
                "zoom_crop": [8, 8, 40, 40],
                "rich_evidence": "Missing pin in top-left compartment.",
            }
            build_teacher_inputs(mp, rec_def, num_registers=6, pad_token_id=0, include_full_query=True, device="cpu")
            self.assertEqual(len(mp.last_images), 3)
            self.assertIn("Full inspection product image:", mp.last_text)
            self.assertIn("Zoomed-in view of the manufacturing defect:", mp.last_text)

        # Dual Trust-Region (lambda_kl=0.30 + lambda_prior_kl=0.50) task invariance & batch equivalence
        torch.manual_seed(53)
        base = _MaskAwareMockQwen3VL(vocab_size=64, hidden_size=32, num_layers=6).eval()
        for p in base.parameters():
            p.requires_grad_(False)
        orig_l5_weight = base.model.language_model.layers[5].q_proj.weight.detach().clone()
        with torch.no_grad():
            base.model.language_model.layers[5].q_proj.weight.add_(0.15)
        for p in base.model.language_model.layers[5].parameters():
            p.requires_grad_(True)

        from contextlib import contextmanager

        @contextmanager
        def _mock_disable_adapter():
            w = base.model.language_model.layers[5].q_proj.weight
            drifted = w.detach().clone()
            with torch.no_grad():
                w.copy_(orig_l5_weight)
            try:
                yield
            finally:
                with torch.no_grad():
                    w.copy_(drifted)

        base.disable_adapter = _mock_disable_adapter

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
            robust_snr_l0=True,
            max_transport_ratio=0.45,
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
            balance_ad_prior=False,
            universal_kl=True,
            focal_gamma=0.0,
            lambda_align=1.0,
            lambda_prior_kl=0.50,
            lambda_kl=0.30,
            lambda_ev=0.35,
            lambda_gate=0.0,
            lambda_null=0.0,
            lambda_ortho=0.0,
            lambda_disp=0.0,
            null_normal_flow=False,
            preserve_prob=0.0,
        )

        def _make_qa(seq_list, prior_list, task_name, ans, is_def, defect_type="scratch"):
            t_ids = torch.tensor([seq_list], dtype=torch.long)
            p_ids = torch.tensor([prior_list], dtype=torch.long)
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
                "prior_inputs": {"input_ids": p_ids, "attention_mask": torch.ones_like(p_ids)},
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
                _make_qa([1, 11, 10, 10, 10, 10, 12, 3, 11, 10, 10, 10, 10, 12, 40, 41], [1, 40, 41], "Defect Classification", "C", True),
                _make_qa([1, 11, 10, 10, 10, 10, 12, 3, 11, 10, 10, 10, 10, 12, 42, 43, 44], [1, 42, 43, 44], "Defect Localization", "B", True),
            ],
            "need_teacher": True,
            "teacher_inputs": t_inp0,
            "preserve_prompt": None,
        }
        rec_a_relabeled = copy.deepcopy(rec_a)
        rec_a_relabeled["record"]["defect_type"] = "unseen_logical_category"
        for q, new_task in zip(rec_a_relabeled["qa_items"], ("Object Analysis", "Defect Description")):
            q["task"] = new_task
            q["mcq"]["task"] = new_task
            q["is_obj_task"] = new_task in ("Object Analysis", "Object Classification")

        for p in trainable:
            p.grad = None
        st_orig = backward_micro_batch(
            wrapper=wrapper, processor=None, prepared_records=[rec_a], trainable_params=trainable,
            letter_ids=letter_ids, space_letter_ids=space_letter_ids, pad_token_id=0,
            args=args, dispersion_bank=None, rng=random.Random(101), device="cpu",
        )
        self.assertGreater(st_orig["prior_kl_loss_sum"], 0.0)
        self.assertGreater(st_orig["kl_loss_sum"], 0.0)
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
        max_task_grad_diff = max((g1 - g2).abs().max().item() for g1, g2 in zip(grads_orig, grads_relabeled))
        self.assertEqual(max_task_grad_diff, 0.0)

        rec_b = {
            "record": {"id": "rec_False", "defective": False, "defect_type": None},
            "qa_items": [
                _make_qa([1, 11, 10, 10, 10, 10, 12, 45, 46], [1, 45, 46], "Anomaly Detection", "A", False),
                _make_qa([1, 11, 10, 10, 10, 10, 12, 47, 48, 49], [1, 47, 48, 49], "Object Classification", "D", False),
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

        self.assertAlmostEqual(st_batched["prior_kl_loss_sum"], st_s1["prior_kl_loss_sum"] + st_s2["prior_kl_loss_sum"], places=4)
        max_batch_grad_diff = max((gb - gs).abs().max().item() for gb, gs in zip(grads_batched, grads_seq))
        self.assertLess(max_batch_grad_diff, 1e-4)

        z = torch.tensor([0.1, 1.5, -0.3, 0.2])
        ce0, _ = compute_universal_focal_ce(z, 1, gamma=0.0)
        self.assertAlmostEqual(float(ce0.item()), float(F.cross_entropy(z.unsqueeze(0), torch.tensor([1])).item()), places=6)
        self.assertIsNotNone(LatentQueryReadout)

    def test_loo_logit_adjustment_and_null_equilibrium_flow_matching(self):
        # 1. Build synthetic corpus with:
        #    (a) skewed DC labels ("Scratch" gold 40x, "Discoloration" distractor 40x / gold 0x)
        #    (b) unique open-ended DD/DA sentences (appear == 1 -> exact 0.0 LOO offset!)
        #    (c) imbalanced binary AD ("Yes." 35x vs "No." 15x)
        rows = []
        for idx in range(40):
            rows.append({
                "id": f"d_{idx}",
                "defective": True,
                "mcqs": [
                    {
                        "task": "Defect Classification",
                        "options": {"A": "Scratch", "B": "Discoloration.", "C": "Chipped edge", "D": "Burn mark"},
                        "answer": "A",
                    },
                    {
                        "task": "Defect Description",
                        "options": {
                            "A": f"Unique fine linear mark number {idx}",
                            "B": f"Unique dark circular stain number {idx}",
                            "C": f"Unique flaky white patch number {idx}",
                            "D": f"Unique glossy raised bump number {idx}",
                        },
                        "answer": "A",
                    },
                    {
                        "task": "Anomaly Detection",
                        "options": {"A": "Yes.", "B": "No."},
                        "answer": "A" if idx < 35 else "B",
                    },
                ],
            })
        stats = build_corpus_option_stats(rows)
        letter_ids = {"A": 10, "B": 11, "C": 12, "D": 13}

        # Open-ended unique DD sentence MUST receive exact None (0.000000 offset, zero self-leakage!)
        dd_mcq = rows[0]["mcqs"][1]
        self.assertIsNone(compute_mcq_prior_offsets(dd_mcq, stats, letter_ids, alpha=8.0, tau=1.0))

        # Binary AD receives positive offset on majority "Yes" and negative on minority "No"
        ad_mcq = rows[0]["mcqs"][2]
        ad_off = compute_mcq_prior_offsets(ad_mcq, stats, letter_ids, alpha=8.0, tau=1.0)
        self.assertIsNotNone(ad_off)
        self.assertGreater(ad_off[10], 0.0)
        self.assertLess(ad_off[11], 0.0)

        # Skewed DC: "Scratch" gets positive offset, "Discoloration" gets negative offset,
        # dramatically suppressing unfair negative distractor gradient on "Discoloration" while
        # keeping raw_log_probs (for Trust-Region KL) 100% unadjusted!
        dc_mcq = rows[0]["mcqs"][0]
        dc_off = compute_mcq_prior_offsets(dc_mcq, stats, letter_ids, alpha=8.0, tau=1.0)
        self.assertGreater(dc_off[10], 0.8)
        self.assertLess(dc_off[11], -1.3)

        base_opt_logits = torch.zeros(20)
        for tid in letter_ids.values():
            base_opt_logits[tid] = 10.0  # Realistic LLM state: probability mass concentrated on valid option letters
        logits_std = base_opt_logits.clone().requires_grad_(True)
        loss_std, raw_lp_std = compute_universal_focal_ce(logits_std, 10, gamma=0.0, prior_offsets=None)
        loss_std.backward()
        grad_discolor_std = float(logits_std.grad[11].item())  # positive dL/dz_11 pushes z_11 DOWN

        logits_la = base_opt_logits.clone().requires_grad_(True)
        loss_la, raw_lp_la = compute_universal_focal_ce(logits_la, 10, gamma=0.0, prior_offsets=dc_off)
        loss_la.backward()
        grad_discolor_la = float(logits_la.grad[11].item())

        self.assertTrue(torch.equal(raw_lp_std, raw_lp_la))
        self.assertLess(grad_discolor_la, 0.28 * grad_discolor_std)

        # 1b. Slash-synonym & shared head-token unification ("Deformation" + "Deformation / warp",
        #     "Missing material" -> "Missing part.") while >4-word DA clauses remain exact None!
        syn_rows = []
        for idx in range(50):
            if idx < 8:
                opts = {"A": "Deformation", "B": "Burn mark", "C": "Pinhole", "D": "Peeling"}
            else:
                opts = {"A": "Missing material", "B": "Deformation / warp", "C": "Discoloration / tint shift", "D": "Pinhole"}
            syn_rows.append({
                "id": f"s_{idx}",
                "defective": True,
                "mcqs": [
                    {"task": "Defect Classification", "options": opts, "answer": "A"},
                    {
                        "task": "Defect Analysis",
                        "options": {
                            "A": f"Reduced structural adhesion and potential leakage case {idx}",
                            "B": f"Enhanced mechanical flexibility under cyclic loading case {idx}",
                            "C": f"Improved ultraviolet resistance on exterior coating case {idx}",
                            "D": f"Increased electrical conductivity across terminal pads case {idx}",
                        },
                        "answer": "A",
                    },
                ],
            })
        syn_stats = build_corpus_option_stats(syn_rows)
        # >4-word DA options with repeating words ("Reduced", "Enhanced") MUST NOT leak into token table -> exact None!
        self.assertIsNone(compute_mcq_prior_offsets(syn_rows[0]["mcqs"][1], syn_stats, letter_ids, alpha=8.0, tau=1.0))
        # 1-word "Deformation" (8/8 as 1-word, 0/42 inside "Deformation / warp" -> net 8/50 < 25%) is protected from false +0.8 penalty!
        def_off = compute_mcq_prior_offsets(syn_rows[0]["mcqs"][0], syn_stats, letter_ids, alpha=8.0, tau=1.0)
        self.assertLess(def_off[10], 0.35)
        # "Missing part" (unseen phrase, shares "missing" token with 42x gold "Missing material") inherits positive training offset!
        probe_missing = {
            "options": {"A": "Surface damage", "B": "Missing part", "C": "Discoloration", "D": "Deformation"},
            "answer": "A",
        }
        miss_off = compute_mcq_prior_offsets(probe_missing, syn_stats, letter_ids, alpha=8.0, tau=1.0)
        self.assertGreater(miss_off[11], 0.25)
        self.assertLess(miss_off[12], -0.40)

        # 2. Null-Equilibrium Flow Matching on normal record WITHOUT teacher_inputs (0 teacher forward passes)
        torch.manual_seed(91)
        base = _MaskAwareMockQwen3VL(vocab_size=64, hidden_size=32, num_layers=6).eval()
        for p in base.parameters():
            p.requires_grad_(False)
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
            robust_snr_l0=True,
            max_transport_ratio=1.15,
            placeholder_token_id=5,
        )
        with torch.no_grad():
            for p in mod.parameters():
                p.normal_(mean=0.0, std=0.08)  # Non-zero velocity field -> must incur positive Null-Eq FM loss!
        wrapper = FlowRegWrapper(base, mod)
        trainable = [p for p in mod.parameters() if p.requires_grad]

        seq_norm = torch.tensor([[1, 11, 10, 10, 10, 10, 12, 3, 11, 10, 10, 10, 10, 12, 45, 46]])
        norm_rec = {
            "record": {"id": "norm_0", "defective": False, "defect_type": None},
            "qa_items": [{
                "mcq_idx": 0,
                "record": {"id": "norm_0", "defective": False, "defect_type": None},
                "mcq": ad_mcq,
                "task": "Anomaly Detection",
                "is_obj_task": False,
                "is_defective": False,
                "is_logical": False,
                "is_think": False,
                "gold_id": 11,
                "target_1d": None,
                "ans_idx": -1,
                "inputs": {"input_ids": seq_norm, "attention_mask": torch.ones_like(seq_norm)},
                "prior_inputs": None,
            }],
            "need_teacher": True,
            "teacher_inputs": None,  # Proves zero teacher forward pass is needed for normal images!
            "preserve_prompt": None,
        }
        args_null = SimpleNamespace(
            mode="flow",
            grad_accum=1,
            max_micro_tokens=4096,
            stratified_fm=True,
            null_eq_flow=True,
            null_normal_flow=False,
            uniform_loss=True,
            logit_adjust_tau=1.0,
            logit_adjust_alpha=8.0,
            _option_stats=stats,
            balance_ad_prior=False,
            universal_kl=False,
            focal_gamma=0.0,
            lambda_align=1.0,
            lambda_prior_kl=0.0,
            lambda_kl=0.0,
            lambda_ev=0.35,
            lambda_gate=0.0,
            lambda_null=0.0,
            lambda_ortho=0.0,
            lambda_disp=0.0,
            preserve_prob=0.0,
        )
        st_null = backward_micro_batch(
            wrapper=wrapper,
            processor=None,
            prepared_records=[norm_rec],
            trainable_params=trainable,
            letter_ids=letter_ids,
            space_letter_ids=letter_ids,
            pad_token_id=0,
            args=args_null,
            dispersion_bank=None,
            rng=random.Random(7),
            device="cpu",
        )
        self.assertGreater(st_null["align_loss_sum"], 0.0)
        self.assertGreater(float(mod.velocity_net.out_proj.weight.grad.abs().sum().item()), 0.0)

    def test_symmetric_bisnr_and_mass_conservation_l0_detect_missing_and_duplicated_parts(self):
        torch.manual_seed(314)
        bsz, n_ref, n_qry, dim = 2, 16, 16, 32
        # Orthonormal-like distinct part features in Reference; patch 5 is a key structural component
        ref_feats = F.normalize(torch.randn(n_ref, dim), dim=-1) * 2.5
        # Query has mild 3D multi-view jitter everywhere, MISSING component 5 (replaced by background patch 0),
        # and DUPLICATED component 2 across patches {2, 7, 11}!
        qry_feats = ref_feats + 0.06 * torch.randn(n_qry, dim)
        qry_feats[5] = ref_feats[0] + 0.03 * torch.randn(dim)   # component 5 missing in Query!
        qry_feats[7] = ref_feats[2] + 0.02 * torch.randn(dim)   # component 2 duplicated!
        qry_feats[11] = ref_feats[2] + 0.02 * torch.randn(dim)  # component 2 triplicated!

        h_vis = torch.zeros((bsz, n_ref + n_qry, dim), dtype=torch.float32)
        h_vis[0, :n_ref] = ref_feats
        h_vis[0, n_ref:] = qry_feats
        h_vis[1, n_ref:] = ref_feats  # Single-image sample (no ref)

        roles = torch.zeros((bsz, n_ref + n_qry), dtype=torch.long)
        roles[0, :n_ref] = 1
        roles[0, n_ref:] = 2
        roles[1, n_ref:] = 2
        mask = roles > 0

        block = CrossImageComparisonBlock(
            hidden_size=dim,
            out_dim=24,
            cmp_dim=32,
            num_heads=4,
            bidirectional=True,
            robust_snr=True,
            mass_conservation=True,
        )
        out0, sal0 = block.forward_with_saliency(h_vis, vis_roles=roles, vis_mask=mask)
        # Exact Step-0 zero-init identity across all 4 output heads (Query, Ref, Mass_R, Mass_Q)
        self.assertEqual(float(out0.abs().max().item()), 0.0)
        self.assertEqual(float(sal0[1].abs().max().item()), 0.0)

        # Missing component 5 in Query -> Reference patch 5 has no matching part in Query -> high Ref->Query SNR spike!
        r_sal = sal0[0, :n_ref]
        missing_spike = float(r_sal[5].item())
        intact_mask = torch.ones(n_ref, dtype=torch.bool)
        intact_mask[torch.tensor([5, 7, 11])] = False
        ref_bg_med = float(r_sal[intact_mask].median().item())
        self.assertGreater(missing_spike / max(1e-6, ref_bg_med), 2.5)

        # Isolate pure Mass-Conservation signal (leave appearance out_proj & out_proj_ref at exact zero!)
        with torch.no_grad():
            block.mass_proj_r[2].weight.normal_(0.0, 0.15)
            block.mass_proj_q[2].weight.normal_(0.0, 0.15)
        out_mass = block(h_vis, vis_roles=roles, vis_mask=mask)
        self.assertEqual(float(out_mass[1].abs().max().item()), 0.0)
        # Triplicated component 2 vs missing component 5 receive distinct non-zero mass-excess/deficit vectors
        self.assertGreater(float((out_mass[0, 2] - out_mass[0, 5]).norm().item()), 1e-3)

        # Enable reverse appearance head too and verify full gradient flow
        with torch.no_grad():
            block.out_proj.weight.normal_(0.0, 0.1)
            block.out_proj_ref.weight.normal_(0.0, 0.1)
        out_full = block(h_vis, vis_roles=roles, vis_mask=mask)
        out_full.pow(2).sum().backward()
        self.assertGreater(float(block.out_proj_ref.weight.grad.abs().sum().item()), 0.0)
        self.assertGreater(float(block.mass_proj_r[0].weight.grad.abs().sum().item()), 0.0)
        self.assertGreater(float(block.mass_proj_q[0].weight.grad.abs().sum().item()), 0.0)

        # Verify FlowRegModule round-trip save/load + legacy config backward compatibility + CLI tag
        mod = FlowRegModule(
            hidden_size=32,
            num_registers=6,
            layer_idx=2,
            mode="flow",
            flow_dim=32,
            num_blocks=2,
            num_heads=4,
            ode_steps=2,
            use_l0_comparison=True,
            bidirectional_l0=True,
            robust_snr_l0=True,
            mass_l0=True,
            max_transport_ratio=1.15,
            placeholder_token_id=5,
        )
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            mod.save_pretrained(tmp_p)
            loaded = FlowRegModule.from_pretrained(tmp_p)
            self.assertTrue(loaded.config["bidirectional_l0"])
            self.assertTrue(loaded.config["robust_snr_l0"])
            self.assertTrue(loaded.config["mass_l0"])
            self.assertIsNotNone(loaded.velocity_net.l0_compare.mass_proj_r)

            # Simulate legacy Stage-1 checkpoint config lacking "mass_l0" key
            import json
            legacy_dir = tmp_p / "legacy"
            mod_leg = FlowRegModule(
                hidden_size=32, num_registers=6, layer_idx=2, mode="flow", flow_dim=32,
                num_blocks=2, num_heads=4, ode_steps=2, use_l0_comparison=True, robust_snr_l0=True,
            )
            mod_leg.save_pretrained(legacy_dir)
            cfg_file = legacy_dir / "flowreg_config.json"
            raw_cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
            raw_cfg.pop("mass_l0", None)
            cfg_file.write_text(json.dumps(raw_cfg), encoding="utf-8")
            loaded_leg = FlowRegModule.from_pretrained(legacy_dir)
            self.assertFalse(loaded_leg.config["mass_l0"])
            self.assertIsNone(loaded_leg.velocity_net.l0_compare.mass_proj_r)

        old_argv = sys.argv
        try:
            sys.argv = ["flowreg_train.py", "flow", "--bidirectional-l0", "--mass-l0"]
            parsed_bi = options()
        finally:
            sys.argv = old_argv
        self.assertTrue(parsed_bi.bidirectional_l0)
        self.assertTrue(parsed_bi.mass_l0)
        self.assertIn("-BiSNRMassL0-", str(parsed_bi.out))


if __name__ == "__main__":
    unittest.main()
