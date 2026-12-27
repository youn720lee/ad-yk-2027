"""CPU unit tests for Robust-SNR L0, Radial Trust-Ball Register Flow, and Dual Trust-Region Objective."""
import copy
import json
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
    RegisterDispersionBank,
    apply_latent_patch_perturbation,
    apply_trust_ball_bound,
    build_2d_fourier_features,
    build_dual_focus_visual_mask,
    build_teacher_inputs,
    compute_effective_rank,
)
from flowreg_train import (
    _teacher_cache_key,
    backward_micro_batch,
    build_corpus_option_stats,
    build_epoch_records,
    build_stage1_normal_ref_index,
    build_thinking_rationale,
    compute_mcq_prior_offsets,
    compute_universal_focal_ce,
    maybe_swap_stage1_normal_ref,
    normalize_option_concept,
    options,
    plan_seam_free_latent_episode,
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
        # AND duplicated component 2 (matching texture, 3x mass excess) ALSO spikes in Unit-Z saliency (zero 30x drowning)!
        r_sal = sal0[0, :n_ref]
        missing_spike = float(r_sal[5].item())
        dup_mass_spike = float(r_sal[2].item())
        intact_mask = torch.ones(n_ref, dtype=torch.bool)
        intact_mask[torch.tensor([2, 5, 7, 11])] = False
        ref_bg_med = float(r_sal[intact_mask].median().item())
        self.assertGreater(missing_spike / max(1e-6, ref_bg_med), 2.5)
        self.assertGreater(dup_mass_spike / max(1e-6, ref_bg_med), 2.0)

        # Isolate pure Mass-Conservation signal (leave appearance out_proj & out_proj_ref at exact zero!)
        with torch.no_grad():
            block.mass_proj_r[2].weight.normal_(0.0, 0.15)
            block.mass_proj_q[2].weight.normal_(0.0, 0.15)
        out_mass = block(h_vis, vis_roles=roles, vis_mask=mask)
        self.assertEqual(float(out_mass[1].abs().max().item()), 0.0)
        # Triplicated component 2 vs missing component 5 receive distinct non-zero mass-excess/deficit vectors
        self.assertGreater(float((out_mass[0, 2] - out_mass[0, 5]).norm().item()), 1e-3)

        # Large-area (>40% patch fraction) logical fill/compartment anomaly check:
        # Global mass conservation must NOT collapse under MAD 50% breakdown when 5/12 (41.7%) patches vanish!
        h_vis_large = h_vis.clone().detach()
        for miss_idx in (1, 3, 5, 7, 9):
            h_vis_large[0, n_ref + miss_idx] = h_vis_large[0, 0]
        out_mass_large = block(h_vis_large, vis_roles=roles, vis_mask=mask)
        self.assertGreater(float((out_mass_large[0, 0] - out_mass_large[0, 5]).norm().item()), 1e-3)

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

    def test_pos2d_fourier_and_mass_saliency_dual_focus_and_checkpoint_compat(self):
        torch.manual_seed(91)
        coords = torch.tensor([[-0.75, -0.75], [0.75, 0.75]], dtype=torch.float32)
        ff = build_2d_fourier_features(coords, num_bands=8)
        self.assertEqual(tuple(ff.shape), (2, 34))
        self.assertTrue(torch.isfinite(ff).all())
        self.assertGreater(float((ff[0] - ff[1]).norm().item()), 1.0)

        # Identical anomaly vector placed at Top-Left (patch 0) vs Bottom-Right (patch 15) on a 4x4 grid
        dim = 32
        bg_vec = torch.randn(1, dim)
        anom_vec = torch.randn(1, dim) * 2.0
        h_vis_tl = bg_vec.repeat(32, 1)
        h_vis_br = bg_vec.repeat(32, 1)
        h_vis_tl[16 + 0] = anom_vec[0]
        h_vis_br[16 + 15] = anom_vec[0]
        h_vis = torch.stack([h_vis_tl, h_vis_br], dim=0)  # [2, 32, D]
        roles = torch.tensor([[1] * 16 + [2] * 16, [1] * 16 + [2] * 16], dtype=torch.long)
        mask = torch.ones((2, 32), dtype=torch.bool)
        span_grids = [{"ref": (4, 4), "qry": (4, 4)}, {"ref": (4, 4), "qry": (4, 4)}]

        mod = FlowRegModule(
            hidden_size=dim,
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
            pos2d=True,
            saliency_topk=4,
            max_transport_ratio=1.15,
            placeholder_token_id=5,
        )
        x0 = torch.randn(2, 6, dim) * 0.25
        x0[1] = x0[0].clone()

        # Exact Step-0 zero-init identity is preserved even with pos2d=True & saliency_topk=4
        t_zero = torch.zeros(2, dtype=torch.float32)
        v0 = mod.velocity_net(
            x0, t_zero, h_vis, vis_roles=roles, vis_mask=mask, h_vis_l0=h_vis, span_grids=span_grids
        )
        self.assertEqual(float(v0.abs().max().item()), 0.0)

        # Activate velocity output projection -> Top-Left vs Bottom-Right produce distinct spatial register flows!
        with torch.no_grad():
            mod.velocity_net.out_proj.weight.normal_(0.0, 0.12)
            mod.velocity_net.out_ada[1].weight.normal_(0.0, 0.05)
        vis_enc, vis_sal = mod.velocity_net.encode_visual_with_saliency(
            h_vis, vis_roles=roles, h_vis_l0=h_vis, vis_mask=mask, span_grids=span_grids
        )
        # Dual-focus mask selects exact top-4 salient patches for focus registers (k >= 3) while keeping all 32 for global registers
        df_mask = build_dual_focus_visual_mask(mask, vis_sal, num_registers=6, topk=4)
        self.assertEqual(int(df_mask[0, 0].sum().item()), 32)
        self.assertEqual(int(df_mask[0, 4].sum().item()), 4)
        self.assertTrue(bool(df_mask[0, 4, 16 + 0].item()))
        self.assertTrue(bool(df_mask[1, 4, 16 + 15].item()))

        pred, _ = mod.velocity_net.integrate_encoded(
            x0, vis_enc, vis_roles=roles, vis_mask=mask, vis_saliency=vis_sal, steps=2, solver="euler", return_gate=True
        )
        self.assertGreater(float((pred[0] - pred[1]).norm().item()), 1e-3)

        # Save/load round-trip + legacy checkpoint compatibility without "pos2d"
        import json
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            mod.save_pretrained(tmp_p / "pos2d_ckpt")
            loaded = FlowRegModule.from_pretrained(tmp_p / "pos2d_ckpt")
            self.assertTrue(loaded.config["pos2d"])
            self.assertEqual(loaded.config["saliency_topk"], 4)
            self.assertIsNotNone(loaded.velocity_net.vis_pos_proj)

            cfg_p = tmp_p / "pos2d_ckpt" / "flowreg_config.json"
            legacy_dir = tmp_p / "legacy_nopos"
            mod_no = FlowRegModule(hidden_size=dim, num_registers=6, layer_idx=2, mode="flow", flow_dim=32, num_blocks=2, num_heads=4)
            mod_no.save_pretrained(legacy_dir)
            raw_c = json.loads((legacy_dir / "flowreg_config.json").read_text(encoding="utf-8"))
            raw_c.pop("pos2d", None)
            (legacy_dir / "flowreg_config.json").write_text(json.dumps(raw_c), encoding="utf-8")
            loaded_no = FlowRegModule.from_pretrained(legacy_dir)
            self.assertFalse(loaded_no.config["pos2d"])
            self.assertIsNone(loaded_no.velocity_net.vis_pos_proj)

    def test_register_aligned_teacher_grounded_think_and_seam_free_latent_episode_backward(self):
        torch.manual_seed(137)
        rng = random.Random(137)

        # 1. Grounded <think> rationale formatting across Defective, Normal, and Object tasks
        rec_def = {
            "id": "def_1",
            "category": "pcb_connector",
            "defective": True,
            "bbox_norm": [120, 240, 380, 520],
            "location": "top left",
            "rich_evidence": "A bent metallic contact pin protrudes sideways relative to the normal reference. Secondary text ignored.",
        }
        mcq_dc = {
            "task": "Defect Classification",
            "options": {"A": "Scratch", "B": "Deformation", "C": "Stain", "D": "Crack"},
            "answer": "B",
        }
        rat_def = build_thinking_rationale(rec_def, "Defect Classification", mcq=mcq_dc, grounded=True)
        self.assertTrue(rat_def.startswith("Box: [120, 240, 380, 520] (top left). Cue:"))
        self.assertNotIn("Verdict:", rat_def)
        self.assertNotIn("(B)", rat_def)
        self.assertNotIn("Deformation", rat_def)
        self.assertLess(len(rat_def.split()), 38)

        rec_norm = {"id": "norm_1", "category": "pcb_connector", "defective": False, "bbox_norm": None}
        mcq_ad_n = {"task": "Anomaly Detection", "options": {"A": "No.", "B": "Yes."}, "answer": "A"}
        rat_norm = build_thinking_rationale(rec_norm, "Anomaly Detection", mcq=mcq_ad_n, grounded=True)
        self.assertTrue(rat_norm.startswith("Box: none. Cue:"))
        self.assertNotIn("Verdict:", rat_norm)
        self.assertNotIn("(A)", rat_norm)

        mcq_oa = {"task": "Object Analysis", "options": {"A": "4 pins", "B": "8 pins"}, "answer": "B"}
        rat_oa = build_thinking_rationale(rec_def, "Object Analysis", mcq=mcq_oa, grounded=True)
        self.assertTrue(rat_oa.startswith("Box: global. Cue:"))
        self.assertNotIn("Verdict:", rat_oa)
        self.assertNotIn("8 pins", rat_oa)

        # 2. Seam-free latent compositional episodes + post-ViT Layer-0 token grid perturbation + register-aligned Teacher
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            im_arr = Image.new("RGB", (96, 96), color=(28, 30, 32))
            for y in range(28, 64):
                for x in range(30, 66):
                    im_arr.putpixel((x, y), (220, 195, 140))
            ref_path = tmp_p / "ref_norm.png"
            qry_path = tmp_p / "qry_norm.png"
            im_arr.save(ref_path)
            im_arr.save(qry_path)

            base_norm_rec = {
                "id": "realiad_norm_01",
                "source": "Real-IAD",
                "category": "switch",
                "image": str(qry_path),
                "ref": str(ref_path),
                "defective": False,
                "bbox_norm": None,
                "mcqs": [
                    {"task": "Anomaly Detection", "question": "Defect?", "options": {"A": "No.", "B": "Yes."}, "answer": "A"},
                    {"task": "Object Classification", "question": "What object?", "options": {"A": "Switch", "B": "Bottle"}, "answer": "A"},
                ],
            }

            seen_ops = set()
            episodes = []
            for s_i in range(24):
                ep = plan_seam_free_latent_episode(base_norm_rec, random.Random(500 + s_i), episode_tag=f"t{s_i}")
                seen_ops.add(ep["_latent_op"]["op"])
                episodes.append(ep)
                self.assertTrue(ep["defective"])
                self.assertTrue(ep["is_latent_logical"])
                self.assertEqual(ep["anomaly_regime"], "logical")
                self.assertEqual(len(ep["bbox_norm"]), 4)
                tasks_ep = [m["task"] for m in ep["mcqs"]]
                self.assertIn("Anomaly Detection", tasks_ep)
                self.assertIn("Defect Localization", tasks_ep)
                self.assertIn("Defect Classification", tasks_ep)
                self.assertIn("Defect Description", tasks_ep)
                self.assertIn("Object Classification", tasks_ep)
            self.assertEqual(seen_ops, {"omission", "duplication", "misplacement"})

            # Verify apply_latent_patch_perturbation leaves Ref & Text tokens untouched while modifying Query 2D grid
            h0_orig = torch.randn(1, 22, 16)
            v_roles = torch.tensor([[0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 2, 2, 2, 2, 2, 2, 2, 2, 2, 0, 0]], dtype=torch.long)
            for op_name in ("omission", "duplication", "misplacement"):
                spec = {"op": op_name, "dst_box": [0, 0, 340, 340], "src_box": [660, 660, 1000, 1000]}
                h0_pert = apply_latent_patch_perturbation(
                    h0_orig, v_roles, span_grids=[{"ref": (3, 3), "qry": (3, 3)}], latent_ops=[spec]
                )
                self.assertTrue(torch.equal(h0_pert[:, :11], h0_orig[:, :11]))
                self.assertTrue(torch.equal(h0_pert[:, 20:], h0_orig[:, 20:]))
                self.assertFalse(torch.allclose(h0_pert[:, 11:20], h0_orig[:, 11:20]))

            # Mock processor to verify teacher_mode="register_aligned" exact K-register placement + _latent_op propagation
            class _MockTeacherProc:
                class _Tok:
                    def convert_tokens_to_ids(self, tok):
                        return {"<|vision_start|>": 11, "<|vision_end|>": 12, "<|image_pad|>": 10}.get(tok, 4)
                    def encode(self, txt, add_special_tokens=False):
                        return [14, 15, 16]
                tokenizer = _Tok()

                def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=False):
                    parts = []
                    for c in msgs[0]["content"]:
                        parts.append("<IMG>" if c["type"] == "image" else c["text"])
                    return " ".join(parts)

                def __call__(self, text, images, return_tensors="pt"):
                    ids = [1]
                    grids = []
                    for _ in images:
                        ids.extend([11] + [10] * 9 + [12])
                        grids.append([1, 6, 6])  # 6x6 / 2x2 merge -> 3x3 = 9 tokens
                    ids.extend([25, 26])  # trailing chat tokens after <|vision_end|> that register_aligned must slice off!
                    t_ids = torch.tensor([ids], dtype=torch.long)
                    return {
                        "input_ids": t_ids,
                        "attention_mask": torch.ones_like(t_ids),
                        "image_grid_thw": torch.tensor(grids, dtype=torch.long),
                    }

            mock_proc = _MockTeacherProc()
            ep0 = episodes[0]
            t_inp = build_teacher_inputs(
                mock_proc, ep0, num_registers=6, pad_token_id=5, teacher_mode="register_aligned", device="cpu"
            )
            self.assertEqual(t_inp["_evidence_span_len"], 6)
            self.assertEqual(t_inp["_latent_op"], ep0["_latent_op"])
            # Trailing [25, 26] were sliced off; sequence ends with <|vision_end|>=12 followed by exact 6 register tokens (5)!
            self.assertEqual(int(t_inp["input_ids"][0, -7].item()), 12)
            self.assertEqual(t_inp["input_ids"][0, -6:].tolist(), [5] * 6)

            class _ViTAwareMockQwen3VL(_MaskAwareMockQwen3VL):
                """Simulates Qwen3-VL ViT patch scatter onto `<|image_pad|>` slots right before Layer 0."""
                def forward(self, input_ids, attention_mask=None, **kwargs):
                    hidden = self.embed_tokens(input_ids).clone()
                    vis_pos = (input_ids == self.config.image_token_id)
                    if vis_pos.any():
                        g = torch.Generator(device=hidden.device).manual_seed(777)
                        n_vis = int(vis_pos.sum().item())
                        hidden[vis_pos] = torch.randn((n_vis, hidden.shape[-1]), generator=g, device=hidden.device)
                    for layer in self.decoder_layers:
                        hidden = layer(hidden, attention_mask=attention_mask)
                    return SimpleNamespace(logits=self.lm_head(hidden))

            base = _ViTAwareMockQwen3VL(vocab_size=48, hidden_size=24, num_layers=5)
            mod = FlowRegModule(
                hidden_size=24,
                num_registers=6,
                layer_idx=2,
                mode="flow",
                flow_dim=24,
                num_blocks=2,
                num_heads=4,
                ode_steps=2,
                use_l0_comparison=True,
                bidirectional_l0=True,
                robust_snr_l0=True,
                mass_l0=True,
                pos2d=True,
                saliency_topk=4,
                max_transport_ratio=1.15,
                placeholder_token_id=5,
            )
            wrapper = FlowRegWrapper(base, mod)
            x1_pert = wrapper.extract_teacher_target(t_inp)
            self.assertEqual(tuple(x1_pert.shape), (1, 6, 24))
            t_inp_unpert = {k: v for k, v in t_inp.items() if k != "_latent_op"}
            x1_unpert = wrapper.extract_teacher_target(t_inp_unpert)
            self.assertFalse(torch.allclose(x1_pert, x1_unpert))

            # 3. End-to-end backward_micro_batch with mixed latent-logical + normal + physical & universal_kl=True
            for p in base.parameters():
                p.requires_grad_(False)
            with torch.no_grad():
                mod.velocity_net.out_proj.weight.normal_(0.0, 0.05)
            trainable = [p for p in mod.parameters() if p.requires_grad]

            seq_pair = torch.tensor([[1, 11] + [10] * 9 + [12, 3, 11] + [10] * 9 + [12, 30, 31]])
            seq_think = torch.tensor([[1, 11] + [10] * 9 + [12, 3, 11] + [10] * 9 + [12, 30, 31, 32, 33, 21, 2]])
            grid_pair = torch.tensor([[1, 6, 6], [1, 6, 6]], dtype=torch.long)

            prep_records = [
                {
                    "record": ep0,
                    "need_teacher": True,
                    "teacher_inputs": t_inp,
                    "qa_items": [
                        {
                            "inputs": {
                                "input_ids": seq_pair.clone(),
                                "attention_mask": torch.ones_like(seq_pair),
                                "image_grid_thw": grid_pair.clone(),
                                "_latent_op": ep0["_latent_op"],
                            },
                            "mcq": {"task": "Defect Classification", "options": {"A": "Scratch", "B": "Logical anomaly"}, "answer": "B"},
                            "task": "Defect Classification",
                            "is_defective": True,
                            "is_latent_logical": True,
                            "is_obj_task": False,
                            "is_think": True,
                            "target_1d": torch.tensor([32, 33, 21, 2], dtype=torch.long),
                            "ans_idx": 2,
                            "gold_id": 21,
                            "ans_token_id": 21,
                        },
                        {
                            "inputs": {
                                "input_ids": seq_pair.clone(),
                                "attention_mask": torch.ones_like(seq_pair),
                                "image_grid_thw": grid_pair.clone(),
                                "_latent_op": ep0["_latent_op"],
                            },
                            "mcq": {"task": "Object Classification", "options": {"A": "Switch", "B": "Bottle"}, "answer": "A"},
                            "task": "Object Classification",
                            "is_defective": True,
                            "is_latent_logical": True,
                            "is_obj_task": True,
                            "is_think": False,
                            "target_1d": None,
                            "ans_idx": -1,
                            "gold_id": 20,
                            "ans_token_id": 20,
                        },
                    ],
                },
                {
                    "record": base_norm_rec,
                    "need_teacher": True,
                    "teacher_inputs": None,
                    "qa_items": [
                        {
                            "inputs": {
                                "input_ids": seq_think[:, :-4].clone(),
                                "attention_mask": torch.ones_like(seq_think[:, :-4]),
                                "image_grid_thw": grid_pair.clone(),
                            },
                            "mcq": {"task": "Anomaly Detection", "options": {"A": "No.", "B": "Yes."}, "answer": "A"},
                            "task": "Anomaly Detection",
                            "is_defective": False,
                            "is_latent_logical": False,
                            "is_obj_task": False,
                            "is_think": False,
                            "target_1d": None,
                            "ans_idx": -1,
                            "gold_id": 20,
                            "ans_token_id": 20,
                        }
                    ],
                },
            ]
            args_mb = SimpleNamespace(
                mode="flow",
                grad_accum=2,
                max_micro_tokens=4096,
                null_eq_flow=True,
                null_normal_flow=False,
                stratified_fm=True,
                lambda_kl=0.22,
                lambda_prior_kl=0.0,
                lambda_align=1.0,
                lambda_ev=0.35,
                lambda_gate=0.0,
                lambda_null=0.0,
                lambda_ortho=0.0,
                lambda_disp=0.0,
                universal_kl=True,
                uniform_loss=True,
                balance_ad_prior=False,
                focal_gamma=0.0,
                logit_adjust_tau=0.0,
                logit_adjust_alpha=8.0,
            )
            letter_ids = {"A": 20, "B": 21, "C": 22, "D": 23}
            t_cache = {}
            stats_mb = backward_micro_batch(
                wrapper=wrapper,
                processor=mock_proc,
                prepared_records=prep_records,
                trainable_params=trainable,
                letter_ids=letter_ids,
                space_letter_ids=letter_ids,
                pad_token_id=0,
                args=args_mb,
                dispersion_bank=RegisterDispersionBank(),
                rng=rng,
                device=torch.device("cpu"),
                teacher_cache=t_cache,
            )
            self.assertGreater(stats_mb["qa_loss_sum"], 0.0)
            self.assertGreaterEqual(stats_mb["kl_loss_sum"], 0.0)
            self.assertEqual(stats_mb["total"]["Defect Classification"], 1)
            self.assertEqual(stats_mb["total"]["Object Classification"], 1)
            self.assertEqual(stats_mb["total"]["Anomaly Detection"], 1)
            self.assertIn(ep0["id"], t_cache)
            self.assertGreater(float(mod.velocity_net.vis_pos_proj.weight.grad.abs().sum().item()), 0.0)

        # 4. Verify --grounded-flow CLI preset + explicit CLI override safety + Counterfactual Twin prior neutrality
        old_argv = sys.argv
        try:
            sys.argv = ["flowreg_train.py", "flow", "--grounded-flow"]
            parsed_gf = options()
            sys.argv = [
                "flowreg_train.py", "flow", "--grounded-flow",
                "--saliency-topk", "32", "--think-prob", "0.25",
                "--query-readout", "--teacher-mode", "visual_semantic",
                "--intra-cat-ref-prob", "0.0",
            ]
            parsed_ovr = options()
        finally:
            sys.argv = old_argv
        self.assertTrue(parsed_gf.pos2d)
        self.assertTrue(parsed_gf.bidirectional_l0)
        self.assertTrue(parsed_gf.mass_l0)
        self.assertTrue(parsed_gf.grounded_think)
        self.assertEqual(parsed_gf.saliency_topk, 0)
        self.assertEqual(parsed_gf.teacher_mode, "register_aligned")
        self.assertFalse(parsed_gf.query_readout)
        self.assertAlmostEqual(parsed_gf.intra_cat_ref_prob, 0.75)
        self.assertTrue(parsed_gf.multi_scale_teacher)
        self.assertAlmostEqual(parsed_gf.latent_logical_prob, 0.20)
        self.assertAlmostEqual(parsed_gf.think_prob, 0.35)
        self.assertEqual(parsed_gf.val_think_images, 72)
        self.assertEqual(parsed_gf.max_pixels, 1003520)
        self.assertIn("-BiSNRMassL0-Pos2D-GThink-", str(parsed_gf.out))
        self.assertNotIn("-QRead-", str(parsed_gf.out))
        self.assertEqual(parsed_ovr.saliency_topk, 32)
        self.assertAlmostEqual(parsed_ovr.think_prob, 0.25)
        self.assertTrue(parsed_ovr.query_readout)
        self.assertEqual(parsed_ovr.teacher_mode, "visual_semantic")
        self.assertAlmostEqual(parsed_ovr.intra_cat_ref_prob, 0.0)

        # 5. Verify build_epoch_records preserves 100% of intact Normals, 0% hypernym contradiction,
        #    0% real-photo synthetic DC injection, and exact AD prior calibration without synthetic distractor LOO pollution
        with tempfile.TemporaryDirectory() as tmp2:
            im2 = Path(tmp2) / "norm.png"
            Image.new("RGB", (48, 48), (60, 70, 80)).save(im2)
            base_rows = []
            for idx_n in range(80):
                base_rows.append({
                    "id": f"n_{idx_n}",
                    "image": str(im2),
                    "ref": str(im2),
                    "defective": False,
                    "mcqs": [{"task": "Anomaly Detection", "question": "Defect?", "options": {"A": "No.", "B": "Yes."}, "answer": "A"}],
                })
            for idx_d in range(100):
                base_rows.append({
                    "id": f"d_{idx_d}",
                    "image": str(im2),
                    "ref": str(im2),
                    "defective": True,
                    "defect_type": "scratch",
                    "mcqs": [
                        {"task": "Anomaly Detection", "question": "Defect?", "options": {"A": "Yes.", "B": "No."}, "answer": "A"},
                        {
                            "task": "Defect Classification",
                            "question": "What defect?",
                            "options": {"A": "Scratch", "B": "Dent", "C": "Crack", "D": "Stain"},
                            "answer": "A",
                        },
                    ],
                })
            orig_dc_opts_snapshot = [dict(r["mcqs"][1]["options"]) for r in base_rows[80:]]
            ep_recs = build_epoch_records(base_rows, latent_logical_prob=0.50, seed=17, epoch=0)
            ep_recs_repeat = build_epoch_records(base_rows, latent_logical_prob=0.50, seed=17, epoch=0)
            self.assertEqual([r["id"] for r in ep_recs], [r["id"] for r in ep_recs_repeat])
            # Confirm 0% in-place mutation of `base_rows` AND 0% synthetic DC injection onto real physical photos!
            self.assertEqual([dict(r["mcqs"][1]["options"]) for r in base_rows[80:]], orig_dc_opts_snapshot)
            for rec_ep in ep_recs:
                if rec_ep["defective"] and not rec_ep.get("is_latent_logical"):
                    self.assertEqual(len(rec_ep["mcqs"]), 2)
                    dc_vals = {normalize_option_concept(v) for v in rec_ep["mcqs"][1]["options"].values()}
                    self.assertNotIn("logical anomaly", dc_vals)
                    self.assertNotIn("physical defect", dc_vals)
            # All 80 intact Normal records remain untouched (`defective == False`)!
            n_intact_norm = sum(not r["defective"] for r in ep_recs)
            n_twins = sum(bool(r.get("is_latent_logical")) for r in ep_recs)
            self.assertEqual(n_intact_norm, 80)
            self.assertGreater(n_twins, 15)
            self.assertEqual(len(ep_recs), 180 + n_twins)

            # Verify 0% semantic hypernym contradiction across 200 latent logical episodes:
            # 'Logical anomaly' NEVER appears as a wrong distractor on ANY logical anomaly episode!
            many_twins = [plan_seam_free_latent_episode(base_rows[0], random.Random(900 + k), f"m{k}") for k in range(200)]
            for tw in many_twins:
                dc_m = next(m for m in tw["mcqs"] if m["task"] == "Defect Classification")
                ans_k = str(dc_m["answer"]).strip().upper()
                wrong_concepts = [
                    normalize_option_concept(v) for k_opt, v in dc_m["options"].items() if str(k_opt).strip().upper() != ans_k
                ]
                self.assertNotIn("logical anomaly", wrong_concepts)
            # Verify synthetic twin DC/DL/DD distractors NEVER pollute LOO `_option_stats`, while twin AD IS counted!
            twin_stats = build_corpus_option_stats(many_twins)
            self.assertEqual(twin_stats["appear"]["logical anomaly"], 0)
            self.assertEqual(twin_stats["appear"]["physical defect"], 0)
            self.assertEqual(twin_stats["gold"]["yes"], 200)

            ep_stats = build_corpus_option_stats(ep_recs)
            self.assertEqual(ep_stats["gold"]["no"], 80)
            self.assertEqual(ep_stats["gold"]["yes"], 100 + n_twins)
            self.assertEqual(ep_stats["appear"]["logical anomaly"], 0)
            self.assertEqual(ep_stats["appear"]["physical defect"], 0)
            self.assertEqual(ep_stats["appear"]["crack"], 100)  # Strictly from the 100 real physical records!

            # 6. Verify Stage-1 Student cross-view reference re-pairing + Stationary Canonical Teacher (`_canonical_ref`)
            n_v1 = Path(tmp2) / "pcb_v1.png"
            n_v2 = Path(tmp2) / "pcb_v2.png"
            n_v3 = Path(tmp2) / "pcb_v3.png"
            d_v1 = Path(tmp2) / "pcb_def.png"
            other_n = Path(tmp2) / "bottle_v1.png"
            for idx_c, p_img in enumerate((n_v1, n_v2, n_v3, d_v1, other_n)):
                Image.new("RGB", (32, 32), (40 + 20 * idx_c, 90, 100)).save(p_img)
            multi_view_rows = [
                {"id": "mv_n1", "source": "Real-IAD", "category": "pcb", "view": "C1", "image": str(n_v1), "ref": str(n_v2), "defective": False, "mcqs": base_rows[0]["mcqs"]},
                {"id": "mv_n2", "source": "Real-IAD", "category": "pcb", "view": "C2", "image": str(n_v2), "ref": str(n_v1), "defective": False, "mcqs": base_rows[0]["mcqs"]},
                {"id": "mv_n3", "source": "Real-IAD", "category": "pcb", "view": "C3", "image": str(n_v3), "ref": str(n_v1), "defective": False, "mcqs": base_rows[0]["mcqs"]},
                {"id": "mv_d1", "source": "Real-IAD", "category": "pcb", "view": "C1", "image": str(d_v1), "ref": str(n_v1), "defective": True, "defect_type": "scratch", "mcqs": base_rows[80]["mcqs"]},
                {"id": "mv_b1", "source": "Real-IAD", "category": "bottle", "view": "C1", "image": str(other_n), "ref": str(other_n), "defective": False, "mcqs": base_rows[0]["mcqs"]},
            ]
            s1_idx = build_stage1_normal_ref_index(multi_view_rows)
            self.assertEqual(len(s1_idx[("real-iad", "pcb")]), 3)
            self.assertEqual(_teacher_cache_key(multi_view_rows[3]), "mv_d1")
            swapped = maybe_swap_stage1_normal_ref(multi_view_rows[3], s1_idx, random.Random(11), prob=1.0)
            self.assertIn(swapped["ref"], {str(n_v2), str(n_v3)})
            self.assertEqual(swapped["_canonical_ref"], str(n_v1))
            self.assertEqual(_teacher_cache_key(swapped), "mv_d1")  # 100% Epoch 2-3 teacher RAM cache reuse!
            # Verify `build_teacher_inputs` reads `_canonical_ref` (`n_v1`, R=40) even when Student `ref` is swapped!
            captured_imgs = []
            class _CanonTeacherProc:
                class _Tok:
                    def convert_tokens_to_ids(self, tok):
                        return {"<|vision_start|>": 11, "<|vision_end|>": 12, "<|image_pad|>": 10}.get(tok, 4)
                    def encode(self, txt, add_special_tokens=False):
                        return [14, 15, 16]
                tokenizer = _Tok()
                def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=False):
                    return "prompt"
                def __call__(self, text, images, return_tensors="pt"):
                    captured_imgs.clear()
                    captured_imgs.extend(images)
                    t_ids = torch.tensor([[1, 11, 10, 12, 11, 10, 12, 25]], dtype=torch.long)
                    return {"input_ids": t_ids, "attention_mask": torch.ones_like(t_ids)}

            build_teacher_inputs(_CanonTeacherProc(), swapped, num_registers=6, pad_token_id=0, teacher_mode="register_aligned", device="cpu")
            self.assertEqual(captured_imgs[0].getpixel((0, 0))[0], 40)
            self.assertEqual(multi_view_rows[3]["ref"], str(n_v1))  # 0 in-place mutation!
            ep_jit = build_epoch_records(multi_view_rows, latent_logical_prob=0.0, seed=17, epoch=1, intra_cat_ref_prob=1.0)
            d1_ep = next(r for r in ep_jit if r["id"] == "mv_d1")
            self.assertIn(d1_ep["ref"], {str(n_v2), str(n_v3)})
            self.assertEqual(d1_ep["_canonical_ref"], str(n_v1))
            self.assertNotEqual(d1_ep["ref"], str(other_n))

    def test_platonic_four_pillars_deepstack_self_context_spatial_mass_zoom_and_alignment(self):
        import json
        from flowreg_model import (
            PlatonicAlignmentBank,
            compute_spatial_aperture_loss,
            resolve_region_9_index,
            slice_spatial_prediction,
            subspace_slices,
        )

        torch.manual_seed(202705)
        self.assertEqual(subspace_slices(24), ((0, 8), (8, 16), (16, 24)))
        self.assertEqual(subspace_slices(6), ((0, 2), (2, 4), (4, 6)))
        self.assertEqual(resolve_region_9_index(location="top left"), 0)
        self.assertEqual(resolve_region_9_index(location="middle center"), 4)
        self.assertEqual(resolve_region_9_index(bbox_norm=[780, 810, 960, 950]), 8)

        # 1. Self-Context L0 (`self_context=True`): activates on single-image VISION (nr == 0) AND cancels cross-SKU offset!
        dim = 32
        n_q = 16
        uniform_brand = F.normalize(torch.randn(1, dim), dim=-1) * 2.5
        qry_single = uniform_brand.repeat(n_q, 1) + 0.03 * torch.randn(n_q, dim)
        qry_single[5] = -uniform_brand[0] * 1.5  # Local surface anomaly at patch 5
        h_single = qry_single.unsqueeze(0)
        roles_single = torch.full((1, n_q), 2, dtype=torch.long)
        mask_single = torch.ones((1, n_q), dtype=torch.bool)

        blk_sc = CrossImageComparisonBlock(
            hidden_size=dim, out_dim=24, cmp_dim=32, num_heads=4,
            bidirectional=True, robust_snr=True, mass_conservation=True,
            self_context=True, spatial_mass=True,
        )
        out_sc0, sal_sc0 = blk_sc.forward_with_saliency(
            h_single, vis_roles=roles_single, vis_mask=mask_single, span_grids=[{"ref": None, "qry": (4, 4)}]
        )
        self.assertEqual(float(out_sc0.abs().max().item()), 0.0)  # Exact Step-0 identity preserved!
        spike_5 = float(sal_sc0[0, 5].item())
        med_other = float(sal_sc0[0, torch.arange(n_q) != 5].median().item())
        self.assertGreater(spike_5 / max(1e-6, med_other), 3.0)

        # 2. Spatial-Mass L0 (`spatial_mass=True`): detects pure zero-count-change 2D part swap (`diff_q == 0, mass_q == 0`)!
        ref_parts = F.normalize(torch.randn(16, dim), dim=-1) * 3.0
        swap_perm = torch.arange(16, dtype=torch.long)
        swap_perm[1], swap_perm[14] = 14, 1  # Swap top-left part (1) with bottom-right part (14)!
        qry_swapped = ref_parts[swap_perm]
        h_swap = torch.cat([ref_parts, qry_swapped], dim=0).unsqueeze(0)  # [1, 32, D]
        roles_swap = torch.tensor([[1] * 16 + [2] * 16], dtype=torch.long)
        mask_swap = torch.ones((1, 32), dtype=torch.bool)
        grids_swap = [{"ref": (4, 4), "qry": (4, 4)}]

        with torch.no_grad():
            blk_sc.mass_proj_q[2].weight.normal_(0.0, 0.20)
            blk_sc.mass_proj_r[2].weight.normal_(0.0, 0.20)
        out_sw, sal_sw = blk_sc.forward_with_saliency(
            h_swap, vis_roles=roles_swap, vis_mask=mask_swap, span_grids=grids_swap
        )
        q_out_sw = out_sw[0, 16:]
        # Swapped patches (1, 14) receive strong displacement signal compared to unswapped patch 6!
        self.assertGreater(float(q_out_sw[1].norm().item()), 3.0 * float(q_out_sw[6].norm().item()) + 1e-3)
        self.assertGreater(float(q_out_sw[14].norm().item()), 3.0 * float(q_out_sw[6].norm().item()) + 1e-3)
        self.assertGreater(float(sal_sw[0, 16 + 1].item()), 2.0 * float(sal_sw[0, 16 + 6].item()))

        # 3. DeepStack `_deepstack_process` Hook Capture + Ghost-Leak Elimination + Mid-ODE Spatial-Zoom Padding Parity
        class _DeepStackMockQwen3VL(_MaskAwareMockQwen3VL):
            def __init__(self, vocab_size=64, hidden_size=32, num_layers=6):
                super().__init__(vocab_size=vocab_size, hidden_size=hidden_size, num_layers=num_layers)

                def _deepstack_process(hidden_states, visual_pos_masks, visual_embeds):
                    visual_pos_masks = visual_pos_masks.to(hidden_states.device)
                    visual_embeds = visual_embeds.to(hidden_states.device, hidden_states.dtype)
                    hidden_states = hidden_states.clone()
                    hidden_states[visual_pos_masks, :] = hidden_states[visual_pos_masks, :] + visual_embeds
                    return hidden_states

                self.model.language_model._deepstack_process = _deepstack_process
                self.ds_injected_snapshots = []

            def forward(self, input_ids, attention_mask=None, **kwargs):
                self.ds_injected_snapshots.clear()
                hidden = self.embed_tokens(input_ids).clone()
                vis_mask = (input_ids == self.config.image_token_id)
                n_vis_tot = int(vis_mask.sum().item())
                # Deterministic per-sample visual-token DeepStack features for layers 0, 1, 2 (matching per-image ViT encoding)
                ds_levels = []
                for lvl in range(3):
                    row_chunks = []
                    for b_row in range(int(input_ids.shape[0])):
                        n_vb = int(vis_mask[b_row].sum().item())
                        if n_vb > 0:
                            ar = torch.arange(n_vb * hidden.shape[-1], device=hidden.device, dtype=torch.float32)
                            row_chunks.append(torch.sin(ar * (0.17 * (lvl + 1)) + float(lvl)).view(n_vb, hidden.shape[-1]) * 0.35)
                    t_lvl = (
                        torch.cat(row_chunks, dim=0)
                        if row_chunks
                        else torch.zeros((0, hidden.shape[-1]), device=hidden.device, dtype=torch.float32)
                    )
                    ds_levels.append(t_lvl)
                for l_idx, layer in enumerate(self.decoder_layers):
                    hidden = layer(hidden, attention_mask=attention_mask)
                    if l_idx < 3 and n_vis_tot > 0:
                        before_ds = hidden.detach().clone()
                        hidden = self.model.language_model._deepstack_process(hidden, vis_mask, ds_levels[l_idx])
                        self.ds_injected_snapshots.append((hidden.detach() - before_ds)[vis_mask].clone())
                return SimpleNamespace(logits=self.lm_head(hidden))

        base_ds = _DeepStackMockQwen3VL(vocab_size=64, hidden_size=32, num_layers=6).eval()
        for p in base_ds.parameters():
            p.requires_grad_(False)

        mod_plat = FlowRegModule(
            hidden_size=32,
            num_registers=6,
            layer_idx=4,
            mode="flow",
            flow_dim=32,
            num_blocks=4,
            num_heads=4,
            ode_steps=2,
            use_l0_comparison=True,
            bidirectional_l0=True,
            robust_snr_l0=True,
            mass_l0=True,
            pos2d=True,
            deepstack_l0=True,
            self_context_l0=True,
            spatial_mass_l0=True,
            platonic_subspaces=True,
            max_transport_ratio=1.15,
            placeholder_token_id=5,
        )
        w_plat = FlowRegWrapper(base_ds, mod_plat)

        seq_a = torch.tensor([[1, 11] + [10] * 9 + [12, 3, 11] + [10] * 9 + [12, 20, 21]])
        seq_b = torch.tensor([[1, 11] + [10] * 9 + [12, 22, 23, 24, 25]])
        grid_a = torch.tensor([[1, 6, 6], [1, 6, 6]], dtype=torch.long)
        grid_b = torch.tensor([[1, 6, 6]], dtype=torch.long)
        inp_a = {"input_ids": seq_a, "attention_mask": torch.ones_like(seq_a), "image_grid_thw": grid_a}
        inp_b = {"input_ids": seq_b, "attention_mask": torch.ones_like(seq_b), "image_grid_thw": grid_b}

        # Step-0 exact identity (`delta_tensor == 0`) AND non-None DeepStack `[1, 3, 18, 32]` + `spatial_pred`!
        out_a0, ctx_a0, _ = w_plat.forward_with_registers(inp_a, use_cache=False, logits_to_keep=1)
        self.assertEqual(float(ctx_a0["delta_tensor"].abs().max().item()), 0.0)
        self.assertEqual(tuple(ctx_a0["h_vis_deepstack"].shape), (1, 3, 18, 32))
        self.assertIsNotNone(ctx_a0["spatial_pred"])
        self.assertEqual(tuple(ctx_a0["spatial_pred"]["box_xyxy"].shape), (1, 4))
        self.assertEqual(tuple(ctx_a0["spatial_pred"]["grid_logits"].shape), (1, 9))
        # Verify `_deepstack_process` monkey-patch was cleanly restored after forward!
        self.assertNotEqual(base_ds.model.language_model._deepstack_process.__name__, "_wrapped_deepstack")

        # Verify Ghost-Leak Elimination: when `_latent_op` omits top-left Query patch, ALL 3 DeepStack levels are perturbed too!
        _ = w_plat.forward_with_registers(inp_a, use_cache=False, logits_to_keep=1)
        unpert_snaps = [s.clone() for s in base_ds.ds_injected_snapshots]
        op_omit = {"op": "omission", "dst_box": [0, 0, 340, 340], "src_box": [660, 660, 1000, 1000]}
        _ = w_plat.forward_with_registers(dict(inp_a, _latent_op=op_omit), use_cache=False, logits_to_keep=1)
        pert_snaps = [s.clone() for s in base_ds.ds_injected_snapshots]
        self.assertEqual(len(pert_snaps), 3)
        for lvl in range(3):
            # Reference tokens (0..8) stay identical; omitted Query token (9) is replaced by clean background token (17)!
            self.assertTrue(torch.equal(unpert_snaps[lvl][:9], pert_snaps[lvl][:9]))
            self.assertFalse(torch.allclose(unpert_snaps[lvl][9], pert_snaps[lvl][9]))
            self.assertTrue(torch.allclose(pert_snaps[lvl][9], unpert_snaps[lvl][17], atol=1e-6))

        # Verify Step-0 SpatialApertureHead loss has non-zero gradients EVEN when `velocity_net.out_proj == 0`!
        sp_loss_def = compute_spatial_aperture_loss(
            slice_spatial_prediction(ctx_a0["spatial_pred"], 0),
            {"defective": True, "bbox_norm": [100, 150, 420, 480], "location": "top left"},
        )
        sp_loss_def.backward()
        self.assertGreater(float(mod_plat.velocity_net.spatial_head.box_head.weight.grad.abs().sum().item()), 0.0)
        self.assertGreater(float(mod_plat.velocity_net.ds_fine_proj[1].weight.grad.abs().sum().item()), 0.0)
        mod_plat.zero_grad(set_to_none=True)

        # Break Step-0 out_proj zero-init and verify B=1 vs left-padded B=2 exact parity + live zoom gradients
        with torch.no_grad():
            for p in mod_plat.parameters():
                if p.ndim >= 2:
                    p.add_(0.04 * torch.randn_like(p))
        mod_plat.eval()
        batch_ab = collate_left_padded([{"inputs": inp_a}, {"inputs": inp_b}], pad_token_id=0)
        with torch.inference_mode():
            out_ab, ctx_ab, _ = w_plat.forward_with_registers(batch_ab, use_cache=False, logits_to_keep=1)
            out_s_a, _, _ = w_plat.forward_with_registers(inp_a, use_cache=False, logits_to_keep=1)
            out_s_b, _, _ = w_plat.forward_with_registers(inp_b, use_cache=False, logits_to_keep=1)
        self.assertLess(float((out_ab.logits[0, -1] - out_s_a.logits[0, -1]).abs().max().item()), 1e-4)
        self.assertLess(float((out_ab.logits[1, -1] - out_s_b.logits[0, -1]).abs().max().item()), 1e-4)

        # Verify VQA loss alone sends end-to-end autograd through `B_zoom` into `spatial_head.box_head` & `log_zoom_gain`!
        mod_plat.train()
        mod_plat.zero_grad(set_to_none=True)
        out_live, _, _ = w_plat.forward_with_registers(inp_a, use_cache=False, logits_to_keep=1)
        out_live.logits[0, -1, 21].backward()
        self.assertGreater(float(mod_plat.velocity_net.spatial_head.box_head.weight.grad.abs().sum().item()), 0.0)
        self.assertGreater(float(mod_plat.velocity_net.spatial_head.log_zoom_gain.grad.abs().sum().item()), 0.0)
        self.assertGreater(float(mod_plat.velocity_net.ds_scale_logits.grad.abs().sum().item()), 0.0)
        self.assertGreater(float(mod_plat.velocity_net.l0_compare.self_q_proj.weight.grad.abs().sum().item()), 0.0)

        # Save/load round-trip + legacy checkpoint compatibility without the 4 new flags
        with tempfile.TemporaryDirectory() as tmp_d:
            tp = Path(tmp_d)
            mod_plat.save_pretrained(tp / "plat_ckpt")
            reloaded = FlowRegModule.from_pretrained(tp / "plat_ckpt")
            for flag_k in ("deepstack_l0", "self_context_l0", "spatial_mass_l0", "platonic_subspaces"):
                self.assertTrue(reloaded.config[flag_k])
            raw_c = json.loads((tp / "plat_ckpt" / "flowreg_config.json").read_text(encoding="utf-8"))
            leg_d = tp / "legacy_v3"
            mod_leg = FlowRegModule(hidden_size=32, num_registers=6, layer_idx=4, mode="flow", flow_dim=32, num_blocks=2, num_heads=4)
            mod_leg.save_pretrained(leg_d)
            leg_c = json.loads((leg_d / "flowreg_config.json").read_text(encoding="utf-8"))
            for flag_k in ("deepstack_l0", "self_context_l0", "spatial_mass_l0", "platonic_subspaces"):
                leg_c.pop(flag_k, None)
            (leg_d / "flowreg_config.json").write_text(json.dumps(leg_c), encoding="utf-8")
            loaded_leg = FlowRegModule.from_pretrained(leg_d)
            for flag_k in ("deepstack_l0", "self_context_l0", "spatial_mass_l0", "platonic_subspaces"):
                self.assertFalse(loaded_leg.config[flag_k])
            self.assertIsNotNone(raw_c)

        # 4. PlatonicAlignmentBank: Step-0 smooth gradient (no 1e6 blowup!) + rank expansion from collapsed erank ~ 1.0 to > 6.0!
        p_bank = PlatonicAlignmentBank(max_size=64)
        z_zero = torch.zeros((1, 12, 32), dtype=torch.float32, requires_grad=True)
        full_rank_star = torch.linalg.qr(torch.randn(32, 12))[0].t().unsqueeze(0) * 0.5
        l_p0 = p_bank.loss_and_update(z_zero, full_rank_star)
        self.assertTrue(torch.isfinite(l_p0))
        l_p0.backward()
        self.assertTrue(torch.isfinite(z_zero.grad).all())
        self.assertGreater(float(z_zero.grad.norm().item()), 1e-2)
        self.assertLess(float(z_zero.grad.norm().item()), 50.0)  # Smooth O(1) scale, zero 1e6 explosion!

        # Optimize a rank-1 collapsed tensor [1, 12, 32] toward full_rank_star using PlatonicAlignmentBank
        for k_seed in range(6):
            _ = p_bank.loss_and_update(torch.randn(1, 12, 32) * 0.2, torch.randn(1, 12, 32) * 0.4)
        collapsed = (torch.randn(1, 1, 32).repeat(1, 12, 1) + 0.01 * torch.randn(1, 12, 32)).detach().requires_grad_(True)
        er_before = compute_effective_rank(collapsed)
        self.assertLess(er_before, 1.5)
        opt_p = torch.optim.Adam([collapsed], lr=0.09)
        for _ in range(70):
            opt_p.zero_grad()
            lp_step = p_bank.loss_and_update(collapsed, full_rank_star, update_bank=False)
            lp_step.backward()
            opt_p.step()
        er_after = compute_effective_rank(collapsed)
        self.assertGreater(er_after, 7.5)

        # 5. CLI `--grounded-flow` & `--platonic-flow` presets + explicit `--no-*` override safety
        old_argv = sys.argv
        try:
            sys.argv = ["flowreg_train.py", "flow", "--platonic-flow"]
            p_pf = options()
            sys.argv = ["flowreg_train.py", "flow", "--grounded-flow", "--no-deepstack-l0", "--lambda-platonic", "0.0"]
            p_no_ds = options()
        finally:
            sys.argv = old_argv
        self.assertTrue(p_pf.deepstack_l0)
        self.assertTrue(p_pf.self_context_l0)
        self.assertTrue(p_pf.spatial_mass_l0)
        self.assertTrue(p_pf.platonic_subspaces)
        self.assertAlmostEqual(p_pf.lambda_platonic, 0.30)
        self.assertAlmostEqual(p_pf.lambda_spatial, 0.35)
        self.assertIn("-PlatZoom-", str(p_pf.out))
        self.assertFalse(p_no_ds.deepstack_l0)
        self.assertAlmostEqual(p_no_ds.lambda_platonic, 0.0)


if __name__ == "__main__":
    unittest.main()
