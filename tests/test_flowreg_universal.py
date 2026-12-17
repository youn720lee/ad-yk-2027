"""CPU unit tests for Geometry-Aware L0, Post-ODE Query Readout, and Null-Visual Prior-KL FlowReg."""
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
    build_dual_focus_visual_mask,
    build_teacher_inputs,
)
from flowreg_train import (
    backward_micro_batch,
    compute_universal_focal_ce,
    options,
)
from tests.test_flowreg_eval_fast import _MaskAwareMockQwen3VL


class FlowRegUniversalTests(unittest.TestCase):
    def test_geometry_aware_symmetric_l0_displacement_and_single_image_zero(self):
        torch.manual_seed(7)
        bsz, n_ref, n_qry, dim = 2, 12, 12, 32
        base_grid = torch.randn(n_ref, dim)
        # Swap top-left (0..2) and bottom-right (9..11) patches with ZERO novel texture & ZERO mean/std shift!
        perm = torch.tensor([9, 10, 11, 3, 4, 5, 6, 7, 8, 0, 1, 2], dtype=torch.long)
        swapped_grid = base_grid[perm]

        h_vis = torch.zeros((bsz, n_ref + n_qry, dim), dtype=torch.float32)
        h_vis[0, :n_ref] = base_grid
        h_vis[0, n_ref:] = swapped_grid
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
        # Step 0 exact identity guarantee
        out0, sal0 = block.forward_with_saliency(h_vis, vis_roles=roles, vis_mask=mask, span_grids=span_grids)
        self.assertEqual(float(out0.abs().max().item()), 0.0)
        # Pure spatial swap of intact textures triggers strong 2D displacement saliency!
        self.assertGreater(float(sal0[0, :n_ref].max().item()), 1e-2)
        self.assertGreater(float(sal0[0, n_ref:].max().item()), 1e-2)
        # Single-image sample stays strictly 0
        self.assertEqual(float(sal0[1].abs().max().item()), 0.0)

        with torch.no_grad():
            block.out_proj.weight.normal_(0.0, 0.1)
            block.out_proj_ref.weight.normal_(0.0, 0.1)

        out1, sal1 = block.forward_with_saliency(h_vis, vis_roles=roles, vis_mask=mask, span_grids=span_grids)
        self.assertGreater(float(out1[0, :n_ref].abs().max().item()), 0.0)
        self.assertGreater(float(out1[0, n_ref:].abs().max().item()), 0.0)
        self.assertEqual(float(out1[1].abs().max().item()), 0.0)

        loss = out1.pow(2).sum()
        loss.backward()
        self.assertGreater(float(block.out_proj.weight.grad.abs().sum().item()), 0.0)
        self.assertGreater(float(block.out_proj_ref.weight.grad.abs().sum().item()), 0.0)
        self.assertGreater(float(block.pos_qk.weight.grad.abs().sum().item()), 0.0)

        dual_mask = build_dual_focus_visual_mask(mask, sal1, num_registers=8, topk=5)
        self.assertEqual(tuple(dual_mask.shape), (bsz, 8, n_ref + n_qry))
        self.assertEqual(int(dual_mask[0, 4].sum().item()), 5)

    def test_post_ode_query_readout_conflict_free_zero_leak_and_batch_invariance(self):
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
            noise_sigma=0.0,
            use_l0_comparison=True,
            bidirectional_l0=True,
            spatial_l0=True,
            query_readout=True,
            prompt_cross_attn=False,
            placeholder_token_id=5,
        ).eval()
        self.assertIsInstance(mod.query_readout, LatentQueryReadout)

        # At Step 0 (zero-init out_proj on both velocity_net and query_readout), transport_norm == 0
        wrapper = FlowRegWrapper(base, mod).eval()
        seq_p1 = torch.tensor([[1, 11, 10, 10, 10, 10, 12, 3, 11, 10, 10, 10, 10, 12, 20, 21, 22, 23]])
        grid_2img = torch.tensor([[1, 4, 4], [1, 4, 4]], dtype=torch.long)  # merge=2 -> 2x2=4 tokens each
        with torch.inference_mode():
            _, ctx0, meta0 = wrapper.forward_with_registers(
                {"input_ids": seq_p1, "attention_mask": torch.ones_like(seq_p1), "image_grid_thw": grid_2img},
                use_cache=False,
                logits_to_keep=1,
            )
            self.assertEqual(meta0["span_grids"][0], {"ref": (2, 2), "qry": (2, 2)})
            self.assertEqual(ctx0["transport_norm"], 0.0)

        # Activate weights and verify:
        # (a) Distinct candidate-option prompts steer post-ODE registers differently
        # (b) Flow Matching align_loss stays 100% invariant to prompt Q (ZERO gradient conflict with R*!)
        with torch.no_grad():
            for p in mod.parameters():
                p.normal_(mean=0.0, std=0.05)

        seq_p2 = torch.tensor([[1, 11, 10, 10, 10, 10, 12, 3, 11, 10, 10, 10, 10, 12, 35, 36, 37, 38]])
        fixed_x1 = torch.randn(1, 8, 32)
        fixed_t = torch.tensor([0.5], dtype=torch.float32)
        with torch.inference_mode():
            _, ctx1, _ = wrapper.forward_with_registers(
                {"input_ids": seq_p1, "attention_mask": torch.ones_like(seq_p1), "image_grid_thw": grid_2img},
                teacher_target=fixed_x1,
                teacher_t=fixed_t,
                use_cache=False,
                logits_to_keep=1,
            )
            _, ctx2, _ = wrapper.forward_with_registers(
                {"input_ids": seq_p2, "attention_mask": torch.ones_like(seq_p2), "image_grid_thw": grid_2img},
                teacher_target=fixed_x1,
                teacher_t=fixed_t,
                use_cache=False,
                logits_to_keep=1,
            )
            reg_diff = (ctx1["captured_reg_after"] - ctx2["captured_reg_after"]).abs().max().item()
            self.assertGreater(reg_diff, 1e-4)
            self.assertAlmostEqual(float(ctx1["align_loss"].item()), float(ctx2["align_loss"].item()), places=6)

        # (c) Strict zero answer leakage when teacher-forced target tokens are masked by target_lengths
        seq_a = torch.cat([seq_p1, torch.tensor([[41, 42, 43]])], dim=1)
        seq_b = torch.cat([seq_p1, torch.tensor([[55, 56, 57]])], dim=1)
        with torch.inference_mode():
            _, ctx_a, _ = wrapper.forward_with_registers(
                {"input_ids": seq_a, "attention_mask": torch.ones_like(seq_a), "image_grid_thw": grid_2img},
                target_lengths=[3],
                use_cache=False,
                logits_to_keep=4,
            )
            _, ctx_b, _ = wrapper.forward_with_registers(
                {"input_ids": seq_b, "attention_mask": torch.ones_like(seq_b), "image_grid_thw": grid_2img},
                target_lengths=[3],
                use_cache=False,
                logits_to_keep=4,
            )
            leak = (ctx_a["captured_reg_after"] - ctx_b["captured_reg_after"]).abs().max().item()
            self.assertEqual(leak, 0.0)

        # (d) Left-padded multi-sample batch invariance (paired 2-image + single 1-image)
        seq_single = torch.tensor([[1, 11, 10, 10, 10, 10, 10, 10, 12, 28, 29]])
        grid_1img = torch.tensor([[1, 4, 6]], dtype=torch.long)  # merge=2 -> 2x3=6 tokens
        items = [
            {"inputs": {"input_ids": seq_p1, "attention_mask": torch.ones_like(seq_p1), "image_grid_thw": grid_2img}},
            {"inputs": {"input_ids": seq_single, "attention_mask": torch.ones_like(seq_single), "image_grid_thw": grid_1img}},
        ]
        batch = collate_left_padded(items, pad_token_id=0)
        with torch.inference_mode():
            out_b, _, meta_b = wrapper.forward_with_registers(batch, use_cache=False, logits_to_keep=1)
            self.assertEqual(meta_b["span_grids"], [{"ref": (2, 2), "qry": (2, 2)}, {"ref": None, "qry": (2, 3)}])
            for idx, it in enumerate(items):
                out_s, _, _ = wrapper.forward_with_registers(it["inputs"], use_cache=False, logits_to_keep=1)
                diff = (out_b.logits[idx, -1] - out_s.logits[0, -1]).abs().max().item()
                self.assertLess(diff, 1e-4)

        # (e) Save/load roundtrip
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            mod.save_pretrained(tmp_p)
            loaded = FlowRegModule.from_pretrained(tmp_p)
            self.assertTrue(loaded.config["bidirectional_l0"])
            self.assertTrue(loaded.config["spatial_l0"])
            self.assertTrue(loaded.config["query_readout"])

    def test_null_visual_prior_kl_and_multiscale_teacher_and_task_invariance(self):
        # 1. Verify safe, risk-eliminated CLI defaults
        old_argv = sys.argv
        try:
            sys.argv = ["flowreg_train.py", "flow"]
            parsed = options()
        finally:
            sys.argv = old_argv
        self.assertTrue(parsed.uniform_loss)
        self.assertTrue(parsed.balance_ad_prior)
        self.assertTrue(parsed.universal_kl)
        self.assertTrue(parsed.bidirectional_l0)
        self.assertTrue(parsed.spatial_l0)
        self.assertTrue(parsed.query_readout)
        self.assertTrue(parsed.multi_scale_teacher)
        self.assertFalse(parsed.prompt_cross_attn)
        self.assertEqual(parsed.saliency_topk, 0)
        self.assertAlmostEqual(parsed.think_prob, 0.35)
        self.assertEqual(parsed.val_think_images, 0)
        self.assertAlmostEqual(parsed.focal_gamma, 0.0)
        self.assertAlmostEqual(parsed.lambda_prior_kl, 0.50)
        self.assertAlmostEqual(parsed.lambda_kl, 0.08)
        self.assertTrue(str(parsed.out).endswith("flow-L4-K24-GeoL0-QRead-LoRA16"))

        # 2. Verify multi-scale teacher includes BOTH full query and zoomed crop on defective images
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
            self.assertEqual(len(mp.last_images), 3)  # Ref + Full Query + ZoomCrop
            self.assertIn("Full inspection product image:", mp.last_text)
            self.assertIn("Zoomed-in view of the manufacturing defect:", mp.last_text)

        # 3. Verify Null-Visual Language-Prior KL fires against drifted upper decoder & preserves batch invariance
        torch.manual_seed(53)
        base = _MaskAwareMockQwen3VL(vocab_size=64, hidden_size=32, num_layers=6).eval()
        for p in base.parameters():
            p.requires_grad_(False)
        # Attach a mock disable_adapter() context simulating drifted Upper-LoRA vs frozen pretrained prior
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
            bidirectional_l0=True,
            spatial_l0=True,
            query_readout=True,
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
            lambda_kl=0.08,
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
        self.assertAlmostEqual(st_orig["prior_kl_loss_sum"], st_relabeled["prior_kl_loss_sum"], places=6)
        max_task_grad_diff = max((g1 - g2).abs().max().item() for g1, g2 in zip(grads_orig, grads_relabeled))
        self.assertEqual(max_task_grad_diff, 0.0)

        # 4. Multi-image batched == sequential single-image within < 1e-4 (including prior_kl!)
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

        # Focal CE helper sanity
        z = torch.tensor([0.1, 1.5, -0.3, 0.2])
        ce0, _ = compute_universal_focal_ce(z, 1, gamma=0.0)
        self.assertAlmostEqual(float(ce0.item()), float(F.cross_entropy(z.unsqueeze(0), torch.tensor([1])).item()), places=6)


if __name__ == "__main__":
    unittest.main()
