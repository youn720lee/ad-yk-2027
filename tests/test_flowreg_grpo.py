"""CPU unit tests for Coupled Bilevel Flow-GRPO (`flowreg_grpo.py`) and Flow-SDE rollouts."""
import copy
from types import SimpleNamespace
import unittest

import torch
import torch.nn as nn

import flowreg_grpo as fg
from flowreg_model import FlowRegModule, FlowRegWrapper
from tests.test_flowreg_eval_fast import _MaskAwareMockQwen3VL


class _MockSamplingQwen3VL(_MaskAwareMockQwen3VL):
    """Extends mock Qwen3-VL with stochastic sampling support in generate()."""

    def generate(self, input_ids, attention_mask=None, max_new_tokens=6, do_sample=False, temperature=1.0, **kwargs):
        cur_ids = input_ids
        cur_mask = attention_mask
        out0 = self.forward(input_ids=cur_ids, attention_mask=cur_mask)
        logits = out0.logits[:, -1, :].float()
        if do_sample:
            probs = torch.softmax(logits / max(1e-3, float(temperature)), dim=-1)
            next_tok = torch.multinomial(probs, num_samples=1)
        else:
            next_tok = logits.argmax(dim=-1, keepdim=True)
        chunks = [input_ids, next_tok]
        for _ in range(max(0, int(max_new_tokens) - 1)):
            step_out = self.forward(input_ids=next_tok)
            s_logits = step_out.logits[:, -1, :].float()
            if do_sample:
                probs = torch.softmax(s_logits / max(1e-3, float(temperature)), dim=-1)
                next_tok = torch.multinomial(probs, num_samples=1)
            else:
                next_tok = s_logits.argmax(dim=-1, keepdim=True)
            chunks.append(next_tok)
        return torch.cat(chunks, dim=1)


class FlowRegGRPOTests(unittest.TestCase):
    def test_flow_sde_logprob_exactness_analytical_kl_and_l0_gradients(self):
        torch.manual_seed(123)
        mod = FlowRegModule(
            hidden_size=32,
            num_registers=6,
            layer_idx=2,
            mode="flow",
            flow_dim=16,
            num_blocks=2,
            num_heads=4,
            ode_steps=4,
            solver="euler",
            condition_on_question=True,
            use_l0_comparison=True,
            robust_snr_l0=True,
            max_transport_ratio=1.15,
            placeholder_token_id=9,
        )
        # Break exact zero-init symmetry on out_proj so gradients flow into L0 comparison at step 0
        with torch.no_grad():
            mod.velocity_net.out_proj.weight.normal_(0.0, 0.05)
            mod.velocity_net.l0_compare.out_proj.weight.normal_(0.0, 0.05)

        ref_mod = copy.deepcopy(mod).eval()
        for p in ref_mod.parameters():
            p.requires_grad_(False)

        bsz_g = 5
        x_init = torch.randn(bsz_g, 6, 32) * 0.4
        h_vis = torch.randn(1, 8, 32)
        h_vis_l0 = torch.randn(1, 8, 32)
        vis_roles = torch.tensor([[1, 1, 1, 1, 2, 2, 2, 2]], dtype=torch.long)
        vis_mask = torch.ones((1, 8), dtype=torch.bool)
        q_summary = torch.randn(1, 32)

        with torch.no_grad():
            x_end, old_lp, traj, _ = mod.velocity_net.rollout_sde(
                x_init,
                h_vis=h_vis,
                vis_roles=vis_roles,
                vis_mask=vis_mask,
                q_summary=q_summary,
                h_vis_l0=h_vis_l0,
                steps=4,
                solver="euler",
                sde_eta=0.20,
                sde_decay=0.70,
                branch_steps=(0, 1),
            )
        self.assertEqual(x_end.shape, (bsz_g, 6, 32))
        self.assertEqual(len(traj), 2)

        new_lp, kl_zero = mod.velocity_net.evaluate_sde_logprob(
            traj,
            h_vis=h_vis,
            vis_roles=vis_roles,
            vis_mask=vis_mask,
            q_summary=q_summary,
            h_vis_l0=h_vis_l0,
            steps=4,
            solver="euler",
            ref_velocity_net=ref_mod.velocity_net,
        )
        self.assertTrue(torch.allclose(new_lp, old_lp, atol=1e-5))
        self.assertTrue(torch.allclose(kl_zero, torch.zeros_like(kl_zero), atol=1e-7))

        adv = torch.tensor([1.2, -0.8, 0.4, -0.5, -0.3], dtype=torch.float32)
        loss = -(new_lp * adv).mean()
        loss.backward()

        self.assertIsNotNone(mod.velocity_net.out_proj.weight.grad)
        self.assertGreater(mod.velocity_net.out_proj.weight.grad.abs().sum().item(), 0.0)
        self.assertIsNotNone(mod.velocity_net.l0_compare.q_proj.weight.grad)
        self.assertGreater(mod.velocity_net.l0_compare.q_proj.weight.grad.abs().sum().item(), 0.0)

        # Perturb velocity_net and verify analytical KL becomes strictly positive
        with torch.no_grad():
            mod.velocity_net.out_proj.weight.add_(0.05)
        _, kl_pos = mod.velocity_net.evaluate_sde_logprob(
            traj,
            h_vis=h_vis,
            vis_roles=vis_roles,
            vis_mask=vis_mask,
            q_summary=q_summary,
            h_vis_l0=h_vis_l0,
            steps=4,
            solver="euler",
            ref_velocity_net=ref_mod.velocity_net,
        )
        self.assertTrue(torch.all(kl_pos > 0.0))

    def test_counterfactual_reward_margin_format_and_ref_lora_swap(self):
        logits = torch.zeros(32)
        logits[5] = 3.0  # gold 'B'
        logits[4] = 1.0  # rival 'A'
        m_hi = fg.compute_option_gold_margin(logits, [4, 5], gold_id=5)
        self.assertAlmostEqual(m_hi, 2.0, places=5)

        r_grounded = fg.compute_counterfactual_reward(True, margin_transported=2.5, margin_null=0.5, alpha_cf=0.35)
        r_blind = fg.compute_counterfactual_reward(True, margin_transported=0.5, margin_null=0.5, alpha_cf=0.35)
        r_degraded = fg.compute_counterfactual_reward(False, margin_transported=-1.0, margin_null=0.8, alpha_cf=0.35)
        self.assertGreater(r_grounded, r_blind)
        self.assertAlmostEqual(r_blind, 1.0, places=6)
        self.assertLess(r_degraded, 0.0)

        self.assertTrue(
            fg.check_clean_thinking_format(
                "<think> Reference has two intact pins while query left pin is bent outward. </think>\nAnswer: C"
            )
        )
        self.assertFalse(fg.check_clean_thinking_format("<think> too short </think>\nAnswer: C"))
        self.assertFalse(fg.check_clean_thinking_format("No think tags at all\nAnswer: A"))

        # Test zero-copy reference weight pointer swap restoration
        lin = nn.Linear(4, 4, bias=False)
        orig_copy = lin.weight.detach().clone()
        ref_map = {"weight": torch.full_like(lin.weight, 7.0)}
        with fg.use_reference_lora_weights(lin, ref_map):
            self.assertTrue(torch.all(lin.weight == 7.0))
        self.assertTrue(torch.equal(lin.weight, orig_copy))

    def test_coupled_bilevel_grpo_direct_and_think_end_to_end_update(self):
        torch.manual_seed(99)
        base = _MockSamplingQwen3VL(vocab_size=48, hidden_size=24, num_layers=5)
        for p in base.parameters():
            p.requires_grad_(False)
        # Simulate Upper-LoRA: only decoder layers >= 3 are trainable; layers 0..2 stay frozen!
        for layer_i in (3, 4):
            for p in base.decoder_layers[layer_i].parameters():
                p.requires_grad_(True)

        mod = FlowRegModule(
            hidden_size=24,
            num_registers=4,
            layer_idx=2,
            mode="flow",
            flow_dim=16,
            num_blocks=2,
            num_heads=4,
            ode_steps=4,
            condition_on_question=True,
            use_l0_comparison=True,
            robust_snr_l0=True,
            max_transport_ratio=1.15,
            placeholder_token_id=9,
        )
        with torch.no_grad():
            mod.register_embeds.normal_(0.0, 0.2)
            mod.velocity_net.out_proj.weight.normal_(0.0, 0.04)
            mod.velocity_net.l0_compare.out_proj.weight.normal_(0.0, 0.04)
        mod.register_embeds.requires_grad_(False)
        r0_before = mod.register_embeds.detach().clone()
        l1_before = base.decoder_layers[1].q_proj.weight.detach().clone()
        l4_before = base.decoder_layers[4].o_proj.weight.detach().clone()
        vnet_before = mod.velocity_net.out_proj.weight.detach().clone()

        ref_mod = copy.deepcopy(mod).eval()
        for p in ref_mod.parameters():
            p.requires_grad_(False)
        ref_lora = {n: p.detach().clone() for n, p in base.named_parameters() if p.requires_grad}

        wrapper = FlowRegWrapper(base, mod)
        letter_ids = {"A": 20, "B": 21, "C": 22, "D": 23}
        mcq = {
            "task": "Defect Classification",
            "question": "What is the anomaly class?",
            "options": {"A": "Scratch", "B": "Missing wire", "C": "Dent", "D": "Stain"},
            "answer": "B",
        }
        seq_dir = torch.tensor([[1, 11, 10, 10, 12, 5, 11, 10, 10, 12, 30, 31]])
        seq_th = torch.tensor([[1, 11, 10, 10, 12, 5, 11, 10, 10, 12, 30, 31, 35, 36]])
        dir_inp = {"input_ids": seq_dir, "attention_mask": torch.ones_like(seq_dir)}
        th_inp = {"input_ids": seq_th, "attention_mask": torch.ones_like(seq_th)}

        class _MockDecodeProc:
            def batch_decode(self, gen_ids, skip_special_tokens=True):
                outs = []
                for idx in range(gen_ids.shape[0]):
                    ans_ch = "B" if (idx % 2 == 0) else "A"
                    outs.append(
                        f"<think> Comparing left connector pins against normal reference reveals missing wire. </think>\nAnswer: {ans_ch}"
                    )
                return outs

        ro_dir = fg.rollout_direct_group(
            wrapper,
            dir_inp,
            mcq,
            letter_ids,
            prior_offsets=None,
            group_size=6,
            sde_eta=0.22,
            branch_steps=(0, 1),
        )
        ro_th = fg.rollout_think_group(
            wrapper,
            _MockDecodeProc(),
            dir_inp,
            th_inp,
            mcq,
            letter_ids,
            prior_offsets=None,
            group_size=4,
            pad_token_id=0,
            eos_token_id=2,
            max_new_tokens=5,
            sde_eta=0.22,
            branch_steps=(0, 1),
        )

        flow_params = [p for p in mod.parameters() if p.requires_grad]
        lora_params = [p for p in base.parameters() if p.requires_grad]
        trainable = flow_params + lora_params
        opt = torch.optim.AdamW(
            [{"params": flow_params, "lr": 1e-3}, {"params": lora_params, "lr": 1e-3}]
        )
        args = SimpleNamespace(
            ppo_epochs=2,
            clip_eps=0.20,
            beta_flow=0.04,
            beta_tok=0.02,
            token_micro_batch=8,
        )
        upd = fg.update_bilevel_policy(
            wrapper=wrapper,
            flowreg_ref=ref_mod,
            ref_lora_tensors=ref_lora,
            rollouts=[ro_dir, ro_th],
            optimizer=opt,
            trainable_params=trainable,
            pad_token_id=0,
            args=args,
            device=torch.device("cpu"),
        )
        self.assertEqual(upd["updated"], 1)
        self.assertGreater(upd["grad_norm"], 0.0)
        self.assertIsNone(mod.register_embeds.grad)
        self.assertTrue(torch.equal(mod.register_embeds, r0_before))
        self.assertTrue(torch.equal(base.decoder_layers[1].q_proj.weight, l1_before))
        self.assertFalse(torch.equal(base.decoder_layers[4].o_proj.weight, l4_before))
        self.assertFalse(torch.equal(mod.velocity_net.out_proj.weight, vnet_before))

    def test_stratified_prompt_pool_balances_tasks_and_binary_classes(self):
        rows = []
        # Skewed corpus: 80% 'Yes.' (anomalous) vs 20% 'No.' (normal)
        for i in range(20):
            is_def = (i < 16)
            mcqs = [{
                "task": "Anomaly Detection",
                "options": {"A": "No.", "B": "Yes."},
                "answer": "B" if is_def else "A",
            }]
            if is_def:
                mcqs.append({
                    "task": "Defect Classification",
                    "options": {"A": "Scratch", "B": "Dent", "C": "Crack", "D": "Stain"},
                    "answer": "A",
                })
            rows.append({"defective": is_def, "mcqs": mcqs})

        pool = fg.build_stratified_prompt_pool(rows, seed=7)
        ad_yes = ad_no = dc_cnt = 0
        for r_idx, m_idx in pool[:40]:
            m = rows[r_idx]["mcqs"][m_idx]
            if m["task"] == "Anomaly Detection":
                if m["answer"] == "B":
                    ad_yes += 1
                else:
                    ad_no += 1
            elif m["task"] == "Defect Classification":
                dc_cnt += 1
        self.assertEqual(ad_yes, ad_no)
        self.assertEqual(ad_yes + ad_no, dc_cnt)

    def test_batched_multiprompt_think_rollout_and_variable_length_seq_logprob_exactness(self):
        torch.manual_seed(2027)
        base = _MockSamplingQwen3VL(vocab_size=48, hidden_size=24, num_layers=5)
        for p in base.parameters():
            p.requires_grad_(False)
        for layer_i in (3, 4):
            for p in base.decoder_layers[layer_i].parameters():
                p.requires_grad_(True)

        mod = FlowRegModule(
            hidden_size=24,
            num_registers=4,
            layer_idx=2,
            mode="flow",
            flow_dim=16,
            num_blocks=2,
            num_heads=4,
            ode_steps=4,
            condition_on_question=True,
            use_l0_comparison=True,
            robust_snr_l0=True,
            max_transport_ratio=1.15,
            placeholder_token_id=9,
        )
        with torch.no_grad():
            mod.register_embeds.normal_(0.0, 0.2)
            mod.velocity_net.out_proj.weight.normal_(0.0, 0.04)
            mod.velocity_net.l0_compare.out_proj.weight.normal_(0.0, 0.04)
        mod.register_embeds.requires_grad_(False)
        ref_mod = copy.deepcopy(mod).eval()
        for p in ref_mod.parameters():
            p.requires_grad_(False)
        ref_lora = {n: p.detach().clone() for n, p in base.named_parameters() if p.requires_grad}
        wrapper = FlowRegWrapper(base, mod).eval()

        # Two prompts with different visual & question lengths
        s1_d = torch.tensor([[1, 11, 10, 10, 12, 5, 11, 10, 10, 12, 30, 31]])
        s1_t = torch.tensor([[1, 11, 10, 10, 12, 5, 11, 10, 10, 12, 30, 31, 35]])
        s2_d = torch.tensor([[1, 11, 10, 12, 5, 11, 10, 10, 10, 12, 32, 33, 34, 37]])
        s2_t = torch.tensor([[1, 11, 10, 12, 5, 11, 10, 10, 10, 12, 32, 33, 34, 37, 35, 36]])

        p1 = {
            "mcq": {"task": "Defect Localization", "options": {"A": "Top", "B": "Bottom"}, "answer": "A"},
            "dir_inputs": {"input_ids": s1_d, "attention_mask": torch.ones_like(s1_d)},
            "think_inputs": {"input_ids": s1_t, "attention_mask": torch.ones_like(s1_t)},
            "prior_offsets": None,
        }
        p2 = {
            "mcq": {"task": "Defect Classification", "options": {"A": "Crack", "B": "Missing pin"}, "answer": "B"},
            "dir_inputs": {"input_ids": s2_d, "attention_mask": torch.ones_like(s2_d)},
            "think_inputs": {"input_ids": s2_t, "attention_mask": torch.ones_like(s2_t)},
            "prior_offsets": None,
        }

        # Verify sliced batched L4 context matches single-item L4 context
        from flowreg_eval_fast import collate_left_padded
        b_th = collate_left_padded([{"inputs": p1["think_inputs"]}, {"inputs": p2["think_inputs"]}], pad_token_id=0)
        _, ctx_b, _ = wrapper.forward_with_registers(b_th, capture_l4_context=True, stop_at_l4=True)
        _, ctx_1, _ = wrapper.forward_with_registers(p1["think_inputs"], capture_l4_context=True, stop_at_l4=True)
        sliced_1 = fg.slice_single_l4_context(ctx_b["l4_context"], 0)
        self.assertTrue(torch.allclose(sliced_1["h_r"], ctx_1["l4_context"]["h_r"], atol=1e-5))
        self.assertTrue(torch.allclose(sliced_1["q_summary"], ctx_1["l4_context"]["q_summary"], atol=1e-5))

        class _DummyTok:
            def __init__(self):
                self._n = 0
            def decode(self, ids, skip_special_tokens=True):
                self._n += 1
                ch = "A" if (self._n % 2 == 1) else "B"
                return f"<think> Comparing left and right subcomponents against normal template shows anomaly. </think>\nAnswer: {ch}"

        dummy_proc = SimpleNamespace(tokenizer=_DummyTok())
        letter_ids = {"A": 20, "B": 21, "C": 22, "D": 23}
        ros = fg.rollout_think_groups_batched(
            wrapper,
            dummy_proc,
            [p1, p2],
            letter_ids,
            group_size=3,
            pad_token_id=0,
            eos_token_id=2,
            device=torch.device("cpu"),
            max_new_tokens=6,
            sde_eta=0.20,
        )
        self.assertEqual(len(ros), 2)
        # Force distinct completion lengths across the two groups to test batched variable-length backward
        ros[0]["completions_cpu"][0] = torch.tensor([25, 26, 2], dtype=torch.long)
        ros[1]["completions_cpu"][0] = torch.tensor([27, 28, 29, 30, 2], dtype=torch.long)

        trainable = [p for p in list(mod.parameters()) + list(base.parameters()) if p.requires_grad]
        opt = torch.optim.AdamW(trainable, lr=1e-3)
        args = SimpleNamespace(ppo_epochs=2, clip_eps=0.20, beta_flow=0.04, beta_tok=0.02, token_micro_batch=8)
        upd = fg.update_bilevel_policy(
            wrapper=wrapper,
            flowreg_ref=ref_mod,
            ref_lora_tensors=ref_lora,
            rollouts=ros,
            optimizer=opt,
            trainable_params=trainable,
            pad_token_id=0,
            args=args,
            device=torch.device("cpu"),
        )
        self.assertEqual(upd["updated"], 1)
        self.assertGreater(upd["grad_norm"], 0.0)

    def test_antithetic_sde_batched_direct_rollouts_and_frozen_lora_latent_only_update(self):
        torch.manual_seed(4096)
        base = _MockSamplingQwen3VL(vocab_size=48, hidden_size=24, num_layers=5)
        for p in base.parameters():
            p.requires_grad_(False)  # Simulates --lora-lr 0.0 (100% frozen Upper-LoRA!)

        mod = FlowRegModule(
            hidden_size=24,
            num_registers=4,
            layer_idx=2,
            mode="flow",
            flow_dim=16,
            num_blocks=2,
            num_heads=4,
            ode_steps=4,
            condition_on_question=True,
            use_l0_comparison=True,
            bidirectional_l0=True,
            robust_snr_l0=True,
            mass_l0=True,
            max_transport_ratio=1.15,
            placeholder_token_id=9,
        )
        with torch.no_grad():
            mod.register_embeds.normal_(0.0, 0.2)
            mod.velocity_net.out_proj.weight.normal_(0.0, 0.06)
            mod.velocity_net.l0_compare.out_proj.weight.normal_(0.0, 0.05)
            mod.velocity_net.l0_compare.out_proj_ref.weight.normal_(0.0, 0.05)
            mod.velocity_net.l0_compare.mass_proj_r[2].weight.normal_(0.0, 0.05)
        mod.register_embeds.requires_grad_(False)

        # 1. Verify Antithetic Flow-SDE pairs center exactly on deterministic drift (`0.5*(x_+ + x_-) == mu_0`)
        x0 = (torch.randn(1, 4, 24) * 0.3).expand(6, -1, -1).contiguous()
        hv = torch.randn(1, 8, 24)
        vr = torch.tensor([[1, 1, 1, 1, 2, 2, 2, 2]], dtype=torch.long)
        vm = torch.ones((1, 8), dtype=torch.bool)
        qs = torch.randn(1, 24)
        x_end_1, _, _, _ = mod.velocity_net.rollout_sde(
            x0, h_vis=hv, vis_roles=vr, vis_mask=vm, q_summary=qs, h_vis_l0=hv,
            steps=1, solver="euler", sde_eta=0.16, branch_steps=(0,), antithetic=True,
        )
        x_det_1, _, _, _ = mod.velocity_net.rollout_sde(
            x0[:3], h_vis=hv, vis_roles=vr, vis_mask=vm, q_summary=qs, h_vis_l0=hv,
            steps=1, solver="euler", sde_eta=0.0, branch_steps=(0,), antithetic=False,
        )
        self.assertFalse(torch.allclose(x_end_1[:3], x_end_1[3:]))
        self.assertTrue(torch.allclose(0.5 * (x_end_1[:3] + x_end_1[3:]), x_det_1, atol=1e-6))

        _, old_lp_a, traj_a, _ = mod.velocity_net.rollout_sde(
            x0, h_vis=hv, vis_roles=vr, vis_mask=vm, q_summary=qs, h_vis_l0=hv,
            steps=4, solver="euler", sde_eta=0.16, branch_steps=(0, 1), antithetic=True,
        )
        new_lp_a, _ = mod.velocity_net.evaluate_sde_logprob(
            traj_a, h_vis=hv, vis_roles=vr, vis_mask=vm, q_summary=qs, h_vis_l0=hv, steps=4, solver="euler",
        )
        self.assertTrue(torch.allclose(old_lp_a, new_lp_a, atol=1e-5))

        # 2. Verify Batched Multi-Prompt Direct Rollouts + Rao-Blackwellized Latent-Only Update
        ref_mod = copy.deepcopy(mod).eval()
        for p in ref_mod.parameters():
            p.requires_grad_(False)
        wrapper = FlowRegWrapper(base, mod).eval()
        letter_ids = {"A": 20, "B": 21, "C": 22, "D": 23}

        s1 = torch.tensor([[1, 11, 10, 10, 12, 5, 11, 10, 10, 12, 30, 31]])
        s2 = torch.tensor([[1, 11, 10, 10, 10, 12, 5, 11, 10, 10, 10, 12, 32, 33, 34]])
        prepped_dir = [
            {
                "mcq": {"task": "Anomaly Detection", "options": {"A": "No.", "B": "Yes."}, "answer": "B"},
                "dir_inputs": {"input_ids": s1, "attention_mask": torch.ones_like(s1)},
                "prior_offsets": None,
            },
            {
                "mcq": {"task": "Defect Classification", "options": {"A": "Missing wire", "B": "Scratch", "C": "Dent"}, "answer": "A"},
                "dir_inputs": {"input_ids": s2, "attention_mask": torch.ones_like(s2)},
                "prior_offsets": None,
            },
        ]
        ros_dir = fg.rollout_direct_groups_batched(
            wrapper,
            prepped_dir,
            letter_ids,
            group_size=6,
            pad_token_id=0,
            device=torch.device("cpu"),
            sde_eta=0.18,
            branch_steps=(0, 1),
        )
        self.assertEqual(len(ros_dir), 2)
        for ro in ros_dir:
            self.assertIn("advantages_flow", ro)
            self.assertEqual(int(ro["advantages_flow"].numel()), 6)

        l4_base_before = base.decoder_layers[4].o_proj.weight.detach().clone()
        vnet_before = mod.velocity_net.out_proj.weight.detach().clone()
        mass_before = mod.velocity_net.l0_compare.mass_proj_r[0].weight.detach().clone()

        flow_params = [p for p in mod.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(flow_params, lr=2e-3)
        args = SimpleNamespace(
            ppo_epochs=2,
            clip_eps=0.20,
            beta_flow=0.08,
            beta_tok=0.35,
            token_micro_batch=8,
        )
        upd = fg.update_bilevel_policy(
            wrapper=wrapper,
            flowreg_ref=ref_mod,
            ref_lora_tensors={},  # Frozen LoRA: zero token-policy drift!
            rollouts=ros_dir,
            optimizer=opt,
            trainable_params=flow_params,
            pad_token_id=0,
            args=args,
            device=torch.device("cpu"),
        )
        self.assertEqual(upd["updated"], 1)
        self.assertEqual(upd["loss_tok"], 0.0)
        self.assertEqual(upd["tok_kl"], 0.0)
        self.assertTrue(torch.equal(base.decoder_layers[4].o_proj.weight, l4_base_before))
        self.assertFalse(torch.equal(mod.velocity_net.out_proj.weight, vnet_before))
        self.assertFalse(torch.equal(mod.velocity_net.l0_compare.mass_proj_r[0].weight, mass_before))

        # 3. Verify Hard-Boundary Saturation Gate skips >92% solved prompts & keeps boundary prompts active
        sat_logits = torch.zeros(4, 30)
        sat_logits[:, 21] = 5.0 + torch.tensor([0.00, 0.01, -0.01, 0.02])  # p_gold ~ 0.993 across all 4
        sat_logits[:, 20] = 0.0
        sc_sat = fg._score_direct_trajectory_group(sat_logits, [20, 21], gold_id=21, m_null=5.0)
        self.assertTrue(sc_sat["is_flat_flow"])
        self.assertEqual(float(sc_sat["advantages_flow"].abs().max().item()), 0.0)

        bnd_logits = torch.zeros(4, 30)
        bnd_logits[:, 21] = torch.tensor([0.6, -0.3, 0.9, -0.1])  # genuine boundary prompt
        bnd_logits[:, 20] = 0.1
        sc_bnd = fg._score_direct_trajectory_group(bnd_logits, [20, 21], gold_id=21, m_null=0.1)
        self.assertFalse(sc_bnd["is_flat_flow"])
        self.assertGreater(float(sc_bnd["advantages_flow"].abs().max().item()), 0.5)


if __name__ == "__main__":
    unittest.main()
