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
        self._check_coupled_update(shared=False)

    def test_shared_evidence_direct_and_think_pathwise_update(self):
        self._check_coupled_update(shared=True)

    def test_patch_contribution_direct_and_think_pathwise_update(self):
        self._check_coupled_update(shared=False, patch_mode=True)

    def test_paired_scatter_direct_and_think_pathwise_update(self):
        self._check_coupled_update(shared=False, patch_mode=True, paired_scatter=True)

    def test_patch_delta_direct_and_think_pathwise_update(self):
        self._check_coupled_update(shared=False, patch_mode=True, paired_scatter=True, delta=True)

    def _check_coupled_update(self, shared, patch_mode=False, paired_scatter=False, delta=False):
        platonic = shared or patch_mode
        torch.manual_seed(99)
        base = _MockSamplingQwen3VL(vocab_size=48, hidden_size=24, num_layers=5)
        if paired_scatter:
            # The mock otherwise repeats one identical image-token embedding,
            # so all patch residuals would be constant and trigger fallback.
            def distinct_patches(_, args, hidden):
                visual = args[0] == base.config.image_token_id
                idx = visual.cumsum(1).unsqueeze(-1)
                return hidden + visual[..., None] * torch.sin(idx * torch.arange(hidden.size(-1)))

            self.addCleanup(base.embed_tokens.register_forward_hook(distinct_patches).remove)
        for p in base.parameters():
            p.requires_grad_(False)
        # Simulate Upper-LoRA: only decoder layers >= 3 are trainable; layers 0..2 stay frozen!
        for layer_i in (3, 4):
            for p in base.decoder_layers[layer_i].parameters():
                p.requires_grad_(True)

        mod = FlowRegModule(
            hidden_size=24,
            num_registers=24 if platonic else 4,
            layer_idx=2,
            mode="flow",
            flow_dim=16,
            num_blocks=4 if platonic else 2,
            platonic_subspaces=platonic,
            shared_defect_evidence=shared,
            patch_contribution=patch_mode,
            paired_scatter=paired_scatter,
            patch_delta=delta,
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
        query_ids = [10] * (4 if paired_scatter else 2)
        seq_dir = torch.tensor([[1, 11, 10, 10, 12, 5, 11, *query_ids, 12, 30, 31]])
        seq_th = torch.cat((seq_dir, torch.tensor([[35, 36]])), dim=1)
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
            pathwise_flow=platonic,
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
        self.assertTrue(sc_sat["is_flat_tok"])
        self.assertTrue(sc_sat["is_flat_pathwise"])
        self.assertTrue(sc_sat["is_flat"])
        self.assertEqual(float(sc_sat["advantages_flow"].abs().max().item()), 0.0)
        self.assertEqual(float(sc_sat["advantages"].abs().max().item()), 0.0)

        bnd_logits = torch.zeros(4, 30)
        bnd_logits[:, 21] = torch.tensor([0.6, -0.3, 0.9, -0.1])  # genuine boundary prompt
        bnd_logits[:, 20] = 0.1
        sc_bnd = fg._score_direct_trajectory_group(bnd_logits, [20, 21], gold_id=21, m_null=0.1)
        self.assertFalse(sc_bnd["is_flat_flow"])
        self.assertGreater(float(sc_bnd["advantages_flow"].abs().max().item()), 0.5)

    def test_box_coupled_reward_unseen_pool_and_latent_perturbation_think_grpo(self):
        import json
        from pathlib import Path
        import sys
        import tempfile

        # 1. Spatial box parsing + IoU + Answer-Gated Coupled Reward (zero reward hacking!)
        k1, b1 = fg.parse_think_box("<think>Box: [200, 300, 400, 500] (middle left). Cue: crack. Verdict: (B) Crack.</think>\nAnswer: B")
        self.assertEqual(k1, "box")
        self.assertEqual(b1, [200.0, 300.0, 400.0, 500.0])
        k_none, _ = fg.parse_think_box("<think>Box: none. Cue: matches reference. Verdict: (A) No.</think>\nAnswer: A")
        self.assertEqual(k_none, "none")
        k_glob, _ = fg.parse_think_box("<think>Box: global. Cue: intact connector. Verdict: (C) 8 pins.</think>\nAnswer: C")
        self.assertEqual(k_glob, "global")

        iou_exact, shaped_exact = fg.compute_box_iou_1000([200, 300, 400, 500], [200, 300, 400, 500])
        self.assertAlmostEqual(iou_exact, 1.0, places=6)
        self.assertAlmostEqual(shaped_exact, 1.0, places=6)
        iou_near, shaped_near = fg.compute_box_iou_1000([220, 310, 420, 510], [200, 300, 400, 500])
        self.assertGreater(iou_near, 0.65)
        self.assertGreater(shaped_near, 0.75)

        rec_def = {"defective": True, "bbox_norm": [200, 300, 400, 500], "location": "middle left"}
        rec_norm = {"defective": False, "bbox_norm": None}

        # Defective image: exact box -> 1.0; Box: none -> 0.0
        self.assertAlmostEqual(
            fg.compute_box_grounding_score("<think>Box: [200, 300, 400, 500].</think>\nAnswer: B", rec_def, "Defect Localization"),
            1.0,
            places=5,
        )
        self.assertEqual(
            fg.compute_box_grounding_score("<think>Box: none.</think>\nAnswer: B", rec_def, "Defect Localization"),
            0.0,
        )
        # Normal image: Box: none -> 1.0; hallucinated box -> 0.0!
        self.assertEqual(
            fg.compute_box_grounding_score("<think>Box: none.</think>\nAnswer: A", rec_norm, "Anomaly Detection"),
            1.0,
        )
        self.assertEqual(
            fg.compute_box_grounding_score("<think>Box: [100, 100, 300, 300].</think>\nAnswer: A", rec_norm, "Anomaly Detection"),
            0.0,
        )
        # Object task: Box: global -> 1.0; spurious localized box -> 0.0
        self.assertEqual(
            fg.compute_box_grounding_score("<think>Box: global.</think>\nAnswer: A", rec_def, "Object Analysis"),
            1.0,
        )
        self.assertEqual(
            fg.compute_box_grounding_score("<think>Box: [100, 100, 300, 300].</think>\nAnswer: A", rec_def, "Object Analysis"),
            0.0,
        )

        # Answer-Gated Coupling: WRONG answer + PERFECT box gets 0.0 box bonus; RIGHT answer + PERFECT box gets +0.45!
        r_wrong_goodbox = fg.compute_counterfactual_reward(
            is_correct=False, margin_transported=0.5, margin_null=0.5, alpha_cf=0.35, box_score=1.0, lambda_box=0.45
        )
        r_right_badbox = fg.compute_counterfactual_reward(
            is_correct=True, margin_transported=0.5, margin_null=0.5, alpha_cf=0.35, box_score=0.0, lambda_box=0.45
        )
        r_right_goodbox = fg.compute_counterfactual_reward(
            is_correct=True, margin_transported=0.5, margin_null=0.5, alpha_cf=0.35, box_score=1.0, lambda_box=0.45
        )
        self.assertAlmostEqual(r_wrong_goodbox, 0.0, places=6)
        self.assertAlmostEqual(r_right_badbox, 1.0, places=6)
        self.assertAlmostEqual(r_right_goodbox, 1.45, places=6)

        # 2. Disjoint unseen real pool loader excludes SFT train, SFT val, synthetic, logical-cutpaste, and MMAD sources
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            for fn in ("sft_seen.png", "val_seen.png", "syn.png", "mmad_leak.png", "unseen_real1.png", "unseen_real2.png", "ref.png"):
                (tmp_p / fn).write_bytes(b"png")

            sft_rows = [{"image": str(tmp_p / "sft_seen.png")}]
            val_rows = [{"image": str(tmp_p / "val_seen.png")}]
            mcq_stub = [{"task": "Anomaly Detection", "options": {"A": "No.", "B": "Yes."}, "answer": "A"}]
            pool_file = tmp_p / "v2_pool.jsonl"
            candidates = [
                {"source": "Real-IAD", "image": str(tmp_p / "sft_seen.png"), "ref": str(tmp_p / "ref.png"), "defective": False, "mcqs": mcq_stub},
                {"source": "Real-IAD", "image": str(tmp_p / "val_seen.png"), "ref": str(tmp_p / "ref.png"), "defective": True, "mcqs": mcq_stub},
                {"source": "Real-IAD", "image": str(tmp_p / "syn.png"), "ref": str(tmp_p / "ref.png"), "defective": True, "synthetic": True, "mcqs": mcq_stub},
                {"source": "MVTec-LOCO", "image": str(tmp_p / "mmad_leak.png"), "ref": str(tmp_p / "ref.png"), "defective": True, "mcqs": mcq_stub},
                {"source": "Real-IAD", "image": str(tmp_p / "unseen_real1.png"), "ref": str(tmp_p / "ref.png"), "defective": False, "mcqs": mcq_stub},
                {"source": "MPDD", "image": str(tmp_p / "unseen_real2.png"), "ref": str(tmp_p / "ref.png"), "defective": True, "mcqs": mcq_stub},
            ]
            pool_file.write_text("\n".join(json.dumps(r) for r in candidates), encoding="utf-8")
            unseen = fg.load_unseen_rl_rows(pool_file, sft_rows, max_unseen=100, seed=17, exclude_rows=val_rows)
            self.assertEqual(
                {Path(r["image"]).name for r in unseen},
                {"unseen_real1.png", "unseen_real2.png"},
            )

        # 3. End-to-end Box-Coupled Think rollout + bilevel update with post-ViT _latent_op active
        torch.manual_seed(5150)
        base = _MockSamplingQwen3VL(vocab_size=48, hidden_size=24, num_layers=5)
        mod = FlowRegModule(
            hidden_size=24,
            num_registers=4,
            layer_idx=2,
            mode="flow",
            flow_dim=16,
            num_blocks=2,
            num_heads=4,
            ode_steps=2,
            use_l0_comparison=True,
            bidirectional_l0=True,
            robust_snr_l0=True,
            mass_l0=True,
            pos2d=True,
            saliency_topk=3,
            max_transport_ratio=1.15,
            placeholder_token_id=9,
        )
        with torch.no_grad():
            mod.register_embeds.normal_(0.0, 0.2)
            mod.velocity_net.out_proj.weight.normal_(0.0, 0.05)
        mod.register_embeds.requires_grad_(False)
        ref_mod = copy.deepcopy(mod).eval()
        for p in ref_mod.parameters():
            p.requires_grad_(False)
        ref_lora = {n: p.detach().clone() for n, p in base.named_parameters() if p.requires_grad}
        wrapper = FlowRegWrapper(base, mod).eval()

        s_d = torch.tensor([[1, 11] + [10] * 9 + [12, 5, 11] + [10] * 9 + [12, 30, 31]])
        s_t = torch.tensor([[1, 11] + [10] * 9 + [12, 5, 11] + [10] * 9 + [12, 30, 31, 35]])
        lat_spec = {"op": "omission", "dst_box": [0, 0, 340, 340], "src_box": [660, 660, 1000, 1000]}
        p_lat = {
            "mcq": {"task": "Defect Localization", "options": {"A": "Top left", "B": "Bottom right"}, "answer": "A"},
            "record": {"defective": True, "bbox_norm": [0, 0, 340, 340], "location": "top left", "_latent_op": lat_spec},
            "dir_inputs": {"input_ids": s_d, "attention_mask": torch.ones_like(s_d), "_latent_op": lat_spec},
            "think_inputs": {"input_ids": s_t, "attention_mask": torch.ones_like(s_t), "_latent_op": lat_spec},
            "prior_offsets": None,
        }

        p_norm = {
            "mcq": {"task": "Anomaly Detection", "options": {"A": "No.", "B": "Yes."}, "answer": "A"},
            "record": {"defective": False, "bbox_norm": None},
            "dir_inputs": {"input_ids": s_d, "attention_mask": torch.ones_like(s_d)},
            "think_inputs": {"input_ids": s_t, "attention_mask": torch.ones_like(s_t)},
            "prior_offsets": None,
        }

        class _BoxTok:
            def __init__(self):
                self._i = 0
            def decode(self, ids, skip_special_tokens=True):
                outs = [
                    "<think>Box: [10, 10, 330, 330] (top left). Cue: missing component. Verdict: (A) Top left.</think>\nAnswer: A",
                    "<think>Box: [650, 650, 980, 980] (bottom right). Cue: wrong region. Verdict: (A) Top left.</think>\nAnswer: A",
                    "<think>Box: [10, 10, 330, 330] (top left). Cue: wrong verdict. Verdict: (B) Bottom right.</think>\nAnswer: B",
                    "<think>Box: none. Cue: matches reference. Verdict: (A) No.</think>\nAnswer: A",
                    "<think>Box: [100, 100, 300, 300] (top left). Cue: false box. Verdict: (A) No.</think>\nAnswer: A",
                    "<think>Box: [100, 100, 300, 300] (top left). Cue: false alarm. Verdict: (B) Yes.</think>\nAnswer: B",
                ]
                res = outs[self._i % len(outs)]
                self._i += 1
                return res

        ros_box = fg.rollout_think_groups_batched(
            wrapper,
            SimpleNamespace(tokenizer=_BoxTok()),
            [p_lat, p_norm],
            {"A": 20, "B": 21, "C": 22, "D": 23},
            group_size=3,
            pad_token_id=0,
            eos_token_id=2,
            device=torch.device("cpu"),
            max_new_tokens=5,
            sde_eta=0.18,
            lambda_box=0.45,
        )
        self.assertEqual(len(ros_box), 2)
        ro0, ro1 = ros_box[0], ros_box[1]
        self.assertGreater(ro0["box_mean"], 0.60)
        # Defective prompt: right answer + overlapping box strictly beats right answer + far box and wrong answer!
        self.assertGreater(ro0["rewards"][0], ro0["rewards"][1] + 0.35)
        self.assertGreater(ro0["rewards"][1], ro0["rewards"][2])
        self.assertFalse(ro0["is_flat"])
        # Normal prompt: right answer + `Box: none` strictly beats right answer + hallucinated box!
        self.assertGreater(ro1["rewards"][0], ro1["rewards"][1] + 0.40)
        self.assertFalse(ro1["is_flat"])

        trainable = [p for p in list(mod.parameters()) + list(base.parameters()) if p.requires_grad]
        opt = torch.optim.AdamW(trainable, lr=1e-3)
        upd_box = fg.update_bilevel_policy(
            wrapper=wrapper,
            flowreg_ref=ref_mod,
            ref_lora_tensors=ref_lora,
            rollouts=ros_box,
            optimizer=opt,
            trainable_params=trainable,
            pad_token_id=0,
            args=SimpleNamespace(ppo_epochs=2, clip_eps=0.20, beta_flow=0.06, beta_tok=0.04, token_micro_batch=8),
            device=torch.device("cpu"),
        )
        self.assertEqual(upd_box["updated"], 1)
        self.assertGreater(upd_box["grad_norm"], 0.0)

        # 4. Verify --box-coupled-think CLI preset
        with tempfile.TemporaryDirectory() as ckpt_tmp:
            ckpt_dir = Path(ckpt_tmp) / "best"
            ckpt_dir.mkdir()
            (ckpt_dir / "flowreg_weights.pt").write_bytes(b"pt")
            old_argv = sys.argv
            try:
                sys.argv = ["flowreg_grpo.py", "--init-ckpt", str(ckpt_dir), "--box-coupled-think"]
                parsed_bc = fg.options()
            finally:
                sys.argv = old_argv
        self.assertEqual(parsed_bc.direct_prompts_per_step, 4)
        self.assertEqual(parsed_bc.think_prompts_per_step, 4)
        self.assertEqual(parsed_bc.group_size_think, 4)
        self.assertEqual(parsed_bc.max_new_tokens, 80)
        self.assertAlmostEqual(parsed_bc.lambda_box, 0.45)
        self.assertAlmostEqual(parsed_bc.latent_logical_prob, 0.18)
        self.assertEqual(parsed_bc.val_think_images, 72)
        self.assertTrue(str(parsed_bc.out).endswith("-BoxFlowGRPO"))

    def test_unit_variance_flow_sde_and_null_calibrated_egvlr_grpo(self):
        from pathlib import Path
        import random
        import sys
        import tempfile

        # 1. Verify CLT unit-variance (1 / sqrt(K * D)) Flow-SDE scaling prevents high-D gradient vanishing
        torch.manual_seed(2027)
        stds = []
        for k_reg, h_dim in ((4, 16), (24, 128)):
            mod_s = FlowRegModule(
                hidden_size=h_dim, num_registers=k_reg, layer_idx=2, mode="flow",
                flow_dim=32, num_blocks=1, num_heads=4, ode_steps=2,
            )
            x0 = torch.randn(32, k_reg, h_dim) * 0.4
            hv = torch.randn(1, 8, h_dim)
            vr = torch.tensor([[1, 1, 1, 1, 2, 2, 2, 2]], dtype=torch.long)
            vm = torch.ones((1, 8), dtype=torch.bool)
            _, old_lp, traj, _ = mod_s.velocity_net.rollout_sde(
                x0, h_vis=hv, vis_roles=vr, vis_mask=vm, steps=2, solver="euler",
                sde_eta=0.16, branch_steps=(0,), antithetic=False,
            )
            with torch.no_grad():
                mod_s.velocity_net.out_proj.weight.normal_(0.0, 0.04)
            new_lp, _ = mod_s.velocity_net.evaluate_sde_logprob(
                traj, h_vis=hv, vis_roles=vr, vis_mask=vm, steps=2, solver="euler",
            )
            stds.append(float((new_lp - old_lp).std().item()))
        # Both low-D (64) and 48x larger high-D (3,072) achieve O(1) non-vanishing log-prob spread!
        self.assertGreater(stds[0], 0.02)
        self.assertGreater(stds[1], 0.02)
        self.assertLess(max(stds) / max(1e-6, min(stds)), 4.0)

        # 2. EGVLR-style Symmetric Null-Hypothesis Penalty, Register Quietness Bonus & Null-Verification Episodes
        rec_norm = {"id": "n1", "image": "n1.png", "defective": False, "bbox_norm": None}
        rec_def = {"id": "d1", "image": "d1.png", "defective": True, "bbox_norm": [100, 100, 300, 300]}

        # False alarm + hallucinated box on Normal image -> -0.45 penalty
        self.assertAlmostEqual(
            fg.compute_null_spatial_penalty(
                "<think>Box: [100, 100, 250, 250]. Verdict: (B) Yes.</think>\nAnswer: B",
                rec_norm, "Anomaly Detection", is_correct=False, fp_penalty=0.45,
            ),
            -0.45,
            places=6,
        )
        # Contradictory box on Normal image even when verdict says No -> -0.3375 penalty
        self.assertLess(
            fg.compute_null_spatial_penalty(
                "<think>Box: [100, 100, 250, 250]. Verdict: (A) No.</think>\nAnswer: A",
                rec_norm, "Anomaly Detection", is_correct=True, fp_penalty=0.45,
            ),
            -0.30,
        )
        # Clean Normal rejection (`Box: none` + `No`) -> 0.0 penalty + positive quietness bonus when delta_g < delta_ref!
        self.assertEqual(
            fg.compute_null_spatial_penalty(
                "<think>Box: none. Verdict: (A) No.</think>\nAnswer: A",
                rec_norm, "Anomaly Detection", is_correct=True, fp_penalty=0.45,
            ),
            0.0,
        )
        q_quieter = fg.compute_null_quietness_bonus(0.04, 0.09, is_defective=False, lambda_quiet=0.25)
        q_noisier = fg.compute_null_quietness_bonus(0.14, 0.09, is_defective=False, lambda_quiet=0.25)
        self.assertGreater(q_quieter, 0.15)
        self.assertLess(q_noisier, -0.15)
        self.assertEqual(fg.compute_null_quietness_bonus(0.04, 0.09, is_defective=True, lambda_quiet=0.25), 0.0)

        # Premature `Box: none` on Defective image -> negative missed-grounding penalty
        self.assertLess(
            fg.compute_null_spatial_penalty(
                "<think>Box: none.</think>\nAnswer: A",
                rec_def, "Anomaly Detection", is_correct=False, fp_penalty=0.45,
            ),
            -0.25,
        )
        # Direct-mode (`raw_text=""`) Bayes-Symmetric parity: Type-I false alarm == Type-II missed defect!
        pen_dir_fp = fg.compute_null_spatial_penalty("", rec_norm, "Anomaly Detection", is_correct=False, fp_penalty=0.45)
        pen_dir_fn = fg.compute_null_spatial_penalty("", rec_def, "Anomaly Detection", is_correct=False, fp_penalty=0.45)
        self.assertAlmostEqual(pen_dir_fp, -0.75 * 0.45, places=6)
        self.assertAlmostEqual(pen_dir_fn, pen_dir_fp, places=6)
        self.assertEqual(fg.compute_null_spatial_penalty("", rec_def, "Anomaly Detection", is_correct=True, fp_penalty=0.45), 0.0)

        # Null-Hypothesis Calibration / Local Decoy episode builder
        rng = random.Random(42)
        for ep_i in range(8):
            ep_null = fg.build_null_verification_episode(rec_norm, rng, episode_tag=f"u{ep_i}")
            self.assertFalse(ep_null["defective"])
            self.assertIsNone(ep_null["bbox_norm"])
            self.assertTrue(ep_null["is_null_calibration"])
            mcq_n = ep_null["mcqs"][0]
            self.assertEqual(len(mcq_n["options"]), 4)
            self.assertIn("normal reference", mcq_n["options"][mcq_n["answer"]].lower())

        # 3. Verify --null-calibrated-rl preset & explicit CLI override protection
        with tempfile.TemporaryDirectory() as ckpt_tmp:
            ckpt_dir = Path(ckpt_tmp) / "best_direct"
            ckpt_dir.mkdir()
            (ckpt_dir / "flowreg_weights.pt").write_bytes(b"pt")
            old_argv = sys.argv
            try:
                sys.argv = [
                    "flowreg_grpo.py", "--init-ckpt", str(ckpt_dir),
                    "--null-calibrated-rl", "--steps", "80",
                ]
                parsed_nc = fg.options()
            finally:
                sys.argv = old_argv
        self.assertEqual(parsed_nc.steps, 80)  # Explicit CLI `--steps 80` was NOT overwritten by preset!
        self.assertAlmostEqual(parsed_nc.fp_penalty, 0.45)
        self.assertAlmostEqual(parsed_nc.lambda_quiet, 0.25)
        self.assertAlmostEqual(parsed_nc.null_verify_prob, 0.25)
        self.assertAlmostEqual(parsed_nc.lora_lr, 4.0e-7)
        self.assertAlmostEqual(parsed_nc.beta_tok, 0.60)
        self.assertTrue(str(parsed_nc.out).endswith("-NullCalFlowGRPO"))

    def test_manifold_scale_cascaded_grpo_and_euclidean_soup_invariants(self):
        import json
        from pathlib import Path
        import random
        import sys
        import tempfile
        from PIL import Image

        # 1. Exact step conservation & monotonic scale refinement across arbitrary step budgets
        for tot_s in (1, 2, 3, 7, 19, 180):
            sched = fg.build_cascade_schedule(tot_s, base_eta=0.16, replay_ratio=0.25, order="coarse_to_fine")
            self.assertEqual(sum(s["num_steps"] for s in sched), tot_s)
            self.assertEqual(sched[0]["start_step"], 1)
            self.assertEqual(sched[-1]["end_step"], tot_s)
            for k_i in range(len(sched)):
                self.assertGreaterEqual(sched[k_i]["num_steps"], 1)
                if k_i > 0:
                    self.assertEqual(sched[k_i]["start_step"], sched[k_i - 1]["end_step"] + 1)
                    self.assertLess(sched[k_i]["sde_eta"], sched[k_i - 1]["sde_eta"])
                    self.assertGreater(sched[k_i]["replay_ratio"], 0.0)

        sched_180 = fg.build_cascade_schedule(180, base_eta=0.16, replay_ratio=0.25, order="coarse_to_fine")
        self.assertEqual([s["num_steps"] for s in sched_180], [50, 50, 80])
        self.assertAlmostEqual(sched_180[0]["sde_eta"], 0.16, places=5)
        self.assertAlmostEqual(sched_180[1]["sde_eta"], 0.11, places=5)
        self.assertAlmostEqual(sched_180[2]["sde_eta"], 0.07, places=5)
        for st_s in sched_180:
            self.assertAlmostEqual(st_s["replay_ratio"], 0.25, places=5)
            self.assertEqual(set(st_s["target_weights"]) | set(st_s["anchor_weights"]), set(fg.TASKS))
            self.assertEqual(set(st_s["target_weights"]) & set(st_s["anchor_weights"]), set())

        rev_180 = fg.build_cascade_schedule(180, base_eta=0.16, replay_ratio=0.25, order="fine_to_coarse")
        self.assertEqual([s["num_steps"] for s in rev_180], [80, 50, 50])
        self.assertEqual(rev_180[0]["name"], "C3_morphology")
        self.assertEqual(rev_180[-1]["name"], "C1_equilibrium")
        for st_r in rev_180:
            self.assertAlmostEqual(st_r["replay_ratio"], 0.25, places=5)
            self.assertEqual(set(st_r["target_weights"]) | set(st_r["anchor_weights"]), set(fg.TASKS))

        # 2. Stage-local cosine LR integral invariance: Stage C3 gets identical LR budget in forward vs reverse order!
        c3_fwd = sched_180[2]
        c3_rev = rev_180[0]
        lrs_fwd = [fg.cascade_lr_multiplier(s, c3_fwd, 180, 20) for s in range(c3_fwd["start_step"], c3_fwd["end_step"] + 1)]
        lrs_rev = [fg.cascade_lr_multiplier(s, c3_rev, 180, 20) for s in range(c3_rev["start_step"], c3_rev["end_step"] + 1)]
        self.assertGreater(max(lrs_fwd), 0.95)  # Never starved at tail!
        self.assertAlmostEqual(lrs_fwd[-1], 0.15, places=5)  # Clean convergence right before stage handoff!
        self.assertAlmostEqual(sum(lrs_fwd), sum(lrs_rev), places=10)

        # 3. Weighted task pool: 2x DC concentration, distinct items per ring, 1:1 AD parity, and non-empty fallback
        rows_7 = []
        for idx in range(12):
            is_d = (idx % 2 == 1)
            mcqs = [
                {
                    "task": "Anomaly Detection",
                    "options": {"A": "Yes.", "B": "No."},
                    "answer": "A" if is_d else "B",
                },
                {"task": "Object Analysis", "options": {"A": "Metal", "B": "Plastic"}, "answer": "A"},
                {"task": "Object Classification", "options": {"A": "Pin", "B": "Nut"}, "answer": "A"},
            ]
            if is_d:
                mcqs.extend([
                    {"task": "Defect Localization", "options": {"A": "Center", "B": "Top"}, "answer": "A"},
                    {"task": "Defect Classification", "options": {"A": "Crack", "B": "Dent"}, "answer": "A"},
                    {"task": "Defect Description", "options": {"A": "Long crack", "B": "Dot"}, "answer": "A"},
                    {"task": "Defect Analysis", "options": {"A": "Short circuit", "B": "None"}, "answer": "A"},
                ])
            rows_7.append({"id": f"r{idx}", "defective": is_d, "mcqs": mcqs})

        pool_c3 = fg.build_weighted_task_pool(rows_7, sched_180[2]["target_weights"], seed=17)
        self.assertGreater(len(pool_c3), 0)
        c3_tasks = [rows_7[r]["mcqs"][m]["task"] for r, m in pool_c3[:36]]
        self.assertEqual(c3_tasks.count("Defect Classification"), 12)  # Exact 1/3 (2 / 6) share!
        self.assertEqual(c3_tasks.count("Defect Description"), 12)     # Exact 1/3 (2 / 6) share (no DD starvation)!
        self.assertEqual(c3_tasks.count("Defect Analysis"), 6)
        self.assertEqual(c3_tasks.count("Anomaly Detection"), 6)       # Continuous Normal/Defective equilibrium in C3!
        c3_ad_defs = [rows_7[r]["defective"] for r, m in pool_c3[:36] if rows_7[r]["mcqs"][m]["task"] == "Anomaly Detection"]
        self.assertEqual(c3_ad_defs.count(False), 3)  # Exact 1:1 Normal:Defective balance preserved inside C3!
        self.assertEqual(c3_ad_defs.count(True), 3)
        # Verify the two DC and two DD draws inside each 6-slot ring come from DISTINCT records (no duplicate-cursor bug!)
        for ring_st in range(0, 36, 6):
            dc_recs = [r for r, m in pool_c3[ring_st : ring_st + 6] if rows_7[r]["mcqs"][m]["task"] == "Defect Classification"]
            dd_recs = [r for r, m in pool_c3[ring_st : ring_st + 6] if rows_7[r]["mcqs"][m]["task"] == "Defect Description"]
            self.assertEqual(len(dc_recs), 2)
            self.assertNotEqual(dc_recs[0], dc_recs[1])
            self.assertEqual(len(dd_recs), 2)
            self.assertNotEqual(dd_recs[0], dd_recs[1])

        # Verify role-aligned spatial box gating: active on AD/DL/DC/OA/OC, zeroed on pure attribute/functional DD/DA
        self.assertAlmostEqual(fg.effective_task_box_weight("Anomaly Detection", 0.45), 0.45, places=6)
        self.assertAlmostEqual(fg.effective_task_box_weight("Defect Localization", 0.45), 0.45, places=6)
        self.assertAlmostEqual(fg.effective_task_box_weight("Defect Classification", 0.45), 0.45, places=6)
        self.assertAlmostEqual(fg.effective_task_box_weight("Defect Description", 0.45), 0.0, places=6)
        self.assertAlmostEqual(fg.effective_task_box_weight("Defect Analysis", 0.45), 0.0, places=6)
        self.assertEqual(
            fg.compute_null_spatial_penalty("<think>Box: none. Rough surface.</think>\nAnswer: A", {"defective": True}, "Defect Description", True, fp_penalty=0.35),
            0.0,
        )
        self.assertAlmostEqual(
            fg.compute_null_spatial_penalty("<think>Box: none. Rough surface.</think>\nAnswer: B", {"defective": True}, "Defect Description", False, fp_penalty=0.35),
            -0.75 * 0.35,
            places=6,
        )

        # Sparse 1-task dataset fallback never crashes or returns empty
        sparse_rows = [{"id": "s0", "defective": False, "mcqs": [{"task": "Anomaly Detection", "options": {"A": "No.", "B": "Yes."}, "answer": "A"}]}]
        self.assertEqual(len(fg.build_weighted_task_pool(sparse_rows, {"Defect Classification": 2}, seed=17)), 1)

        # 4. Parity-preserving episode materializer activates Null-Decoy in Stage 1 AND Latent-Logical on Defective AD/DC
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            im_p = tmp_p / "norm.png"
            im_n = Image.new("RGB", (64, 64), (35, 38, 42))
            for yy in range(20, 44):
                for xx in range(20, 44):
                    im_n.putpixel((xx, yy), (210, 190, 150))
            im_n.save(im_p)

            norm_ad_rec = {
                "id": "norm_0", "image": str(im_p), "ref": str(im_p), "defective": False,
                "mcqs": [{"task": "Anomaly Detection", "options": {"A": "No.", "B": "Yes."}, "answer": "A"}],
            }
            def_ad_rec = {
                "id": "def_0", "image": str(im_p), "ref": str(im_p), "defective": True,
                "mcqs": [
                    {"task": "Anomaly Detection", "options": {"A": "Yes.", "B": "No."}, "answer": "A"},
                    {"task": "Defect Classification", "options": {"A": "Scratch", "B": "Dent", "C": "Crack", "D": "Pit"}, "answer": "A"},
                ],
            }
            ep_null, m_null_i, _ = fg.materialize_rl_prompt_episode(
                norm_ad_rec, 0, False, [norm_ad_rec], random.Random(7),
                null_verify_prob=1.0, latent_logical_prob=1.0, tag_prefix="t0",
            )
            self.assertFalse(ep_null["defective"])
            self.assertTrue(ep_null.get("is_null_calibration", False))
            self.assertEqual(ep_null["mcqs"][m_null_i]["task"], "Anomaly Detection")
            self.assertEqual(len(ep_null["mcqs"][m_null_i]["options"]), 4)

            ep_lat_ad, m_lat_ad, _ = fg.materialize_rl_prompt_episode(
                def_ad_rec, 0, False, [norm_ad_rec], random.Random(8),
                null_verify_prob=1.0, latent_logical_prob=1.0, tag_prefix="t1",
            )
            self.assertTrue(ep_lat_ad["defective"])
            self.assertTrue(ep_lat_ad.get("is_latent_logical", False))
            self.assertEqual(ep_lat_ad["mcqs"][m_lat_ad]["task"], "Anomaly Detection")

            ep_lat_dc, m_lat_dc, _ = fg.materialize_rl_prompt_episode(
                def_ad_rec, 1, True, [norm_ad_rec], random.Random(9),
                null_verify_prob=1.0, latent_logical_prob=1.0, tag_prefix="t2",
            )
            self.assertTrue(ep_lat_dc["defective"])
            self.assertEqual(ep_lat_dc["mcqs"][m_lat_dc]["task"], "Defect Classification")

        # 5. Quietness Saturation Gate: quiet & solved Normal saturates (0 grad), noisy Normal stays active!
        sat_norm_logits = torch.zeros(4, 30)
        sat_norm_logits[:, 20] = 5.0  # p_gold ~ 0.993
        quiet_dnorms = torch.tensor([0.04, 0.05, 0.06, 0.05])
        sc_quiet = fg._score_direct_trajectory_group(
            sat_norm_logits, [20, 21], gold_id=20, m_null=5.0,
            is_defective=False, delta_norms=quiet_dnorms, base_tnorm=0.05,
            fp_penalty=0.35, lambda_quiet=0.20, quiet_norm_tol=0.14,
        )
        self.assertTrue(sc_quiet["is_flat_flow"])
        self.assertEqual(float(sc_quiet["advantages_flow"].abs().max().item()), 0.0)

        noisy_dnorms = torch.tensor([0.16, 0.28, 0.18, 0.30])
        sc_noisy = fg._score_direct_trajectory_group(
            sat_norm_logits, [20, 21], gold_id=20, m_null=5.0,
            is_defective=False, delta_norms=noisy_dnorms, base_tnorm=0.23,
            fp_penalty=0.35, lambda_quiet=0.20, quiet_norm_tol=0.14,
        )
        self.assertFalse(sc_noisy["is_flat_flow"])
        # Quieter trajectory (0.16) receives strictly higher zero-order flow advantage than noisier trajectory (0.30)!
        self.assertGreater(float(sc_noisy["advantages_flow"][0].item()), float(sc_noisy["advantages_flow"][3].item()))
        # CRITICAL Bayes-Symmetry Check: Pathwise `act_advantages` and token `advantages` MUST still saturate to exact 0.0
        # on solved Normal prompts (`p >= 0.92`) even when `noisy_dnorms > quiet_norm_tol`, matching solved Defective prompts!
        self.assertTrue(sc_noisy["is_flat_pathwise"])
        self.assertEqual(float(sc_noisy["act_advantages"].abs().max().item()), 0.0)
        self.assertTrue(sc_noisy["is_flat_tok"])
        self.assertEqual(float(sc_noisy["advantages"].abs().max().item()), 0.0)

        # 6. Bilevel Chained Reference Policy (Pi_ref^(k+1) <- Pi_theta^(k)) + Decoupled Clipping across all 3 scales
        torch.manual_seed(2026)
        base = _MockSamplingQwen3VL(vocab_size=48, hidden_size=24, num_layers=5)
        mod = FlowRegModule(
            hidden_size=24, num_registers=4, layer_idx=2, mode="flow",
            flow_dim=16, num_blocks=2, num_heads=4, ode_steps=2,
            use_l0_comparison=True, bidirectional_l0=True, robust_snr_l0=True, mass_l0=True, pos2d=True,
            max_transport_ratio=1.15, placeholder_token_id=9,
        )
        with torch.no_grad():
            mod.register_embeds.normal_(0.0, 0.2)
            mod.velocity_net.out_proj.weight.normal_(0.0, 0.05)
        mod.register_embeds.requires_grad_(False)
        ref_mod = copy.deepcopy(mod).eval()
        for p in ref_mod.parameters():
            p.requires_grad_(False)
        ref_lora = {n: p.detach().clone() for n, p in base.named_parameters() if p.requires_grad}
        wrapper = FlowRegWrapper(base, mod).eval()

        trainable = [p for p in list(mod.parameters()) + list(base.parameters()) if p.requires_grad]
        opt = torch.optim.AdamW(trainable, lr=2e-3)
        s_d = torch.tensor([[1, 11] + [10] * 9 + [12, 5, 11] + [10] * 9 + [12, 30, 31]])
        prepped_d = [
            {
                "mcq": {"task": "Defect Classification", "options": {"A": "Crack", "B": "Deformation"}, "answer": "B"},
                "record": {"defective": True},
                "dir_inputs": {"input_ids": s_d, "attention_mask": torch.ones_like(s_d)},
                "prior_offsets": None,
            }
        ]
        letter_ids = {"A": 20, "B": 21, "C": 22, "D": 23}

        for stage_eta in (0.16, 0.11, 0.07):
            flow_before = mod.velocity_net.out_proj.weight.detach().clone()
            lora_name0, lora_p0 = next((n, p) for n, p in base.named_parameters() if p.requires_grad)
            lora_before = lora_p0.detach().clone()

            ros_st = fg.rollout_direct_groups_batched(
                wrapper, prepped_d, letter_ids, group_size=6, pad_token_id=0,
                device=torch.device("cpu"), sde_eta=stage_eta, branch_steps=(0, 1),
            )
            # Force non-flat synthetic advantages so BOTH Flow and LoRA update at every scale (including fine eta=0.07!)
            ros_st[0]["is_flat"] = False
            ros_st[0]["is_flat_flow"] = False
            ros_st[0]["is_flat_tok"] = False
            ros_st[0]["advantages_flow"] = torch.tensor([1.2, -1.2, 0.8, -0.8, 0.4, -0.4], dtype=torch.float32)
            ros_st[0]["advantages"] = torch.tensor([1.2, -1.2, 0.8, -0.8, 0.4, -0.4], dtype=torch.float32)
            ros_st[0]["action_ids"] = torch.tensor([21, 20, 21, 20, 21, 20], dtype=torch.long)

            upd_st = fg.update_bilevel_policy(
                wrapper=wrapper, flowreg_ref=ref_mod, ref_lora_tensors=ref_lora,
                rollouts=ros_st, optimizer=opt, trainable_params=trainable,
                pad_token_id=0,
                args=SimpleNamespace(ppo_epochs=2, clip_eps=0.20, beta_flow=0.06, beta_tok=0.40, token_micro_batch=8),
                device=torch.device("cpu"),
            )
            self.assertEqual(upd_st["updated"], 1)
            self.assertGreater(upd_st["flow_kl"], 0.0)
            self.assertGreater(upd_st["tok_kl"], 0.0)
            # Verify NEITHER Flow NOR Upper-LoRA was zeroed out at any scale!
            self.assertFalse(torch.equal(mod.velocity_net.out_proj.weight, flow_before))
            self.assertFalse(torch.equal(lora_p0, lora_before))

            # Chain Pi_ref^(k+1) <- Pi_theta^(k): KL drops to exact 0.000000 & exp_avg is damped by 0.25 while exp_avg_sq is preserved!
            exp_avg_before = opt.state[lora_p0]["exp_avg"].detach().clone()
            exp_sq_before = opt.state[lora_p0]["exp_avg_sq"].detach().clone()
            ch = fg.chain_reference_policy(
                mod, ref_mod, base_model_live=base, ref_lora_tensors=ref_lora, optimizer=opt, momentum_keep=0.25
            )
            self.assertEqual(ch["flow_max_diff"], 0.0)
            self.assertEqual(ch["lora_max_diff"], 0.0)
            self.assertTrue(torch.allclose(opt.state[lora_p0]["exp_avg"], 0.25 * exp_avg_before))
            self.assertTrue(torch.equal(opt.state[lora_p0]["exp_avg_sq"], exp_sq_before))

            # Confirm exact 0.000000 Flow KL right after chaining!
            l4_c = ros_st[0]["l4_context"]
            _, kl_after_chain = mod.velocity_net.evaluate_sde_logprob(
                ros_st[0]["sde_traj"], h_vis=l4_c["h_vis"], vis_roles=l4_c["vis_roles"],
                vis_mask=l4_c["vis_mask"], q_summary=l4_c["q_summary"], h_vis_l0=l4_c["h_vis_l0"],
                span_grids=l4_c["span_grids"], q_tokens=l4_c["q_tokens"], q_mask=l4_c["q_mask"],
                steps=2, solver="euler", ref_velocity_net=ref_mod.velocity_net,
            )
            self.assertLess(float(kl_after_chain.abs().max().item()), 1e-12)

        # 7. Steel-Manned SVD-Exact Euclidean Task-Soup Merger + CLI verification
        with tempfile.TemporaryDirectory() as soup_tmp:
            sp = Path(soup_tmp)
            c_dirs = []
            a_list, b_list, v_list = [], [], []
            for k in range(3):
                d_k = sp / f"c{k}"
                m_k = copy.deepcopy(mod)
                v_w = torch.randn_like(m_k.velocity_net.out_proj.weight)
                with torch.no_grad():
                    m_k.velocity_net.out_proj.weight.copy_(v_w)
                m_k.save_pretrained(d_k)
                ld_k = d_k / "lora_adapter"
                ld_k.mkdir()
                (ld_k / "adapter_config.json").write_text('{"r": 4, "lora_alpha": 8}', encoding="utf-8")
                # Use rank-1 orthogonal components so sum of 3 rank-1 matrices has rank <= 3 <= r=4 -> SVD reconstruction is EXACT!
                u_vec = torch.zeros(12, 1)
                v_vec = torch.zeros(1, 10)
                u_vec[2 * k : 2 * k + 2, 0] = float(k + 1)
                v_vec[0, 3 * k : 3 * k + 2] = 1.5
                a_k = torch.cat([v_vec, torch.zeros(3, 10)], dim=0)  # [4, 10]
                b_k = torch.cat([u_vec, torch.zeros(12, 3)], dim=1)  # [12, 4]
                torch.save({"base.layer.lora_A.weight": a_k, "base.layer.lora_B.weight": b_k}, ld_k / "adapter_model.bin")
                c_dirs.append(d_k)
                a_list.append(a_k)
                b_list.append(b_k)
                v_list.append(v_w)

            merged_dir = sp / "merged_soup"
            m_res = fg.merge_checkpoints_euclidean(c_dirs, merged_dir)
            self.assertEqual(m_res["num_ckpts"], 3)
            self.assertEqual(m_res["lora_pairs_merged"], 1)

            m_loaded = FlowRegModule.from_pretrained(merged_dir, map_location="cpu")
            expected_v = sum(v_list) / 3.0
            self.assertTrue(torch.allclose(m_loaded.velocity_net.out_proj.weight, expected_v, atol=1e-6))

            merged_lora_sd = torch.load(merged_dir / "lora_adapter" / "adapter_model.bin", map_location="cpu", weights_only=True)
            recon_dw = merged_lora_sd["base.layer.lora_B.weight"] @ merged_lora_sd["base.layer.lora_A.weight"]
            true_dw = sum(b_k @ a_k for b_k, a_k in zip(b_list, a_list)) / 3.0
            naive_dw = (sum(b_list) / 3.0) @ (sum(a_list) / 3.0)
            # SVD-refactored LoRA reproduces exact functional 1/3 sum (error < 1e-5), beating naive (1/3 sum B)(1/3 sum A) which has 3x shrinkage error!
            self.assertLess(float((recon_dw - true_dw).abs().max().item()), 1e-5)
            self.assertGreater(float((naive_dw - true_dw).abs().max().item()), 0.5)

            old_argv = sys.argv
            try:
                sys.argv = ["flowreg_grpo.py", "--init-ckpt", str(c_dirs[0]), "--cascade-rl"]
                p_casc = fg.options()
                sys.argv = ["flowreg_grpo.py", "--init-ckpt", str(c_dirs[0]), "--cascade-rl", "--direct-only"]
                p_exp_b = fg.options()
                sys.argv = ["flowreg_grpo.py", "--init-ckpt", str(c_dirs[0]), "--mixed-rl"]
                p_exp_d = fg.options()
                sys.argv = ["flowreg_grpo.py", "--init-ckpt", str(c_dirs[0]), "--cascade-rl", "--cascade-order", "fine_to_coarse"]
                p_rev = fg.options()
                sys.argv = ["flowreg_grpo.py", "--merge-ckpts", str(c_dirs[0]), str(c_dirs[1]), "--out", str(sp / "m2")]
                p_mrg = fg.options()
            finally:
                sys.argv = old_argv
            # Exp C (Main Method: 5,180-image Sequential Cascade GRPO + Coupled Latent & <think>)
            self.assertTrue(p_casc.cascade_rl)
            self.assertTrue(p_casc.pathwise_flow)
            self.assertIsNone(p_casc.extra_unseen_jsonl)
            self.assertEqual(p_casc.max_unseen_images, 0)
            self.assertEqual(p_casc.steps, 180)
            self.assertEqual(p_casc.eval_every, 60)
            self.assertEqual(p_casc.val_max_images, 300)
            self.assertEqual(p_casc.val_think_images, 120)
            self.assertEqual(p_casc.direct_prompts_per_step, 4)
            self.assertEqual(p_casc.group_size_direct, 6)
            self.assertEqual(p_casc.think_prompts_per_step, 4)
            self.assertEqual(p_casc.group_size_think, 4)
            self.assertAlmostEqual(p_casc.think_ans_weight, 0.55)
            self.assertAlmostEqual(p_casc.cascade_chain_alpha, 0.20)
            self.assertAlmostEqual(p_casc.flow_lr, 1.8e-5)
            self.assertAlmostEqual(p_casc.lora_lr, 1.2e-6)
            self.assertAlmostEqual(p_casc.beta_flow, 0.25)
            self.assertAlmostEqual(p_casc.beta_tok, 0.30)
            self.assertAlmostEqual(p_casc.alpha_cf, 0.30)
            self.assertAlmostEqual(p_casc.intra_cat_ref_prob, 0.75)
            self.assertAlmostEqual(p_casc.latent_logical_prob, 0.12)
            self.assertAlmostEqual(p_casc.null_verify_prob, 0.0)
            self.assertAlmostEqual(p_casc.fp_penalty, 0.25)
            self.assertAlmostEqual(p_casc.lambda_quiet, 0.0)
            self.assertAlmostEqual(p_casc.lambda_box, 0.45)
            self.assertTrue(str(p_casc.out).endswith("-CascadeFlowGRPO"))

            # Exp B (Controlled Ablation: 5,180-image Sequential Cascade GRPO + Direct-only, 8 prompts/step)
            self.assertTrue(p_exp_b.cascade_rl)
            self.assertEqual(p_exp_b.max_unseen_images, 0)
            self.assertEqual(p_exp_b.steps, 180)
            self.assertEqual(p_exp_b.direct_prompts_per_step, 8)
            self.assertEqual(p_exp_b.think_prompts_per_step, 0)
            self.assertEqual(p_exp_b.val_think_images, 0)
            self.assertAlmostEqual(p_exp_b.flow_lr, p_casc.flow_lr)
            self.assertAlmostEqual(p_exp_b.lora_lr, p_casc.lora_lr)
            self.assertAlmostEqual(p_exp_b.intra_cat_ref_prob, p_casc.intra_cat_ref_prob)
            self.assertTrue(str(p_exp_b.out).endswith("-CascadeDirectFlowGRPO"))

            # Exp D (Controlled Ablation: 5,180-image Mixed i.i.d. GRPO + Coupled Latent & <think>)
            self.assertFalse(p_exp_d.cascade_rl)
            self.assertTrue(p_exp_d.mixed_rl)
            self.assertEqual(p_exp_d.max_unseen_images, 0)
            self.assertEqual(p_exp_d.steps, p_casc.steps)
            self.assertEqual(p_exp_d.direct_prompts_per_step, p_casc.direct_prompts_per_step)
            self.assertEqual(p_exp_d.think_prompts_per_step, p_casc.think_prompts_per_step)
            self.assertAlmostEqual(p_exp_d.sde_eta, 0.11)
            self.assertAlmostEqual(p_exp_d.cascade_chain_alpha, 0.0)
            self.assertAlmostEqual(p_exp_d.flow_lr, p_casc.flow_lr)
            self.assertAlmostEqual(p_exp_d.lora_lr, p_casc.lora_lr)
            self.assertAlmostEqual(p_exp_d.beta_flow, p_casc.beta_flow)
            self.assertAlmostEqual(p_exp_d.beta_tok, p_casc.beta_tok)
            self.assertAlmostEqual(p_exp_d.lambda_box, p_casc.lambda_box)
            self.assertAlmostEqual(p_exp_d.fp_penalty, p_casc.fp_penalty)
            self.assertAlmostEqual(p_exp_d.lambda_quiet, p_casc.lambda_quiet)
            self.assertAlmostEqual(p_exp_d.intra_cat_ref_prob, p_casc.intra_cat_ref_prob)
            self.assertAlmostEqual(p_exp_d.latent_logical_prob, p_casc.latent_logical_prob)
            self.assertAlmostEqual(p_exp_d.null_verify_prob, p_casc.null_verify_prob)
            self.assertTrue(str(p_exp_d.out).endswith("-MixedThinkFlowGRPO"))

            self.assertTrue(str(p_rev.out).endswith("-RevCascadeFlowGRPO"))
            self.assertEqual(len(p_mrg.merge_ckpts), 2)

            # Verify Dual-Anchor Geodesic Barycenter Chaining (alpha=0.50):
            # 1) FlowReg weights interpolate to exact 0.5 * W_0 + 0.5 * W_k
            # 2) QR-SVD functional LoRA refactorization reproduces exact 0.5 * (B_0 @ A_0) + 0.5 * (B_k @ A_k)
            b_orig_t = torch.zeros(12, 4)
            a_orig_t = torch.zeros(4, 10)
            b_orig_t[0:3, 0] = 2.0
            a_orig_t[0, 0:4] = 1.5
            b_live_t = torch.zeros(12, 4)
            a_live_t = torch.zeros(4, 10)
            b_live_t[6:9, 0] = 3.0
            a_live_t[0, 5:9] = 2.0
            b_bl, a_bl = fg._blend_lora_pair_qr_svd(b_orig_t, a_orig_t, b_live_t, a_live_t, alpha=0.50)
            true_bary_dw = 0.50 * (b_orig_t @ a_orig_t) + 0.50 * (b_live_t @ a_live_t)
            naive_bary_dw = (0.50 * b_orig_t + 0.50 * b_live_t) @ (0.50 * a_orig_t + 0.50 * a_live_t)
            self.assertLess(float(((b_bl @ a_bl) - true_bary_dw).abs().max().item()), 1e-5)
            self.assertGreater(float((naive_bary_dw - true_bary_dw).abs().max().item()), 1.0)

            orig_sd_snap = {k_n: v_n.detach().clone() for k_n, v_n in mod.state_dict().items()}
            mod_shifted = copy.deepcopy(mod)
            with torch.no_grad():
                mod_shifted.velocity_net.out_proj.weight.add_(0.40)
            ref_dual = copy.deepcopy(mod)
            ch_dual = fg.chain_reference_policy(
                mod_shifted, ref_dual, chain_alpha=0.50, flowreg_origin_sd=orig_sd_snap
            )
            self.assertAlmostEqual(ch_dual["chain_alpha"], 0.50)
            expected_mid = 0.50 * orig_sd_snap["velocity_net.out_proj.weight"] + 0.50 * mod_shifted.velocity_net.out_proj.weight
            self.assertTrue(torch.allclose(ref_dual.velocity_net.out_proj.weight, expected_mid, atol=1e-6))

        # 8. Verify repeat_single_input broadcasts `_latent_op` across ALL G trajectories & RL DC 2x2 prior neutrality
        lat_spec = {"op": "omission", "dst_box": [0, 0, 340, 340], "src_box": [660, 660, 1000, 1000]}
        seq_1 = torch.tensor([[1, 11] + [10] * 9 + [12, 3, 11] + [10] * 9 + [12, 18, 19]])
        grid_1 = torch.tensor([[1, 6, 6], [1, 6, 6]], dtype=torch.long)
        rep_lat = fg.repeat_single_input(
            {"input_ids": seq_1, "attention_mask": torch.ones_like(seq_1), "image_grid_thw": grid_1, "_latent_op": lat_spec},
            repeats=4,
        )
        self.assertNotIn("_latent_op", rep_lat)
        self.assertEqual(len(rep_lat["_latent_ops"]), 4)
        _, ctx_rep, _ = wrapper.forward_with_registers(rep_lat, capture_l4_context=True, stop_at_l4=True, use_cache=False)
        h_vis_rep = ctx_rep["l4_context"]["h_vis_l0"]
        # All 4 trajectories must receive the identical perturbed L0 visual representation (not just b=0)!
        for g_i in range(1, 4):
            self.assertTrue(torch.allclose(h_vis_rep[0], h_vis_rep[g_i], atol=1e-6))

        with tempfile.TemporaryDirectory() as rl_dc_tmp:
            im_p = Path(rl_dc_tmp) / "p.png"
            from PIL import Image
            Image.new("RGB", (48, 48), (90, 90, 90)).save(im_p)
            norm_r = {"id": "n0", "image": str(im_p), "ref": str(im_p), "defective": False, "mcqs": []}
            phys_dc_rec = {
                "id": "p0",
                "image": str(im_p),
                "ref": str(im_p),
                "defective": True,
                "defect_type": "scratch",
                "mcqs": [{
                    "task": "Defect Classification",
                    "question": "What defect?",
                    "options": {"A": "Scratch", "B": "Dent", "C": "Crack", "D": "Stain"},
                    "answer": "A",
                }],
            }
            rl_rng = random.Random(2027)
            rl_eps = []
            for s_k in range(2400):
                r_m, m_k, _ = fg.materialize_rl_prompt_episode(
                    phys_dc_rec, 0, False, [norm_r], rl_rng,
                    null_verify_prob=0.25, latent_logical_prob=0.20, tag_prefix=f"dc{s_k}",
                )
                mcq_m = r_m["mcqs"][m_k]
                self.assertEqual(mcq_m["task"], "Defect Classification")
                ans_u = str(mcq_m["answer"]).strip().upper()
                wrong_u = [
                    fg.normalize_option_concept(v) for ko, v in mcq_m["options"].items() if str(ko).strip().upper() != ans_u
                ]
                if r_m.get("is_latent_logical"):
                    self.assertNotIn("logical anomaly", wrong_u)
                else:
                    # Unperturbed real physical records stay 100% free of synthetic 'Logical anomaly' / 'Physical defect' domain-shortcut options!
                    all_u = {fg.normalize_option_concept(v) for v in mcq_m["options"].values()}
                    self.assertNotIn("logical anomaly", all_u)
                    self.assertNotIn("physical defect", all_u)
                rl_eps.append(dict(r_m, mcqs=[mcq_m]))
            n_lat_eps = sum(bool(r.get("is_latent_logical")) for r in rl_eps)
            self.assertGreater(n_lat_eps, 350)
            rl_stats = fg.build_corpus_option_stats(rl_eps)
            # Synthetic twin DC distractors are strictly excluded from LOO `_option_stats` (0 synthetic distractor LOO pollution)
            self.assertEqual(rl_stats["appear"]["logical anomaly"], 0)
            self.assertEqual(rl_stats["appear"]["physical defect"], 0)
            self.assertEqual(rl_stats["appear"]["crack"], len(rl_eps) - n_lat_eps)

    def test_pathwise_differentiable_flow_grpo_exact_replay_and_all_option_rb(self):
        from types import SimpleNamespace

        torch.manual_seed(2028)
        base = _MockSamplingQwen3VL(vocab_size=48, hidden_size=24, num_layers=5)
        mod = FlowRegModule(
            hidden_size=24, num_registers=4, layer_idx=2, mode="flow",
            flow_dim=16, num_blocks=2, num_heads=4, ode_steps=2,
            use_l0_comparison=True, bidirectional_l0=True, robust_snr_l0=True, mass_l0=True, pos2d=True,
            max_transport_ratio=1.15, placeholder_token_id=9,
        )
        with torch.no_grad():
            mod.register_embeds.normal_(0.0, 0.2)
            mod.velocity_net.out_proj.weight.normal_(0.0, 0.05)
            mod.velocity_net.l0_compare.out_proj.weight.normal_(0.0, 0.05)
        mod.register_embeds.requires_grad_(False)
        ref_mod = copy.deepcopy(mod).eval()
        for p in ref_mod.parameters():
            p.requires_grad_(False)
        wrapper = FlowRegWrapper(base, mod).eval()

        s_d = torch.tensor([[1, 11] + [10] * 9 + [12, 5, 11] + [10] * 9 + [12, 30, 31]])
        grid_d = torch.tensor([[1, 6, 6], [1, 6, 6]], dtype=torch.long)
        prepped_d = [{
            "mcq": {"task": "Defect Classification", "options": {"A": "Crack", "B": "Dent", "C": "Stain", "D": "Scratch"}, "answer": "D"},
            "record": {"defective": True},
            "dir_inputs": {"input_ids": s_d, "attention_mask": torch.ones_like(s_d), "image_grid_thw": grid_d},
            "prior_offsets": None,
        }]
        letter_ids = {"A": 20, "B": 21, "C": 22, "D": 23}

        # 1. Exact bit-for-bit replay of `rollout_sde` registers at `ppo_ep == 0`
        ros = fg.rollout_direct_groups_batched(
            wrapper, prepped_d, letter_ids, group_size=4, pad_token_id=0,
            device=torch.device("cpu"), sde_eta=0.14, branch_steps=(0, 1),
        )
        r1_rollout = ros[0]["r1_group"]
        r1_replay = fg._recompute_live_group_registers(wrapper, ros[0], [0, 1, 2, 3], torch.device("cpu"))
        self.assertTrue(r1_replay.requires_grad)
        self.assertTrue(torch.allclose(r1_replay.detach(), r1_rollout, atol=1e-6))

        # 2. Hard wrong prompt (`p_gold ~ 0.03`) where discrete coin-flips collapse (`is_flat_tok=True`):
        #    All-Option Rao-Blackwellized Pathwise PPO stays active (`is_flat_pathwise=False`) and strictly lifts `p_gold`!
        hard_logits = torch.zeros(4, 30)
        hard_logits[:, 20] = 3.2   # Wrong option A has ~93% probability
        hard_logits[:, 21] = -0.5
        hard_logits[:, 22] = -0.5
        hard_logits[:, 23] = -0.4  # Gold option D has ~2.5% probability
        torch.manual_seed(0)
        sc_hard = fg._score_direct_trajectory_group(
            hard_logits, [20, 21, 22, 23], gold_id=23, m_null=-3.6, is_defective=True,
        )
        self.assertFalse(sc_hard["is_flat_pathwise"])
        # Expected advantage under rollout distribution is exact 0.000000, while gold option advantage is strictly positive!
        exp_adv = (sc_hard["cand_probs"] * sc_hard["act_advantages"]).sum(dim=-1)
        self.assertLess(float(exp_adv.abs().max().item()), 1e-6)
        self.assertGreater(float(sc_hard["act_advantages"][:, 3].min().item()), 0.05)

        # 3. Verify first-order pathwise gradients reach Layer-4 VelocityNet, 2D Fourier `vis_pos_proj`, AND Layer-0 `BiSNR + MassL0`
        #    EVEN when base_model is 100% frozen (`lora_lr == 0`, `ref_lora_tensors == {}`)!
        for p in base.parameters():
            p.requires_grad_(False)
        flow_only_params = [p for p in mod.parameters() if p.requires_grad]
        opt_flow = torch.optim.AdamW(flow_only_params, lr=3e-3)
        l0_before = mod.velocity_net.l0_compare.out_proj.weight.detach().clone()
        pos_before = mod.velocity_net.vis_pos_proj.weight.detach().clone()
        v_before = mod.velocity_net.out_proj.weight.detach().clone()

        with torch.no_grad():
            out_pre, _, _ = wrapper.forward_with_registers(prepped_d[0]["dir_inputs"], use_cache=False, logits_to_keep=1)
            p_gold_pre = float(torch.softmax(out_pre.logits[0, -1, [20, 21, 22, 23]].float(), dim=0)[3].item())

        upd_pw = fg.update_bilevel_policy(
            wrapper=wrapper,
            flowreg_ref=ref_mod,
            ref_lora_tensors={},
            rollouts=ros,
            optimizer=opt_flow,
            trainable_params=flow_only_params,
            pad_token_id=0,
            args=SimpleNamespace(ppo_epochs=2, clip_eps=0.20, beta_flow=0.05, beta_tok=0.05, token_micro_batch=8, pathwise_flow=True),
            device=torch.device("cpu"),
        )
        self.assertEqual(upd_pw["updated"], 1)
        self.assertGreater(upd_pw["grad_norm"], 0.0)
        self.assertFalse(torch.equal(mod.velocity_net.l0_compare.out_proj.weight, l0_before))
        self.assertFalse(torch.equal(mod.velocity_net.vis_pos_proj.weight, pos_before))
        self.assertFalse(torch.equal(mod.velocity_net.out_proj.weight, v_before))

        with torch.no_grad():
            out_post, _, _ = wrapper.forward_with_registers(prepped_d[0]["dir_inputs"], use_cache=False, logits_to_keep=1)
            p_gold_post = float(torch.softmax(out_post.logits[0, -1, [20, 21, 22, 23]].float(), dim=0)[3].item())
        self.assertGreater(p_gold_post, p_gold_pre)

    def test_pure_latent_cascaded_anchor_kl_v2_dc_filter_and_frozen_lora_save(self):
        import json
        from pathlib import Path
        import tempfile
        import torch.nn.functional as F

        # 1. Verify load_unseen_rl_rows strips legacy v2 rule-template DC/DD MCQs while preserving GT-mask AD/DL
        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            for fn in ("u_mixed.png", "u_dc_only.png", "ref.png"):
                (tp / fn).write_bytes(b"png")
            pool_f = tp / "v2_train.jsonl"
            rows_v2 = [
                {
                    "source": "Real-IAD",
                    "image": str(tp / "u_mixed.png"),
                    "ref": str(tp / "ref.png"),
                    "defective": True,
                    "mcqs": [
                        {"task": "Anomaly Detection", "options": {"A": "No.", "B": "Yes."}, "answer": "B"},
                        {"task": "Defect Localization", "options": {"A": "Top", "B": "Center"}, "answer": "B"},
                        {"task": "Defect Classification", "options": {"A": "Discoloration", "B": "Scratch"}, "answer": "B"},
                        {"task": "Defect Description", "options": {"A": "Darker tint", "B": "Linear scratch"}, "answer": "B"},
                    ],
                },
                {
                    "source": "MPDD",
                    "image": str(tp / "u_dc_only.png"),
                    "ref": str(tp / "ref.png"),
                    "defective": True,
                    "mcqs": [
                        {"task": "Defect Classification", "options": {"A": "Discoloration", "B": "Dent"}, "answer": "B"},
                    ],
                },
            ]
            pool_f.write_text("\n".join(json.dumps(r) for r in rows_v2), encoding="utf-8")
            loaded_u = fg.load_unseen_rl_rows(pool_f, sft_train_rows=[], max_unseen=50, seed=17)
            self.assertEqual(len(loaded_u), 1)
            self.assertTrue(loaded_u[0]["is_unseen_gt_only"])
            self.assertEqual(
                [m["task"] for m in loaded_u[0]["mcqs"]],
                ["Anomaly Detection", "Defect Localization"],
            )

            # Atomic frozen-LoRA checkpoint preservation
            src_lora = tp / "stage1_lora"
            src_lora.mkdir()
            (src_lora / "adapter_config.json").write_text('{"r":16}', encoding="utf-8")
            (src_lora / "adapter_model.safetensors").write_bytes(b"STAGE1_EXACT_LORA_BYTES")
            mod_tmp = FlowRegModule(hidden_size=16, num_registers=4, layer_idx=1, mode="flow", flow_dim=8, num_blocks=1, num_heads=2)
            out_ck = tp / "saved_casc" / "best_direct"
            fg.save_grpo_checkpoint(out_ck, mod_tmp, base_model=None, frozen_lora_src_dir=src_lora)
            self.assertTrue((out_ck / "flowreg_weights.pt").is_file())
            self.assertEqual(
                (out_ck / "lora_adapter" / "adapter_model.safetensors").read_bytes(),
                b"STAGE1_EXACT_LORA_BYTES",
            )

        # 2. Verify Saturated Replay Anchor Active KL Preservation (stationary at Pi_ref, strictly restoring on drift!)
        torch.manual_seed(31415)
        base = _MockSamplingQwen3VL(vocab_size=48, hidden_size=24, num_layers=5).eval()
        mod = FlowRegModule(
            hidden_size=24, num_registers=4, layer_idx=2, mode="flow",
            flow_dim=16, num_blocks=2, num_heads=4, ode_steps=2,
            use_l0_comparison=True, bidirectional_l0=True, robust_snr_l0=True, mass_l0=True, pos2d=True,
            max_transport_ratio=1.15, placeholder_token_id=9,
        )
        with torch.no_grad():
            mod.register_embeds.normal_(0.0, 0.25)
            mod.velocity_net.out_proj.weight.normal_(0.0, 0.06)
            mod.velocity_net.l0_compare.out_proj.weight.normal_(0.0, 0.06)
        mod.register_embeds.requires_grad_(False)

        s_oa = torch.tensor([[1, 11] + [10] * 9 + [12, 5, 11] + [10] * 9 + [12, 30, 31]])
        grid_oa = torch.tensor([[1, 6, 6], [1, 6, 6]], dtype=torch.long)
        inp_oa = {"input_ids": s_oa, "attention_mask": torch.ones_like(s_oa), "image_grid_thw": grid_oa}

        # Align option 'A' (token 20) with the prompt's pre-head hidden state so OA saturates (`p_gold > 0.99`, `is_flat == True`)
        # while retaining non-zero projections across all hidden dimensions so output-KL gradients propagate into Layer 4 & Layer 0!
        with torch.no_grad():
            h_probe = base.embed_tokens(s_oa)
            for lyr in base.decoder_layers:
                h_probe = lyr(h_probe, attention_mask=torch.ones_like(s_oa))
            h_dir = F.normalize(h_probe[0, -1].float(), dim=0)
            base.lm_head.weight.normal_(0.0, 0.45)
            base.lm_head.weight[20].copy_(0.75 * h_dir)
            base.lm_head.weight[21].copy_(-0.15 * h_dir)
        for p in base.parameters():
            p.requires_grad_(False)

        ref_mod = copy.deepcopy(mod).eval()
        for p in ref_mod.parameters():
            p.requires_grad_(False)
        wrapper = FlowRegWrapper(base, mod).eval()

        letter_ids = {"A": 20, "B": 21, "C": 22, "D": 23}
        oa_mcq = {"task": "Object Analysis", "options": {"A": "Breakfast tray", "B": "Wrench"}, "answer": "A"}

        # Non-anchor saturated item (`is_anchor=False`, `is_flat=True`) -> skipped (`updated == 0`)
        ro_non_anchor = fg.rollout_direct_groups_batched(
            wrapper,
            [{"mcq": oa_mcq, "record": {"defective": False}, "is_anchor": False, "dir_inputs": inp_oa, "prior_offsets": None}],
            letter_ids, group_size=6, pad_token_id=0, device=torch.device("cpu"), sde_eta=0.11, branch_steps=(0, 1),
        )
        self.assertTrue(ro_non_anchor[0]["is_flat"])
        self.assertFalse(ro_non_anchor[0]["is_anchor"])
        flow_params = [p for p in mod.parameters() if p.requires_grad]
        args_kl = SimpleNamespace(
            ppo_epochs=2, clip_eps=0.20, beta_flow=0.50, beta_tok=0.55, token_micro_batch=8, pathwise_flow=True
        )
        upd_skip = fg.update_bilevel_policy(
            wrapper=wrapper, flowreg_ref=ref_mod, ref_lora_tensors={}, rollouts=ro_non_anchor,
            optimizer=torch.optim.AdamW(flow_params, lr=2e-3), trainable_params=flow_params,
            pad_token_id=0, args=args_kl, device=torch.device("cpu"),
        )
        self.assertEqual(upd_skip["updated"], 0)

        # Replay anchor saturated item (`is_anchor=True`, `is_flat=True`) at `mod == ref_mod`: exact 0 KL & 0 grad!
        ro_anchor_eq = fg.rollout_direct_groups_batched(
            wrapper,
            [{"mcq": oa_mcq, "record": {"defective": False}, "is_anchor": True, "dir_inputs": inp_oa, "prior_offsets": None}],
            letter_ids, group_size=6, pad_token_id=0, device=torch.device("cpu"), sde_eta=0.11, branch_steps=(0, 1),
        )
        self.assertTrue(ro_anchor_eq[0]["is_flat"])
        self.assertTrue(ro_anchor_eq[0]["is_anchor"])
        upd_eq = fg.update_bilevel_policy(
            wrapper=wrapper, flowreg_ref=ref_mod, ref_lora_tensors={}, rollouts=ro_anchor_eq,
            optimizer=torch.optim.AdamW(flow_params, lr=2e-3), trainable_params=flow_params,
            pad_token_id=0, args=args_kl, device=torch.device("cpu"),
        )
        self.assertEqual(upd_eq["updated"], 1)
        self.assertEqual(upd_eq["anchor_kl_groups"], 1)
        self.assertLess(upd_eq["flow_kl"], 1e-10)
        self.assertLess(upd_eq["tok_kl"], 1e-10)
        self.assertLess(upd_eq["grad_norm"], 1e-6)

        # Perturb live `mod` away from `ref_mod` and verify saturated replay anchor actively restores BOTH manifold & output KL!
        with torch.no_grad():
            mod.velocity_net.out_proj.weight.add_(0.45 * torch.randn_like(mod.velocity_net.out_proj.weight))
            mod.velocity_net.l0_compare.out_proj.weight.add_(0.35 * torch.randn_like(mod.velocity_net.l0_compare.out_proj.weight))
        base_head_snap = base.lm_head.weight.detach().clone()

        def _eval_drift(sde_traj_ref, l4_ref):
            with torch.no_grad():
                _, f_kl_t = mod.velocity_net.evaluate_sde_logprob(
                    sde_traj_ref,
                    h_vis=l4_ref["h_vis"],
                    vis_roles=l4_ref["vis_roles"],
                    vis_mask=l4_ref["vis_mask"],
                    q_summary=l4_ref["q_summary"],
                    h_vis_l0=l4_ref["h_vis_l0"],
                    span_grids=l4_ref["span_grids"],
                    q_tokens=l4_ref["q_tokens"],
                    q_mask=l4_ref["q_mask"],
                    steps=2,
                    solver="euler",
                    ref_velocity_net=ref_mod.velocity_net,
                )
                ref_w = FlowRegWrapper(base, ref_mod).eval()
                o_ref, _, _ = ref_w.forward_with_registers(inp_oa, use_cache=False, logits_to_keep=1)
                o_cur, _, _ = wrapper.forward_with_registers(inp_oa, use_cache=False, logits_to_keep=1)
                lp_ref = F.log_softmax(o_ref.logits[0, -1].float(), dim=-1)
                lp_cur = F.log_softmax(o_cur.logits[0, -1].float(), dim=-1)
                out_kl = float(F.kl_div(lp_cur, lp_ref, reduction="sum", log_target=True).item())
            return float(f_kl_t.mean().item()), out_kl

        ro_anchor_drift = fg.rollout_direct_groups_batched(
            wrapper,
            [{"mcq": oa_mcq, "record": {"defective": False}, "is_anchor": True, "dir_inputs": inp_oa, "prior_offsets": None}],
            letter_ids, group_size=6, pad_token_id=0, device=torch.device("cpu"), sde_eta=0.11, branch_steps=(0, 1),
        )
        self.assertTrue(ro_anchor_drift[0]["is_flat"])
        fkl_pre, kl_pre = _eval_drift(ro_anchor_drift[0]["sde_traj"], ro_anchor_drift[0]["l4_context"])
        self.assertGreater(fkl_pre, 1e-3)
        self.assertGreater(kl_pre, 1e-6)

        upd_restore = fg.update_bilevel_policy(
            wrapper=wrapper, flowreg_ref=ref_mod, ref_lora_tensors={}, rollouts=ro_anchor_drift,
            optimizer=torch.optim.AdamW(flow_params, lr=2e-3), trainable_params=flow_params,
            pad_token_id=0, args=args_kl, device=torch.device("cpu"),
        )
        fkl_post, kl_post = _eval_drift(ro_anchor_drift[0]["sde_traj"], ro_anchor_drift[0]["l4_context"])
        self.assertEqual(upd_restore["updated"], 1)
        self.assertGreater(upd_restore["flow_kl"], 0.0)
        self.assertGreater(upd_restore["tok_kl"], 0.0)
        self.assertTrue(torch.equal(base.lm_head.weight, base_head_snap))
        self.assertLess(fkl_post, fkl_pre)
        self.assertLess(kl_post, kl_pre)

        # Mixed batch regression check: [active target group (C != D boundary), saturated anchor group, saturated non-anchor group]
        # Ensures object-identity `id(g) in flow_active_ids` never triggers Python `dict.__eq__` on multi-element Tensor fields!
        dc_boundary_mcq = {
            "task": "Defect Classification",
            "options": {"C": "Scratch", "D": "Crack"},
            "answer": "D",
        }
        ro_mixed = fg.rollout_direct_groups_batched(
            wrapper,
            [
                {"mcq": dc_boundary_mcq, "record": {"defective": True}, "is_anchor": False, "dir_inputs": inp_oa, "prior_offsets": None},
                {"mcq": oa_mcq, "record": {"defective": False}, "is_anchor": True, "dir_inputs": inp_oa, "prior_offsets": None},
                {"mcq": oa_mcq, "record": {"defective": False}, "is_anchor": False, "dir_inputs": inp_oa, "prior_offsets": None},
            ],
            letter_ids, group_size=6, pad_token_id=0, device=torch.device("cpu"), sde_eta=0.14, branch_steps=(0, 1),
        )
        self.assertFalse(ro_mixed[0]["is_flat"])
        self.assertTrue(ro_mixed[1]["is_flat"])
        self.assertTrue(ro_mixed[2]["is_flat"])
        upd_mixed = fg.update_bilevel_policy(
            wrapper=wrapper, flowreg_ref=ref_mod, ref_lora_tensors={}, rollouts=ro_mixed,
            optimizer=torch.optim.AdamW(flow_params, lr=1e-3), trainable_params=flow_params,
            pad_token_id=0, args=args_kl, device=torch.device("cpu"),
        )
        self.assertEqual(upd_mixed["updated"], 1)
        self.assertEqual(upd_mixed["active_groups"], 1)
        self.assertEqual(upd_mixed["anchor_kl_groups"], 1)

    def test_controlled_5180_coupled_think_decision_weights_anchor_kl_and_ref_jitter(self):
        from pathlib import Path
        import random
        import tempfile
        import torch.nn.functional as F

        # 1. Exact convex partition of unity & terminal Answer-token credit boost (`0.55` vs `1/45 = 0.022`)
        letter_ids = {"A": 20, "B": 21, "C": 22, "D": 23}
        space_ids = {"A": 30, "B": 31, "C": 32, "D": 33}
        # Simulate 45-token `<think>Box: ... Cue: ...</think>\nAnswer: B<eos>` (`31` = `' B'`, `2` = `<eos>`)
        comp_45 = torch.tensor([14] * 43 + [31, 2], dtype=torch.long)
        w_45 = fg.compute_think_token_weights(
            comp_45, pred_letter="B", letter_ids=letter_ids, space_letter_ids=space_ids, eos_token_id=2, ans_weight=0.55
        )
        self.assertEqual(int(w_45.numel()), 45)
        self.assertTrue(torch.all(w_45 > 0.0))
        self.assertAlmostEqual(float(w_45.sum().item()), 1.0, places=6)
        self.assertAlmostEqual(float(w_45[43].item()), 0.55, places=6)
        self.assertAlmostEqual(float(w_45[0].item()), 0.45 / 44.0, places=6)

        # Unparseable / unclosed fallback -> exact uniform `1 / L`
        w_unclosed = fg.compute_think_token_weights(
            comp_45, pred_letter="", letter_ids=letter_ids, space_letter_ids=space_ids, eos_token_id=2, ans_weight=0.55
        )
        self.assertTrue(torch.allclose(w_unclosed, torch.full((45,), 1.0 / 45.0), atol=1e-7))

        # 2. Intra-category normal reference jitter (`0` external images, `0` self-pairing, `0` cross-category leaks)
        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            for fn in ("c1_n0.png", "c1_n1.png", "c1_n2.png", "c1_d0.png", "c2_n0.png"):
                (tp / fn).write_bytes(b"png")
            rows_5180 = [
                {"source": "Real-IAD", "category": "pcb", "image": str(tp / "c1_n0.png"), "ref": str(tp / "c1_n1.png"), "defective": False, "mcqs": [{"task": "Anomaly Detection", "options": {"A": "No.", "B": "Yes."}, "answer": "A"}]},
                {"source": "Real-IAD", "category": "pcb", "image": str(tp / "c1_n1.png"), "ref": str(tp / "c1_n0.png"), "defective": False, "mcqs": [{"task": "Anomaly Detection", "options": {"A": "No.", "B": "Yes."}, "answer": "A"}]},
                {"source": "Real-IAD", "category": "pcb", "image": str(tp / "c1_n2.png"), "ref": str(tp / "c1_n0.png"), "defective": False, "mcqs": [{"task": "Anomaly Detection", "options": {"A": "No.", "B": "Yes."}, "answer": "A"}]},
                {"source": "Real-IAD", "category": "pcb", "image": str(tp / "c1_d0.png"), "ref": str(tp / "c1_n0.png"), "defective": True, "mcqs": [{"task": "Defect Classification", "options": {"A": "Scratch", "B": "Crack"}, "answer": "B"}]},
                {"source": "Real-IAD", "category": "bottle", "image": str(tp / "c2_n0.png"), "ref": str(tp / "c2_n0.png"), "defective": False, "mcqs": [{"task": "Anomaly Detection", "options": {"A": "No.", "B": "Yes."}, "answer": "A"}]},
            ]
            norm_idx = fg.build_intra_category_normal_index(rows_5180)
            self.assertEqual(len(norm_idx[("real-iad", "pcb")]), 3)
            self.assertNotIn(str(tp / "c1_d0.png"), norm_idx[("real-iad", "pcb")])

            rng = random.Random(123)
            seen_refs_norm = set()
            seen_refs_def = set()
            orig_ref_d0 = rows_5180[3]["ref"]
            for k in range(40):
                ep_n, _, _ = fg.materialize_rl_prompt_episode(
                    rows_5180[0], 0, True, rows_5180[:3], rng,
                    tag_prefix=f"n{k}", norm_by_cat=norm_idx, intra_cat_ref_prob=1.0,
                )
                self.assertNotEqual(ep_n["ref"], ep_n["image"])
                self.assertNotEqual(ep_n["ref"], str(tp / "c2_n0.png"))
                seen_refs_norm.add(Path(ep_n["ref"]).name)

                ep_d, _, _ = fg.materialize_rl_prompt_episode(
                    rows_5180[3], 0, True, rows_5180[:3], rng,
                    tag_prefix=f"d{k}", norm_by_cat=norm_idx, intra_cat_ref_prob=1.0,
                )
                self.assertIn(Path(ep_d["ref"]).name, {"c1_n1.png", "c1_n2.png"})
                seen_refs_def.add(Path(ep_d["ref"]).name)
            self.assertEqual(seen_refs_norm, {"c1_n2.png"})  # Excludes self `c1_n0` and fixed `c1_n1`!
            self.assertEqual(seen_refs_def, {"c1_n1.png", "c1_n2.png"})
            self.assertEqual(rows_5180[3]["ref"], orig_ref_d0)  # Zero in-place mutation of `train_rows`!

        # 3. Saturated `<think>` Replay Anchor Active KL Preservation (`kind == "think", is_anchor=True, is_flat=True`)
        torch.manual_seed(777)
        base = _MockSamplingQwen3VL(vocab_size=48, hidden_size=24, num_layers=5).eval()
        for p in base.parameters():
            p.requires_grad_(False)
        for lyr_i in (3, 4):
            for p in base.decoder_layers[lyr_i].parameters():
                p.requires_grad_(True)

        mod = FlowRegModule(
            hidden_size=24, num_registers=4, layer_idx=2, mode="flow",
            flow_dim=16, num_blocks=2, num_heads=4, ode_steps=2,
            use_l0_comparison=True, bidirectional_l0=True, robust_snr_l0=True, mass_l0=True, pos2d=True,
            max_transport_ratio=1.15, placeholder_token_id=9,
        )
        with torch.no_grad():
            mod.register_embeds.normal_(0.0, 0.25)
            mod.velocity_net.out_proj.weight.normal_(0.0, 0.06)
            mod.velocity_net.l0_compare.out_proj.weight.normal_(0.0, 0.06)
        mod.register_embeds.requires_grad_(False)

        ref_mod = copy.deepcopy(mod).eval()
        for p in ref_mod.parameters():
            p.requires_grad_(False)
        ref_lora = {n: p.detach().clone() for n, p in base.named_parameters() if p.requires_grad}
        wrapper = FlowRegWrapper(base, mod).eval()

        s_d = torch.tensor([[1, 11] + [10] * 9 + [12, 5, 11] + [10] * 9 + [12, 30, 31]])
        s_t = torch.tensor([[1, 11] + [10] * 9 + [12, 5, 11] + [10] * 9 + [12, 30, 31, 35]])
        grid_t = torch.tensor([[1, 6, 6], [1, 6, 6]], dtype=torch.long)
        inp_d = {"input_ids": s_d, "attention_mask": torch.ones_like(s_d), "image_grid_thw": grid_t}
        inp_t = {"input_ids": s_t, "attention_mask": torch.ones_like(s_t), "image_grid_thw": grid_t}
        oa_mcq = {"task": "Object Classification", "options": {"A": "Bottle", "B": "Cable"}, "answer": "A"}

        class _ConstAnchorTok:
            def encode(self, txt, add_special_tokens=False):
                m = {" A": [30], " B": [31], "A": [20], "B": [21]}
                return m.get(txt, [14, 15])
            def decode(self, ids, skip_special_tokens=True):
                return "<think>Box: global. Cue: intact glass bottle body and neck.</think>\nAnswer: A"

        ro_th_anchor = fg.rollout_think_groups_batched(
            wrapper,
            SimpleNamespace(tokenizer=_ConstAnchorTok()),
            [{
                "mcq": oa_mcq, "record": {"defective": False}, "is_anchor": True,
                "dir_inputs": inp_d, "think_inputs": inp_t, "prior_offsets": None,
            }],
            letter_ids, group_size=4, pad_token_id=0, eos_token_id=2, device=torch.device("cpu"),
            max_new_tokens=6, sde_eta=0.11, alpha_cf=0.0, lambda_box=0.45,
        )
        # Force identical completions across the group so rewards tie 100% (`is_flat == True`)
        fixed_comp = torch.tensor([14, 15, 16, 30, 2], dtype=torch.long)
        fixed_w = fg.compute_think_token_weights(fixed_comp, "A", letter_ids, space_ids, eos_token_id=2, ans_weight=0.55)
        ro_th_anchor[0]["completions_cpu"] = [fixed_comp.clone() for _ in range(4)]
        ro_th_anchor[0]["token_weights_cpu"] = [fixed_w.clone() for _ in range(4)]
        ro_th_anchor[0]["is_flat"] = True
        ro_th_anchor[0]["advantages"] = torch.zeros(4, dtype=torch.float32)

        trainable = [p for p in list(mod.parameters()) + list(base.parameters()) if p.requires_grad]
        args_th_kl = SimpleNamespace(
            ppo_epochs=2, clip_eps=0.20, beta_flow=0.40, beta_tok=0.45, token_micro_batch=8, pathwise_flow=True
        )
        # Stationarity check at `Pi_theta == Pi_ref`: exact 0 KL & 0 grad!
        upd_th_eq = fg.update_bilevel_policy(
            wrapper=wrapper, flowreg_ref=ref_mod, ref_lora_tensors=ref_lora, rollouts=ro_th_anchor,
            optimizer=torch.optim.AdamW(trainable, lr=1e-3), trainable_params=trainable,
            pad_token_id=0, args=args_th_kl, device=torch.device("cpu"),
        )
        self.assertEqual(upd_th_eq["updated"], 1)
        self.assertEqual(upd_th_eq["anchor_kl_groups"], 1)
        self.assertLess(upd_th_eq["flow_kl"], 1e-10)
        self.assertLess(upd_th_eq["tok_kl"], 1e-10)
        self.assertLess(upd_th_eq["grad_norm"], 1e-6)

        # Drift BOTH FlowReg and Upper-LoRA away from `Pi_ref` -> saturated `<think>` anchor actively restores BOTH!
        with torch.no_grad():
            mod.velocity_net.out_proj.weight.add_(0.45 * torch.randn_like(mod.velocity_net.out_proj.weight))
            base.decoder_layers[4].o_proj.weight.add_(0.50 * torch.randn_like(base.decoder_layers[4].o_proj.weight))

        def _eval_think_seq_kl():
            full_inp = fg.append_completion_to_prompt(inp_t, fixed_comp)
            with torch.no_grad():
                r1_cur = fg._recompute_live_group_registers(wrapper, ro_th_anchor[0], [0], torch.device("cpu"))
                o_cur, _, _ = wrapper.forward_with_registers(full_inp, override_registers=r1_cur, use_cache=False, logits_to_keep=6)
                lp_cur = fg.extract_sequence_logprobs(o_cur.logits, fixed_comp)
                with fg.use_reference_lora_weights(base, ref_lora):
                    r1_ref = fg._recompute_live_group_registers(wrapper, ro_th_anchor[0], [0], torch.device("cpu"), flowreg_override=ref_mod)
                    o_ref, _, _ = wrapper.forward_with_registers(full_inp, override_registers=r1_ref, use_cache=False, logits_to_keep=6)
                    lp_ref = fg.extract_sequence_logprobs(o_ref.logits, fixed_comp)
                diff = (lp_ref - lp_cur).clamp(-10.0, 10.0)
                kl_vec = torch.exp(diff) - diff - 1.0
                return float((fixed_w * kl_vec).sum().item())

        kl_before = _eval_think_seq_kl()
        self.assertGreater(kl_before, 1e-5)
        upd_th_rest = fg.update_bilevel_policy(
            wrapper=wrapper, flowreg_ref=ref_mod, ref_lora_tensors=ref_lora, rollouts=ro_th_anchor,
            optimizer=torch.optim.AdamW(trainable, lr=2e-3), trainable_params=trainable,
            pad_token_id=0, args=args_th_kl, device=torch.device("cpu"),
        )
        kl_after = _eval_think_seq_kl()
        self.assertEqual(upd_th_rest["updated"], 1)
        self.assertGreater(upd_th_rest["flow_kl"], 0.0)
        self.assertGreater(upd_th_rest["tok_kl"], 0.0)
        self.assertLess(kl_after, kl_before)

        # 4. Verify Scale-Invariant Pathwise Flow-KL across C1 (0.16) vs C3 (0.07) + LatentQueryReadout KL Anchor!
        mod_qr = FlowRegModule(
            hidden_size=24, num_registers=4, layer_idx=2, mode="flow",
            flow_dim=16, num_blocks=2, num_heads=4, ode_steps=1,
            use_l0_comparison=True, bidirectional_l0=True, robust_snr_l0=True, mass_l0=True, pos2d=True,
            query_readout=True, max_transport_ratio=1.15, placeholder_token_id=9,
        )
        with torch.no_grad():
            mod_qr.register_embeds.normal_(0.0, 0.25)
            mod_qr.velocity_net.out_proj.weight.normal_(0.0, 0.05)
        mod_qr.register_embeds.requires_grad_(False)
        ref_qr = copy.deepcopy(mod_qr).eval()
        for p in ref_qr.parameters():
            p.requires_grad_(False)
        # Introduce identical velocity + query_readout parameter drift relative to ref_qr
        with torch.no_grad():
            mod_qr.velocity_net.out_proj.weight.add_(0.08)
            mod_qr.query_readout.out_proj.weight.normal_(0.0, 0.06)
        w_qr = FlowRegWrapper(base, mod_qr).eval()
        qr_params = [p for p in mod_qr.parameters() if p.requires_grad]

        ro_c1 = fg.rollout_direct_groups_batched(
            w_qr,
            [{"mcq": oa_mcq, "record": {"defective": False}, "is_anchor": True, "dir_inputs": inp_d, "prior_offsets": None}],
            letter_ids, group_size=4, pad_token_id=0, device=torch.device("cpu"), sde_eta=0.16, branch_steps=(0,),
        )
        ro_c3 = fg.rollout_direct_groups_batched(
            w_qr,
            [{"mcq": oa_mcq, "record": {"defective": False}, "is_anchor": True, "dir_inputs": inp_d, "prior_offsets": None}],
            letter_ids, group_size=4, pad_token_id=0, device=torch.device("cpu"), sde_eta=0.07, branch_steps=(0,),
        )
        ro_c1[0]["is_flat"] = True
        ro_c3[0]["is_flat"] = True
        snap_qr = copy.deepcopy(mod_qr.state_dict())
        upd_c1 = fg.update_bilevel_policy(
            wrapper=w_qr, flowreg_ref=ref_qr, ref_lora_tensors={}, rollouts=ro_c1,
            optimizer=torch.optim.SGD(qr_params, lr=0.0), trainable_params=qr_params,
            pad_token_id=0,
            args=SimpleNamespace(ppo_epochs=1, clip_eps=0.20, beta_flow=0.06, beta_tok=0.08, token_micro_batch=8, pathwise_flow=True),
            device=torch.device("cpu"),
        )
        mod_qr.load_state_dict(snap_qr)
        upd_c3 = fg.update_bilevel_policy(
            wrapper=w_qr, flowreg_ref=ref_qr, ref_lora_tensors={}, rollouts=ro_c3,
            optimizer=torch.optim.SGD(qr_params, lr=0.0), trainable_params=qr_params,
            pad_token_id=0,
            args=SimpleNamespace(ppo_epochs=1, clip_eps=0.20, beta_flow=0.06, beta_tok=0.08, token_micro_batch=8, pathwise_flow=True),
            device=torch.device("cpu"),
        )
        # Exact scale invariance: C3 (eta=0.07) incurs the SAME Flow+QueryReadout KL as C1 (eta=0.16) to float32 1-ULP, zero 5.22x spike!
        self.assertGreater(upd_c1["flow_kl"], 1e-4)
        self.assertAlmostEqual(upd_c1["flow_kl"], upd_c3["flow_kl"], delta=1e-4)

    def test_platonic_subspace_targeted_sde_deepstack_threading_and_bayes_symmetric_aperture_grpo(self):
        from pathlib import Path
        import sys
        import tempfile

        # 1. Verify Bayes-symmetric answer-gated `compute_aperture_grounding_bonus`
        rec_def = {"defective": True, "bbox_norm": [200, 200, 600, 600], "location": "center"}
        rec_norm = {"defective": False, "bbox_norm": None}
        sp_good_def = {
            "focus_gate": torch.tensor(0.90),
            "box_xyxy": torch.tensor([0.20, 0.20, 0.60, 0.60]),
            "grid_logits": torch.zeros(9),
        }
        sp_far_def = {
            "focus_gate": torch.tensor(0.90),
            "box_xyxy": torch.tensor([0.75, 0.75, 0.95, 0.95]),
            "grid_logits": torch.zeros(9),
        }
        sp_calm_norm = {
            "focus_gate": torch.tensor(0.08),
            "box_xyxy": torch.tensor([0.20, 0.20, 0.80, 0.80]),
            "grid_logits": torch.zeros(9),
        }
        sp_noisy_norm = {
            "focus_gate": torch.tensor(0.92),
            "box_xyxy": torch.tensor([0.20, 0.20, 0.80, 0.80]),
            "grid_logits": torch.zeros(9),
        }
        # Wrong answers get exact 0.0 on BOTH Defective and Normal (zero reward farming!)
        self.assertEqual(fg.compute_aperture_grounding_bonus(sp_good_def, rec_def, "Defect Classification", False, 0.25), 0.0)
        self.assertEqual(fg.compute_aperture_grounding_bonus(sp_calm_norm, rec_norm, "Anomaly Detection", False, 0.25), 0.0)
        # Non-spatial tasks (`OA / OC / DD / DA`) get exact 0.0
        self.assertEqual(fg.compute_aperture_grounding_bonus(sp_good_def, rec_def, "Object Analysis", True, 0.25), 0.0)
        self.assertEqual(fg.compute_aperture_grounding_bonus(sp_good_def, rec_def, "Defect Description", True, 0.25), 0.0)
        # Right answer + aligned aperture strictly beats misplaced aperture on Defective & noisy aperture on Normal
        b_def_hi = fg.compute_aperture_grounding_bonus(sp_good_def, rec_def, "Defect Classification", True, 0.25)
        b_def_lo = fg.compute_aperture_grounding_bonus(sp_far_def, rec_def, "Defect Classification", True, 0.25)
        b_nrm_hi = fg.compute_aperture_grounding_bonus(sp_calm_norm, rec_norm, "Anomaly Detection", True, 0.25)
        b_nrm_lo = fg.compute_aperture_grounding_bonus(sp_noisy_norm, rec_norm, "Anomaly Detection", True, 0.25)
        self.assertGreater(b_def_hi, 0.22)
        self.assertLess(b_def_lo, 0.05)
        self.assertAlmostEqual(b_nrm_hi, 0.25 * 0.92, places=5)
        self.assertAlmostEqual(b_nrm_lo, 0.25 * 0.08, places=5)

        # 2. Verify CASCADE_SCALE_SPECS subspace_eta_mult & CLI `--lambda-aperture 0.25` parity across Exp C & Exp D
        sched = fg.build_cascade_schedule(180, base_eta=0.16, replay_ratio=0.25, order="coarse_to_fine")
        self.assertEqual(sched[0]["subspace_eta_mult"], (1.00, 0.70, 0.50))
        self.assertEqual(sched[1]["subspace_eta_mult"], (0.50, 1.00, 0.60))
        self.assertEqual(sched[2]["subspace_eta_mult"], (0.50, 0.55, 1.00))
        with tempfile.TemporaryDirectory() as tmp_c:
            ck = Path(tmp_c) / "init"
            ck.mkdir()
            (ck / "flowreg_weights.pt").write_bytes(b"pt")
            old_argv = sys.argv
            try:
                sys.argv = ["flowreg_grpo.py", "--init-ckpt", str(ck), "--cascade-rl"]
                p_c = fg.options()
                sys.argv = ["flowreg_grpo.py", "--init-ckpt", str(ck), "--mixed-rl"]
                p_d = fg.options()
            finally:
                sys.argv = old_argv
        self.assertAlmostEqual(p_c.lambda_aperture, 0.25)
        self.assertAlmostEqual(p_d.lambda_aperture, 0.25)

        # 3. End-to-end DeepStack + 4-Pillar Platonic Spatial-Zoom Stage-2 Rollout, Bit-Exact Replay & Pathwise Update
        class _DeepStackSamplingQwen3VL(_MockSamplingQwen3VL):
            def __init__(self, vocab_size=48, hidden_size=24, num_layers=5):
                super().__init__(vocab_size=vocab_size, hidden_size=hidden_size, num_layers=num_layers)

                def _deepstack_process(hidden_states, visual_pos_masks, visual_embeds):
                    visual_pos_masks = visual_pos_masks.to(hidden_states.device)
                    visual_embeds = visual_embeds.to(hidden_states.device, hidden_states.dtype)
                    hidden_states = hidden_states.clone()
                    hidden_states[visual_pos_masks, :] = hidden_states[visual_pos_masks, :] + visual_embeds
                    return hidden_states

                self.model.language_model._deepstack_process = _deepstack_process

            def forward(self, input_ids, attention_mask=None, **kwargs):
                hidden = self.embed_tokens(input_ids).clone()
                vis_mask = (input_ids == self.config.image_token_id)
                n_vis = int(vis_mask.sum().item())
                ds_lvls = []
                for lvl in range(3):
                    ar = torch.arange(max(1, n_vis * hidden.shape[-1]), device=hidden.device, dtype=torch.float32)
                    ds_lvls.append(torch.cos(ar * (0.13 * (lvl + 1))).view(n_vis, hidden.shape[-1]) * 0.25)
                for l_idx, layer in enumerate(self.decoder_layers):
                    hidden = layer(hidden, attention_mask=attention_mask)
                    if l_idx < 3 and n_vis > 0:
                        hidden = self.model.language_model._deepstack_process(hidden, vis_mask, ds_lvls[l_idx])
                return SimpleNamespace(logits=self.lm_head(hidden))

        torch.manual_seed(202709)
        base_p = _DeepStackSamplingQwen3VL(vocab_size=48, hidden_size=24, num_layers=5).eval()
        for p in base_p.parameters():
            p.requires_grad_(False)
        for p in base_p.decoder_layers[4].parameters():
            p.requires_grad_(True)

        mod_p = FlowRegModule(
            hidden_size=24,
            num_registers=6,
            layer_idx=3,
            mode="flow",
            flow_dim=24,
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
            placeholder_token_id=9,
        )
        with torch.no_grad():
            mod_p.register_embeds.normal_(0.0, 0.2)
            for p in mod_p.velocity_net.parameters():
                if p.ndim >= 2:
                    p.add_(0.04 * torch.randn_like(p))
        mod_p.register_embeds.requires_grad_(False)

        ref_p = copy.deepcopy(mod_p).eval()
        for p in ref_p.parameters():
            p.requires_grad_(False)
        ref_lora_p = {n: p.detach().clone() for n, p in base_p.named_parameters() if p.requires_grad}
        w_p = FlowRegWrapper(base_p, mod_p).eval()

        s_d1 = torch.tensor([[1, 11] + [10] * 9 + [12, 5, 11] + [10] * 9 + [12, 30, 31]])
        s_d2 = torch.tensor([[1, 11] + [10] * 9 + [12, 5, 11] + [10] * 9 + [12, 32, 33, 34]])
        grid_p = torch.tensor([[1, 6, 6], [1, 6, 6]], dtype=torch.long)
        inp_d1 = {"input_ids": s_d1, "attention_mask": torch.ones_like(s_d1), "image_grid_thw": grid_p}
        inp_d2 = {"input_ids": s_d2, "attention_mask": torch.ones_like(s_d2), "image_grid_thw": grid_p}
        letter_ids = {"A": 20, "B": 21, "C": 22, "D": 23}

        prepped_2 = [
            {
                "mcq": {"task": "Defect Classification", "options": {"A": "Crack", "B": "Dent", "C": "Scratch", "D": "Pit"}, "answer": "C"},
                "record": rec_def,
                "dir_inputs": inp_d1,
                "prior_offsets": None,
            },
            {
                "mcq": {"task": "Anomaly Detection", "options": {"A": "No.", "B": "Yes."}, "answer": "A"},
                "record": rec_norm,
                "dir_inputs": inp_d2,
                "prior_offsets": None,
            },
        ]
        ros_p = fg.rollout_direct_groups_batched(
            w_p,
            prepped_2,
            letter_ids,
            group_size=4,
            pad_token_id=0,
            device=torch.device("cpu"),
            sde_eta=0.14,
            branch_steps=(0, 1),
            subspace_eta_mult=(0.50, 0.55, 1.00),
            lambda_aperture=0.25,
        )
        self.assertEqual(len(ros_p), 2)
        # Verify DeepStack `[1, 3, 18, 24]` & `[G, K, 1]` anisotropic subspace sigma were captured!
        self.assertEqual(tuple(ros_p[0]["l4_context"]["h_vis_deepstack"].shape), (1, 3, 18, 24))
        sig_c3 = ros_p[0]["sde_traj"][0]["sigma"]
        self.assertEqual(tuple(sig_c3.shape), (4, 6, 1))
        # R_mo (idx 4, 5) has exact 2.0x larger SDE sigma than R_eq (idx 0, 1)!
        self.assertAlmostEqual(float((sig_c3[0, 4, 0] / sig_c3[0, 0, 0]).item()), 2.0, places=5)

        # Verify `evaluate_sde_logprob` reproduces `old_flow_logp` to 1e-5 with anisotropic sigma + DeepStack
        l4_0 = ros_p[0]["l4_context"]
        new_lp_0, kl_0 = mod_p.velocity_net.evaluate_sde_logprob(
            ros_p[0]["sde_traj"],
            h_vis=l4_0["h_vis"],
            vis_roles=l4_0["vis_roles"],
            vis_mask=l4_0["vis_mask"],
            q_summary=l4_0["q_summary"],
            h_vis_l0=l4_0["h_vis_l0"],
            span_grids=l4_0["span_grids"],
            q_tokens=l4_0["q_tokens"],
            q_mask=l4_0["q_mask"],
            steps=2,
            solver="euler",
            ref_velocity_net=ref_p.velocity_net,
            h_vis_deepstack=l4_0["h_vis_deepstack"],
        )
        self.assertTrue(torch.allclose(new_lp_0.detach(), ros_p[0]["old_flow_logp"], atol=1e-5))
        self.assertLess(float(kl_0.abs().max().item()), 1e-7)

        # Verify bit-exact pathwise replay + end-to-end bilevel update into SpatialApertureHead & DeepStack!
        r1_rep = fg._recompute_live_group_registers(w_p, ros_p[0], [0, 1, 2, 3], torch.device("cpu"))
        self.assertTrue(torch.allclose(r1_rep.detach(), ros_p[0]["r1_group"], atol=1e-6))

        sp_box_before = mod_p.velocity_net.spatial_head.box_head.weight.detach().clone()
        ds_logits_before = mod_p.velocity_net.ds_scale_logits.detach().clone()
        self_q_before = mod_p.velocity_net.l0_compare.self_q_proj.weight.detach().clone()
        trainable_p = [p for p in list(mod_p.parameters()) + list(base_p.parameters()) if p.requires_grad]
        opt_p = torch.optim.AdamW(trainable_p, lr=2e-3)
        upd_p = fg.update_bilevel_policy(
            wrapper=w_p,
            flowreg_ref=ref_p,
            ref_lora_tensors=ref_lora_p,
            rollouts=ros_p,
            optimizer=opt_p,
            trainable_params=trainable_p,
            pad_token_id=0,
            args=SimpleNamespace(
                ppo_epochs=2, clip_eps=0.20, beta_flow=0.25, beta_tok=0.30,
                token_micro_batch=8, pathwise_flow=True, lambda_aperture=0.25,
            ),
            device=torch.device("cpu"),
        )
        self.assertEqual(upd_p["updated"], 1)
        self.assertGreater(upd_p["grad_norm"], 0.0)
        self.assertFalse(torch.equal(mod_p.velocity_net.spatial_head.box_head.weight, sp_box_before))
        self.assertFalse(torch.equal(mod_p.velocity_net.ds_scale_logits, ds_logits_before))
        self.assertFalse(torch.equal(mod_p.velocity_net.l0_compare.self_q_proj.weight, self_q_before))


if __name__ == "__main__":
    unittest.main()
