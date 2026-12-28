"""Small, deterministic checks for the Stage 2 Shared Defect Evidence switch."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

import flowreg_grpo as grpo
import flowreg_model as model


def _model(**overrides):
    settings = dict(hidden_size=16, flow_dim=16, num_heads=2, num_blocks=4,
                    num_registers=24, platonic_subspaces=True, prompt_cross_attn=True)
    module = model.FlowRegModule(**{**settings, **overrides})
    # The default zero output projection would hide changes to attention.
    with torch.no_grad():
        module.velocity_net.out_proj.weight.normal_(0, 0.05)
    return module


class SharedDefectEvidenceTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(73)

    def test_pre_zoom_agreement_and_stop_gradient(self):
        # Three Query patches and one Reference token, with equal total image mass.
        maps = torch.tensor([[.55, .15, .30], [.45, .40, .15], [.45, .35, .20]])
        query = maps.repeat_interleave(8, dim=0)[None, None] * .5
        probs = torch.cat((query, torch.full_like(query[..., :1], .5)), -1).requires_grad_()
        mask = torch.tensor([True, True, True, False])[None, None, None]
        raw = probs.detach().log().requires_grad_()
        gate = torch.tensor([.8], requires_grad=True)
        after = model._shared_defect_evidence(raw, probs, mask, gate)
        torch.testing.assert_close(2 * after[0, 0, [8, 16], 1], torch.tensor([.496, .454]))
        after.square().sum().backward()
        self.assertIsNone(raw.grad)
        self.assertIsNone(gate.grad)
        self.assertTrue(torch.isfinite(probs.grad).all())
        # Zoom bias alone cannot create agreement.
        self.assertTrue(torch.equal(model._shared_defect_evidence(raw * 0, probs, mask, gate), probs))

    def test_visibility_and_per_row_mass(self):
        raw = torch.randn(3, 2, 24, 32)
        mask = torch.rand(3, 1, 24, 32) > .25
        mask[..., :12] = False  # Reference
        mask[..., -2:] = False  # padding
        mask[0, :, 10] = False  # one register without any visible Query patch
        mask[1] = False
        probs = (raw + torch.randn_like(raw)).softmax(-1)
        after = model._shared_defect_evidence(raw, probs, mask, torch.tensor([.8, .9, 0.]))
        self.assertFalse(torch.equal(after[0], probs[0]))
        self.assertTrue(torch.equal(after[1:], probs[1:]))
        self.assertTrue(torch.equal(after[:, :, :8], probs[:, :, :8]))
        self.assertTrue(torch.equal(after.masked_select(~mask), probs.masked_select(~mask)))
        self.assertTrue((after >= 0).all())
        torch.testing.assert_close((after * mask).sum(-1), (probs * mask).sum(-1), rtol=0, atol=1e-6)

    def test_only_first_zoomed_visual_block_respects_topk(self):
        net = _model(shared_defect_evidence=True, saliency_topk=4).velocity_net
        valid = torch.tensor([[True] * 9 + [False]])
        roles = torch.tensor([[1] * 4 + [2] * 6])
        vis = torch.randn(1, 10, 16)
        coords, query = net._prepare_query_coords(vis, vis_roles=roles, vis_mask=valid)
        saliency = torch.arange(10).float()[None]
        with patch.object(model, "_shared_defect_evidence", wraps=model._shared_defect_evidence) as op:
            net.forward_encoded(torch.randn(1, 24, 16), torch.rand(1), vis, vis_mask=valid,
                                prompt_encoded=torch.randn(1, 3, 16), vis_saliency=saliency,
                                qry_coords_01=coords, qry_valid_mask=query)
        op.assert_called_once()
        mask = op.call_args.args[2]
        expected = model.build_dual_focus_visual_mask(valid, saliency, 24, 4) & query[:, None]
        self.assertTrue(torch.equal(mask, expected[:, None]))

    def test_cli_changes_only_architecture_and_output_for_c_and_d(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "stage1" / "best_direct"
            _model().save_pretrained(ckpt)
            for preset in ("--cascade-rl", "--mixed-rl"):
                args = ["flowreg_grpo.py", preset, "--init-ckpt", str(ckpt)]
                with patch.object(sys, "argv", args):
                    baseline = grpo.options()
                with patch.object(sys, "argv", args + ["--shared-defect-evidence"]):
                    enabled = grpo.options()
                self.assertFalse(baseline.shared_defect_evidence)
                self.assertTrue(enabled.shared_defect_evidence)
                changed = {key for key, val in vars(baseline).items() if val != getattr(enabled, key)}
                self.assertEqual(changed, {"out", "shared_defect_evidence"})

    def test_legacy_load_resume_and_eval(self):
        with tempfile.TemporaryDirectory() as tmp:
            init, saved = Path(tmp) / "stage1", Path(tmp) / "best_direct"
            original = _model()
            original.save_pretrained(init)
            enabled = grpo._load_grpo_policy(init, "cpu", shared_defect_evidence=True, initial=True)
            grpo.save_grpo_checkpoint(saved, enabled)
            resumed = grpo._load_grpo_policy(saved, "cpu", shared_defect_evidence=True)
            evaluated = model.FlowRegModule.from_pretrained(saved).eval()
            legacy = model.FlowRegModule.from_pretrained(init)
            self.assertEqual(legacy.config, original.config)
            self.assertFalse(legacy.velocity_net.shared_defect_evidence)
            self.assertEqual(legacy.state_dict().keys(), enabled.state_dict().keys())
            inputs = (torch.randn(1, 24, 16), torch.rand(1), torch.randn(1, 12, 16))
            roles = torch.tensor([[1] * 6 + [2] * 6])
            def predict(module):
                return module.velocity_net(*inputs, vis_roles=roles)
            self.assertTrue(torch.equal(predict(original), predict(legacy)))
            self.assertFalse(torch.equal(predict(legacy), predict(enabled)))
            self.assertTrue(torch.equal(predict(enabled), predict(resumed)))
            self.assertTrue(torch.equal(predict(enabled), predict(evaluated)))
            with self.assertRaisesRegex(ValueError, "mismatch"):
                grpo._load_grpo_policy(init, "cpu", shared_defect_evidence=True)
            with self.assertRaisesRegex(ValueError, "shared_defect_evidence"):
                grpo.merge_checkpoints_euclidean([init, saved], Path(tmp) / "bad-merge")

    def test_incompatible_configs_fail_explicitly(self):
        for override in (dict(num_registers=6), dict(platonic_subspaces=False), dict(num_blocks=1), dict(mode="mse")):
            with self.subTest(**override), self.assertRaisesRegex(ValueError, "Shared Defect Evidence"):
                _model(shared_defect_evidence=True, **override)

    def test_sde_group_replay_and_existing_gradient_paths(self):
        net = _model(shared_defect_evidence=True).velocity_net
        x = torch.randn(4, 24, 16)
        ctx = dict(h_vis=torch.randn(1, 12, 16), vis_roles=torch.tensor([[1] * 6 + [2] * 6]),
                   vis_mask=torch.ones(1, 12, dtype=torch.bool), q_tokens=torch.randn(1, 5, 16), steps=2)
        with torch.no_grad():
            end, old_lp, traj, _ = net.rollout_sde(x, **ctx, sde_eta=.16, branch_steps=(0, 1))
        replay = net.recompute_sde_endpoint(x, traj, **ctx)
        lp, kl = net.evaluate_sde_logprob(traj, **ctx, ref_velocity_net=net)
        torch.testing.assert_close(replay, end, rtol=0, atol=1e-6)
        torch.testing.assert_close(lp, old_lp, rtol=0, atol=1e-5)
        torch.testing.assert_close(kl, torch.zeros_like(kl), rtol=0, atol=1e-7)
        (replay.square().mean() + lp.mean()).backward()
        for layer in (net.blocks[2].cross_q, net.spatial_head.box_head, net.spatial_head.anom_head):
            grad = layer.weight.grad
            self.assertTrue(torch.isfinite(grad).all() and grad.abs().sum() > 0)
