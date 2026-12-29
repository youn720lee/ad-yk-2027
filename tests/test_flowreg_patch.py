"""Patch contribution invariants independent of a VLM or MMAD labels."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

import flowreg_grpo as grpo
import flowreg_model as model


def module(**kwargs):
    cfg = dict(hidden_size=16, flow_dim=16, num_heads=2, num_blocks=4, num_registers=24,
               use_l0_comparison=True, platonic_subspaces=True, patch_contribution=True,
               prompt_cross_attn=True, use_gate=True)
    mod = model.FlowRegModule(**{**cfg, **kwargs})
    with torch.no_grad():
        mod.velocity_net.out_proj.weight.normal_(0, .05)
    return mod


def context():
    return dict(h_vis=torch.randn(1, 12, 16), h_vis_l0=torch.randn(1, 12, 16),
                vis_roles=torch.tensor([[1] * 6 + [2] * 6]), vis_mask=torch.ones(1, 12, dtype=torch.bool),
                span_grids=[{"qry": (2, 3), "ref": (3, 2)}], q_tokens=torch.randn(1, 5, 16))


class PatchTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(73)

    def test_matches_literal_removal_and_respects_padding(self):
        coords, valid = model.build_query_patch_coords_01(3, 20)
        valid[:, :5] = False
        valid[:, -1] = False
        a, diff = torch.rand(3, 20), torch.randn(3, 20, 32)
        p, fallback, _ = model._patch_contribution(a, diff, coords, valid)
        z = (a * valid).unsqueeze(-1) * diff
        energy = z.sum(1).square().sum(-1)
        scores = []
        for i in range(20):
            kept = torch.cat((z[:, :i], z[:, i + 1:]), 1)
            scores.append((energy - kept.sum(1).square().sum(-1)).relu())
        scores = torch.stack(scores, -1)
        torch.testing.assert_close(p, scores / scores.sum(-1, keepdim=True), atol=1e-6, rtol=1e-5)
        self.assertFalse(fallback.any() or p[~valid].any())

    def test_single_small_patch_and_cancellation(self):
        coords, valid = model.build_query_patch_coords_01(3, 64, span_grids=[{"qry": (2, 32)}] * 3)
        valid[2] = False
        a, diff = torch.ones(3, 64), torch.zeros(3, 64, 1)
        diff[0, 63] = 1
        diff[1, 0], diff[1, 1] = 1, -1
        p, fallback, box = model._patch_contribution(a, diff, coords, valid)
        self.assertEqual(fallback.tolist(), [False, True, True])
        torch.testing.assert_close(box[0], torch.tensor([63/64, .75, 1/32, .5]))
        torch.testing.assert_close(box[1:], torch.tensor([[.5, .5, 1., 1.]]).expand(2, -1))
        torch.testing.assert_close(p[1], torch.full((64,), 1/64))
        self.assertFalse(p[2].any())
        tiny, fallback, box = model._patch_contribution(a * 1e-20, diff, coords, valid)
        self.assertTrue(fallback.all() and not tiny.any())
        torch.testing.assert_close(box, torch.tensor([[.5, .5, 1., 1.]]).expand(3, -1))

    def test_morphology_only_preserves_query_mass_and_reference(self):
        probs = torch.randn(3, 2, 24, 10).softmax(-1)
        mask = torch.zeros(3, 1, 24, 10, dtype=torch.bool)
        mask[..., 5:9] = True
        mask[:, :, 17, 8] = False
        p = torch.zeros(3, 10)
        p[:, 8] = 1
        out = model._read_morphology(probs, mask, torch.tensor([1., .3, 0.]), p)
        self.assertTrue(torch.equal(out[:, :, :16], probs[:, :, :16]))
        self.assertTrue(torch.equal(out[:, :, 17], probs[:, :, 17]))
        self.assertTrue(torch.equal(out[2], probs[2]))
        self.assertTrue(torch.equal(out.masked_select(~mask), probs.masked_select(~mask)))
        torch.testing.assert_close(out.sum(-1), probs.sum(-1))
        torch.testing.assert_close(out[0, :, 16, 8], probs[0, :, 16, 5:9].sum(-1))

    def test_box_backpropagates_to_matching_and_pre_zoom_attention(self):
        net = module(bidirectional_l0=True, robust_snr_l0=True, self_context_l0=True,
                     mass_l0=True, spatial_mass_l0=True, deepstack_l0=True, pos2d=True).velocity_net
        self.assertIsNone(net.spatial_head.box_head)
        with patch.object(model, "_read_morphology", wraps=model._read_morphology) as read:
            _, pred = net(torch.randn(1, 24, 16), torch.rand(1), **context(),
                          h_vis_deepstack=torch.randn(1, 3, 12, 16), return_spatial=True)
        read.assert_called_once()
        self.assertIs(read.call_args.args[-1], pred["patch_map"])
        self.assertFalse(pred["patch_fallback"].any())
        self.assertFalse(pred["patch_map"][:, :6].any())
        pred["box_xyxy"].sum().backward()
        for layer in (net.l0_compare.q_proj, net.l0_compare.v_proj, net.blocks[1].cross_q):
            grad = layer.weight.grad
            self.assertTrue(torch.isfinite(grad).all() and grad.abs().sum() > 0)

    def test_missing_reference_and_no_query_are_finite(self):
        net = module(saliency_topk=4).velocity_net
        roles = torch.tensor([[2] * 6, [1] * 6, [1] * 3 + [2] * 3])
        mask = torch.ones_like(roles, dtype=torch.bool)
        mask[2] = False
        out, pred = net.integrate(torch.randn(3, 24, 16), torch.randn(3, 6, 16),
                                  vis_roles=roles, vis_mask=mask, h_vis_l0=torch.randn(3, 6, 16),
                                  steps=2, solver="heun", return_spatial=True)
        self.assertTrue(pred["patch_fallback"].all())
        torch.testing.assert_close(pred["patch_map"].sum(-1), torch.tensor([1., 0., 0.]))
        self.assertTrue(torch.isfinite(out).all() and torch.isfinite(pred["box_xyxy"]).all())

    def test_round_trip_and_group_replay(self):
        mod = module()
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "best_direct"
            mod.save_pretrained(ckpt)
            ref = grpo._load_grpo_policy(ckpt, "cpu", shared_defect_evidence=False, patch_contribution=True)
            with self.assertRaisesRegex(ValueError, "mismatch"):
                grpo._load_grpo_policy(ckpt, "cpu", shared_defect_evidence=False)
            with self.assertRaisesRegex(ValueError, "mutually exclusive"):
                model.FlowRegModule.from_pretrained(ckpt, enable_shared_defect_evidence=True)
        x, net = torch.randn(4, 24, 16), mod.velocity_net
        ctx = dict(**context(), steps=2)
        with torch.no_grad():
            end, old_lp, traj, _ = net.rollout_sde(x, **ctx, sde_eta=.16, branch_steps=(0, 1))
        replay = net.recompute_sde_endpoint(x, traj, **ctx)
        lp, kl = net.evaluate_sde_logprob(traj, **ctx, ref_velocity_net=ref.velocity_net)
        torch.testing.assert_close(replay, end, rtol=0, atol=1e-6)
        torch.testing.assert_close(lp, old_lp, rtol=0, atol=1e-5)
        torch.testing.assert_close(kl, torch.zeros_like(kl), rtol=0, atol=1e-7)
        (replay.square().mean() + lp.mean()).backward()
        grad = net.l0_compare.v_proj.weight.grad
        self.assertTrue(torch.isfinite(grad).all() and grad.abs().sum() > 0)
