"""Integration checks for per-register spatial-to-morphology routing."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

import flowreg_grpo as grpo
import flowreg_model as model
from tests.test_flowreg_patch import context, module


class PairedScatterTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.mod = module(paired_scatter=True, use_gate=False, prompt_cross_attn=False,
                          bidirectional_l0=True, robust_snr_l0=True, self_context_l0=True,
                          mass_l0=True, spatial_mass_l0=True, deepstack_l0=True, pos2d=True,
                          ode_steps=4, max_transport_ratio=1.15)
        self.net = self.mod.velocity_net
        self.x = torch.randn(1, 24, 16)
        self.ctx = dict(context(), h_vis_deepstack=torch.randn(1, 3, 12, 16))

    def test_box_gradients_and_final_step_routing(self):
        read = model._read_morphology
        with patch.object(model, "_read_morphology", wraps=read) as routed:
            end, pred = self.net.integrate(self.x, **self.ctx, steps=4, return_spatial=True)
        self.assertEqual(routed.call_count, 4)
        maps = routed.call_args.args[-1]
        torch.testing.assert_close(maps, pred["paired_patch_maps"])
        self.assertEqual(maps.shape, (1, 8, 12))
        self.assertFalse(maps[..., :6].any())  # Reference
        torch.testing.assert_close(maps.sum(-1), torch.ones(1, 8))
        self.assertFalse(pred["patch_fallback"].any())
        self.assertEqual(pred["patch_map"].shape, (1, 12))
        pred["box_xyxy"].sum().backward()
        for layer in (self.net.l0_compare.v_proj, self.net.blocks[1].cross_q):
            grad = layer.weight.grad
            self.assertTrue(grad.isfinite().all() and grad.norm() > 0)

        # Earlier swaps could move the next Euler step's box. Change only the last read.
        def swap(probs, visible, gate, paired):
            if swapped.call_count == 4:
                paired = paired.roll(1, dims=1)
            return read(probs, visible, gate, paired)

        with torch.no_grad(), patch.object(model, "_read_morphology", side_effect=swap) as swapped:
            alt, other = self.net.integrate(self.x, **self.ctx, steps=4, return_spatial=True)
        for key in ("box_xyxy", "patch_map", "paired_patch_maps", "focus_gate"):
            self.assertTrue(torch.equal(pred[key], other[key]))
        self.assertFalse(torch.equal(end, alt))

    def test_checkpoint_and_cascade_group_replay(self):
        flags = dict(shared_defect_evidence=False, patch_contribution=True, paired_scatter=True)
        with tempfile.TemporaryDirectory() as tmp:
            ckpt, legacy = Path(tmp) / "best_direct", Path(tmp) / "legacy"
            self.mod.save_pretrained(ckpt)
            module().save_pretrained(legacy)
            ref = grpo._load_grpo_policy(ckpt, "cpu", **flags).eval()
            self.assertTrue(ref.config["paired_scatter"] and ref.velocity_net.paired_scatter)
            with self.assertRaisesRegex(ValueError, "mismatch"):
                grpo._load_grpo_policy(legacy, "cpu", **flags)
            with self.assertRaisesRegex(ValueError, "mismatch"):
                grpo._load_grpo_policy(ckpt, "cpu", shared_defect_evidence=False, patch_contribution=True)

        wrapper = SimpleNamespace(flowreg=self.mod)
        ctx = dict(self.ctx, q_summary=None, q_mask=None)
        l4 = dict(ctx, h_r=self.x)
        for stage in grpo.CASCADE_SCALE_SPECS:
            for size in (6, 4):
                with torch.no_grad():
                    end, old_lp, traj, _, _, pred = grpo._sample_sde_registers_from_l4(
                        wrapper, l4, size, .16 * stage["eta_mult"], .7, (0, 1),
                        stage["subspace_eta_mult"], return_spatial=True)
                self.assertEqual(pred["patch_map"].shape, (size, 12))
                self.assertEqual(pred["paired_patch_maps"].shape, (size, 8, 12))
                self.assertFalse(pred["patch_fallback"].any())
                idx = [size - 1, 1, 0, 1]
                live = grpo._recompute_live_group_registers(
                    wrapper, dict(l4_context=l4, sde_traj=traj), idx, "cpu")
                lp, kl = self.net.evaluate_sde_logprob(traj, **ctx, steps=4, ref_velocity_net=ref.velocity_net)
                torch.testing.assert_close(live, end[idx], rtol=0, atol=1e-5)
                torch.testing.assert_close(lp, old_lp, rtol=0, atol=1e-5)
                torch.testing.assert_close(kl, torch.zeros_like(kl), rtol=0, atol=1e-7)
                self.net.zero_grad(set_to_none=True)
                (live.square().mean() + lp.mean()).backward()
                grad = self.net.l0_compare.v_proj.weight.grad
                self.assertTrue(grad.isfinite().all() and grad.norm() > 0)
