"""Invariants of the shared spatial density and the single decoder update."""
import copy

import pytest
import torch
from torch.nn import functional as F

from flowreg_action import FlowAction, cat_actions
from flowreg_contrast import region_logits, write_patch_delta
from flowreg_model import (FlowRegModule, build_query_patch_coords_01, compute_spatial_aperture_loss,
                           slice_spatial_prediction)
from flowreg_grpo import _recompute_live_group_registers, _sample_sde_registers_from_l4


def test_two_reads_match_dense_operator_and_gradients():
    torch.manual_seed(100)
    roles = torch.tensor([[0, 1, 1, 0, 2, 2, 2, 2, 0], [0, 0, 0, 2, 2, 2, 0, 0, 0]])
    h = torch.randn(2, 9, 12, requires_grad=True)
    p = torch.rand(2, 6, requires_grad=True)
    a = torch.rand(2, 6, requires_grad=True)
    g = torch.tensor([.61, .91], requires_grad=True)
    actual = write_patch_delta(h, roles, p, a, g)
    assert torch.equal(actual[roles != 2], h[roles != 2])
    expected = h.clone()
    for i, cols in enumerate((slice(2, 6), slice(0, 3))):
        def outer(v):
            w = (v - v.mean()) / v.norm()
            return torch.outer(w, w)

        mask = roles[i] == 2
        diff = outer(p[i, cols]) - outer(a[i, cols])
        op = torch.eye(len(diff)) + g[i] * diff
        eig = torch.linalg.eigvalsh(op)
        assert eig.min() >= 1 - g[i] - 1e-6 and eig.max() <= 1 + g[i] + 1e-6
        expected[i, mask] = op @ h[i, mask]
        torch.testing.assert_close(actual[i, mask].mean(0), h[i, mask].mean(0))
    torch.testing.assert_close(actual, expected)
    target = torch.randn_like(h)
    params = (h, p, a, g)
    gh = torch.autograd.grad(actual, params, target)
    ref = torch.autograd.grad(expected, params, target)
    for left, right in zip(gh, ref):
        torch.testing.assert_close(left, right)
        assert left.isfinite().all() and left.norm() > 0


@pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16))
def test_identical_maps_or_closed_gate_are_bit_exact(dtype):
    roles = torch.tensor([[1, 1, 0, 2, 2, 2, 0], [1, 2, 2, 0, 0, 0, 0]])
    h = torch.randn(2, 7, 16).to(dtype)
    p = torch.rand(2, 5)
    g = torch.rand(2)
    with torch.autocast(device_type='cpu', dtype=torch.bfloat16):
        assert torch.equal(h, write_patch_delta(h, roles, p, p, g))
        assert torch.equal(h, write_patch_delta(h, roles, p, p.flip(1), g * 0))
        assert torch.equal(h, write_patch_delta(h, roles * 0, p, p.flip(1), g))
    with pytest.raises(ValueError, match="packed shape"):
        write_patch_delta(h, roles, p, p[:, :-1], g)


def test_regional_marginals_measure_area_and_supervise_the_same_patches():
    roles = torch.tensor([[1, 2, 2, 2, 2, 0, 0, 0, 0], [2] * 9, [0] * 9])
    xy, ok = build_query_patch_coords_01(3, 9, roles, span_grids=[{'qry': (2, 2)}, {'qry': (3, 3)}, {}])
    uniform = region_logits(torch.ones(3, 9), xy, ok).softmax(-1)
    torch.testing.assert_close(uniform, torch.full_like(uniform, 1/9))
    x = torch.zeros(3, 9)
    x[0, 0] = 999.  # Any reference mass is ignored.
    x[0, 1] = 1.
    x[1, 7] = 1.
    probs = region_logits(x, xy, ok).softmax(-1)
    torch.testing.assert_close(probs[0], torch.tensor([4., 2., 0., 2., 1., 0., 0., 0., 0.]) / 9)
    torch.testing.assert_close(probs[1], F.one_hot(torch.tensor(7), 9).float())
    logits = torch.zeros(1, 9, requires_grad=True)
    spatial = {"anom_logit": torch.zeros(1),
               "grid_logits": region_logits(logits.softmax(-1), xy[1:2], ok[1:2])}
    loss = compute_spatial_aperture_loss(slice_spatial_prediction(spatial, 0),
                                         dict(defective=True, location="bottom center"))
    loss.backward()
    assert logits.grad.argmin().item() == 7
    torch.testing.assert_close(logits.grad[0, 7], torch.tensor(-4/9))


def test_mixed_width_actions_aggregate_and_keep_row_gradients():
    def item(batch, width):
        return FlowAction(torch.randn(batch, 24, 8), torch.rand(batch, width, requires_grad=True),
                          torch.rand(batch, width, requires_grad=True), torch.rand(batch))

    small, wide = item(2, 3), item(1, 7)
    out = cat_actions([small[1:2], wide, small[:1], small[1:2]])
    assert out.shape == (4, 24, 8)
    for name in ("patch_map", "patch_prior"):
        vals = getattr(out, name)
        assert torch.equal(vals[1], getattr(wide, name)[0])
        assert torch.count_nonzero(vals[[0, 2, 3], 3:]) == 0
        vals.sum().backward()
        torch.testing.assert_close(getattr(small, name).grad, torch.tensor([[1.] * 3, [2.] * 3]))
    assert not out.detach().to("cpu").patch_prior.requires_grad
    with pytest.raises(ValueError, match="Cannot mix"):
        cat_actions([out, small.registers])
    with pytest.raises(ValueError, match="Missing"):
        FlowAction.from_spatial(out.registers, dict(patch_map=out.patch_map))
    with pytest.raises(ValueError, match="Misaligned"):
        FlowAction(out.registers, out.patch_map, out.patch_prior[:1], out.focus_gate)


def test_validation_geometry_does_not_replace_the_decoder_score():
    from flowreg_train import _validation_patch_stats, format_val_block
    row = _validation_patch_stats(dict(box_xyxy=torch.tensor([.4, .8, .6, 1.]),
                                       grid_logits=F.one_hot(torch.tensor(7), 9),
                                       patch_map=torch.tensor([.2, .8]), patch_prior=torch.tensor([.5, .5]),
                                       patch_fallback=torch.tensor(False)),
                                  dict(location="bottom center", bbox_norm=[400, 800, 600, 1000]))
    torch.testing.assert_close(row, torch.tensor([1., 1., .3, 0.]))
    vals = dict(patch_dl_n=1, patch_grid9=1., patch_iou=1., patch_tv=.3, patch_fallback=0.)
    vals.update({"Defect Localization": 0., "Macro Avg": 10., "Defect Analysis": 10.})
    desc = format_val_block(0, 1, vals, None, 10., False, 0.)
    assert "grid9=100.00%" in desc and "Box IoU=1.0000" in desc
    assert vals["Macro Avg"] == 10. and vals["Defect Localization"] == 0.


def _module(delta):
    torch.manual_seed(71)
    model = FlowRegModule(hidden_size=24, layer_idx=4, num_registers=24, num_blocks=4, flow_dim=16,
                          num_heads=4, use_l0_comparison=True, platonic_subspaces=True, paired_scatter=True,
                          patch_contribution=True, patch_delta=delta, max_transport_ratio=1.15)
    with torch.no_grad():
        model.velocity_net.out_proj.weight.normal_(0, .1)
    return model.eval()


def test_checkpoint_rng_and_legacy_state(tmp_path):
    old = _module(False)
    new = _module(True)
    assert new.velocity_net.spatial_head.grid_head is None
    assert "patch_delta" not in old.config
    assert set(old.state_dict()) - set(new.state_dict()) == {
        "velocity_net.spatial_head.grid_head.weight", "velocity_net.spatial_head.grid_head.bias"}
    for key, t in new.state_dict().items():
        assert torch.equal(t, old.state_dict()[key])
    for i, model in enumerate((old, new)):
        path = tmp_path / str(i)
        model.save_pretrained(path)
        loaded = FlowRegModule.from_pretrained(path)
        assert loaded.config == model.config
        for key, v in loaded.state_dict().items():
            assert torch.equal(v, model.state_dict()[key])
    with pytest.raises(ValueError, match="paired_scatter"):
        FlowRegModule(hidden_size=16, patch_delta=True)


def test_repeated_reordered_replay_uses_the_selected_policy_for_both_maps():
    from types import SimpleNamespace

    model = _module(True)
    frozen = copy.deepcopy(model).requires_grad_(False)
    wrapper = SimpleNamespace(flowreg=model)
    roles = torch.tensor([[1, 1, 1, 1] + [2] * 9])
    l4 = dict(h_r=torch.randn(1, 24, 24), h_vis=torch.randn(1, 13, 24), h_vis_l0=torch.randn(1, 13, 24),
              vis_roles=roles, vis_mask=roles.bool(), span_grids=[dict(ref=(2, 2), qry=(3, 3))],
              q_summary=None, q_tokens=None, q_mask=None)
    with torch.no_grad():
        action, _, trajectory, _, _, sp = _sample_sde_registers_from_l4(
            wrapper, l4, 6, .11, .7, (0, 1), return_spatial=True)
    assert not sp["patch_fallback"].any()
    assert (action.patch_map - action.patch_prior).abs().max() > 1.e-5
    torch.testing.assert_close(sp["grid_logits"].softmax(-1), action.patch_map[:, 4:])
    group, idx = {"sde_traj": trajectory, "l4_context": l4}, [5, 0, 3, 0]
    first = _recompute_live_group_registers(wrapper, group, idx, "cpu")
    for field in ("registers", "patch_map", "patch_prior", "focus_gate"):
        torch.testing.assert_close(getattr(first, field), getattr(action, field)[idx], atol=5e-6, rtol=2e-5)
    with torch.no_grad():
        model.velocity_net.vis_in[-1].weight.mul_(.1)
        model.velocity_net.l0_compare.v_proj.weight[0].mul_(20)
    live = _recompute_live_group_registers(wrapper, group, idx, "cpu")
    anchor = _recompute_live_group_registers(wrapper, group, idx, "cpu", flowreg_override=frozen)
    for field in ("patch_map", "patch_prior"):
        a, b = getattr(live, field), getattr(anchor, field)
        assert not torch.allclose(a, b)
        assert a.requires_grad and not b.requires_grad
        torch.testing.assert_close(b, getattr(action, field)[idx], atol=5e-6, rtol=2e-5)
    h = l4["h_vis"].expand(len(idx), -1, -1)
    updated = write_patch_delta(h, roles.expand(len(idx), -1), live.patch_map, live.patch_prior, live.focus_gate)
    updated.square().mean().backward()
    for linear in (model.velocity_net.vis_in[-1], model.velocity_net.l0_compare.v_proj):
        assert linear.weight.grad.norm() > 0 and linear.weight.grad.isfinite().all()
