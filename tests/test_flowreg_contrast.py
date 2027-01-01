"""Geometry, data isolation and external-probe checks for the L4 contrast."""
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from flowreg_contrast import contrast_direction, rotate_query, use_patch_contrast, write_contrast
import flowreg_probe_grounding as grounding
import flowreg_probe_values as pv


def test_projector_preserves_mean_and_orthogonal_components():
    torch.manual_seed(19)
    h = torch.randn(2, 9, 7, requires_grad=True)
    roles = torch.tensor([[0, 1, 1, 0, 2, 2, 2, 2, 0], [0, 0, 0, 2, 2, 2, 0, 0, 0]])
    p = torch.tensor([[99., 21., .1, .2, .4, .3], [.9, .0, .1, 1., 2., 3.]], requires_grad=True)
    g = torch.tensor([.7, .95], requires_grad=True)
    out = write_contrast(h, roles, p, g)
    assert torch.equal(out[roles != 2], h[roles != 2])
    for i, weights in enumerate((p[0, 2:], p[1, :3])):
        x, y = h[i, roles[i] == 2], out[i, roles[i] == 2]
        v = (weights - weights.mean()) / weights.norm()
        expected = torch.eye(len(v)) + g[i] * torch.outer(v, v)
        torch.testing.assert_close(y, expected @ x)
        torch.testing.assert_close(x.mean(0), y.mean(0))
        assert 1 <= float((1 + g[i] * v.square().sum()).detach()) <= 2
        torch.testing.assert_close(v @ y, (1 + g[i] * v.square().sum()) * (v @ x))
    out.square().sum().backward()
    for t in (h, p, g):
        assert t.grad.norm() > 0 and t.grad.isfinite().all()
    assert not p.grad[0, :2].any() and not p.grad[1, 3:].any()


def test_null_spatial_direction():
    roles = torch.tensor([[1, 0, 2, 2, 2, 0], [0, 0, 0, 0, 0, 0]])
    for dtype in (torch.float32, torch.bfloat16):
        x = torch.randn(2, 6, 3, dtype=dtype)
        for p in (torch.zeros(2, 4), torch.ones(2, 4), torch.zeros(2, 0)):
            assert torch.equal(write_contrast(x, roles, p, torch.ones(2)), x)
        p = torch.rand(2, 4)
        assert torch.equal(write_contrast(x, roles, p, torch.zeros(2)), x)
        with pytest.raises(ValueError):
            write_contrast(x, roles, p, torch.ones(1))
    with pytest.raises(ValueError):
        contrast_direction(torch.ones(2, 3, 4), roles)


def test_matched_location_only_control():
    roles = torch.tensor([[1, 1, 2, 2, 2], [2, 2, 2, 2, 0]])
    p = torch.tensor([[0., 0., .95, .05, 0.], [.3, .5, .1, .1, 0.]])
    rot = rotate_query(p, roles)
    torch.testing.assert_close(rot, torch.tensor([[0., 0., 0., .05, .95], [.1, .1, .5, .3, 0.]]))
    assert torch.equal(p, rotate_query(rot, roles))
    h = torch.randn(2, 5, 11)
    g = torch.tensor([.3, .9])
    y = write_contrast(h, roles, p, g)
    torch.testing.assert_close(write_contrast(h, roles, p, -g), 2 * h - y)
    for dest in (rot, rot.square()):
        moved = write_contrast(h, roles, p, g, destination=dest)
        assert not torch.allclose(y, moved)
        torch.testing.assert_close((y - h).norm(dim=(1, 2)), (moved - h).norm(dim=(1, 2)))
        # Same content direction, scaled by the new spatial coefficients.
        w = contrast_direction(dest, roles)
        read = contrast_direction(p, roles)
        a = torch.bmm((w / w.norm(dim=1, keepdim=True))[:, None], moved - h)
        b = torch.bmm((read / read.norm(dim=1, keepdim=True))[:, None], y - h)
        torch.testing.assert_close(a, b)


def test_probe_direct_and_cached_generation():
    class Decoder(torch.nn.Module):
        def forward(self, hidden_states):
            return hidden_states

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.param = torch.nn.Parameter(torch.tensor(1.))
            self.flowreg = SimpleNamespace(config=dict(layer_idx=0))
            self.layers = [None, Decoder()]
            self._active_ctx = dict(
                visual_roles=torch.tensor([[1, 0, 2, 2, 0]]),
                vis_roles_compact=torch.tensor([[1, 2, 2]]),
                vis_mask_compact=torch.ones(1, 3, dtype=torch.bool),
                span_grids=[{"qry": (1, 2)}],
                spatial_pred=dict(focus_gate=torch.ones(1), patch_map=torch.tensor([[0., 1., 0.]])))

        def forward_with_registers(self, batch, **kwargs):
            h = torch.tensor([[[0., 0.], [0., 0.], [4., 3.], [7., -.5], [0., 0.]]])
            return SimpleNamespace(logits=self.layers[1](hidden_states=h)[:, 2:3]), None, None

        def generate(self, **kwargs):
            self.forward_with_registers({})
            self.layers[1](torch.zeros(1, 1, 2))
            return torch.ones(1, 7, dtype=torch.long)

    def prep(processor, rec, **kwargs):
        return [dict(record=rec, mcq=mcq, mcq_idx=i, task=mcq["task"], is_defective=True,
                     inputs=dict(input_ids=torch.ones(1, 5, dtype=torch.long), attention_mask=torch.ones(1, 5)))
                for i, mcq in enumerate(rec["mcqs"])]

    tok = SimpleNamespace(pad_token_id=1, encode=lambda s, **kw: ["ABCD".index(s)])
    proc = SimpleNamespace(tokenizer=tok, batch_decode=lambda *a, **kw: ["Answer: B"])
    samples = [dict(id=1, source="test", defective=True, bbox_norm=[0, 10, 120, 110],
                    mcqs=[dict(task="Defect Localization", answer="B", options={"A": "a", "B": "b"})])]
    model = Model()
    with patch.object(pv, "preprocess_record_mcqs", prep), patch.object(pv, "verify_train_prefix_bit_exact",
             return_value=True), patch("builtins.print"):
        result = pv.probe_values(model, proc, samples, thinking=True, max_tokens=4, contrast=True, initial={2},
                                 helpers=(grounding.region_map, grounding.move_box,
                                          grounding.valid_box, grounding.record_scores))
    row = result[1, 0]
    assert [row[k] for k in ("native", "routed", "rotated", "damped", "matched", "gt", "sham",
                             "routed_think")] == [0, 1, 0, 0, 0, 1, 0, 1]
    assert not model.layers[1]._forward_pre_hooks
    with pytest.raises(RuntimeError, match="stop"):
        with use_patch_contrast(model):
            raise RuntimeError("stop")
    assert not model.layers[1]._forward_pre_hooks
