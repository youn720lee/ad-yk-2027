"""Numerical reference and mask tests for paired patch scatter."""
import unittest

import torch

from flowreg_model import _paired_scatter, _read_morphology, _scatter_scores, build_query_patch_coords_01


def literal_scores(a, residual):
    """Delete one patch, refit the center, keep all retained weights unchanged."""
    def scatter(w):
        center = (w @ residual) / w.sum(-1, keepdim=True).clamp_min(1e-12)
        dist2 = (residual[:, None] - center[:, :, None]).square().sum(-1)
        return (w * dist2).sum(-1)

    full = scatter(a)
    scores = []
    for i in range(a.size(-1)):
        rest = a.clone()
        rest[:, :, i] = 0.
        scores.append(full - scatter(rest))
    return torch.stack(scores, dim=-1)


class ScatterTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(73)

    def test_deletion_refits_mean_including_peaky_attention(self):
        x = torch.randn(2, 19, 12, dtype=torch.float64)
        for scale in (1., 10., 30.):
            a = (scale * torch.randn(2, 8, 19, dtype=x.dtype)).softmax(-1)
            expected = literal_scores(a, x)
            torch.testing.assert_close(_scatter_scores(a, x), expected, rtol=0, atol=1e-9)
            torch.testing.assert_close(_scatter_scores(a.float(), x.float()).double(),
                                       expected, rtol=0, atol=1e-5)

    def test_common_shift_and_permutation_preserve_box(self):
        coords, mask = build_query_patch_coords_01(2, 20)
        mask[:, :4] = False
        a = torch.rand(2, 8, 20, dtype=torch.float64)
        x = torch.randn(2, 20, 7, dtype=a.dtype)
        p, fallback, box, paired = _paired_scatter(a, x, coords, mask)
        p2, _, box2, paired2 = _paired_scatter(a.roll(1, 1), x + 10., coords, mask)
        self.assertFalse(fallback.any() or paired[..., :4].any())
        torch.testing.assert_close(p, p2)
        torch.testing.assert_close(box, box2)
        torch.testing.assert_close(paired.roll(1, 1), paired2)
        masked = a * mask[:, None]
        scores = literal_scores(masked / masked.sum(-1, keepdim=True), x)
        merged = scores.sum(1)
        torch.testing.assert_close(p, merged / merged.sum(-1, keepdim=True))
        torch.testing.assert_close(paired, scores / scores.sum(-1, keepdim=True))

    def test_degenerate_rows_skip_read_and_preserve_reference(self):
        coords, mask = build_query_patch_coords_01(4, 12)
        mask[:, :4] = False
        mask[1] = False
        a = torch.ones(4, 8, 12)
        a[0, 0, 5:] = 0.  # one visible Query patch for this register
        a[2] = 1e-18
        x = torch.randn(4, 12, 8, requires_grad=True)
        with torch.no_grad():
            x[3] = .7
        p, fallback, box, paired = _paired_scatter(a, x, coords, mask)
        self.assertEqual(fallback.tolist(), [False, True, True, True])
        self.assertFalse(paired[0, 0].any() or paired[1:].any() or p[1:3].any())
        torch.testing.assert_close(p[3, 4:], torch.full((8,), .125))
        torch.testing.assert_close(box[1:3], torch.tensor([[.5, .5, 1., 1.]]).expand(2, -1))
        probs = torch.randn(4, 2, 24, 12).softmax(-1)
        visible = mask[:, None, None].expand(-1, 1, 24, -1).clone()
        visible[:, :, 17, 9:] = False
        out = _read_morphology(probs, visible, torch.ones(4), paired)
        self.assertTrue(torch.equal(probs[:, :, :17], out[:, :, :17]))
        self.assertTrue(torch.equal(probs[1:], out[1:]))
        self.assertTrue(torch.equal(probs.masked_select(~visible), out.masked_select(~visible)))
        torch.testing.assert_close(out.sum(-1), probs.sum(-1))
        (box.sum() + out.square().sum()).backward()
        self.assertTrue(torch.isfinite(x.grad).all())
