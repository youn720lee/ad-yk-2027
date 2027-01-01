"""Exercise external-val interventions without a checkpoint or MMAD data."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

import flowreg_probe_grounding as probe
import flowreg_model as fm
from tests.test_flowreg_patch import context, module


class ProbeTests(unittest.TestCase):
    def test_subpatch_box_and_padding(self):
        xy, valid = fm.build_query_patch_coords_01(1, 8, vis_roles=torch.tensor([[1, 1] + [2] * 6]),
                                                    span_grids=[{"qry": (2, 3)}])
        box = torch.tensor([[.012, .040, .023, .047]])
        p = probe.region_map(xy, valid, box)
        self.assertEqual(p[0, 2].item(), 1.)
        shifted = probe.move_box(box)
        self.assertEqual(probe.region_map(xy, valid, shifted)[0, -1].item(), 1.)
        torch.testing.assert_close(shifted[:, 2:] - shifted[:, :2], box[:, 2:] - box[:, :2])

    def test_readers_act_on_all_steps_and_restore(self):
        torch.manual_seed(17)
        net = module(paired_scatter=True).velocity_net
        ctx = context()
        x = torch.randn(1, 24, 16)
        original = fm._paired_scatter
        box = torch.tensor([[.1, .1, .2, .2]])
        with patch.object(fm, "_paired_scatter", wraps=probe.fixed_reader(box)) as op:
            end, sp = net.integrate(x, **ctx, steps=4, return_spatial=True)
        self.assertEqual(op.call_count, 4)
        self.assertIs(fm._paired_scatter, original)
        torch.testing.assert_close(sp["box_xyxy"], box)
        self.assertTrue((sp["paired_patch_maps"][:, :, 6] == 1).all())
        self.assertTrue(end.isfinite().all())
        stats = probe.map_diagnostics(dict(
            spatial_pred=sp, vis_mask_compact=ctx["vis_mask"], vis_roles_compact=ctx["vis_roles"],
            span_grids=ctx["span_grids"]), [dict(record=dict(
                ref="normal", defective=True, bbox_norm=[100, 100, 200, 200]))])[0]
        self.assertAlmostEqual(stats["iou"], 1.0, places=5)
        self.assertEqual(stats["row_tv"], 0.)
        self.assertAlmostEqual(stats["chance"], 1/6)

    def test_end_to_end_same_subset(self):
        def prep(proc, rec, **kw):
            item = dict(input_ids=torch.ones(1, 4, dtype=torch.long), attention_mask=torch.ones(1, 4))
            return [dict(record=rec, mcq=m, inputs=item, prior_inputs=item, mcq_idx=i,
                         task=m["task"], is_defective=rec["defective"]) for i, m in enumerate(rec["mcqs"])]

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.net = module(paired_scatter=True).velocity_net

            def base_model(self, **kw):
                return SimpleNamespace(logits=torch.tensor([[[1., 2.]]]))

            def forward_with_registers(self, batch, skip_velocity=False, **kw):
                ctx = context()
                _, sp = self.net.integrate(torch.randn(1, 24, 16), **ctx, steps=4, return_spatial=True)
                logits = torch.tensor([[[3. if skip_velocity else 1., 2.]]])
                return SimpleNamespace(logits=logits), dict(
                    spatial_pred=sp, span_grids=ctx["span_grids"],
                    vis_mask_compact=ctx["vis_mask"], vis_roles_compact=ctx["vis_roles"]), None

            def generate(self, **kw):
                return torch.ones(1, 9, dtype=torch.long)

        tok = SimpleNamespace(pad_token_id=1, encode=lambda s, **kw: ["ABCD".index(s)])
        proc = SimpleNamespace(tokenizer=tok, batch_decode=lambda *a, **kw: [
            "<think>Box: [100, 100, 200, 200]. Cue: mark.</think>\nAnswer: B"])
        rec = dict(id=1, defective=True, bbox_norm=[100, 100, 200, 200],
                   mcqs=[dict(task="Defect Classification", answer="B", options=dict(A="a", B="b"))])
        with patch.object(probe, "preprocess_record_mcqs", prep), patch.object(
                probe, "verify_train_prefix_bit_exact", return_value=True):
            report = probe.probe(Model(), proc, [rec])
        d = report["Defect Classification"]
        self.assertEqual(d["native-off"]["a_only"], 1)
        self.assertEqual(d["native-think"]["flips"], 0)
        self.assertEqual(d["think_box"]["iou"], 1.)
        self.assertEqual(d["gt-sham"]["n"], 1)
        self.assertEqual(report["text"]["Defect Classification"], 100.)
