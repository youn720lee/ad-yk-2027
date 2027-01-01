"""Test the decoder value intervention without private data or model weights."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from flowreg_value_transport import transport_query_values, use_query_values
import flowreg_probe_grounding as grounding
import flowreg_probe_values as pv


class TestValueTransport(unittest.TestCase):
    def test_conditional_attention_identity_and_gradients(self):
        torch.manual_seed(25)
        values = torch.randn(2, 8, 12, requires_grad=True)
        roles = torch.tensor([[0, 1, 1, 0, 2, 2, 2, 0], [0, 0, 0, 2, 2, 0, 0, 0]])
        maps = torch.tensor([[0., 0., .2, .8, 0.], [.4, .6, 0., 0., 0.]], requires_grad=True)
        gates = torch.tensor([.35, .88], requires_grad=True)
        edited = transport_query_values(values, roles, maps, gates)
        self.assertTrue(torch.equal(edited[roles != 2], values[roles != 2]))
        for i in range(2):
            a = torch.randn(4, 8).softmax(-1)
            desired = a.clone()
            q = roles[i] == 2
            p = maps[i, :int((roles[i] > 0).sum())][roles[i, roles[i] > 0] == 2]
            desired[:, q] = (1-gates[i]) * a[:, q] + gates[i] * a[:, q].sum(-1, keepdim=True) * p
            torch.testing.assert_close(a @ edited[i], desired @ values[i])
            torch.testing.assert_close(a[:, q].sum(-1), desired[:, q].sum(-1))
        edited.square().sum().backward()
        for x in (maps, gates, values):
            self.assertTrue(x.grad.isfinite().all() and x.grad.abs().sum() > 0)

    def test_zero_support_or_gate_and_no_mutation(self):
        v = torch.randn(2, 3, 5).bfloat16()
        x = torch.tensor([[0, 2, 2], [1, 2, 0]])
        p = torch.tensor([[.2, .8], [0., 0.]])
        self.assertTrue(torch.equal(transport_query_values(v, x, p, torch.tensor([0., 1.])), v))
        self.assertTrue(torch.equal(transport_query_values(v, x, p[:, :0], torch.ones(2)), v))

    def test_external_probe_with_cached_decode(self):
        def prep(processor, rec, **kwargs):
            return [dict(record=rec, mcq=mcq, mcq_idx=i, task=mcq["task"], is_defective=True,
                         inputs=dict(input_ids=torch.ones(1, 5, dtype=torch.long), attention_mask=torch.ones(1, 5)))
                    for i, mcq in enumerate(rec["mcqs"])]

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.param = torch.nn.Parameter(torch.tensor(1.))
                self.flowreg = SimpleNamespace(config=dict(layer_idx=0))
                self.proj = torch.nn.Identity()
                self.layers = [None, SimpleNamespace(self_attn=SimpleNamespace(v_proj=self.proj))]
                self._active_ctx = dict(
                    visual_roles=torch.tensor([[1, 0, 2, 2, 0]]),
                    vis_roles_compact=torch.tensor([[1, 2, 2]]),
                    vis_mask_compact=torch.ones(1, 3, dtype=torch.bool),
                    span_grids=[{"qry": (1, 2)}],
                    spatial_pred=dict(focus_gate=torch.ones(1), patch_map=torch.tensor([[0., 1., 0.]])))
            def forward_with_registers(self, batch, **kwargs):
                values = torch.tensor([[[0., 0.], [0., 0.], [0., 5.], [2., 0.], [0., 0.]]])
                return SimpleNamespace(logits=self.proj(values)[:, 3:4]), None, None
            def generate(self, **kwargs):
                self.forward_with_registers({})
                self.proj(torch.zeros(1, 1, 2))
                return torch.ones(1, 7, dtype=torch.long)

        tok = SimpleNamespace(pad_token_id=1, encode=lambda s, **kw: ["ABCD".index(s)])
        proc = SimpleNamespace(tokenizer=tok, batch_decode=lambda *a, **kw: ["Answer: B"])
        samples = [dict(id=1, source="test", defective=True, bbox_norm=[0, 10, 120, 110],
                        mcqs=[dict(task="Defect Localization", answer="B", options={"A":"a", "B":"b"})])]
        model = Model()
        with patch.object(pv, "preprocess_record_mcqs", prep), patch.object(pv, "verify_train_prefix_bit_exact",
                 return_value=True), patch("builtins.print"):
            result = pv.probe_values(model, proc, samples, thinking=True, max_tokens=4,
                                     helpers=(grounding.region_map, grounding.move_box,
                                              grounding.valid_box, grounding.record_scores))
        row = result[1, 0]
        self.assertEqual([row[k] for k in ("native", "routed", "uniform", "gt", "sham", "routed_think")],
                         [0, 1, 1, 1, 0, 1])
        self.assertFalse(model.proj._forward_hooks)
        with self.assertRaisesRegex(RuntimeError, "stop"):
            with use_query_values(model):
                raise RuntimeError("stop")
        self.assertFalse(model.proj._forward_hooks)
