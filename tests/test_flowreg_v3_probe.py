from pathlib import Path
import sys
import unittest
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image
import torch
import torch.nn as nn

from flowreg_v3_probe import (
    box_containment,
    compute_auroc,
    compute_patch_discrepancy_map,
    crop_pil_normalized,
    discrepancy_map_to_crop_boxes,
    draw_thin_gt_box,
    extract_json_object,
    extract_multidepth_discrepancy,
    grid_cell_from_xy,
    infer_spatial_grid,
    parse_cot_prediction,
    validate_distilled_mcq,
)


class _TinyLayer(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(dim))

    def forward(self, hidden_states, **kwargs):
        return (hidden_states * self.scale,)


class _TinyVLModel(nn.Module):
    def __init__(self, dim=16, num_layers=10):
        super().__init__()
        self.device = torch.device("cpu")
        self.config = SimpleNamespace(
            vision_start_token_id=1,
            vision_end_token_id=2,
            image_token_id=3,
            vision_config=SimpleNamespace(spatial_merge_size=2),
        )
        self.model = SimpleNamespace(
            language_model=SimpleNamespace(layers=nn.ModuleList([_TinyLayer(dim) for _ in range(num_layers)]))
        )
        self._preset_embeds = None

    def forward(self, input_ids=None, **kwargs):
        h = self._preset_embeds.clone()
        for layer in self.model.language_model.layers:
            h = layer(h)[0]
        return SimpleNamespace(logits=h)


class _TinyProcessor:
    def __init__(self, grid_hw=(6, 6)):
        self.grid_hw = grid_hw
        self.tokenizer = SimpleNamespace(convert_tokens_to_ids=lambda s: {"<|vision_start|>": 1, "<|vision_end|>": 2, "<|image_pad|>": 3}[s])

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=False):
        return "<ref><qry>"

    def __call__(self, text=None, images=None, return_tensors="pt"):
        h, w = self.grid_hw
        n = h * w
        # [10, 1, 3*n, 2, 11, 1, 3*n, 2, 12]
        ids = [10, 1] + [3] * n + [2, 11, 1] + [3] * n + [2, 12]
        return {
            "input_ids": torch.tensor([ids], dtype=torch.long),
            "attention_mask": torch.ones((1, len(ids)), dtype=torch.long),
            "image_grid_thw": torch.tensor([[1, h * 2, w * 2], [1, h * 2, w * 2]], dtype=torch.long),
        }


class FlowRegV3ProbeTests(unittest.TestCase):
    def test_spatial_grid_and_translation_invariant_discrepancy(self):
        self.assertEqual(infer_spatial_grid(36, [1, 12, 12], default_merge=2), (6, 6))
        self.assertEqual(infer_spatial_grid(48, [1, 12, 16], default_merge=2), (6, 8))

        torch.manual_seed(7)
        h, w, dim = 12, 12, 32
        # Build smooth spatial feature map for normal ref
        ref_2d = torch.randn(h, w, dim)
        ref_feats = ref_2d.reshape(h * w, dim)

        # Normal query shifted by 1 column (cyclic) -> near-zero discrepancy everywhere!
        norm_2d = torch.roll(ref_2d, shifts=1, dims=1)
        disc_norm = compute_patch_discrepancy_map(norm_2d.reshape(-1, dim), ref_feats, (h, w), (h, w))
        self.assertLess(disc_norm["image_score"], 1e-4)

        # Defective query: plant distinct anomaly block at bottom-left (rows 8..10, cols 1..3)
        def_2d = norm_2d.clone()
        anomaly_vec = torch.randn(dim) * 10.0
        def_2d[8:11, 1:4] = anomaly_vec
        disc_def = compute_patch_discrepancy_map(def_2d.reshape(-1, dim), ref_feats, (h, w), (h, w))

        self.assertGreater(disc_def["image_score"], 0.3)
        self.assertEqual(compute_auroc([disc_norm["image_score"], disc_def["image_score"]], [0, 1]), 100.0)
        cx, cy = disc_def["peak_xy_norm"]
        self.assertEqual(grid_cell_from_xy(cx, cy), "bottom left")

        q_box, r_box = discrepancy_map_to_crop_boxes(disc_def)
        gt_box = (1 / 12.0, 8 / 12.0, 4 / 12.0, 11 / 12.0)
        self.assertGreaterEqual(box_containment(q_box, gt_box), 0.90)
        # Ensure matched ref box is valid and in bounds
        self.assertTrue(0.0 <= r_box[0] < r_box[2] <= 1.0)
        self.assertTrue(0.0 <= r_box[1] < r_box[3] <= 1.0)

    def test_multidepth_hook_extraction_end_to_end(self):
        h, w, dim = 6, 6, 16
        model = _TinyVLModel(dim=dim, num_layers=10)
        proc = _TinyProcessor(grid_hw=(h, w))
        n = h * w
        seq_len = 2 * n + 7
        torch.manual_seed(11)
        embeds = torch.randn(1, seq_len, dim)
        # Make query visual tokens match ref except top-right corner patch (row 0, col 5)
        ref_slice = slice(2, 2 + n)
        qry_slice = slice(2 + n + 3, 2 + 2 * n + 3)
        embeds[:, qry_slice] = embeds[:, ref_slice]
        embeds[0, qry_slice.start + 5] = -embeds[0, ref_slice.start + 5] * 5.0
        model._preset_embeds = embeds

        im = Image.new("RGB", (64, 64), (120, 120, 120))
        maps, (qhw, rhw) = extract_multidepth_discrepancy(model, proc, im, im, depths=(0, 4, 8))
        self.assertEqual(qhw, (6, 6))
        self.assertEqual(rhw, (6, 6))
        self.assertEqual(set(maps.keys()), {"L0", "L4", "L8", "L0+L4"})
        for k in ("L0", "L4", "L8", "L0+L4"):
            cx, cy = maps[k]["peak_xy_norm"]
            self.assertEqual(grid_cell_from_xy(cx, cy), "top right")

    def test_cot_parser_json_extractor_and_crop_helpers(self):
        opts = {"A": "Scratch", "B": "Dent", "C": "Stain", "D": "Crack"}
        self.assertEqual(parse_cot_prediction("Comparing the images, there is a linear mark. Answer: A", opts)[0], "A")
        self.assertEqual(parse_cot_prediction("Not A or B, clearly a dark spot.\nAnswer: (C).", opts)[0], "C")
        self.assertEqual(parse_cot_prediction("D", opts)[0], "D")
        self.assertEqual(parse_cot_prediction("Unclear output without letter", opts)[0], "")

        raw_json = '```json\n{"rich_evidence": "A chip on the rim.", "dc_mcq": {"question": "What is the defect type?", "options": {"A": "Chip", "B": "Scratch", "C": "Stain", "D": "Burn"}, "answer": "A"}}\n```'
        obj = extract_json_object(raw_json)
        self.assertIsNotNone(obj)
        ok, reason = validate_distilled_mcq(obj["dc_mcq"])
        self.assertTrue(ok, reason)

        bad_dup = {"question": "What is the defect type?", "options": {"A": "Chip", "B": "chip", "C": "Stain", "D": "Burn"}, "answer": "A"}
        self.assertFalse(validate_distilled_mcq(bad_dup)[0])

        img = Image.new("RGB", (200, 100), (80, 90, 100))
        boxed = draw_thin_gt_box(img, [20, 10, 60, 50])
        self.assertEqual(boxed.size, (200, 100))
        crop = crop_pil_normalized(img, (0.1, 0.1, 0.4, 0.5), out_max_edge=448, out_min_edge=336)
        self.assertGreaterEqual(max(crop.size), 336)


if __name__ == "__main__":
    unittest.main()
