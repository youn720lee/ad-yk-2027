"""Test the new ablation on the matched cohort and exact, unpadded CycleGRPO targets."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image

import cycle_comparison
from cycle_box_targets import attach_targets
from morphology_data import prepare
from morphology_grpo import read_pairs
from test_morphology_data import fixture


class ComparisonTests(unittest.TestCase):
    def test_mask_boxes_are_exclusive_and_not_padded_patch_coordinates(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = fixture(Path(tmp).resolve())
            with redirect_stdout(io.StringIO()):
                prepare(args.data, args.image_root, args.sft, args.morphology_data.parent, 17)
            rows = read_pairs(args)
            fingerprint = attach_targets(rows, args.image_root)
            self.assertEqual(fingerprint, attach_targets(rows, args.image_root))
            for row in rows:
                expected = [45, 45, 91, 51] if row["defect_type"] == "scratch" else [45, 45, 57, 57]
                self.assertEqual(row["target_box"], expected)
                self.assertEqual(row["original_size"], [100, 100])
                self.assertNotEqual(expected, row["candidates"][row["target_index"]]["crop"])
            with Image.open(rows[0]["original_image"]) as img:
                changed = img.convert("RGB")
            changed.putpixel((50, 47), (1, 2, 3))
            changed.save(rows[0]["original_image"])
            with self.assertRaisesRegex(ValueError, "no longer matches"):
                attach_targets(rows, args.image_root)

    def test_annotation_advantages_with_no_visual_calls(self):
        row = dict(image="target", defect_type="scratch", type_options=["pit", "scratch"], target_index=1,
                   candidates=[dict(attributes=dict(shape="elongated", orientation="vertical")),
                               dict(attributes=dict(shape="elongated", orientation="horizontal"))])
        # Control correctness = 1, .5, .5. Annotation bonus = 1, 1, 0.
        texts = [dict(type="scratch", description="elongated, horizontal"),
                 dict(type="pit", description="elongated, horizontal"),
                 dict(type="scratch", description="compact")]
        processor = SimpleNamespace(decode=lambda ids, **kwargs: json.dumps(texts[ids[0]]))
        params = SimpleNamespace(group_size=3, rollout_chunk=1)
        generate = lambda *args: [[0], [1], [2]]
        with patch.dict(sys.modules, {"train_policy": SimpleNamespace(generate=generate)}), patch.object(
            cycle_comparison, "image_prompt", return_value={}
        ), patch.object(cycle_comparison, "update_samples", return_value=(1.0, 1)) as update:
            result = cycle_comparison.annotation_step(params, None, processor, [row], None, [], None)
        stats = result["grade_sums"]
        self.assertEqual(stats["verifier_calls"], 0)
        self.assertEqual(stats["groups_changed_by_annotations"], 1)
        self.assertEqual(stats["attribute_distinctive"], 2)
        self.assertEqual(stats["reward_sum"], 2.0)
        self.assertEqual([w for _, _, w in update.call_args.args[-2]],
                         cycle_comparison.advantages([1.0, 0.75, 0.25]))

    def test_actual_optimizer_updates_positive_action_and_skips_flat_batch(self):
        try:
            import torch
        except ImportError:
            self.skipTest("Torch required for optimizer test")
        from cycle_optimization import update_samples
        logits = torch.nn.Parameter(torch.zeros(2))
        opt = torch.optim.SGD([logits], lr=0.1)

        def optimize(optimizer, params):
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
            optimizer.step()
            optimizer.zero_grad()
            return norm

        policy = SimpleNamespace(logprobs=lambda model, _, ids: model.log_softmax(0)[ids], optimize=optimize)
        args = SimpleNamespace(ppo_epochs=2)
        with patch.dict(sys.modules, {"train_policy": policy}):
            norm, count = update_samples(args, logits, opt, [logits], [({}, [0], 1.), ({}, [1], -1.)], 2)
            self.assertEqual(count, 2)
            self.assertGreater(norm, 0)
            self.assertGreater(logits[0].item(), logits[1].item())
            self.assertEqual(update_samples(args, logits, opt, [logits], [], 2), (0.0, 0))
