import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

from cycle_box_grpo import caption_and_reference, cycle_credit, group_step, parse_box


class BoxCycleTest(unittest.TestCase):
    def test_parse_single_qwen_box_and_reject_ambiguous_outputs(self):
        for text in ('[0,10,600,999]', '{"bbox_2d":[0,10,600,999]}',
                     '[{"bbox_2d":[0,10,600,999],"label":"scratch"}]'):
            self.assertEqual(parse_box(text), [0, 10, 600, 999])
        for text in ('[2,4,1,30]', '[0,0,0,30]', '[true,0,3,4]', '[0,0,1001,2]',
                     '[{"bbox_2d":[1,2,3,4]},{"bbox_2d":[3,4,5,6]}]', '{"bbox_2d":[]}', 'no target'):
            self.assertIsNone(parse_box(text))

    def test_marking_does_not_change_grounding_image_or_round_tiny_defect_away(self):
        im = Image.new("RGB", (4096, 100), (10, 10, 10))
        marked, gold = caption_and_reference(im, [100, 10, 101, 11])
        self.assertGreater(gold[2] - gold[0], 0)
        self.assertLess(gold[2] - gold[0], 1)
        self.assertEqual(im.getpixel((99, 9)), (10, 10, 10))
        self.assertEqual(marked.getpixel((99, 9)), (0, 255, 255))
        with self.assertRaises(ValueError):
            caption_and_reference(im, [0, 2, 4100, 5])

    def test_groupwise_credit_uses_both_rollouts(self):
        cap, loc, cap_weight, loc_weight = cycle_credit([[0.25, 0.75], [0, 0.25], [0, 0]])
        self.assertEqual(cap, [0.5, 0.125, 0.0])
        self.assertEqual(loc, [[0.125, 0.375], [0.0, 0.03125], [0.0, 0.0]])
        self.assertGreater(cap_weight[0], cap_weight[1])
        self.assertAlmostEqual(sum(cap_weight), 0)
        for siblings in loc_weight:
            self.assertAlmostEqual(sum(siblings), 0)
        self.assertEqual(loc_weight[-1], [0, 0])

    def test_shared_actor_and_inverse_prompt_without_labels(self):
        args = SimpleNamespace(group_size=2, grounding_rollouts=2, rollout_chunk=2)
        actor = object()
        decoded = {0: "A fine horizontal scratch", 1: "[100,200,300,400]",
                   2: "[100,200,300,400]", 3: "not a box"}
        processor = SimpleNamespace(decode=lambda ids, **kwargs: decoded[ids[0]])
        inputs = []

        def encode(proc, photo, text):
            inputs.append((photo.tobytes(), text))
            return len(inputs) - 1

        def generate(model, index, config, n, chunk):
            self.assertIs(model, actor)
            self.assertEqual(n, 2)
            return ([[0], [1]], [[2], [3]], [[2], [2]])[index]

        def update(args, model, opt, params, samples, total):
            self.assertEqual(total, 6)
            self.assertIs(model, actor)
            self.assertEqual([prompt_id for prompt_id, ids, weight in samples], [0, 0, 1, 1])
            self.assertEqual([weight > 0 for prompt_id, ids, weight in samples], [True, False, True, False])
            return 1.5, 1

        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "sample.png"
            im = Image.new("RGB", (100, 50), "black")
            im.save(path)
            rows = [dict(original_image=str(path), original_size=[100, 50], target_box=[10, 10, 30, 20])]
            with patch("cycle_box_grpo.encode", side_effect=encode), patch.dict(sys.modules, {
                "train_policy": SimpleNamespace(generate=generate),
                "cycle_optimization": SimpleNamespace(update_samples=update),
            }):
                result = group_step(args, actor, processor, rows, None, [], None, None)
            self.assertNotEqual(inputs[0][0], im.tobytes())
            self.assertEqual(inputs[1][0], im.tobytes())
            self.assertEqual(inputs[2][0], im.tobytes())
            self.assertIn(decoded[0], inputs[1][1])
            self.assertNotIn(decoded[1], inputs[2][1])
            stats = result["grade_sums"]
            self.assertEqual((stats["caption_rollouts"], stats["grounding_rollouts"]), (2, 4))
            self.assertEqual((stats["valid_captions"], stats["parseable_boxes"], stats["positive_iou_rollouts"]),
                             (1, 3, 1))
            self.assertEqual((stats["caption_reward_sum"], stats["localization_reward_sum"]), (0.5, 0.5))


if __name__ == "__main__":
    unittest.main()
