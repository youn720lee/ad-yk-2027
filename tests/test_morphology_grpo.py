"""Exercise the rollout-to-optimizer path without loading Qwen or a GPU."""
import json
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import morphology_grpo as trainer


class Retrieval(unittest.TestCase):
    candidates = [{"image": "first"}, {"image": "other"}]

    def test_order_bias_and_abstention(self):
        for target in (0, 1):
            for choice in ("A", "B", "X"):
                self.assertFalse(trainer.retrieve_both_orders(self.candidates, target, "horizontal",
                                                             lambda paths, desc: choice))
            match = self.candidates[target]["image"]
            self.assertTrue(trainer.retrieve_both_orders(self.candidates, target, "horizontal",
                                                        lambda paths, desc: "AB"[paths.index(match)]))

    def test_relative_credit_ignores_uniform_bonus_and_scale(self):
        a = trainer.advantages([0.1, 0.8, 0.4])
        self.assertFalse(trainer.changed_signal(a, trainer.advantages([0.5, 1.2, 0.8])))
        self.assertFalse(trainer.changed_signal(a, trainer.advantages([0.2, 1.6, 0.8])))
        self.assertTrue(trainer.changed_signal(a, trainer.advantages([0.1, 0.8, 1.4])))
        self.assertTrue(trainer.changed_signal(trainer.advantages([1, 1]), trainer.advantages([1, 0])))

    def test_sample_grade_cache_and_update(self):
        try:
            import torch
        except ImportError:
            self.skipTest("Torch is required for the CPU optimizer check")
        row = dict(image="target", defect_type="scratch", type_options=["pit", "scratch"], target_index=1,
                   candidates=[dict(image="foil", attributes=dict(shape="elongated", orientation="vertical")),
                               dict(image="target", attributes=dict(shape="elongated", orientation="horizontal"))])
        responses = [dict(type="scratch", description="elongated, horizontal"),
                     dict(type="pit", description="elongated, horizontal"),
                     dict(type="scratch", description="compact")]
        processor = SimpleNamespace(decode=lambda ids, **kwargs: json.dumps(responses[ids[0]]))
        mock_policy = SimpleNamespace(
            generate=lambda *args: [[0], [1], [2]],
            logprobs=lambda model, inputs, ids: model.log_softmax(0)[ids],
        )

        def step(optimizer, params):
            grad = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
            optimizer.step()
            optimizer.zero_grad()
            return grad

        mock_policy.optimize = step
        for mode in (trainer.CONTROL, trainer.CYCLE):
            params = torch.nn.Parameter(torch.zeros(3))
            optimizer = torch.optim.SGD([params], lr=0.05)
            args = SimpleNamespace(group_size=3, rollout_chunk=1, ppo_epochs=2, mode=mode)
            with patch.dict(sys.modules, {"train_policy": mock_policy}), patch.object(
                trainer, "image_prompt", return_value={}
            ), patch.object(trainer, "frozen_choice", side_effect=lambda actor, proc, cfg, paths, words:
                            "AB"[paths.index("target")]) as judge:
                result = trainer.group_step(args, params, processor, [row], optimizer, [params], None, None)
            stats = result["grade_sums"]
            self.assertEqual(stats["optimizer_updates"], 2)
            self.assertEqual(stats["rollouts"], 3)
            self.assertGreater(params[0].item(), params[2].item())
            self.assertEqual(judge.call_count, 2 if mode == trainer.CYCLE else 0)
            if mode == trainer.CYCLE:
                self.assertEqual(stats["groups_changed_by_cycle"], 1)
                self.assertEqual(stats["visual_cycle_correct"], 2)
                for call in judge.call_args_list:
                    self.assertEqual(call.args[-1], "elongated shape and horizontal long axis")


if __name__ == "__main__":
    unittest.main()
