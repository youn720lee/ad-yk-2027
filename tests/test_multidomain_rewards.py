"""Regression tests for the three GRPO objectives; no model or GPU required."""
import unittest

from multidomain_rewards import MODES, credit_weights, grade_completion


class CharacterTokenizer:
    def decode(self, tokens, **_):
        return "".join(chr(token) for token in tokens if token)


class BoxRewardTest(unittest.TestCase):
    first = "<evidence>defect [1,2,3,4]</evidence>"
    second = "<evidence>defect [7,8,9,10]</evidence>"

    def grade(self, mode, evidence, verify, answer="A"):
        text = evidence + f"<answer>{answer}</answer>"
        ids = list(map(ord, text)) + [0]  # include a decoded-empty EOS token
        return grade_completion(mode, CharacterTokenizer(), ids, "A", {"A": "yes", "B": "no"}, verify)

    def test_response_reward_and_coordinate_masks_are_different(self):
        verify = lambda box: box[0] == 1
        # Deliberately give the wrong answer so the group reward and box signal can disagree.
        for mode, expected in zip(MODES, (0.1, 0.35, 0.1)):
            with self.subTest(mode=mode):
                reward, gates, _ = self.grade(mode, self.first, verify, answer="B")
                self.assertAlmostEqual(reward, expected)
                self.assertEqual(any(gates), mode == "evidence-aware-grpo")
        reward, gates, _ = self.grade("response-level-box-grpo", self.second, verify)
        self.assertAlmostEqual(reward, 0.75)
        self.assertFalse(any(gates))

    def test_mixed_boxes_gate_only_their_coordinates(self):
        prefix = self.first + self.second
        verify = lambda box: box[0] == 1
        reward, gates, stats = self.grade("evidence-aware-grpo", prefix, verify)
        self.assertEqual((reward, stats["supported"], stats["unsupported"]), (1.0, 1, 1))
        text = prefix + "<answer>A</answer>"
        self.assertEqual("".join(c for c, g in zip(text, gates) if g == 1), "1234")
        self.assertEqual("".join(c for c, g in zip(text, gates) if g == -1), "78910")
        self.assertEqual(gates[-1], 0)
        self.assertEqual(credit_weights(2, gates).count(0), 5)
        self.assertEqual(credit_weights(-2, gates).count(0), 4)
        reward, gates, _ = self.grade("response-level-box-grpo", prefix, verify)
        self.assertEqual(reward, 1.0)
        self.assertFalse(any(gates))

    def test_none_invalid_and_abstentions(self):
        def unexpected_call(box):
            self.fail(f"Unexpected verifier call for {box}")
        for mode in MODES:
            for prefix, reward in [("<evidence>none</evidence>", 1.0), (self.first + "extra", 0.9)]:
                with self.subTest(mode=mode, prefix=prefix):
                    actual, gates, stats = self.grade(mode, prefix, unexpected_call)
                    self.assertAlmostEqual(actual, reward)
                    self.assertFalse(any(gates))
                    self.assertEqual(stats["box_score"], 0)
            actual, gates, stats = self.grade(mode, self.first, lambda box: None)
            self.assertAlmostEqual(actual, 1.0)
            self.assertFalse(any(gates))
            self.assertEqual(stats["unjudged"], int(mode != "grpo"))
