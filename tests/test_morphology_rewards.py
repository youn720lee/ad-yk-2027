import json
import unittest

from morphology_rewards import reference_completion, response_instruction, score_morphology


def completion(description, defect_type="scratch"):
    return json.dumps({"type": defect_type, "description": description})


class MorphologyRewardTest(unittest.TestCase):
    def setUp(self):
        self.record = {
            "defect_type": "scratch", "type_options": ["scratch", "stain"], "target_index": 0,
            "candidates": [
                {"image": "left.jpg", "attributes": {"shape": "elongated", "orientation": "horizontal"}},
                {"image": "right.jpg", "attributes": {"shape": "elongated", "orientation": "vertical"}},
            ],
        }

    def test_one_word_swap_and_candidate_order(self):
        for target_index in (0, 1):
            record = dict(self.record, target_index=target_index)
            if target_index:
                record["candidates"] = list(reversed(record["candidates"]))
            good = score_morphology(reference_completion(record), record)
            wrong = score_morphology(completion("elongated, vertical"), record)
            tie = score_morphology(completion("elongated"), record)
            self.assertEqual((good["cycle"], good["correctness"]), (1, 1.0))
            self.assertEqual((wrong["cycle"], wrong["correctness"]), (0, 0.75))
            self.assertEqual((tie["tied"], tie["cycle"]), (1, 0))

    def test_cycle_does_not_see_type_order_location(self):
        for name in ("scratch", "stain", None):
            stats = score_morphology(completion("Horizontal and elongated.", name), self.record)
            self.assertEqual(stats["canonical_description"], "elongated shape and horizontal long axis")
            self.assertEqual(stats["cycle"], 1)
            self.assertEqual(stats["type_correct"], int(name == "scratch"))

    def test_missing_attribute_does_not_disambiguate(self):
        self.record["candidates"][1]["attributes"].pop("orientation")
        stats = score_morphology(completion("horizontal"), self.record)
        self.assertEqual((stats["cycle"], stats["tied"]), (0, 1))
        self.record["target_index"] = 1
        stats = score_morphology(completion("elongated; vertical"), self.record)
        self.assertEqual((stats["cycle"], stats["attribute_accuracy"]), (0, 0.5))

    def test_ungraded_type(self):
        self.record["defect_type"] = None
        self.record["type_options"] = []
        stats = score_morphology(completion("elongated, horizontal", None), self.record)
        self.assertEqual((stats["type_graded"], stats["correctness"], stats["cycle"]), (0, 1.0, 1))

    def test_unoffered_label_earns_no_score_even_with_correct_description(self):
        for label, options, gold in (("left patch", ["stain", "scratch"], "scratch"), ("scratch", [], None)):
            record = dict(self.record, type_options=options, defect_type=gold)
            stats = score_morphology(completion("elongated, horizontal", label), record)
            self.assertEqual((stats["schema"], stats["correctness"], stats["cycle"]), (0, 0.0, 0))
            self.assertEqual(stats["canonical_description"], "")

    def test_invalid_unsupported_contradictory_claims(self):
        for text in (
            "no JSON", completion(""), completion("at the top"), completion("not horizontal"),
            completion("elongated and compact"), completion("elongated, scratch"), completion(["elongated"]),
            completion("elongated", {}), '{"type":null,"type":"scratch","description":"elongated"}',
            '{"type":"scratch","description":"elongated","target_index":0}',
        ):
            with self.subTest(text=text):
                stats = score_morphology(text, self.record)
                self.assertEqual((stats["schema"], stats["correctness"], stats["cycle"]), (0, 0.0, 0))
                self.assertEqual(stats["canonical_description"], "")

    def test_unique_type_option_does_not_reveal_answer(self):
        self.assertNotIn("blowhole", response_instruction(["blowhole"]))
        self.assertIn("blowhole", response_instruction(["blowhole", "scratch"]))


if __name__ == "__main__":
    unittest.main()
