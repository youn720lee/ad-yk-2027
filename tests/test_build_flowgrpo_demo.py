"""Offline demo contract tests. No checkpoint, GPU or MMAD assets required."""
from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch

import build_flowgrpo_demo as demo


class DemoTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_excludes_pre_grpo_and_wrong_checkpoint(self):
        run = self.root / "123456789abc"
        train = run / "C"
        out = run / "mmad/C-direct"
        train.mkdir(parents=True)
        out.mkdir(parents=True)
        (out / "predictions.jsonl").touch()
        tag = dict(step=0, flowreg_weights_sha256="f" * 64)
        receipt = dict(mode="flowreg", template="random", thinking=False, max_pixels=1003520,
                       completed_images=8366, completed_qas=39670, annotation_sha256=demo.DIGEST,
                       flowreg_weights_sha256="a" * 64, flowreg_path=(train / "best_direct").as_posix())
        provenance = train / "checkpoint_provenance.json"
        (out / "evaluation_receipt.json").write_text(json.dumps(receipt))
        for step, sha, error in [(0, "a", "Step 0"), (5, "b", "mismatch"), (5, "a", None)]:
            tag.update(step=step, flowreg_weights_sha256=sha * 64)
            provenance.write_text(json.dumps(dict(tags=dict(best_direct=tag))))
            if error:
                with self.assertRaisesRegex(ValueError, error):
                    demo.check_run(run)
            else:
                self.assertEqual((out, tag), demo.check_run(run))

    def test_requires_recorded_answer_and_matching_images(self):
        image, ref = "VisA/pcb1/test/bad/001.JPG", "VisA/pcb1/train/good/002.JPG"
        for key in (image, ref):
            path = self.root / key
            path.parent.mkdir(parents=True)
            path.touch()
        question = dict(type="Defect Classification", Question="Q", Answer="A", Options={"A": "X", "B": "Y"})
        entry = dict(conversation=[question], random_templates=[ref])
        row = dict(image=image, idx=0, ref=ref, task=question["type"], gold="A", pred="A", raw="A")
        with patch.object(demo, "IMAGES", self.root):
            for change in (dict(pred="B", raw="B"), dict(raw="B"), dict(raw=""), dict(correct=False)):
                self.assertIsNone(demo.candidate({**row, **change}, entry, None))
            with self.assertRaisesRegex(ValueError, "DB mismatch"):
                demo.candidate(row, entry, {})
            with self.assertRaisesRegex(ValueError, "Question mismatch"):
                demo.candidate({**row, "ref": image}, entry, None)
            self.assertEqual("DC", demo.candidate(row, entry, None)["t"])

    def test_requires_every_task_and_escapes_script_end(self):
        with self.assertRaisesRegex(ValueError, "No validated"):
            demo.choose({})
        self.assertEqual(demo.TEMPLATE.read_text(encoding="utf-8").count("__DATA__"), 1)
        with patch.object(demo, "TEMPLATE", self.root / "template"):
            demo.TEMPLATE.write_text("__DATA__")
            output = demo.render([], "</script>", {"step": 1, "flowreg_weights_sha256": "a" * 64})
            self.assertNotIn("</script>", output)
            self.assertEqual("</script>", json.loads(output)["meta"]["run"])

    def test_prefers_shared_image_pair_for_related_answers(self):
        complete = "VisA/pcb1/test/bad/001.JPG"
        partial = "VisA/pcb1/test/bad/050.JPG"
        pool = {t: [dict(t=t, image=complete, ref="same", idx=0),
                    dict(t=t, image=partial, ref=t, idx=0)] for t in demo.TASKS}
        rows = demo.choose(pool)
        self.assertEqual([r["image"] for r in rows[::2]], [complete] * 7)

    def test_repeat_export_preserves_older_html(self):
        target = self.root / "demo.html"
        target.write_text("older")
        actual = demo.save(target, "new", "000000000000", 20)
        self.assertEqual("older", target.read_text())
        self.assertEqual(actual, demo.save(target, "new", "000000000000", 20))
        self.assertEqual("new", actual.read_text())


if __name__ == "__main__":
    unittest.main()
