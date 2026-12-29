"""Offline demo contract tests. No checkpoint, GPU or MMAD assets required."""
from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch

import build_flowgrpo_demo as demo


class DemoTests(unittest.TestCase):
    def test_patch_run_requires_explicit_switch_and_ignores_legacy_env(self):
        with patch.dict("os.environ", FLOW_RUN="123456789abc"), \
                patch.object(demo, "check_run", side_effect=ValueError("stop before loading")) as check:
            for flags, expected in [([], demo.ROOT / "123456789abc"), (["--patch-contribution"], demo.PATCH_ROOT)]:
                with patch("sys.argv", ["demo", *flags]), self.assertRaisesRegex(ValueError, "stop before"):
                    demo.main()
                check.assert_called_with(expected)
            with self.assertRaisesRegex(ValueError, "12-character"):
                demo.select_run("patch-contribution")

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

    def test_seven_different_products_and_no_repeated_photos(self):
        pool = {}
        for code in demo.TASKS:
            pool[code] = [dict(t=code, image=f"VisA/{category}/test/bad/{i:03}.JPG",
                               ref=f"VisA/{category}/train/good/{i:03}.JPG",
                               q="Q", idx=0, en={"A": "test"}, pred="A")
                          for category in demo.PRODUCTS[code] for i in range(3)]
        rows = demo.choose(pool)
        self.assertEqual(14, len(rows))
        self.assertEqual(7, len({demo.product(a) for a in rows[::2]}))
        self.assertEqual(28, len({a[k] for a in rows for k in ("image", "ref")}))
        pool["DD"] = [dict(pool["AD"][0], t="DD")]
        pool["AD"] = pool["AD"][:1]
        with self.assertRaisesRegex(ValueError, "distinct"):
            demo.choose(pool)

    def test_accepts_correct_non_pcb_and_rejects_wrong_reference(self):
        image, ref = "VisA/candle/test/bad/000.JPG", "VisA/candle/train/good/009.JPG"
        for key in (image, ref):
            path = self.root / key
            path.parent.mkdir(parents=True)
            path.touch()
        q = dict(type="Defect Localization", Question="Where?", Answer="A", Options={"A":"left", "B":"right"})
        entry = dict(conversation=[q], random_templates=[ref])
        row = dict(image=image, idx=0, ref=ref, task=q["type"], gold="A", pred="A", raw="A")
        with patch.object(demo, "IMAGES", self.root):
            self.assertEqual("DL", demo.candidate(row, entry, None)["t"])
            with self.assertRaisesRegex(ValueError, "Question mismatch"):
                demo.candidate({**row, "ref": image}, entry, None)

    def test_related_answer_requires_both_photos_and_no_cross_link(self):
        query = "VisA/pcb1/test/bad/050.JPG"
        item = dict(image=query, ref="r1", t="AD")
        answer = dict(image=query, ref="r2", t="DL", idx=2, q="Q", en={"A":"left"}, gold="A", pred="A", raw="A")
        demo.add_details([item], {"DL":[answer]})
        self.assertNotIn("detail", item)
        answer["ref"] = "r1"
        demo.add_details([item], {"DL":[answer]})
        self.assertEqual(answer, item["detail"])
        answer["map"] = "unrelated"
        self.assertNotIn("map", item["detail"])

    def test_repeat_export_preserves_older_html(self):
        target = self.root / "demo.html"
        target.write_text("older")
        actual = demo.save(target, "new", "000000000000", 20)
        self.assertEqual("older", target.read_text())
        self.assertEqual(actual, demo.save(target, "new", "000000000000", 20))
        self.assertEqual("new", actual.read_text())


if __name__ == "__main__":
    unittest.main()
