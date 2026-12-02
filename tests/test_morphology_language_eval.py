import csv
import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image, ImageDraw

from evaluate_adapter import file_hash
from morphology_language_eval import (drafts, evaluate_case, load_cohort, prepare, selected_cases,
                                     review_table, save_review, stable_hash, write_results)


def source_fixture(folder):
    raw = folder / "raw"
    product = raw / "mpdd" / "MPDD" / "bracket"
    data = folder / "data"
    data.mkdir()
    for split in ("val", "train"):
        rows = []
        for i, kind in enumerate(("scratch", "pit") if split == "val" else ("normal",)):
            image = product / ("test" if split == "val" else "train") / kind / f"{i}.png"
            image.parent.mkdir(parents=True)
            pic = Image.new("L", (128, 128))
            rect = [40, 40, 90 if kind == "scratch" else 50, 50]
            ImageDraw.Draw(pic).rectangle(rect, fill=255)
            pic.convert("RGB").save(image)
            if split == "val":
                mask = product / "ground_truth" / kind / f"{i}_mask.png"
                mask.parent.mkdir(parents=True)
                pic.save(mask)
            rows.append(dict(split=split, source="mpdd", category="bracket", group=f"{split}/{i}",
                             complete=True, image=str(image), boxes=[rect] if split == "val" else []))
        (data / f"{split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    hashes = {s: file_hash(data / f"{s}.jsonl") for s in ("train", "val")}
    (data / "counts.json").write_text(json.dumps({"manifest_sha256": hashes}), encoding="utf-8")
    return data, raw


class LanguageEvaluationTest(unittest.TestCase):
    def test_prepare_and_preserve_human_review(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data, raw = source_fixture(root)
            out = root / "cases"
            prepare(data, raw, out, 32)
            draft, n, _ = selected_cases(out, "draft")
            self.assertEqual(n, 2)
            self.assertEqual({r["attribute"] for r in draft}, {"shape", "orientation"})
            with self.assertRaisesRegex(ValueError, "No accepted"):
                selected_cases(out, "reviewed")
            with (out / "review.tsv").open(encoding="utf-8", newline="") as f:
                table = list(csv.DictReader(f, delimiter="\t"))
            table[0]["status"] = "accept"
            table[0]["paraphrase"] = "The expert's equivalent description."
            table[1]["status"] = "reject"
            with (out / "review.tsv").open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, list(table[0]), delimiter="\t")
                writer.writeheader()
                writer.writerows(table)
            prepare(data, raw, out, 32)
            reviewed, total, counts = selected_cases(out, "reviewed")
            self.assertEqual(counts, {"accept": 1, "reject": 1})
            self.assertEqual((len(reviewed), total), (1, 2))
            self.assertEqual(reviewed[0]["paraphrase"], table[0]["paraphrase"])
            (out / reviewed[0]["image"]).write_bytes(b"different pixels")
            with self.assertRaisesRegex(ValueError, "Patch does not match"):
                selected_cases(out, "reviewed")

    def test_atomic_review_save_detects_external_edit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data, raw = source_fixture(root)
            out = root / "cases"
            prepare(data, raw, out, 32)
            draft, _, _ = selected_cases(out, "draft")
            table, fingerprint = review_table(out, draft)
            table[0]["status"] = "accept"
            table[0]["original"] = "A personally checked description."
            path = out / "review.tsv"
            updated = save_review(path, table, fingerprint)
            self.assertNotEqual(fingerprint, updated)
            kept, _, counts = selected_cases(out, "reviewed")
            self.assertEqual(counts["pending"], 1)
            self.assertEqual(kept[0]["original"], table[0]["original"])
            with self.assertRaisesRegex(ValueError, "another editor"):
                save_review(path, table, fingerprint)
            self.assertEqual(file_hash(path), updated)

    def test_reject_training_group_overlap(self):
        with tempfile.TemporaryDirectory() as tmp:
            data, raw = source_fixture(Path(tmp))
            path = data / "train.jsonl"
            fields = json.loads(path.read_text())
            fields["group"] = "val/0"
            path.write_text(json.dumps(fields), encoding="utf-8")
            receipt = json.loads((data / "counts.json").read_text())
            receipt["manifest_sha256"]["train"] = file_hash(path)
            (data / "counts.json").write_text(json.dumps(receipt), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "group overlap"):
                load_cohort(data, raw)

    def test_four_conditions_and_resume(self):
        facts = drafts({"shape": "elongated", "orientation": "vertical"}, "0a")
        rows = [dict(id=str(i), image=f"{i}.png", source="mpdd", **facts) for i in (1, 2)]
        valid = {facts["original"], facts["paraphrase"]}
        def answer(_, a, b):
            return {(True, False): "A", (False, True): "B",
                    (True, True): "C", (False, False): "D"}[(a in valid, b in valid)]
        self.assertEqual(evaluate_case(rows[0], answer)["scores"]["all_four"], 1)
        self.assertFalse(any(evaluate_case(rows[0], lambda *unused: "A")["scores"].values()))
        settings = dict(method="fixture", labels="draft", cases_sha256=stable_hash(rows))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            def stop_on_second(image, a, b):
                if image.stem == "2":
                    raise RuntimeError("stopped")
                return answer(image, a, b)
            with self.assertRaisesRegex(RuntimeError, "stopped"):
                write_results(root, rows, 2, {}, settings, root, lambda: stop_on_second)
            called = []
            def complete(image, a, b):
                called.append(image.name)
                return answer(image, a, b)
            write_results(root, rows, 2, {}, settings, root, lambda: complete)
            summary = json.loads((root / "summary.json").read_text())
            self.assertEqual(called, ["2.png"] * 8)
            self.assertEqual(summary["scores"]["all_four"], 100)
            self.assertEqual(summary["cases_scored"], 2)
            with self.assertRaisesRegex(ValueError, "identity changed"):
                write_results(root, rows, 2, {}, dict(settings, labels="reviewed"), root, lambda: complete)


if __name__ == "__main__":
    unittest.main()
