import json
import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from cycle_compare import ANNOTATION, BOX, METHODS, ORDER, arm_root, compare_language, validate_training
from evaluate_adapter import adapter_files, file_hash


class CycleComparisonTest(unittest.TestCase):
    def test_arm_provenance_prevents_mixed_cohorts(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            args = SimpleNamespace(sft_exp=root / "sft", morphology=root / "previous", exp=root / "new")
            adapter = args.sft_exp / "sft" / "final"
            adapter.mkdir(parents=True)
            weights = adapter / "adapter_model.safetensors"
            config = adapter / "adapter_config.json"
            weights.write_bytes(b"test weights")
            config.write_text("{}", encoding="utf-8")
            manifests = [args.sft_exp / "data" / "train.jsonl", args.morphology / "data" / "train.jsonl"]
            for path in manifests:
                path.parent.mkdir(parents=True)
                path.write_text(str(path.parent), encoding="utf-8")
            for arm in ORDER:
                folder = arm_root(arm, args) / arm
                folder.mkdir(parents=True)
                settings = dict(mode=arm, out=str(folder), base="qwen", seed=17, steps=128, group_size=8,
                                prompts_per_step=2, ppo_epochs=2, rollout_chunk=2, max_pixels=1048576,
                                max_new_tokens=160, lr=1e-6, save_every=16)
                record = dict(args=settings, versions=["torch-test"], code={"trainer.py": "abc"},
                              data_sha256=file_hash(manifests[0]), morphology_data_sha256=file_hash(manifests[1]),
                              sft_config_sha256=file_hash(config), sft_weights_sha256=file_hash(weights))
                if arm == BOX:
                    record["box_manifest_sha256"] = "f" * 64
                (folder / "run.json").write_text(json.dumps(record), encoding="utf-8")
            validate_training(args)
            path = arm_root(ANNOTATION, args) / ANNOTATION / "run.json"
            changed = json.loads(path.read_text(encoding="utf-8"))
            changed["morphology_data_sha256"] = "different"
            path.write_text(json.dumps(changed), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "cohort"):
                validate_training(args)

    def test_language_score_table_requires_the_same_cases(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            args = SimpleNamespace(sft_exp=root / "sft-run", morphology=root / "previous", exp=root / "new")
            keys = ["baseline", "sft", *ORDER]
            for key in keys:
                folder = root / key
                folder.mkdir()
                record = dict(labels="draft", method=key, cases_sha256="abc", cases_scored=1,
                              metric_unit="percent", scores={"canonical_vs_edit": 100.0})
                (folder / "summary.json").write_text(json.dumps(record), encoding="utf-8")
                adapter = None
                if key != "baseline":
                    run = args.sft_exp / "sft" if key == "sft" else arm_root(key, args) / key
                    model = run / "final"
                    model.mkdir(parents=True)
                    (model / "adapter_config.json").write_text("{}", encoding="utf-8")
                    (model / "adapter_model.bin").write_text(key, encoding="utf-8")
                    adapter = adapter_files(model)
                settings = dict(adapter=adapter, labels="draft", method=key, cases_sha256="abc",
                                base_files={"qwen.bin":"111"}, protocol="111", image_prompt_code="111",
                                versions={"torch": "test"})
                with closing(sqlite3.connect(folder / "answers.sqlite")) as db:
                    db.execute("CREATE TABLE settings(id, value)")
                    db.execute("CREATE TABLE answers(id)")
                    db.execute("INSERT INTO settings VALUES(1,?)", (json.dumps(settings),))
                    db.execute("INSERT INTO answers VALUES(1)")
                    db.commit()
            compare_language(root, "draft", args)
            table = root / "comparison.csv"
            self.assertIn(METHODS[BOX], table.read_text(encoding="utf-8"))
            path = root / BOX / "summary.json"
            original = json.loads(path.read_text(encoding="utf-8"))
            path.write_text(json.dumps(dict(original, cases_sha256="modified")), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "suite"):
                compare_language(root, "draft", args)
            path.write_text(json.dumps(dict(original, method="baseline")), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "model"):
                compare_language(root, "draft", args)
            path.write_text(json.dumps(original), encoding="utf-8")
            with closing(sqlite3.connect(root / BOX / "answers.sqlite")) as db:
                saved = json.loads(db.execute("SELECT value FROM settings").fetchone()[0])
                db.execute("UPDATE settings SET value=?", (json.dumps(dict(saved, protocol="modified")),))
                db.commit()
            with self.assertRaisesRegex(ValueError, "protocol"):
                compare_language(root, "draft", args)


if __name__ == "__main__":
    unittest.main()
