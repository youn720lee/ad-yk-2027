import json
import math
import random
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from mmad_paired_analysis import MODELS, SOURCES, TASKS, mcnemar, source_of


CODE = Path(__file__).resolve().parents[1]
PREFIXES = {"DS-MVTec": "MVTec-AD", "MVTec-LOCO": "MVTec-LOCO", "VisA": "VisA", "GoodsAD": "GoodsAD"}
OBJECT_SUBTYPES = ("Object Structure", "Object Details")
BALANCED_BY_PATH = ("chosen: correct = exact match; AD averages normal and defective accuracy, "
                    "normal = image path contains 'good'; ")


def questions():
    """Stored task labels keep the benchmark's object sub-types, as the evaluator saves them."""
    rng = random.Random(3)
    rows = []
    for prefix in PREFIXES:
        for number in range(36):
            normal = number % 3 == 0
            image = f"{prefix}/part{number % 4}/test/{'good' if normal else 'bad'}/{number:03d}.png"
            tasks = ["Anomaly Detection", "Object Classification", *OBJECT_SUBTYPES]
            if not normal:
                tasks += [task for task in TASKS if task.startswith("Defect")]
            if number % 4 == 1:
                tasks.append("Object Analysis")
            rows.extend((image, index, task, rng.choice("ABCD")) for index, task in enumerate(tasks))
    return rows


def published_scores(rows, predictions, drop_invalid=False):
    """Score like the benchmark: object sub-types pooled, Anomaly Detection averaged over normal and defective."""
    cells = {}
    for (image, _, task, gold), prediction in zip(rows, predictions):
        if drop_invalid and not prediction:
            continue
        if task in OBJECT_SUBTYPES:
            task = "Object Analysis"
        group = "good" in image if task == "Anomaly Detection" else None
        cell = cells.setdefault((PREFIXES[image.split("/")[0]], task, group), [0, 0])
        cell[0] += prediction == gold
        cell[1] += 1
    table = {}
    for source in SOURCES:
        values = []
        for task in TASKS:
            if task == "Anomaly Detection":
                parts = [cells[source, task, flag] for flag in (True, False)]
                values.append(50 * sum(correct / count for correct, count in parts))
            else:
                correct, count = cells[source, task, None]
                values.append(100 * correct / count)
        table[source] = values + [sum(values) / len(values)]
    table["Average"] = [sum(table[source][i] for source in SOURCES) / len(SOURCES) for i in range(len(TASKS) + 1)]
    header = "," + ",".join([*TASKS, "Average"])
    return "\n".join([header, *(name + "," + ",".join(f"{v:.6f}" for v in row) for name, row in table.items())]) + "\n"


def write_model(root, relative, rows, predictions, drop_invalid=False):
    folder = root / relative
    folder.mkdir(parents=True)
    with closing(sqlite3.connect(folder / "answers.sqlite")) as db:
        db.execute("CREATE TABLE settings (value TEXT)")
        db.execute("INSERT INTO settings VALUES ('{}')")
        db.execute("CREATE TABLE answers (image TEXT, idx INTEGER, ref TEXT, task TEXT, gold TEXT, pred TEXT, "
                   "raw TEXT, PRIMARY KEY(image, idx))")
        db.executemany("INSERT INTO answers VALUES (?,?,?,?,?,?,?)",
                       [(image, index, "ref.png", task, gold, prediction, prediction)
                        for (image, index, task, gold), prediction in zip(rows, predictions)])
        db.commit()
    (folder / "scores.csv").write_text(published_scores(rows, predictions, drop_invalid), encoding="utf-8")


def build_root(root, drop_last_answer_of=None, drop_invalid=False):
    rng = random.Random(11)
    rows = questions()

    def answer(gold):
        return gold if rng.random() < 0.7 else rng.choice([c for c in "ABCD" if c != gold])

    predictions = {"baseline": [answer(gold) for _, _, _, gold in rows]}
    predictions["sft"] = [answer(row[3]) if rng.random() < 0.4 else old for row, old in zip(rows, predictions["baseline"])]
    for name, _ in MODELS:
        if name not in predictions:
            predictions[name] = [answer(row[3]) if rng.random() < 0.05 else old for row, old in zip(rows, predictions["sft"])]
    predictions["morphology-annotation-grpo"] = list(predictions["morphology-cycle-grpo"])
    # Only the original model left some questions unanswered.
    for position in range(5, len(rows), 100):
        predictions["baseline"][position] = None if position % 200 == 5 else ""
    for name, relative in MODELS:
        kept = rows[:-1] if name == drop_last_answer_of else rows
        write_model(root, relative, kept, predictions[name][:len(kept)], drop_invalid)
    return rows, predictions


def run_tool(script, root, *extra):
    return subprocess.run([sys.executable, str(CODE / script), "--root", str(root), *extra],
                          capture_output=True, text=True, check=False)


class PairedAnalysisTest(unittest.TestCase):
    def test_exact_mcnemar(self):
        self.assertEqual(mcnemar(0, 0), 1.0)
        self.assertEqual(mcnemar(5, 5), 1.0)
        self.assertAlmostEqual(mcnemar(10, 2), 158 / 4096, places=12)
        self.assertAlmostEqual(mcnemar(0, 7), 2 / 128, places=12)
        exact = 2 * sum(math.comb(644, k) for k in range(311)) / 2 ** 644
        self.assertAlmostEqual(mcnemar(310, 334), exact, places=10)
        self.assertEqual(mcnemar(310, 334), mcnemar(334, 310))

    def test_image_prefixes_map_to_benchmark_sources(self):
        self.assertEqual([source_of(prefix) for prefix in PREFIXES], list(PREFIXES.values()))
        self.assertIsNone(source_of("Tianchi"))

    def test_reproduces_scores_and_reports_paired_differences(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            rows, predictions = build_root(root)
            result = run_tool("mmad_paired_analysis.py", root, "--replicates", "300")
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            report = result.stdout
            self.assertIn(f"integrity: OK, 9 models share {len(rows)} keys", report)
            stored = {label: sum(task == label for _, _, task, _ in rows) for label in ("Object Analysis", *OBJECT_SUBTYPES)}
            self.assertIn(f"OA {sum(stored.values())} (Object Analysis {stored['Object Analysis']} + "
                          f"Object Details {stored['Object Details']} + Object Structure {stored['Object Structure']})", report)
            unanswered = sum(not prediction for prediction in predictions["baseline"])
            self.assertGreater(unanswered, 5)
            self.assertIn(f"invalid predictions (NULL or empty): baseline {unanswered}; none in the other 8 models", report)
            self.assertIn(BALANCED_BY_PATH + "an invalid prediction counts as wrong", report)
            self.assertNotIn("NO RULE REPRODUCES", report)
            only_sft = sum(s == g != b for (_, _, _, g), s, b in zip(rows, predictions["sft"], predictions["baseline"]))
            only_base = sum(b == g != s for (_, _, _, g), s, b in zip(rows, predictions["sft"], predictions["baseline"]))
            self.assertIn(f"sft - baseline | all {len(rows)} q: only1={only_sft} only2={only_base} ", report)
            identical = report.split("morphology-cycle-grpo - morphology-annotation-grpo")[1].split("-- [")[0]
            self.assertIn("only1=0 only2=0 net=+0 p=1.0000 | pred differs on 0.00%", identical)
            self.assertEqual(identical.count("+0.000 [ +0.000, +0.000]"), len(TASKS) + 1)

    def test_follows_scores_that_leave_out_invalid_predictions(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            build_root(root, drop_invalid=True)
            result = run_tool("mmad_paired_analysis.py", root, "--replicates", "10")
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn(BALANCED_BY_PATH + "invalid predictions are left out of the score", result.stdout)
            self.assertNotIn("NO RULE REPRODUCES", result.stdout)

    def test_names_the_cells_that_no_rule_reproduces(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            build_root(root)
            scores = root / dict(MODELS)["sft"] / "scores.csv"
            lines = scores.read_text(encoding="utf-8").splitlines()
            row = next(i for i, line in enumerate(lines) if line.startswith("VisA,"))
            cells = lines[row].split(",")
            cells[4] = f"{float(cells[4]) + 1.5:.6f}"   # Defect Description
            lines[row] = ",".join(cells)
            scores.write_text("\n".join(lines) + "\n", encoding="utf-8")
            result = run_tool("mmad_paired_analysis.py", root, "--replicates", "10")
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("NO RULE REPRODUCES EVERY scores.csv", result.stdout)
            self.assertRegex(result.stdout, r"!!!   sft \| VisA \| Defect Description: ours \d+\.\d{4}, scores\.csv \d+\.\d{4}")
            self.assertIn(BALANCED_BY_PATH + "an invalid prediction counts as wrong", result.stdout)

    def test_stops_when_models_answered_different_questions(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            build_root(root, drop_last_answer_of="grpo")
            result = run_tool("mmad_paired_analysis.py", root, "--replicates", "10")
            self.assertEqual(result.returncode, 1)
            self.assertIn("INTEGRITY: grpo keys differ", result.stdout)
            self.assertNotIn("Per pair", result.stdout)

    def test_stops_on_a_task_label_the_benchmark_does_not_score(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            rows, _ = build_root(root)
            for _, relative in MODELS:
                with closing(sqlite3.connect(root / relative / "answers.sqlite")) as db:
                    db.execute("UPDATE answers SET task = 'Texture Analysis' WHERE task = 'Defect Analysis'")
                    db.commit()
            result = run_tool("mmad_paired_analysis.py", root, "--replicates", "10")
            self.assertEqual(result.returncode, 1)
            relabelled = sum(task == "Defect Analysis" for _, _, task, _ in rows)
            self.assertIn(f"unknown task labels (label: questions): 'Texture Analysis': {relabelled}", result.stdout)
            self.assertNotIn("Per pair", result.stdout)


class ServerStatusTest(unittest.TestCase):
    def test_summarizes_training_and_evaluation_without_writing(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            build_root(root)
            arm = root / "runs" / "morphology-grpo-cap1000-steps128-seed17-v1" / "morphology-cycle-grpo"
            (arm / "metrics").mkdir(parents=True)
            for step in range(1, 9):
                sums = dict(rollouts=16, valid_schema=14, correctness_sum=4.0, attribute_distinctive=6,
                            visual_cycle_correct=4, groups=2, flat_groups=0, optimizer_updates=2)
                record = dict(grade_sums=sums, grad_norm=0.5, generated_tokens=300, reward_mean=0.25, step=step)
                (arm / "metrics" / f"{step:07d}.json").write_text(json.dumps(record), encoding="utf-8")
            (arm / "checkpoint-0000008").mkdir()
            before = sorted((p.relative_to(root).as_posix(), p.stat().st_size) for p in root.rglob("*") if p.is_file())
            result = run_tool("server_status.py", root)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            report = result.stdout
            self.assertIn("[morphology-cycle-grpo] dir=True steps_logged=8 last_checkpoint=checkpoint-0000008 "
                          "final=False diagnostics=False", report)
            self.assertIn("correctness by quarter : [0.25, 0.25, 0.25, 0.25]", report)
            self.assertIn('"attribute_distinctive": 48', report)
            self.assertIn("[cyclegrpo-box] dir=False steps_logged=0", report)
            answered = len(questions())
            self.assertRegex(report, rf"baseline\s+answers={answered} scores.csv=True receipt=False")
            after = sorted((p.relative_to(root).as_posix(), p.stat().st_size) for p in root.rglob("*") if p.is_file())
            self.assertEqual(before, after)


if __name__ == "__main__":
    unittest.main()
