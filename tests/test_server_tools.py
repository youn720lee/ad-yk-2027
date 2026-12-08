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

import numpy as np

from mmad_paired_analysis import MODELS, SOURCES, TASKS, mcnemar, source_of


CODE = Path(__file__).resolve().parents[1]
LATER = "cap1000-steps1344-seed17-lr1e-5-v1"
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

    def test_compares_a_later_run_with_sft_and_with_its_first_run(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            rows, predictions = build_root(root)
            rng = random.Random(23)
            first = predictions["morphology-cycle-grpo"]
            later = [rng.choice("ABCD") if rng.random() < 0.2 else old for old in first]
            folder = "runs/morphology-grpo-" + LATER + "/mmad/"
            write_model(root, folder + "morphology-cycle-grpo", rows, later)
            (root / folder / "morphology-cycle-grpo" / "evaluation_receipt.json").write_text("{}", encoding="utf-8")
            half = len(rows) // 2   # an evaluation that is still running has some answers and no scores
            running = root / folder / "morphology-correctness-grpo"
            write_model(root, folder + "morphology-correctness-grpo", rows, first)
            with closing(sqlite3.connect(running / "answers.sqlite")) as db:
                db.execute("DELETE FROM answers WHERE rowid > ?", (half,))
                db.commit()
            (running / "scores.csv").unlink()
            # All answers written, but the evaluation has not been recorded as complete.
            write_model(root, "runs/cycle-comparison-" + LATER + "/mmad/morphology-annotation-grpo", rows, first)
            result = run_tool("mmad_paired_analysis.py", root, "--replicates", "50", "--also", LATER, "--also", LATER)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            report = result.stdout
            name = "morphology-cycle-grpo@" + LATER
            self.assertIn(f"evaluation in progress, left out: morphology-correctness-grpo@{LATER} "
                          f"({half} of {len(rows)} answers)", report)
            self.assertIn(f"evaluation not recorded as complete yet, left out: morphology-annotation-grpo@{LATER}", report)
            self.assertIn(f"not evaluated yet: cyclegrpo-box@{LATER}", report)
            self.assertEqual(report.count("not evaluated yet:"), 1)   # naming the same run twice adds nothing
            self.assertIn(f"integrity: OK, 10 models share {len(rows)} keys", report)
            self.assertNotIn("NO RULE REPRODUCES", report)
            gained = sum(new == g != old for (_, _, _, g), new, old in zip(rows, later, first))
            lost = sum(old == g != new for (_, _, _, g), new, old in zip(rows, later, first))
            self.assertIn(f"{name} - morphology-cycle-grpo | all {len(rows)} q: only1={gained} only2={lost} ", report)
            self.assertIn(f"{name} - sft | all {len(rows)} q: ", report)
            self.assertIn(f"{name} - baseline | all {len(rows)} q: ", report)
            self.assertIn(f"{name} - morphology-annotation-grpo@{LATER}: skipped (model missing)", report)
            self.assertRegex(report, rf"{name} 0\.0000 \(")   # its saved scores are reproduced as well

            # Every compared pair says where its answers differ; pairs with SFT also say how many
            # of those answers went back to what the original model said.
            self.assertEqual(report.count("pred differs by task (%):"), report.count(" q: only1="))
            self.assertEqual(report.count("repeat the baseline's answer"), 8)
            sft, original = predictions["sft"], predictions["baseline"]
            differing = sum(new != old for new, old in zip(later, sft))
            back = sum(new != old and new == first_answer for new, old, first_answer in zip(later, sft, original))
            self.assertIn(f"   of the {differing} differing answers, {back} ({100 * back / differing:.1f}%) "
                          "repeat the baseline's answer; by task (% of the differing): AD ", report)
            # Two models that agree everywhere have no differing answers to take a share of.
            self.assertIn("morphology-annotation-grpo - sft", report)
            unchanged = report.split("-- [")[1:]
            same = next(block for block in unchanged if "morphology-cycle-grpo - morphology-annotation-grpo |" in block)
            self.assertIn("pred differs by task (%): AD 0.00 | DA 0.00", same)

            # Differences within each source, with their own intervals.
            self.assertIn("== per-source differences in pp with 95% bootstrap intervals: sft - baseline ==", report)
            grid = report.split(f"== per-source differences in pp with 95% bootstrap intervals: {name} - sft ==\n")[1]
            grid = grid.split("\n\n")[0].splitlines()
            self.assertEqual(len(grid), 1 + 3 * len(SOURCES))

            def source_rows(answers):
                table = published_scores(rows, answers).splitlines()[1:]
                return {line.split(",")[0]: [float(v) for v in line.split(",")[1:]] for line in table}
            new_scores, sft_scores = source_rows(later), source_rows(sft)
            for position, source in enumerate(SOURCES):
                diff, low, high = (line.split() for line in grid[1 + 3 * position:4 + 3 * position])
                self.assertEqual((diff[:2], low[:2], high[:2]), ([source, "diff"], [source, "low"], [source, "high"]))
                expected = [a - b for a, b in zip(new_scores[source], sft_scores[source])]
                for shown, value, lower, upper in zip(diff[2:], expected, low[2:], high[2:]):
                    self.assertAlmostEqual(float(shown), value, delta=0.0051)
                    self.assertLessEqual(float(lower), float(upper))
            self.assertEqual(report.count(f"  {name} pred "), 2)   # classification and description letters
            self.assertEqual(report.count(f"  acc by gold, {name}: 'A' "), 2)


def write_adapter(folder, tensors, stored="F32"):
    """A minimal safetensors file: the header length, a JSON header, then the raw values."""
    folder.mkdir(parents=True, exist_ok=True)
    header, body = {}, b""
    for name, values in tensors.items():
        array = np.array(values, dtype="<f4")
        raw = (array.view("<u4") >> 16).astype("<u2").tobytes() if stored == "BF16" else array.tobytes()
        header[name] = {"dtype": stored, "shape": list(array.shape), "data_offsets": [len(body), len(body) + len(raw)]}
        body += raw
    text = json.dumps(header).encode("utf-8")
    (folder / "adapter_model.safetensors").write_bytes(len(text).to_bytes(8, "little") + text + body)


class ServerStatusTest(unittest.TestCase):
    def test_reports_each_pass_and_how_far_the_weights_moved(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            runs = root / "runs"
            write_adapter(runs / "multidomain-sft-cap1000-seed17-v1" / "sft" / "final",
                          {"a": [3.0, 4.0], "b": [0.0, 0.0, 0.0, 12.0]})
            morph = runs / "morphology-grpo-cap1000-steps8-seed17-lr1e-5-v1"
            (morph / "data").mkdir(parents=True)
            (morph / "data" / "counts.json").write_text(json.dumps({"paired_examples": 6}), encoding="utf-8")
            arm = morph / "morphology-cycle-grpo"
            (arm / "metrics").mkdir(parents=True)
            settings = dict(lr=1e-05, steps=8, prompts_per_step=2, group_size=8, ppo_epochs=2, save_every=3)
            (arm / "run.json").write_text(json.dumps(dict(args=settings, versions=["2.9", "5.0", "0.18"])), encoding="utf-8")
            for step in range(1, 9):   # three steps make one pass over six pairs
                correct = 4.0 * ((step - 1) // 3 + 1)
                sums = dict(rollouts=16, valid_schema=14, correctness_sum=correct, type_graded=16, type_correct=2,
                            attribute_accuracy_sum=8.0, attribute_distinctive=6, visual_cycle_correct=3, groups=2,
                            flat_groups=0, optimizer_updates=2)
                record = dict(grade_sums=sums, grad_norm=0.5, generated_tokens=320, reward_mean=correct / 16, step=step)
                (arm / "metrics" / f"{step:07d}.json").write_text(json.dumps(record), encoding="utf-8")
            (arm / "metrics" / "0000002.json").unlink()   # a lost step must not shift later steps into pass 1
            write_adapter(arm / "checkpoint-0000003", {"a": [3.0, 4.0], "b": [0.0, 0.0, 0.5, 12.0]}, stored="BF16")
            write_adapter(arm / "checkpoint-0000004", {"a": [3.0, 4.0], "b": [0.0, 0.0, 0.5, 12.0]})
            write_adapter(arm / "checkpoint-0000006", {"a": [3.0, 4.0], "b": [[0.0, 0.0], [0.5, 12.0]]})   # other shape
            (arm / "checkpoint-backup").mkdir()
            write_adapter(arm / "final", {"a": [3.0, 4.0], "b": [0.0, 0.0, 1.3, 12.0]})
            result = run_tool("server_status.py", root, "--steps", "8", "--lr", "1e-5")
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            report = result.stdout
            self.assertIn("SFT adapter: 2 tensors, 6 values, stored as F32", report)
            self.assertIn("settings: lr=1e-05 steps=8 prompts_per_step=2 group_size=8 ppo_epochs=2 save_every=3", report)
            self.assertIn("pass 1: 2/3 steps | reward 0.2500 | correctness 0.2500 | type 0.1250 | attributes 0.5000 | "
                          "valid 0.8750 | eligible 0.3750 | verified 0.5000 | flat groups 0/4 | updates 4 | "
                          "tokens per response 20.0", report)
            self.assertIn("pass 2: 3/3 steps | reward 0.5000 | correctness 0.5000", report)
            self.assertIn("pass 3: 2/3 steps | reward 0.7500 | correctness 0.7500", report)
            self.assertIn("weights vs SFT at checkpoint-0000003: relative change 3.8462%, 16.7% of values differ, "
                          "largest change 5.00e-01, stored as BF16", report)
            self.assertNotIn("checkpoint-0000004:", report)   # neither a pass boundary nor the newest state
            self.assertIn("weights vs SFT at checkpoint-0000006: tensor names or shapes differ from the SFT adapter", report)
            self.assertIn("weights vs SFT at %-18s: relative change 10.0000%%, 16.7%% of values differ, "
                          "largest change 1.30e+00, stored as F32" % "final", report)
            self.assertIn("1 steps left", report)
            self.assertNotIn("report stopped", report)

    def test_reports_the_stretches_between_checkpoints(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            runs = root / "runs"
            write_adapter(runs / "multidomain-sft-cap1000-seed17-v1" / "sft" / "final", {"a": [3.0, 4.0]})
            morph = runs / "morphology-grpo-cap1000-steps8-seed17-lr1e-5-v1"
            (morph / "data").mkdir(parents=True)
            (morph / "data" / "counts.json").write_text(json.dumps({"paired_examples": 8}), encoding="utf-8")
            arm = morph / "morphology-cycle-grpo"
            (arm / "metrics").mkdir(parents=True)
            settings = dict(lr=1e-05, steps=8, prompts_per_step=2, group_size=8, ppo_epochs=2, save_every=2)
            (arm / "run.json").write_text(json.dumps(dict(args=settings, versions=["2.9", "5.0", "0.18"])), encoding="utf-8")
            for step in range(1, 9):   # four steps make one pass over eight pairs
                sums = dict(rollouts=16, valid_schema=16, correctness_sum=8.0, type_graded=16, type_correct=4,
                            attribute_accuracy_sum=12.0, attribute_distinctive=8, visual_cycle_correct=4, groups=2,
                            flat_groups=int(step > 4), groups_changed_by_cycle=int(step == 1), optimizer_updates=2)
                record = dict(grade_sums=sums, grad_norm=0.5, generated_tokens=320, reward_mean=0.375, step=step)
                (arm / "metrics" / f"{step:07d}.json").write_text(json.dumps(record), encoding="utf-8")
            write_adapter(arm / "checkpoint-0000002", {"a": [3.0, 4.5]})
            write_adapter(arm / "checkpoint-0000004", {"a": [3.0, 5.0]})
            (arm / "checkpoint-0000006").mkdir()   # a checkpoint that is still being written
            write_adapter(arm / "checkpoint-0000008", {"a": [4.0, 4.0]})
            result = run_tool("server_status.py", root, "--steps", "8", "--lr", "1e-5")
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            report = result.stdout
            measures = ("reward 0.3750 | correctness 0.5000 | type 0.2500 | attributes 0.7500 | valid 1.0000 | "
                        "eligible 0.5000 | verified 0.5000 | ")
            # A line ends with the distance from SFT of the adapter saved at its last step, if one was saved.
            self.assertIn("pass 1: 4/4 steps | " + measures + "flat groups 0/8 | changed by cycle 1 | updates 8 | "
                          "tokens per response 20.0 | weights vs SFT 20.00%\n", report)
            self.assertIn("steps 1-2: 2/2 steps | " + measures + "flat groups 0/4 | changed by cycle 1 | updates 4 | "
                          "tokens per response 20.0 | weights vs SFT 10.00%\n", report)
            self.assertIn("steps 3-4: 2/2 steps | " + measures + "flat groups 0/4 | changed by cycle 0 | updates 4 | "
                          "tokens per response 20.0 | weights vs SFT 20.00%\n", report)
            self.assertIn("steps 5-6: 2/2 steps | " + measures + "flat groups 2/4 | changed by cycle 0 | updates 4 | "
                          "tokens per response 20.0 | weights vs SFT unavailable\n", report)
            self.assertIn("steps 7-8: 2/2 steps | " + measures + "flat groups 2/4 | changed by cycle 0 | updates 4 | "
                          "tokens per response 20.0 | weights vs SFT 20.00%\n", report)
            self.assertIn("weights vs SFT at checkpoint-0000004: relative change 20.0000%", report)
            self.assertIn("weights vs SFT at checkpoint-0000008: relative change 20.0000%", report)
            self.assertNotIn("report stopped", report)

            def report_for(**changed):
                settings.update(changed)
                (arm / "run.json").write_text(json.dumps(dict(args=settings, versions=["2.9", "5.0", "0.18"])),
                                              encoding="utf-8")
                return run_tool("server_status.py", root, "--steps", "8", "--lr", "1e-5").stdout

            # A long run merges neighbouring stretches, so that at most 16 are printed.
            report = report_for(steps=64)
            self.assertNotIn("steps 1-", report)   # the same stretch as a pass is not repeated
            self.assertIn("pass 1: 4/4 steps | " + measures + "flat groups 0/8 | changed by cycle 1 | updates 8 | "
                          "tokens per response 20.0 | weights vs SFT 20.00%\n", report)
            report = report_for(steps=96)
            self.assertIn("steps 1-6: 6/6 steps", report)
            self.assertIn("steps 7-12: 2/6 steps", report)

            # Training that stops between two checkpoints saves its last adapter at the final step.
            sums = dict(rollouts=16, valid_schema=16, correctness_sum=8.0, type_graded=16, type_correct=4,
                        attribute_accuracy_sum=12.0, attribute_distinctive=8, visual_cycle_correct=4, groups=2,
                        flat_groups=2, groups_changed_by_cycle=0, optimizer_updates=0)
            record = dict(grade_sums=sums, grad_norm=0.0, generated_tokens=320, reward_mean=0.375, step=9)
            (arm / "metrics" / "0000009.json").write_text(json.dumps(record), encoding="utf-8")
            write_adapter(arm / "checkpoint-0000009", {"a": [3.0, 5.5]})
            report = report_for(steps=9, save_every=6)
            self.assertIn("steps 1-6: 6/6 steps", report)
            self.assertIn("steps 7-9: 3/3 steps | " + measures + "flat groups 4/6 | changed by cycle 0 | updates 4 | "
                          "tokens per response 20.0 | weights vs SFT 30.00%\n", report)
            self.assertIn("pass 3: 1/4 steps | " + measures + "flat groups 2/2 | changed by cycle 0 | updates 0 | "
                          "tokens per response 20.0 | weights vs SFT 30.00%\n", report)
            self.assertNotIn("steps 7-12:", report)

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
