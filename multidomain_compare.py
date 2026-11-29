"""Compare completed MMAD evaluations on the same questions and gold answers."""
import argparse
from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
import tempfile

import pandas as pd


BASELINE = "Qwen3-VL-8B-Instruct (Baseline)"
TASKS = ("Anomaly Detection", "Defect Analysis", "Defect Classification", "Defect Description",
         "Defect Localization", "Object Analysis", "Object Classification")
SOURCES = {"GoodsAD", "MVTec-AD", "MVTec-LOCO", "VisA"}
ADAPTER_FIELDS = {"adapter_files_sha256", "adapter_path", "evaluation_wrapper_sha256", "peft_version"}


def question_columns(db):
    schema = db.execute("PRAGMA table_info(answers)").fetchall()
    names = {col[1] for col in schema}
    if not {"image", "gold", "pred"} <= names:
        raise ValueError("Expected image, gold and pred in the MMAD answers table")
    primary = [col[1] for col in sorted(schema, key=lambda col: col[5]) if col[5]]
    # The original evaluator's primary key identifies a question. Also compare any
    # stored source, task, text and choices to detect changes behind a numeric key.
    candidates = ("qid", "question_id", "question_idx", "q_index", "qidx", "idx", "id",
                  "question", "options", "source", "category", "task", "type")
    columns = list(dict.fromkeys(["image", *primary, *(name for name in candidates if name in names)]))
    if len(columns) == 1:
        raise ValueError("The MMAD answers table has no question identifier")
    return columns


def read_run(directory, is_baseline):
    db_path = (directory / "answers.sqlite").resolve(strict=True)
    with closing(sqlite3.connect(db_path.as_uri() + "?mode=ro", uri=True)) as db:
        configs = db.execute("SELECT value FROM settings").fetchall()
        if len(configs) != 1:
            raise ValueError(f"Expected one evaluator configuration in {db_path}")
        config = json.loads(configs[0][0])
        if not config.get("runner_sha256") or (not is_baseline and not config.get("adapter_files_sha256")):
            raise ValueError(f"Missing evaluator or adapter identity in {db_path}")
        if is_baseline and "adapter_files_sha256" in config:
            raise ValueError(f"Expected an evaluation of the original Qwen model in {db_path}")
        settings = {name: value for name, value in config.items() if name not in ADAPTER_FIELDS}
        columns = question_columns(db)
        quoted = ", ".join('"' + name.replace('"', '""') + '"' for name in columns)
        gold_by_key = {}
        images = set()
        correct = invalid = 0
        for *key, gold, pred in db.execute(f"SELECT {quoted}, gold, pred FROM answers"):
            key = tuple(key)
            if key in gold_by_key or not gold:
                raise ValueError(f"Duplicate question key or missing gold answer in {db_path}")
            gold_by_key[key] = gold
            images.add(key[0])
            correct += gold == pred
            invalid += pred is None or pred == ""
    if (len(gold_by_key), len(images)) != (39670, 8366):
        raise ValueError(f"Incomplete MMAD run in {db_path}: {len(gold_by_key)} questions, {len(images)} images")
    scores = pd.read_csv(directory / "scores.csv", index_col=0)
    if set(scores.index) != SOURCES | {"Average"} or not scores.index.is_unique:
        raise ValueError(f"Expected four MMAD sources and their average in {directory}/scores.csv")
    score_fields = [*TASKS, "Average"]
    values = scores.loc[:, score_fields].apply(pd.to_numeric)
    if not ((values >= 0) & (values <= 100)).all().all():
        raise ValueError(f"Missing or invalid MMAD scores in {directory}/scores.csv")
    row = values.loc["Average"].to_dict()
    row["MMAD Average (%)"] = row.pop("Average")
    row.update({"Overall accuracy (%)": 100 * correct / len(gold_by_key), "Invalid answers": invalid,
                "Questions": len(gold_by_key), "Images": len(images)})
    return row, settings, columns, gold_by_key


def compare(exp, baseline, tianchi=None):
    methods = {BASELINE: baseline}
    if tianchi is not None:
        methods["Tianchi SFT"] = tianchi
    methods["Multi-domain SFT"] = exp / "mmad" / "sft"
    rows = {}
    for method, directory in methods.items():
        is_baseline = method == BASELINE
        row, settings, columns, keys = read_run(directory, is_baseline)
        if is_baseline:
            base_settings, base_columns, base_keys = settings, columns, keys
        else:
            if settings != base_settings:
                raise ValueError(f"Evaluation settings differ from Baseline for {method}")
            if columns != base_columns or keys != base_keys:
                raise ValueError(f"Question identities or gold answers differ from Baseline for {method}")
        rows[method] = row
    table = pd.DataFrame.from_dict(rows, orient="index").rename_axis("Method")
    score = "MMAD Average (%)"
    difference = "MMAD Average Difference from Baseline (pp)"
    table[difference] = table[score] - table.at[BASELINE, score]
    destination = exp / "comparison.csv"
    # Keep a complete previous report available until the replacement is ready.
    with tempfile.TemporaryDirectory(dir=exp) as temp:
        stage = Path(temp) / "comparison.csv"
        table.to_csv(stage, float_format="%.6f")
        os.replace(stage, destination)
    print(table[[score, difference, "Overall accuracy (%)", "Invalid answers", "Questions"]].to_string(
        formatters={score: "{:.2f}".format, difference: "{:+.2f}".format, "Overall accuracy (%)": "{:.2f}".format}))
    print(f"과제별 점수와 전체 비교표: {destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--tianchi", type=Path, help="Optional completed Tianchi SFT MMAD evaluation directory")
    args = parser.parse_args()
    compare(args.exp, args.baseline, args.tianchi)
