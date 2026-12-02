"""Compare completed MMAD evaluations on the same questions and gold answers."""
import argparse
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import tempfile

import pandas as pd

import evaluate_adapter


BASELINE = "Qwen3-VL-8B-Instruct (Baseline)"
SFT = "Multi-domain SFT"
GRPO_METHODS = {
    "grpo": SFT + " + GRPO",
    "response-level-box-grpo": SFT + " + GRPO (Response-Level Box Reward)",
    "evidence-aware-grpo": SFT + " + Evidence-Aware GRPO",
}
MORPHOLOGY_METHODS = {
    "morphology-correctness-grpo": SFT + " + GRPO (Morphology Correctness)",
    "morphology-cycle-grpo": SFT + " + GRPO (Morphology Correctness + Region Retrieval)",
}
ALL_GRPO_METHODS = {**GRPO_METHODS, **MORPHOLOGY_METHODS}
TASKS = ("Anomaly Detection", "Defect Analysis", "Defect Classification", "Defect Description",
         "Defect Localization", "Object Analysis", "Object Classification")
SOURCES = {"GoodsAD", "MVTec-AD", "MVTec-LOCO", "VisA"}
ADAPTER_FIELDS = {"adapter_files_sha256", "adapter_path", "evaluation_wrapper_sha256", "peft_version"}


class IncompleteEvaluation(Exception):
    """The frozen evaluator can continue from these saved answers."""


def question_columns(db):
    schema = db.execute("PRAGMA table_info(answers)").fetchall()
    names = {col[1] for col in schema}
    if not {"image", "gold", "pred"} <= names:
        raise ValueError("Expected image, gold and pred in the MMAD answers table")
    primary = [col[1] for col in sorted(schema, key=lambda col: col[5]) if col[5]]
    # Key, source and question contents (when stored) must agree across all arms.
    candidates = ("qid", "question_id", "question_idx", "q_index", "qidx", "idx", "id",
                  "question", "options", "source", "category", "task", "type", "qtype", "question_type")
    columns = list(dict.fromkeys(["image", *primary, *(name for name in candidates if name in names)]))
    if len(columns) == 1:
        raise ValueError("The MMAD answers table has no question identifier")
    return columns


def validate_score_summary(values, directory):
    # The evaluator owns task scoring. Only check that its published macro
    # averages reconcile, allowing for rounded source cells in exported CSVs.
    source_rows = values.drop(index="Average")
    errors = (source_rows["Average"] - source_rows[list(TASKS)].mean(axis=1)).abs()
    average_errors = (values.loc["Average"] - source_rows.mean(axis=0)).abs()
    if max(errors.max(), average_errors.max()) > 0.011:
        raise ValueError(f"Inconsistent MMAD source/task averages in {directory}/scores.csv")


def check_receipt(directory, result, record):
    path = directory / "evaluation_receipt.json"
    if record:
        with tempfile.TemporaryDirectory(dir=directory) as temp:
            stage = Path(temp) / path.name
            stage.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n", encoding="utf-8")
            os.replace(stage, path)
    elif not path.is_file():
        raise IncompleteEvaluation(f"Finalize the frozen evaluation to record its fingerprints: {directory}")
    elif json.loads(path.read_text(encoding="utf-8")) != result:
        raise ValueError(f"Saved predictions or scores changed since evaluation completed: {directory}")


def read_run(directory, is_baseline, *, adapter=None, reference=None, strict=False, receipt=None):
    db_path = (directory / "answers.sqlite").resolve()
    if not db_path.is_file():
        if not (directory / "scores.csv").exists():
            raise IncompleteEvaluation(f"No evaluation yet: {db_path}")
        raise ValueError(f"Found scores.csv without its answer database: {db_path}")
    with closing(sqlite3.connect(db_path.as_uri() + "?mode=ro", uri=True)) as db:
        configs = db.execute("SELECT value FROM settings").fetchall()
        if len(configs) != 1:
            raise ValueError(f"Expected one evaluator configuration in {db_path}")
        config = json.loads(configs[0][0])
        if not config.get("runner_sha256") or (not is_baseline and not config.get("adapter_files_sha256")):
            raise ValueError(f"Missing evaluator or adapter identity in {db_path}")
        if is_baseline and "adapter_files_sha256" in config:
            raise ValueError(f"Expected an evaluation of the original Qwen model in {db_path}")
        if adapter is not None:
            if config["adapter_files_sha256"] != evaluate_adapter.adapter_files(adapter):
                raise ValueError(f"Evaluation does not belong to the current adapter {adapter}: {db_path}")
            if config.get("evaluation_wrapper_sha256") != evaluate_adapter.file_hash(Path(evaluate_adapter.__file__)):
                raise ValueError(f"Adapter evaluator hash differs from saved settings: {db_path}")
        settings = {name: value for name, value in config.items() if name not in ADAPTER_FIELDS}
        columns = question_columns(db)
        if reference is not None and (settings != reference[0] or columns != reference[1]):
            raise ValueError(f"Evaluation settings or question identifier columns differ from Baseline: {db_path}")
        quoted = ", ".join('"' + name.replace('"', '""') + '"' for name in columns)
        gold_by_key = {}
        images = set()
        correct = invalid = 0
        digest = hashlib.sha256() if receipt else None
        query = f"SELECT {quoted}, gold, pred FROM answers"
        if receipt:
            query += f" ORDER BY {quoted}"
        for *key, gold, pred in db.execute(query):
            key = tuple(key)
            if key in gold_by_key or not gold:
                raise ValueError(f"Duplicate question key or missing gold answer in {db_path}")
            if reference is not None and reference[2].get(key) != gold:
                raise ValueError(f"Question identities or gold answers differ from Baseline: {db_path}")
            if digest is not None:
                answer = json.dumps([*key, gold, pred], separators=(",", ":"), ensure_ascii=False)
                digest.update((answer + "\n").encode("utf-8"))
            gold_by_key[key] = gold
            images.add(key[0])
            correct += gold == pred
            invalid += pred is None or pred == ""
        if len(gold_by_key) < 39670 or not (directory / "scores.csv").is_file():
            raise IncompleteEvaluation(f"Evaluation not finalized: {directory} ({len(gold_by_key)}/39670)")
        if (len(gold_by_key), len(images)) != (39670, 8366):
            raise ValueError(f"Unexpected MMAD size in {db_path}: {len(gold_by_key)} questions, {len(images)} images")
        scores = pd.read_csv(directory / "scores.csv", index_col=0)
        if set(scores.index) != SOURCES | {"Average"} or not scores.index.is_unique:
            raise ValueError(f"Expected four MMAD sources and their average in {directory}/scores.csv")
        score_fields = [*TASKS, "Average"]
        values = scores.loc[:, score_fields].apply(pd.to_numeric)
        if not ((values >= 0) & (values <= 100)).all().all():
            raise ValueError(f"Missing or invalid MMAD scores in {directory}/scores.csv")
        if strict:
            validate_score_summary(values, directory)
        if receipt:
            result = {
                "settings": config,
                "scored_answers_sha256": digest.hexdigest(),
                "scores_sha256": evaluate_adapter.file_hash(directory / "scores.csv"),
            }
            check_receipt(directory, result, record=(receipt == "record"))
    row = values.loc["Average"].to_dict()
    row["MMAD Average (%)"] = row.pop("Average")
    row.update({"Overall accuracy (%)": 100 * correct / len(gold_by_key), "Invalid answers": invalid,
                "Questions": len(gold_by_key), "Images": len(images)})
    return row, settings, columns, gold_by_key


def check_training_runs(sft, grpo, arms=GRPO_METHODS, *, morphology=False):
    files = evaluate_adapter.adapter_files(sft / "sft" / "final")
    weights = files.get("adapter_model.safetensors") or files.get("adapter_model.bin")
    if not weights:
        raise ValueError("Missing the common SFT adapter weights used by the GRPO trainer")
    reference = None
    for arm in arms:
        path = grpo / arm / "run.json"
        saved = json.loads(path.read_text(encoding="utf-8"))
        args = dict(saved["args"])
        if args.pop("mode") != arm:
            raise ValueError(f"Training mode differs from arm name: {path}")
        args.pop("out")
        if saved["sft_config_sha256"] != files["adapter_config.json"] or saved["sft_weights_sha256"] != weights:
            raise ValueError(f"Training began from a different SFT checkpoint: {path}")
        extra = "morphology_data_sha256" if morphology else "box_reward_weight"
        settings = {key: saved[key] for key in ("data_sha256", "code", "versions", extra)}
        settings["args"] = args
        if reference is not None and settings != reference:
            raise ValueError(f"GRPO training manifest, code, environment or hyperparameters differ: {path}")
        reference = settings


def compare(exp, baseline, tianchi=None, *, grpo_exp=None, morphology_exp=None, check_sft=False,
            check_arm=None, record_arm=None,
            evaluator=Path("scripts/mmad/evaluate_full_qwen.py")):
    roots = [path.resolve() for path in (exp, baseline, grpo_exp, morphology_exp) if path is not None]
    if len(roots) != len(set(roots)):
        raise ValueError("Use separate directories for the baseline, SFT and GRPO experiments")
    output = morphology_exp or grpo_exp or exp
    strict = morphology_exp is not None or grpo_exp is not None or check_sft
    if strict:
        evaluate_adapter.baseline_settings((baseline / "answers.sqlite").resolve(strict=True), evaluator)
    base_row, *reference = read_run(baseline, True, strict=strict)
    rows = {BASELINE: base_row}
    methods = {}
    if tianchi is not None:
        methods["Tianchi SFT"] = (tianchi, None)
    methods[SFT] = (exp / "mmad" / "sft", exp / "sft" / "final" if strict else None)
    selected = check_arm or record_arm
    included = {}
    for directory, family in ((grpo_exp, GRPO_METHODS), (morphology_exp, MORPHOLOGY_METHODS)):
        if directory is None:
            continue
        arms = []
        for arm, label in family.items():
            if selected and arm != selected:
                continue
            result = directory / "mmad" / arm
            # An older run is context for the paired morphology study. Only publish
            # completed arms whose evaluation fingerprints can be checked.
            if not selected and morphology_exp is not None and family is GRPO_METHODS:
                if not (result / "evaluation_receipt.json").is_file():
                    print(f"[기존 비교에서 제외] {label}: 완료된 평가 기록 없음", flush=True)
                    continue
            methods[label] = (result, directory / arm / "final")
            arms.append(arm)
        included[directory] = arms
    for method, (directory, adapter) in methods.items():
        try:
            receipt = None
            if method in ALL_GRPO_METHODS.values():
                receipt = "record" if record_arm else "verify"
            row, *_ = read_run(directory, False, adapter=adapter, strict=strict, reference=reference,
                               receipt=receipt)
        except IncompleteEvaluation as exc:
            if check_arm and method == ALL_GRPO_METHODS[check_arm]:
                print(exc, flush=True)
                raise SystemExit(3)
            raise ValueError(str(exc)) from exc
        rows[method] = row
    if record_arm or check_arm or check_sft:
        method = ALL_GRPO_METHODS[record_arm or check_arm] if record_arm or check_arm else SFT
        print(f"[검증 완료] {method}: 39,670문항, 8,366장", flush=True)
        return
    for directory, arms in included.items():
        if arms:
            check_training_runs(exp, directory, arms, morphology=directory == morphology_exp)
    table = pd.DataFrame.from_dict(rows, orient="index").rename_axis("Method")
    score = "MMAD Average (%)"
    difference = "MMAD Average Difference from Baseline (pp)"
    table[difference] = table[score] - table.at[BASELINE, score]
    if morphology_exp is not None or grpo_exp is not None:
        table["MMAD Average Difference from SFT (pp)"] = table[score] - table.at[SFT, score]
    destination = output / "comparison.csv"
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        stage = Path(temp) / "comparison.csv"
        table.to_csv(stage, float_format="%.6f")
        os.replace(stage, destination)
    print(table[[score, difference, "Overall accuracy (%)", "Invalid answers", "Questions"]].to_string(
        formatters={score: "{:.2f}".format, difference: "{:+.2f}".format, "Overall accuracy (%)": "{:.2f}".format}))
    response = GRPO_METHODS["response-level-box-grpo"]
    evidence = GRPO_METHODS["evidence-aware-grpo"]
    if response in rows and evidence in rows:
        print(f"Evidence-Aware GRPO − GRPO (Response-Level Box Reward): "
              f"{table.at[evidence, score] - table.at[response, score]:+.2f} pp")
    if morphology_exp is not None:
        control, cycle = MORPHOLOGY_METHODS.values()
        for metric in ("Defect Classification", "Defect Description", score):
            print(f"Region retrieval effect ({metric}): {table.at[cycle, metric] - table.at[control, metric]:+.2f} pp")
    print(f"과제별 점수와 전체 비교표: {destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp", type=Path, required=True, help="Completed multi-domain SFT run")
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--tianchi", type=Path, help="Optional completed Tianchi SFT MMAD evaluation directory")
    parser.add_argument("--grpo-exp", type=Path, help="Separate experiment directory for the three GRPO arms")
    parser.add_argument("--evaluator", type=Path, default=Path("scripts/mmad/evaluate_full_qwen.py"))
    parser.add_argument("--morphology-exp", type=Path, help="Paired morphology GRPO experiment directory")
    checks = parser.add_mutually_exclusive_group()
    checks.add_argument("--check-sft", action="store_true", help="Verify the baseline and completed SFT on CPU")
    checks.add_argument("--check-arm", choices=ALL_GRPO_METHODS, help="Exit 0 when valid, 3 when evaluation must continue")
    checks.add_argument("--record-arm", choices=ALL_GRPO_METHODS,
                        help="Record answer and score fingerprints after a successful frozen evaluation")
    args = parser.parse_args()
    arm = args.check_arm or args.record_arm
    if arm in GRPO_METHODS and args.grpo_exp is None:
        parser.error("The selected arm requires --grpo-exp")
    if arm in MORPHOLOGY_METHODS and args.morphology_exp is None:
        parser.error("The selected arm requires --morphology-exp")
    if args.check_sft and (args.grpo_exp or args.morphology_exp):
        parser.error("Use --check-sft without GRPO experiments")
    compare(args.exp, args.baseline, args.tianchi, grpo_exp=args.grpo_exp, morphology_exp=args.morphology_exp,
            check_sft=args.check_sft,
            check_arm=args.check_arm, record_arm=args.record_arm, evaluator=args.evaluator)
