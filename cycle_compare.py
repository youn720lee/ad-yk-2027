"""Compare reference, annotation-only and visual-cycle adapters on identical MMAD questions."""
import argparse
from contextlib import closing
import json
import os
import sqlite3
from pathlib import Path
import tempfile

import pandas as pd

from evaluate_adapter import adapter_files, baseline_settings, file_hash
from multidomain_compare import (BASELINE, SFT, GRPO_METHODS, MORPHOLOGY_METHODS,
                                 IncompleteEvaluation, check_training_runs, read_run)


ANNOTATION = "morphology-annotation-grpo"
BOX = "cyclegrpo-box"
METHODS = {
    **MORPHOLOGY_METHODS,
    ANNOTATION: SFT + " + GRPO (Morphology Correctness + Annotation Retrieval)",
    BOX: SFT + " + CycleGRPO (Industrial Box Adaptation)",
}
ORDER = ["morphology-correctness-grpo", ANNOTATION, "morphology-cycle-grpo", BOX]


def arm_root(arm, args):
    return args.morphology if arm in MORPHOLOGY_METHODS else args.exp


def validate_training(args):
    init = args.sft_exp / "sft" / "final"
    sft_files = adapter_files(init)
    expected = {
        "sft_config_sha256": sft_files["adapter_config.json"],
        "sft_weights_sha256": sft_files.get("adapter_model.safetensors") or sft_files.get("adapter_model.bin"),
        "data_sha256": file_hash(args.sft_exp / "data" / "train.jsonl"),
        "morphology_data_sha256": file_hash(args.morphology / "data" / "train.jsonl"),
    }
    shared_args = ("base", "seed", "steps", "group_size", "prompts_per_step", "ppo_epochs",
                   "rollout_chunk", "max_pixels", "max_new_tokens", "lr", "save_every")
    reference = None
    for arm in ORDER:
        path = arm_root(arm, args) / arm / "run.json"
        run = json.loads(path.read_text(encoding="utf-8"))
        if run["args"]["mode"] != arm or any(run[k] != v for k, v in expected.items()):
            raise ValueError(f"Initial adapter, image cohort or training arm differs: {path}")
        current = {key: run["args"][key] for key in shared_args}
        current["versions"] = run["versions"]
        if reference is not None and current != reference:
            raise ValueError(f"Unequal training settings: {path}")
        reference = current
        if arm == BOX and not run.get("box_manifest_sha256"):
            raise ValueError(f"Missing target-box fingerprint: {path}")
    check_training_runs(args.sft_exp, args.morphology, MORPHOLOGY_METHODS, morphology=True)


def save_table(rows, output):
    table = pd.DataFrame.from_dict(rows, orient="index").rename_axis("Method")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / output.name
        table.to_csv(stage, float_format="%.6f")
        os.replace(stage, output)
    return table


def compare_language(root, labels, args):
    rows = {}
    reference = None
    for key, label in [("baseline", BASELINE), ("sft", SFT), *((a, METHODS[a]) for a in ORDER)]:
        folder = root / key
        summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        with closing(sqlite3.connect((folder / "answers.sqlite").resolve().as_uri() + "?mode=ro", uri=True)) as db:
            saved = json.loads(db.execute("SELECT value FROM settings WHERE id=1").fetchone()[0])
            count = db.execute("SELECT COUNT(*) FROM answers").fetchone()[0]
        if key == "baseline":
            expected = None
        elif key == "sft":
            expected = adapter_files(args.sft_exp / "sft" / "final")
        else:
            expected = adapter_files(arm_root(key, args) / key / "final")
        if saved["adapter"] != expected or summary["method"] != key or saved["method"] != key:
            raise ValueError(f"Wrong model or adapter identity: {folder}")
        common = {k: saved[k] for k in ("cases_sha256", "base_files", "protocol", "image_prompt_code", "versions")}
        if (not all(common.values()) or count == 0 or count != summary["cases_scored"]
                or summary["cases_sha256"] != common["cases_sha256"] or saved["labels"] != labels
                or summary["labels"] != labels or summary["metric_unit"] != "percent"
                or (reference is not None and common != reference)):
            raise ValueError(f"Different description suite, evaluation protocol or denominator: {folder}")
        reference = common
        rows[label] = {**summary["scores"], "Cases": count}
    destination = root / "comparison.csv"
    print(save_table(rows, destination).round(2).to_string())
    print(destination, flush=True)


def compare_mmad(args):
    baseline_settings((args.baseline / "answers.sqlite").resolve(strict=True), args.evaluator)
    baseline, *reference = read_run(args.baseline, True, strict=True)
    selected = args.check_arm or args.record_arm
    if selected:
        root = arm_root(selected, args)
        receipt = "record" if args.record_arm else "verify"
        try:
            read_run(root / "mmad" / selected, False, adapter=root / selected / "final",
                     reference=reference, strict=True, receipt=receipt)
        except IncompleteEvaluation as error:
            if args.check_arm:
                print(error, flush=True)
                return 3
            raise
        print(f"Verified 39,670 MMAD questions: {METHODS[selected]}", flush=True)
        return 0

    validate_training(args)
    sft, *_ = read_run(args.sft_exp / "mmad" / "sft", False, strict=True,
                       adapter=args.sft_exp / "sft" / "final", reference=reference)
    rows = {BASELINE: baseline, SFT: sft}
    if args.legacy:
        completed = [a for a in GRPO_METHODS if (args.legacy / "mmad" / a / "evaluation_receipt.json").is_file()]
        if completed:
            check_training_runs(args.sft_exp, args.legacy, completed)
        for a in completed:
            rows[GRPO_METHODS[a]], *_ = read_run(args.legacy / "mmad" / a, False,
                adapter=args.legacy / a / "final", reference=reference, strict=True, receipt="verify")
    for arm in ORDER:
        root = arm_root(arm, args)
        rows[METHODS[arm]], *_ = read_run(root / "mmad" / arm, False, adapter=root / arm / "final",
                                         reference=reference, strict=True, receipt="verify")

    score = "MMAD Average (%)"
    for row in rows.values():
        row["MMAD Average Difference from Baseline (pp)"] = row[score] - baseline[score]
    destination = args.exp / "comparison.csv"
    columns = ["Defect Classification", "Defect Description", score, "Questions"]
    print(save_table(rows, destination)[columns].round(2).to_string())
    print(destination, flush=True)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    mm = commands.add_parser("mmad")
    for name in ("sft-exp", "baseline", "morphology", "exp"):
        mm.add_argument("--" + name, type=Path, required=True)
    mm.add_argument("--legacy", type=Path)
    mm.add_argument("--evaluator", type=Path, default=Path("scripts/mmad/evaluate_full_qwen.py"))
    action = mm.add_mutually_exclusive_group()
    action.add_argument("--check-arm", choices=METHODS)
    action.add_argument("--record-arm", choices=METHODS)
    language = commands.add_parser("language")
    language.add_argument("--root", type=Path, required=True)
    language.add_argument("--labels", choices=("draft", "reviewed"), required=True)
    for name in ("sft-exp", "morphology", "exp"):
        language.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if args.command == "language":
        compare_language(args.root, args.labels, args)
        return 0
    return compare_mmad(args)


if __name__ == "__main__":
    raise SystemExit(main())
