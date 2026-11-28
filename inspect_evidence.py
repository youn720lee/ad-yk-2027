"""Tianchi validation; independent fixed epoch-0 QA, greedy evidence decoding.

Box support is class-agnostic any-GT IoU >= .5. Precision counts every parsed
in-range box (including duplicate or out-of-format claims); unparsable boxes
are unavailable for that denominator. Normal hallucinations count normal images
with >=1 parsed box. Invalid-format rates expose malformed or missing evidence;
the accompanying strict measures require both the expected format and answer.
"""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import tempfile

from task import example, iou, parse


def fraction(numerator, denominator):
    return {"n": numerator, "N": denominator,
            "percent": round(100 * numerator / denominator, 3) if denominator else None}


def summarize(records):
    counts = Counter()
    for rec in records:
        counts["all"] += 1
        correct = rec["pred"] == rec["gold"]
        matched = sum(rec["supported"])
        n_boxes = len(rec["pred_boxes"])
        counts["correct"] += correct
        counts["invalid_letter"] += rec["pred"] is None
        counts["invalid_format"] += not rec["valid_format"]
        counts["valid_box"] += n_boxes
        counts["supported_box"] += matched
        counts["invalid_format_box"] += n_boxes if not rec["valid_format"] else 0
        if rec["gt_boxes"]:
            counts["defect"] += 1
            counts["box_hit"] += matched > 0
            counts["strict_joint"] += correct and matched > 0 and rec["valid_format"]
        else:
            counts["normal"] += 1
            counts["normal_hallucination"] += n_boxes > 0
            counts["normal_invalid_format"] += not rec["valid_format"]
            counts["normal_strict"] += rec["valid_format"] and n_boxes == 0 and correct
        if rec["question"].startswith("Does the inspection image"):
            actual = bool(rec["gt_boxes"])
            yes = rec["options"].get(rec["pred"]) == "Yes"
            counts["detect_defect" if actual else "detect_normal"] += 1
            counts["detect_tp"] += actual and yes
            counts["detect_tn"] += (not actual) and rec["options"].get(rec["pred"]) == "No"
            counts["detect_tp_hit"] += actual and yes and matched > 0 and rec["valid_format"]
    c = counts
    return {
        "qa_accuracy": fraction(c["correct"], c["all"]),
        "invalid_answer": fraction(c["invalid_letter"], c["all"]),
        "invalid_format": fraction(c["invalid_format"], c["all"]),
        "box_support_precision_iou50": fraction(c["supported_box"], c["valid_box"]),
        "boxes_from_invalid_format": fraction(c["invalid_format_box"], c["valid_box"]),
        "positive_images_with_any_supported_box": fraction(c["box_hit"], c["defect"]),
        "positive_images_with_correct_mcq_supported_box_valid_format": fraction(c["strict_joint"], c["defect"]),
        "normal_images_with_any_predicted_valid_box": fraction(c["normal_hallucination"], c["normal"]),
        "normal_images_with_invalid_format": fraction(c["normal_invalid_format"], c["normal"]),
        "normal_images_with_correct_mcq_none_valid_format": fraction(c["normal_strict"], c["normal"]),
        "binary_question_defect_recall": fraction(c["detect_tp"], c["detect_defect"]),
        "binary_question_normal_recall": fraction(c["detect_tn"], c["detect_normal"]),
        "binary_question_correct_defect_with_supported_box_valid_format": fraction(c["detect_tp_hit"], c["detect_defect"]),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", required=True, type=Path)
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--adapter", type=Path)
    p.add_argument("--out", required=True, type=Path, help="New directory for a completed evaluation")
    p.add_argument("--max-pixels", type=int, default=1024 * 1024)
    p.add_argument("--max-new-tokens", type=int, default=160)
    args = p.parse_args()
    rows = [json.loads(line) for line in args.data.read_text(encoding="utf-8").splitlines() if line.strip()]
    if (not rows or any(r.get("split") != "val" or r.get("complete") is not True for r in rows)
            or len({r["group"] for r in rows}) != 4 or len({r["image"] for r in rows}) != len(rows)):
        p.error("Use the split=val, complete=True, four-pattern Tianchi file from prepare.py --val-out.")
    if args.max_pixels < 4096 or args.max_new_tokens < 1:
        p.error("Invalid limits")
    dest = args.out.resolve()
    if dest.exists():
        p.error(f"Choose a new output directory: {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)

    import torch
    from peft import PeftModel
    from tqdm import tqdm
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    from train_policy import encode

    processor = AutoProcessor.from_pretrained(args.base, local_files_only=True, max_pixels=args.max_pixels)
    processor.image_processor.size = dict(processor.image_processor.size, longest_edge=args.max_pixels)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.base, dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa", local_files_only=True)
    if args.adapter:
        model = PeftModel.from_pretrained(model, str(args.adapter), is_trainable=False)
    model.requires_grad_(False).eval()
    metadata = dict(base=str(args.base.resolve()), adapter=str(args.adapter.resolve()) if args.adapter else None,
                    manifest_sha256=hashlib.sha256(args.data.read_bytes()).hexdigest(), epoch=0,
                    max_pixels=args.max_pixels, max_new_tokens=args.max_new_tokens, iou_threshold=0.5)
    records = []
    # Publish the directory only after every validation image and both result files are complete.
    with tempfile.TemporaryDirectory(prefix=f".{dest.name}.", dir=dest.parent) as temp:
        stage = Path(temp) / "complete"
        stage.mkdir()
        with (stage / "predictions.jsonl").open("w", encoding="utf-8") as out, torch.inference_mode():
            for row in tqdm(rows, unit="image"):
                question, options, gold, _ = example(row, epoch=0)
                inputs = encode(processor, row, question, options, direct=False)
                ids = model.generate(**inputs, do_sample=False, num_beams=1, max_new_tokens=args.max_new_tokens)
                raw = processor.tokenizer.decode(ids[0, inputs["input_ids"].shape[1]:],
                                                 skip_special_tokens=True, clean_up_tokenization_spaces=False)
                pred, fmt, items = parse(raw, options)
                predicted = [b for _, _, b in items]
                supported = [any(iou(b, truth) >= 0.5 for truth in row["boxes"]) for b in predicted]
                rec = dict(image=row["image"], ref=row["ref"], question=question, options=options, gold=gold,
                           pred=pred, raw=raw, valid_format=fmt, gt_boxes=row["boxes"],
                           pred_boxes=predicted, supported=supported)
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                records.append(rec)
        results = dict(settings=metadata, metrics=summarize(records))
        (stage / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        if dest.exists():
            raise FileExistsError(f"Output appeared during evaluation: {dest}")
        os.rename(stage, dest)
    print(json.dumps(results["metrics"], indent=2))


if __name__ == "__main__":
    main()
