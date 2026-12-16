"""Step-0 Fail-Fast Oracle Upper-Bound Check for Mid-Layer Register Flow Matching.

With ZERO training steps on frozen Qwen3-VL-8B-Instruct, tests whether injecting the
Privileged Self-Teacher's K register hidden states x_1^(l) at mid-layer l improves
held-out multi-task inspection accuracy (AD, DL, DC, DD) across layers l in {4..24}.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import time

import torch

from flowreg_model import (
    FlowRegModule,
    FlowRegWrapper,
    build_student_chat,
    build_teacher_inputs,
    default_placeholder_token_id,
    extract_teacher_targets_multi_layer,
    get_text_hidden_size,
)


TASKS = (
    "Anomaly Detection",
    "Defect Localization",
    "Defect Classification",
    "Defect Description",
    "Defect Analysis",
    "Object Analysis",
    "Object Classification",
)


def select_eval_subset(rows, max_images):
    """Deterministic stratified subset across (source, defective) for fast validation."""
    if not max_images or max_images >= len(rows):
        return list(rows)
    buckets = defaultdict(list)
    for row in rows:
        regime = row.get("anomaly_regime", "physical" if row["defective"] else "normal")
        buckets[(row["source"], regime)].append(row)
    keys = sorted(buckets)
    selected = []
    idx = 0
    while len(selected) < max_images:
        progressed = False
        for key in keys:
            if idx < len(buckets[key]):
                selected.append(buckets[key][idx])
                progressed = True
                if len(selected) >= max_images:
                    break
        if not progressed:
            break
        idx += 1
    return selected


def option_token_ids(tokenizer, letters=("A", "B", "C", "D")):
    ids = {}
    for ch in letters:
        toks = tokenizer.encode(ch, add_special_tokens=False)
        if len(toks) != 1:
            raise ValueError(f"Expected single token for option letter {ch!r}, got {toks}")
        ids[ch] = toks[0]
    return ids


@torch.inference_mode()
def predict_option_letter(logits_last, valid_options, letter_ids):
    """Pick argmax over valid option letters (equivalent to greedy single-letter choice)."""
    letters = sorted(valid_options.keys())
    idxs = [letter_ids[ch] for ch in letters]
    scores = logits_last[idxs].float()
    best = int(torch.argmax(scores).item())
    return letters[best]


def summarize_scores(records):
    """Compute balanced AD (normal/defective mean) + DL, DC, DD + Macro Average."""
    by_task = defaultdict(list)
    ad_by_class = {False: [], True: []}
    for task, defective, correct in records:
        by_task[task].append(int(correct))
        if task == "Anomaly Detection":
            ad_by_class[bool(defective)].append(int(correct))

    out = {}
    if ad_by_class[False] and ad_by_class[True]:
        ad_norm = 100.0 * sum(ad_by_class[False]) / len(ad_by_class[False])
        ad_def = 100.0 * sum(ad_by_class[True]) / len(ad_by_class[True])
        out["Anomaly Detection"] = (ad_norm + ad_def) / 2.0
        out["AD_normal"] = ad_norm
        out["AD_defective"] = ad_def
    elif by_task["Anomaly Detection"]:
        out["Anomaly Detection"] = 100.0 * sum(by_task["Anomaly Detection"]) / len(by_task["Anomaly Detection"])

    for task in TASKS[1:]:
        vals = by_task[task]
        out[task] = (100.0 * sum(vals) / len(vals)) if vals else float("nan")

    present = [out[t] for t in TASKS if t in out and out[t] == out[t]]
    out["Macro Avg"] = sum(present) / len(present) if present else float("nan")
    out["counts"] = {t: len(by_task[t]) for t in TASKS}
    return out


def encode_student(processor, record, mcq, device):
    chat = build_student_chat(record["image"], record.get("ref"), mcq["question"], mcq["options"])
    return processor.apply_chat_template(
        chat, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
    ).to(device)


def run_oracle_sweep(args):
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    t0 = time.monotonic()
    rows = [json.loads(line) for line in args.val_data.read_text(encoding="utf-8").splitlines() if line.strip()]
    subset = select_eval_subset(rows, args.max_images)
    layers = [int(x.strip()) for x in args.layers.split(",") if x.strip()]
    print(
        f"Step-0 Oracle Sweep | {len(subset)} held-out val images "
        f"({sum(len(r['mcqs']) for r in subset)} MCQs) | K={args.num_registers} | layers={layers}",
        flush=True,
    )

    processor = AutoProcessor.from_pretrained(args.base, local_files_only=True)
    if args.max_pixels > 0:
        processor.image_processor.size = dict(processor.image_processor.size, longest_edge=args.max_pixels)
    base_model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.base, dtype=torch.bfloat16, attn_implementation="sdpa",
        device_map={"": 0}, local_files_only=True,
    ).eval()
    for p in base_model.parameters():
        p.requires_grad_(False)

    device = next(base_model.parameters()).device
    hidden_size = get_text_hidden_size(base_model)
    placeholder_id = default_placeholder_token_id(processor.tokenizer)
    letter_ids = option_token_ids(processor.tokenizer)

    # Pre-build wrappers per layer (zero extra GPU memory; shares frozen base_model)
    wrappers = {}
    for layer_idx in layers:
        mod = FlowRegModule(
            hidden_size=hidden_size,
            num_registers=args.num_registers,
            layer_idx=layer_idx,
            mode="oracle",
            placeholder_token_id=placeholder_id,
        )
        wrappers[layer_idx] = FlowRegWrapper(base_model, mod, tokenizer=processor.tokenizer)

    results = defaultdict(list)
    norms = {layer_idx: {False: [], True: []} for layer_idx in layers}

    for img_idx, record in enumerate(subset, 1):
        # Extract Privileged Self-Teacher targets across all layers in ONE pass per teacher mode
        teacher_targets = {}
        for tmode in ("visual_only", "visual_semantic"):
            t_inputs = build_teacher_inputs(
                processor, record, args.num_registers, placeholder_id,
                teacher_mode=tmode, device=device,
            )
            multi = extract_teacher_targets_multi_layer(base_model, t_inputs, layers, args.num_registers)
            for layer_idx, target_tensor in multi.items():
                teacher_targets[(tmode, layer_idx)] = target_tensor

        for mcq in record["mcqs"]:
            s_inputs = encode_student(processor, record, mcq, device)
            gold = mcq["answer"]
            task = mcq["task"]
            defective = bool(record["defective"])

            # 1. Frozen Baseline (exact evaluate_full_qwen.py prompt, no registers)
            with torch.inference_mode():
                base_logits = base_model(**s_inputs, use_cache=False, logits_to_keep=1).logits[0, -1]
            pred_base = predict_option_letter(base_logits, mcq["options"], letter_ids)
            results["baseline"].append((task, defective, pred_base == gold))

            # 2. Neutral registers (no transport — checks register insertion does not break baseline)
            first_layer = layers[0]
            with torch.inference_mode():
                out_n, _, _ = wrappers[first_layer].forward_with_registers(
                    s_inputs, mode="static", skip_velocity=True, use_trainable_embeds=False,
                    use_cache=False, logits_to_keep=1,
                )
            pred_n = predict_option_letter(out_n.logits[0, -1], mcq["options"], letter_ids)
            results["neutral_registers"].append((task, defective, pred_n == gold))

            # 3. Oracle register injection across candidate layers
            for layer_idx in layers:
                for tmode in ("visual_only", "visual_semantic"):
                    with torch.inference_mode():
                        out_o, ctx_o, _ = wrappers[layer_idx].forward_with_registers(
                            s_inputs,
                            oracle_target=teacher_targets[(tmode, layer_idx)],
                            mode="oracle",
                            use_trainable_embeds=False,
                            use_cache=False,
                            logits_to_keep=1,
                        )
                    pred_o = predict_option_letter(out_o.logits[0, -1], mcq["options"], letter_ids)
                    results[f"oracle_{tmode}@L{layer_idx}"].append((task, defective, pred_o == gold))
                    if tmode == "visual_semantic" and task == "Anomaly Detection":
                        norms[layer_idx][defective].append(ctx_o["transport_norm"])

        if img_idx % 20 == 0 or img_idx == len(subset):
            print(f"Evaluated {img_idx}/{len(subset)} images ({time.monotonic() - t0:.1f}s)", flush=True)

    summary = {}
    header = f"{'Condition':32s} | {'AD':>6s} | {'DL':>6s} | {'DC':>6s} | {'DD':>6s} | {'Macro':>6s} | {'ΔBase':>7s}"
    print("\n" + header)
    print("-" * len(header))
    base_summary = summarize_scores(results["baseline"])
    base_macro = base_summary["Macro Avg"]
    ordered_keys = ["baseline", "neutral_registers"]
    for layer_idx in layers:
        ordered_keys.append(f"oracle_visual_only@L{layer_idx}")
        ordered_keys.append(f"oracle_visual_semantic@L{layer_idx}")

    for key in ordered_keys:
        sc = summarize_scores(results[key])
        summary[key] = sc
        delta = sc["Macro Avg"] - base_macro
        print(
            f"{key:32s} | {sc['Anomaly Detection']:6.2f} | {sc['Defect Localization']:6.2f} | "
            f"{sc['Defect Classification']:6.2f} | {sc['Defect Description']:6.2f} | "
            f"{sc['Macro Avg']:6.2f} | {delta:+7.2f}"
        )

    norm_report = {}
    print("\n== Oracle Transport Magnitude ||x_1^(l) - H_R^(l)||_rms (Normal vs Defective) ==")
    for layer_idx in layers:
        n_vals = norms[layer_idx][False]
        d_vals = norms[layer_idx][True]
        n_mean = sum(n_vals) / max(1, len(n_vals))
        d_mean = sum(d_vals) / max(1, len(d_vals))
        norm_report[f"L{layer_idx}"] = dict(normal_mean=n_mean, defective_mean=d_mean, ratio=d_mean / max(1e-6, n_mean))
        print(f"  Layer {layer_idx:2d}: normal={n_mean:.4f} | defective={d_mean:.4f} | ratio={d_mean / max(1e-6, n_mean):.2f}x")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(
        val_data=str(args.val_data),
        images_evaluated=len(subset),
        mcqs_evaluated=sum(len(r["mcqs"]) for r in subset),
        num_registers=args.num_registers,
        layers=layers,
        seconds=round(time.monotonic() - t0, 1),
        summary=summary,
        transport_norms=norm_report,
    )
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved oracle sweep report: {args.out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--val-data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--layers", type=str, default="4,8,12,16,20,24")
    parser.add_argument("--num-registers", type=int, default=24)
    parser.add_argument("--max-images", type=int, default=120)
    parser.add_argument("--max-pixels", type=int, default=1048576)
    args = parser.parse_args()
    run_oracle_sweep(args)


if __name__ == "__main__":
    main()
