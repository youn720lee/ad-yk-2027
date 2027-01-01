"""Read-only mechanism checks on the original external validation set, never MMAD.

Hold model, LoRA, image pair and prompt fixed for the velocity and region
interventions. Ground-truth boxes are diagnostic interventions only. This
module is not imported by training, checkpoint selection or MMAD evaluation.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from unittest.mock import patch

import torch

import flowreg_model as fm
from flowreg_eval_fast import apply_max_pixels_to_processor, collate_left_padded, parse_thinking_prediction
from flowreg_grpo import compute_box_iou_1000, file_hash, parse_think_box
from flowreg_oracle_check import option_token_ids, select_eval_subset, summarize_scores
from flowreg_train import preprocess_record_mcqs, split_qa_subbatches, verify_train_prefix_bit_exact


ROOT = Path("runs/flowreg-v3")
LOCAL = {"Defect Localization", "Defect Classification", "Defect Description"}


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def region_map(coords, valid, boxes):
    """Exact overlap with each Query cell, including sub-patch boxes."""
    cell = 2 * coords.masked_fill(~valid[..., None], 1.).amin(1, keepdim=True)
    lo = torch.maximum(coords - cell / 2, boxes[:, None, :2])
    hi = torch.minimum(coords + cell / 2, boxes[:, None, 2:])
    area = (hi - lo).clamp_min(0).prod(-1) * valid
    mass = area.sum(-1, keepdim=True)
    if (mass <= 0).any():
        raise ValueError("Empty validation box or missing Query grid")
    return area / mass


def move_box(boxes):
    """Push to the farthest corner at fixed width/height. Test disjointness separately."""
    wh = boxes[:, 2:] - boxes[:, :2]
    lo = torch.where(boxes[:, :2] + boxes[:, 2:] < 1., 1. - wh, 0.)
    return torch.cat([lo, lo + wh], -1)


def fixed_reader(boxes):
    # Only patch routing and zoom geometry change. The model predicts its
    # own focus gate. Both interventions replace every row with the same map.
    def reader(attention, residual, coords, query_mask):
        p = region_map(coords, query_mask, boxes)
        lo, hi = boxes.chunk(2, -1)
        geometry = torch.cat([(hi + lo) / 2, hi - lo], -1)
        return p, p.new_zeros(len(p), dtype=torch.bool), geometry, p[:, None].expand_as(attention)
    return reader


def valid_box(rec):
    b = rec.get("bbox_norm")
    return bool(rec["defective"] and b and len(b) == 4 and
                0 <= b[0] < b[2] <= 1000 and 0 <= b[1] < b[3] <= 1000)


def map_diagnostics(ctx, items):
    sp = ctx["spatial_pred"]
    coords, valid = fm.build_query_patch_coords_01(
        *sp["patch_map"].shape, vis_roles=ctx["vis_roles_compact"],
        vis_mask=ctx["vis_mask_compact"], span_grids=ctx["span_grids"],
        device=sp["patch_map"].device,
    )
    results = []
    for i, it in enumerate(items):
        rec = it["record"]
        diag = dict(gate=float(sp["focus_gate"][i]), fallback=bool(sp["patch_fallback"][i]))
        if valid_box(rec):
            true = rec["bbox_norm"]
            pred = (1000. * sp["box_xyxy"][i]).tolist()
            diag["iou"] = compute_box_iou_1000(pred, true)[0]
            target = coords.new_tensor([true]) / 1000.
            p = sp["patch_map"][i]
            q = region_map(coords[i:i+1], valid[i:i+1], target)[0]
            diag["peak_hit"] = float(q[p.argmax()] > 0)
            diag["chance"] = float((q > 0).sum() / valid[i].sum())
            diag["mass"] = float(p[q > 0].sum())
            rows = sp["paired_patch_maps"][i]
            diag["row_tv"] = float((rows - rows.mean(0)).abs().sum(-1).mean() / 2)
            diag["pred_grid"] = int(sp["grid_logits"][i].argmax())
            diag["grid_ok"] = diag["pred_grid"] == fm.resolve_region_9_index(rec.get("location"), true)
            diag["has_ref"] = bool(rec.get("ref"))
        results.append(diag)
    return results


def record_scores(rows, items, logits, ids, key):
    for it, vec in zip(items, logits):
        mcq = it["mcq"]
        letters = sorted(mcq["options"])
        gold = letters.index(mcq["answer"])
        v = vec[[ids[ch] for ch in letters]].float()
        if not torch.isfinite(v).all():
            raise ValueError("Nonfinite option logits")
        row = rows[(it["record"]["id"], it["mcq_idx"])]
        row[key] = int(v.argmax())
        row[key + "_p"] = float(v.softmax(-1)[gold])
        row.update(gold=gold, task=it["task"], defective=it["is_defective"])


def describe(rows, maps):
    """Report matched outcomes and probabilities. Do not report oracle results as task scores."""
    def avg(vals):
        return round(mean(vals), 5) if vals else None

    def compare(group, a, b):
        pairs = [r for r in group if a in r and b in r]
        if not pairs:
            return None
        x = [r[a] == r["gold"] for r in pairs]
        y = [r[b] == r["gold"] for r in pairs]
        d = [r[a + "_p"] - r[b + "_p"] for r in pairs if a + "_p" in r and b + "_p" in r]
        return dict(n=len(pairs), a=sum(x), b=sum(y), a_only=sum(u and not v for u, v in zip(x, y)),
                    b_only=sum(v and not u for u, v in zip(x, y)),
                    flips=sum(r[a] != r[b] for r in pairs), dp=avg(d), abs_dp=avg(list(map(abs, d))))

    result = {}
    for key in ("native", "off", "text", "think"):
        records = [(r["task"], r["defective"], r[key] == r["gold"]) for r in rows if key in r]
        if records:
            sc = summarize_scores(records)
            result[key] = {k: round(v, 3) for k, v in sc.items() if k != "counts" and v == v}
    for typ in ("normal", "defect", "defect_ref", "defect_single"):
        group = [m for m in maps if (typ == "normal" and not m["defective"])
                 or (typ == "defect" and m["defective"])
                 or (typ == "defect_ref" and m.get("has_ref") is True)
                 or (typ == "defect_single" and m.get("has_ref") is False)]
        if group:
            keys = ("gate", "fallback", "iou", "peak_hit", "chance", "mass", "row_tv", "grid_ok")
            result["map_" + typ] = dict(n=len(group), boxes=sum("iou" in m for m in group),
                                        **{k: avg([m[k] for m in group if k in m]) for k in keys})
    for name in sorted({r["task"] for r in rows}):
        group = [r for r in rows if r["task"] == name]
        tests = {}
        for a, b in [("native", "off"), ("native", "think"), ("gt", "sham"), ("gt", "native")]:
            stats = compare(group, a, b)
            if stats:
                tests[a + "-" + b] = stats
        if name in LOCAL:
            subset = [r for r in group if "think_iou" in r]
            if subset:
                tests["think_box"] = dict(n=len(subset), iou=avg([r["think_iou"] for r in subset]),
                                          emitted=sum(r["emitted"] for r in subset))
        result[name] = tests
    return result


@torch.inference_mode()
def probe(model, processor, records, *, thinking=True, max_tokens=128):
    ids = option_token_ids(processor.tokenizer)
    pad = processor.tokenizer.pad_token_id
    if pad is None:
        pad = processor.tokenizer.eos_token_id
    device = next(model.parameters()).device
    cache = verify_train_prefix_bit_exact(processor, records[:8], ids, grounded_think=True)
    rows, maps = defaultdict(dict), {}

    def batch(items):
        return {k: v.to(device) for k, v in collate_left_padded(items, pad).items()}

    def direct(items):
        data = batch(items)
        out, ctx, _ = model.forward_with_registers(data, use_cache=False, logits_to_keep=1)
        record_scores(rows, items, out.logits[:, -1], ids, "native")
        for it, diag in zip(items, map_diagnostics(ctx, items)):
            rec = it["record"]
            maps.setdefault(rec["id"], dict(diag, defective=it["is_defective"]))
        del out, ctx
        out, _, _ = model.forward_with_registers(data, skip_velocity=True, use_cache=False, logits_to_keep=1)
        record_scores(rows, items, out.logits[:, -1], ids, "off")
        del out, data
        text = batch([dict(inputs=it["prior_inputs"]) for it in items])
        out = model.base_model(**text, use_cache=False, logits_to_keep=1)
        record_scores(rows, items, out.logits[:, -1], ids, "text")
        del out
        local = [it for it in items if it["task"] in LOCAL and valid_box(it["record"])]
        if not local:
            return
        boxes = torch.tensor([it["record"]["bbox_norm"] for it in local], device=device).float() / 1000.
        sham = move_box(boxes)
        overlap = (torch.minimum(boxes[:, 2:], sham[:, 2:]) - torch.maximum(boxes[:, :2], sham[:, :2]))
        keep = (overlap <= 1e-6).any(-1)
        local = [it for it, yes in zip(local, keep.tolist()) if yes]
        if local:
            data = batch(local)
            for key, region in (("gt", boxes[keep]), ("sham", sham[keep])):
                with patch.object(fm, "_paired_scatter", fixed_reader(region)):
                    out, _, _ = model.forward_with_registers(data, use_cache=False, logits_to_keep=1)
                record_scores(rows, local, out.logits[:, -1], ids, key)
                del out

    def generate(items):
        data = batch(items)
        tokens = model.generate(**data, do_sample=False, num_beams=1, pad_token_id=pad, max_new_tokens=max_tokens)
        text = processor.batch_decode(tokens[:, data["input_ids"].size(1):], skip_special_tokens=True)
        for it, response in zip(items, text):
            rec, mcq = it["record"], it["mcq"]
            pred, _ = parse_thinking_prediction(response, mcq["options"])
            r = rows[rec["id"], it["mcq_idx"]]
            r["think"] = sorted(mcq["options"]).index(pred) if pred in mcq["options"] else -1
            if it["task"] in LOCAL and valid_box(rec):
                kind, box = parse_think_box(response)
                r["emitted"] = kind == "box"
                r["think_iou"] = compute_box_iou_1000(box, rec["bbox_norm"])[0] if box else 0.

    for gen in ([False, True] if thinking else [False]):
        for i in range(0, len(records), 4):
            items = [it for r in records[i:i+4] for it in preprocess_record_mcqs(
                processor, r, letter_ids=ids, allow_prefix_cache=cache,
                use_think_flags=[gen] * len(r["mcqs"]), for_generation=gen)]
            for sub in split_qa_subbatches(items, 32768):
                (generate if gen else direct)(sub)
            if i % 24 == 0:
                print("Thinking" if gen else "Direct", min(i + 4, len(records)), "/", len(records), flush=True)
        if not gen:
            print("External validation only. GT/sham are interventions. dp = mean p(gold|a) - p(gold|b).")
            for k, v in describe(list(rows.values()), list(maps.values())).items():
                print(k, v, flush=True)

    n = sum(len(r["mcqs"]) for r in records)
    if len(rows) != n or len(maps) != len(records) or any(
        not {"native", "off", "text"}.issubset(r) or (thinking and "think" not in r) for r in rows.values()
    ):
        raise ValueError("Unmatched validation records")
    return describe(list(rows.values()), list(maps.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="best_think", choices=["best_think", "best_direct", "final"])
    parser.add_argument("--direct-only", action="store_true")
    tests = parser.add_mutually_exclusive_group()
    tests.add_argument("--value-test", action="store_true", help="Test the decoder value read on the same external subset")
    tests.add_argument("--contrast-test", action="store_true", help="Test a position-preserving feature contrast at L4")
    parser.add_argument("--images", type=int, default=0, help="0 uses the original Stage 2 Thinking subset")
    args = parser.parse_args()
    run = ROOT / "paired-scatter" / "C"
    ckpt = run / args.tag
    settings = read(run / "run.json")
    cfg = settings["args"]
    val = ROOT / "data" / "val.jsonl"
    if file_hash(val) != settings["val_sha256"]:
        raise ValueError("External validation manifest changed")
    tag = read(run / "checkpoint_provenance.json")["tags"].get(args.tag)
    if tag and file_hash(ckpt / "flowreg_weights.pt") != tag["flowreg_weights_sha256"]:
        raise ValueError("Flow weights changed")
    if not read(ckpt / "flowreg_config.json").get("paired_scatter"):
        raise ValueError("Expected the paired-scatter checkpoint")
    external = [json.loads(x) for x in val.read_text(encoding="utf-8").splitlines() if x.strip()]
    records = select_eval_subset(external, args.images or cfg["val_think_images"])
    if not records or args.images < 0:
        parser.error("Expected a positive number of external validation images")
    print("External validation", args.tag, "step", tag["step"] if tag else cfg["steps"],
          "images", len(records), "QAs", sum(len(r["mcqs"]) for r in records), flush=True)
    if args.contrast_test:
        from flowreg_probe_grid import grid_audit, read_training_grid
        train = val.with_name("train.jsonl")
        if file_hash(train) != settings["train_sha256"]:
            raise ValueError("External training manifest changed")
        print("Grid audit train", read_training_grid(train), flush=True)
        print("Grid audit val", grid_audit(external), flush=True)
        print("Grid audit probe", grid_audit(records), flush=True)
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration, set_seed
    from peft import PeftModel
    set_seed(cfg["seed"])
    processor = AutoProcessor.from_pretrained(cfg["base"], local_files_only=True)
    apply_max_pixels_to_processor(processor, cfg["max_pixels"])
    processor.tokenizer.padding_side = "left"
    base = Qwen3VLForConditionalGeneration.from_pretrained(
        cfg["base"], dtype=torch.bfloat16, attn_implementation="sdpa",
        device_map={"": 0}, local_files_only=True).eval()
    base = PeftModel.from_pretrained(base, ckpt / "lora_adapter").eval()
    device = next(base.parameters()).device
    module = fm.FlowRegModule.from_pretrained(ckpt, map_location=device).to(device).eval()
    model = fm.FlowRegWrapper(base, module, tokenizer=processor.tokenizer).eval()
    if args.value_test or args.contrast_test:
        from flowreg_probe_values import probe_values
        initial = {r["id"] for r in select_eval_subset(external, cfg["val_think_images"])}
        if args.contrast_test:
            print("External validation only. Contrast after Flow at layer", module.config["layer_idx"])
            print("routed = original location, rotated = same vector moved, damped = opposite sign.")
            print("gt-sham = same GT vector written inside versus outside the annotated region.")
        else:
            print("External validation only. One value read at layer", module.config["layer_idx"] + 1)
        probe_values(model, processor, records, thinking=not args.direct_only,
                     contrast=args.contrast_test, initial=initial, max_tokens=max(128, cfg["max_new_tokens"]),
                     helpers=(region_map, move_box, valid_box, record_scores))
        return
    report = probe(model, processor, records, thinking=not args.direct_only,
                   max_tokens=max(128, cfg["max_new_tokens"]))
    if not args.direct_only:
        print("Same checkpoint, same validation subset")
        print("think", report["think"])
        for k, v in report.items():
            if "native-think" in v:
                print(k, "native-think", v["native-think"], v.get("think_box", ""))


if __name__ == "__main__":
    main()
