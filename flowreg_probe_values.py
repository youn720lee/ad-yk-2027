"""Paired external-validation test of the first upper decoder value read.

No training, no MMAD input, no extra data. Run via flowreg_probe_grounding.py
--value-test. The normal and uniform branches use no privileged information.
GT and displaced controls never change the Flow registers or the focus gate.
"""
from collections import defaultdict
from contextlib import nullcontext

import numpy as np
import torch

import flowreg_model as fm
from flowreg_eval_fast import collate_left_padded, parse_thinking_prediction
from flowreg_oracle_check import option_token_ids, summarize_scores
from flowreg_train import preprocess_record_mcqs, split_qa_subbatches, verify_train_prefix_bit_exact
from flowreg_value_transport import use_query_values


LOCAL = {"Defect Localization", "Defect Classification", "Defect Description"}


def report(rows, key, other, name):
    """Average across questions, resample whole images within source and class."""
    keep = [r for r in rows if key in r and other in r]
    if not keep:
        return None
    x, y = [np.asarray([r[tag] for r in keep]) for tag in (key, other)]
    gold = np.asarray([r["gold"] for r in keep])
    a, b = x == gold, y == gold
    out = dict(n=len(keep), wins=int((a & ~b).sum()), losses=int((b & ~a).sum()), flips=int((x != y).sum()))
    if key + "_p" in keep[0]:
        grouped = defaultdict(lambda: defaultdict(list))
        for r in keep:
            grouped[r["stratum"]][r["image_id"]].append(100. * (r[key + "_p"] - r[other + "_p"]))
        rng = np.random.default_rng(17)
        boot = np.zeros((2000, 2))
        diffs = []
        for g in grouped.values():
            for v in g.values():
                diffs.extend(v)
            pairs = np.array([(sum(v), len(v)) for v in g.values()])
            boot += pairs[rng.integers(0, len(pairs), (len(boot), len(pairs)))].sum(1)
        lo, hi = np.quantile(boot[:, 0] / boot[:, 1], [.025, .975])
        out.update(dp_pp=round(float(np.mean(diffs)), 4), abs_pp=round(float(np.mean(np.abs(diffs))), 4),
                   CI_pp=[round(float(lo), 4), round(float(hi), 4)])
    print(name, key + "-" + other, out, flush=True)
    return out


def compact_map(ctx, boxes, region_map):
    roles = ctx["vis_roles_compact"]
    if boxes is None:
        return (roles == 2).float()
    coords, valid = fm.build_query_patch_coords_01(
        *roles.shape, vis_roles=roles, vis_mask=ctx["vis_mask_compact"],
        span_grids=ctx["span_grids"], device=roles.device)
    return region_map(coords, valid, boxes)


@torch.inference_mode()
def probe_values(model, processor, records, *, thinking, max_tokens, helpers):
    region_map, move_box, valid_box, record_scores = helpers
    ids = option_token_ids(processor.tokenizer)
    pad = processor.tokenizer.pad_token_id
    if pad is None:
        pad = processor.tokenizer.eos_token_id
    device = next(model.parameters()).device
    cache = verify_train_prefix_bit_exact(processor, records[:8], ids, grounded_think=True)
    results = defaultdict(dict)

    def batch(items):
        return {k: v.to(device) for k, v in collate_left_padded(items, pad).items()}

    def evaluate(items, key, gen=False, boxes=None):
        data = batch(items)
        def substitute(ctx):
            return compact_map(ctx, boxes, region_map)
        ctrl = substitute if key in ("uniform", "gt", "sham") else None
        mgr = nullcontext() if key == "native" else use_query_values(model, control=ctrl)
        with mgr as calls:
            if gen:
                tokens = model.generate(**data, do_sample=False, num_beams=1, pad_token_id=pad,
                                        max_new_tokens=max_tokens)
                text = processor.batch_decode(tokens[:, data["input_ids"].size(1):], skip_special_tokens=True)
                for it, response in zip(items, text):
                    opts = it["mcq"]["options"]
                    pred, _ = parse_thinking_prediction(response, opts)
                    r = results[it["record"]["id"], it["mcq_idx"]]
                    r[key + "_think"] = sorted(opts).index(pred) if pred in opts else -1
            else:
                out, _, _ = model.forward_with_registers(data, use_cache=False, logits_to_keep=1)
                record_scores(results, items, out.logits[:, -1], ids, key)
            if key != "native" and not calls:
                raise RuntimeError("Transport did not run")

    for gen in ([False, True] if thinking else [False]):
        for i in range(0, len(records), 4):
            items = [it for r in records[i:i+4] for it in preprocess_record_mcqs(
                processor, r, letter_ids=ids, allow_prefix_cache=cache,
                use_think_flags=[gen] * len(r["mcqs"]), for_generation=gen)]
            for sub in split_qa_subbatches(items, 32768):
                for it in sub:
                    rec = it["record"]
                    results[rec["id"], it["mcq_idx"]].update(
                        stratum=(rec["source"], rec["defective"]), image_id=rec["id"])
                evaluate(sub, "native", gen)
                evaluate(sub, "routed", gen)
                if gen:
                    continue
                evaluate(sub, "uniform")
                loc = [it for it in sub if it["task"] in LOCAL and valid_box(it["record"])]
                if loc:
                    boxes = torch.tensor([it["record"]["bbox_norm"] for it in loc], device=device).float() / 1000.
                    sham = move_box(boxes)
                    diff = torch.minimum(boxes[:, 2:], sham[:, 2:]) - torch.maximum(boxes[:, :2], sham[:, :2])
                    ok = (diff <= 1e-6).any(-1)
                    loc = [it for it, keep in zip(loc, ok.tolist()) if keep]
                    if loc:
                        evaluate(loc, "gt", boxes=boxes[ok])
                        evaluate(loc, "sham", boxes=sham[ok])
            if i % 20 == 0:
                print("Thinking" if gen else "Direct", min(i+4, len(records)), "/", len(records), flush=True)
        rows = list(results.values())
        if len(rows) != sum(len(rec["mcqs"]) for rec in records):
            raise ValueError("Incomplete or repeated external validation IDs")
        modes = ("native_think", "routed_think") if gen else ("native", "routed", "uniform")
        for key in modes:
            sc = summarize_scores([(r["task"], r["defective"], r[key] == r["gold"]) for r in rows])
            print(key, {k: round(v, 3) for k, v in sc.items() if k != "counts"}, flush=True)
        print("Higher first. Wins and losses count correct answers gained/lost. dp_pp = gold probability "
              "difference in percentage points, image-bootstrap 95% CI. GT/sham are diagnostics only.")
        for task in sorted({r["task"] for r in rows}):
            group = [r for r in rows if r["task"] == task]
            report(group, modes[1], modes[0], task)
            if not gen:
                report(group, "routed", "uniform", task)
                report(group, "gt", "sham", task)
        if not gen:
            group = [r for r in rows if r["task"] in LOCAL]
            for a, b in [("routed", "native"), ("routed", "uniform"), ("gt", "sham")]:
                report(group, a, b, "DC+DD+DL micro")
    return results
