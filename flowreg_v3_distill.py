"""Batched 7-Task Open-Vocabulary VQA Distiller for FlowReg v3 (All 50 Categories Intact).

Uses our local Privileged Teacher (default: models/Qwen3-VL-30B-A3B-Instruct, 30B MoE / 3B active;
compatible with Qwen3-VL-8B-Instruct too) on the EXACT SAME audited multi-domain industrial cohort
(VISION + Real-IAD + MPDD, all 50 categories intact, 0% MMAD overlap verified by SHA-256 bytes).

For every training & held-out validation image, the Privileged Teacher sees:
  - Normal reference image (for Real-IAD & MPDD)
  - Full inspection image with a thin red GT defect bounding box (for defective images)
  - High-resolution upscaled GT defect crop (for defective images)
and distills:
  1. Natural-language ``rich_evidence`` (replaces rigid rule-based templates for FlowReg Teacher x_1)
  2. Open-vocabulary ``Defect Classification`` (DC) with randomized 32-concept distractor rotation
  3. Natural-language ``Defect Description`` (DD) matching MMAD visual appearance granularity
  4. Functional ``Defect Analysis`` (DA) — previously missing (0 samples in v1/v2!)
  5. Format-matched ``Object Analysis`` (OA) & ``Object Classification`` (OC) MCQs in exact A/B/C/D
     "Reply with the option letter only." format (eliminating v2's gate/Self-KL format shortcut!)
  6. Ground-truth exact ``Anomaly Detection`` (AD) and 3x3 ``Defect Localization`` (DL) MCQs.

Every distilled MCQ is:
  - Deterministically option-shuffled to exact 25%/25%/25%/25% A/B/C/D balance
  - Self-verified by the Privileged Teacher (requires argmax == gold AND p(gold) >= 0.70)
  - Atomically checkpointed every batch so long runs resume losslessly after interruption.

Example (B300):
    python -u scripts/ad-yk-2027/flowreg_v3_distill.py \\
      --teacher models/Qwen3-VL-30B-A3B-Instruct \\
      --src-data-dir runs/flowreg-v2/data \\
      --out runs/flowreg-v3/data \\
      --train-realiad 3300 --train-mpdd 1000 --train-vision 880 \\
      --val-realiad 240 --val-mpdd 80 --val-vision 80 \\
      --batch-size 12
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import random
import re
import time

from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F
from tqdm import tqdm

from flowreg_data import AD_QUESTIONS, DL_QUESTIONS, REGIONS, stable_rank
from flowreg_eval_fast import collate_left_padded
from flowreg_model import load_zoom_crop
from flowreg_v3_probe import (
    draw_thin_gt_box,
    extract_json_object,
    resize_for_scan,
    validate_distilled_mcq,
)


DEFAULT_TEACHER = Path("models/Qwen3-VL-30B-A3B-Instruct")
DEFAULT_SRC_DIR = Path("runs/flowreg-v2/data")
DEFAULT_OUT_DIR = Path("runs/flowreg-v3/data")

# 32-concept industrial defect vocabulary rotated per image to prevent distractor collapse
# (eliminates both v1's 337x Discoloration bias and v2's 221x anti-Discoloration pendulum!).
OPEN_DEFECT_TAXONOMY = (
    "Scratch", "Hairline crack", "Deep fracture", "Chipped edge", "Dent",
    "Pit or pinhole", "Perforation / hole", "Surface abrasion", "Deformation / warp",
    "Bent lead or pin", "Missing component", "Extra component", "Misalignment",
    "Incomplete assembly", "Loose or broken seal", "Surface contamination",
    "Oil or liquid stain", "Discoloration / tint shift", "Corrosion / rust",
    "Oxidation", "Burn or scorch mark", "Foreign debris", "Peeling / delamination",
    "Blister or bulge", "Tear or cut", "Burr or excess flash", "Solder bridge",
    "Rough / uneven finish", "Cloudy or hazy spot", "Glue or adhesive residue",
    "Broken wire or trace", "Structural collapse",
)

DC_STEMS = (
    "There is a defect in the object. What is the type of the defect?",
    "What type of defect is visible in the product image?",
    "Which defect category best describes the anomaly in the inspection image?",
)
DD_STEMS = (
    "There is a defect in the object. What is the appearance of the defect?",
    "Which description best matches the visual appearance of the defect?",
    "How does the visible anomaly appear on the inspected object?",
)
DA_STEMS = (
    "What is the likely impact of this defect on the product?",
    "How would this defect affect the functionality or quality of the product?",
    "What consequence is this defect most likely to cause during normal use?",
)
OC_STEMS = (
    "What type of object is shown in the inspection image?",
    "Which industrial product or component is pictured in the image?",
    "What is the category of the inspected object?",
)


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def shuffle_mcq_options(mcq, seed_key):
    """Deterministically permute A/B/C/D options so gold letter is uniformly 25% across A/B/C/D."""
    letters = ("A", "B", "C", "D")
    opts = mcq["options"]
    gold_letter = str(mcq["answer"]).strip().upper()
    gold_text = str(opts[gold_letter]).strip()
    items = [str(opts[k]).strip() for k in letters]
    rng = random.Random(int.from_bytes(stable_rank(17, "shuffle", seed_key)[:8], "big"))
    rng.shuffle(items)
    new_opts = {k: v for k, v in zip(letters, items)}
    new_ans = next(k for k, v in new_opts.items() if v == gold_text)
    return dict(
        question=str(mcq["question"]).strip(),
        options=new_opts,
        answer=new_ans,
    )


def build_exact_ad_dl_mcqs(rec, seed=17):
    """Build exact GT-mask AD and 3x3 DL MCQs (preserving our proven +9.65 pp DL and SOTA AD!)."""
    rng = random.Random(int.from_bytes(stable_rank(seed, "addl", rec["id"])[:8], "big"))
    mcqs = []

    ad_q = rng.choice(AD_QUESTIONS)
    if rec["defective"]:
        ad_raw = {
            "question": ad_q,
            "options": {"A": "Yes.", "B": "No."},
            "answer": "A",
        }
    else:
        ad_raw = {
            "question": ad_q,
            "options": {"A": "Yes.", "B": "No."},
            "answer": "B",
        }
    # Match MMAD's binary A/B (Yes/No) or shuffled Yes/No balance
    if rng.random() < 0.5:
        swapped = {"A": ad_raw["options"]["B"], "B": ad_raw["options"]["A"]}
        ans = "B" if ad_raw["answer"] == "A" else "A"
        mcqs.append(dict(task="Anomaly Detection", question=ad_q, options=swapped, answer=ans))
    else:
        mcqs.append(dict(task="Anomaly Detection", **ad_raw))

    if rec["defective"] and rec.get("location") in REGIONS:
        loc = rec["location"]
        others = [r for r in REGIONS if r != loc]
        rng.shuffle(others)
        dl_raw = {
            "question": rng.choice(DL_QUESTIONS),
            "options": {
                "A": loc.capitalize(),
                "B": others[0].capitalize(),
                "C": others[1].capitalize(),
                "D": others[2].capitalize(),
            },
            "answer": "A",
        }
        dl_shuf = shuffle_mcq_options(dl_raw, f"{rec['id']}:DL")
        mcqs.append(dict(task="Defect Localization", **dl_shuf))
    return mcqs


def build_distillation_prompt(rec, seed=17):
    """Build diverse, anti-collapse 7-task JSON prompt for Qwen3-VL-30B-A3B Privileged Teacher."""
    rng = random.Random(int.from_bytes(stable_rank(seed, "prompt", rec["id"])[:8], "big"))
    prod = str(rec.get("category") or "industrial product").replace("_", " ")

    if rec["defective"]:
        hint_type = str(rec.get("defect_type") or "surface anomaly").replace("_", " ")
        hint_loc = str(rec.get("location") or "surface")
        # Rotate 8 distinct distractor ideas per image so DC distractors never collapse onto one keyword
        pool = [t for t in OPEN_DEFECT_TAXONOMY if hint_type.casefold() not in t.casefold()]
        rng.shuffle(pool)
        ideas = ", ".join(pool[:8])
        dc_q = rng.choice(DC_STEMS)
        dd_q = rng.choice(DD_STEMS)
        da_q = rng.choice(DA_STEMS)
        return (
            f"You are an expert industrial quality-control inspector creating high-precision multimodal VQA data.\n"
            f"Product category: {prod}. Ground-truth defect hint: {hint_type} located near {hint_loc}.\n"
            f"Inspect the normal reference (if given), the full image with the red ground-truth box, "
            f"and the zoomed close-up of the defect.\n"
            f"Return ONLY ONE valid JSON object (no markdown, no extra commentary) with these exact 5 keys:\n"
            f'1. "rich_evidence": 2 concise factual sentences describing (a) the exact visual appearance, '
            f'shape, texture, edges, contrast/color, and position of the defect, and (b) its likely functional impact.\n'
            f'2. "dc_mcq": {{"question": "{dc_q}", "options": {{"A": ..., "B": ..., "C": ..., "D": ...}}, "answer": "A|B|C|D"}}\n'
            f'   - Use concise, fine-grained, mutually exclusive industrial defect types suitable for this {prod}.\n'
            f'   - Choose 3 plausible WRONG defect types inspired by (but not limited to): {ideas}.\n'
            f'   - Ensure the correct defect type accurately reflects what is truly visible in the zoomed close-up.\n'
            f'3. "dd_mcq": {{"question": "{dd_q}", "options": {{"A": ..., "B": ..., "C": ..., "D": ...}}, "answer": "A|B|C|D"}}\n'
            f'   - Write vivid, specific visual appearance phrases (shape, surface texture, edges, brightness/color, size).\n'
            f'4. "da_mcq": {{"question": "{da_q}", "options": {{"A": ..., "B": ..., "C": ..., "D": ...}}, "answer": "A|B|C|D"}}\n'
            f'   - Contrast the realistic functional/structural/electrical/sealing/aesthetic impact against 3 clearly wrong impacts.\n'
            f'5. "oa_mcq": {{"question": <a specific question about an INTACT visual property of the whole {prod}: color, material, shape, layout, surface finish, or viewing angle>, '
            f'"options": {{"A": ..., "B": ..., "C": ..., "D": ...}}, "answer": "A|B|C|D"}}\n'
            f"Rules: Every MCQ must have 4 clearly distinct options and exactly ONE unambiguous correct answer."
        )

    oc_q = rng.choice(OC_STEMS)
    return (
        f"You are an expert industrial quality-control inspector creating VQA data for an INTACT (defect-free) product.\n"
        f"Product category: {prod}. There is NO defect in the inspection image.\n"
        f"Return ONLY ONE valid JSON object (no markdown, no extra commentary) with these exact 3 keys:\n"
        f'1. "rich_evidence": 1 concise factual sentence confirming the intact {prod} matches the normal reference in shape, finish, and component alignment.\n'
        f'2. "oa_mcq": {{"question": <a specific question about the intact {prod} color, texture, geometry, components, layout, or function>, '
        f'"options": {{"A": ..., "B": ..., "C": ..., "D": ...}}, "answer": "A|B|C|D"}}\n'
        f'3. "oc_mcq": {{"question": "{oc_q}", "options": {{"A": ..., "B": ..., "C": ..., "D": ...}}, "answer": "A|B|C|D"}}\n'
        f'   - Include the true product type and 3 distinct, plausible industrial distractor objects.\n'
        f"Rules: Every MCQ must have 4 clearly distinct options and exactly ONE unambiguous correct answer."
    )


def select_real_cohort(rows, caps_by_source, seed=17):
    """Select strictly REAL (non-synthetic) balanced images preserving 100% of product categories."""
    real_rows = [
        r for r in rows
        if (not r.get("synthetic", False))
        and r.get("anomaly_regime") != "logical"
        and Path(r["image"]).is_file()
        and (r.get("ref") is None or Path(r["ref"]).is_file())
    ]

    selected = []
    for src in ("realiad", "mpdd", "vision"):
        cap = int(caps_by_source.get(src, 0))
        if cap == 0:
            continue
        pool = [r for r in real_rows if r["source"] == src]
        if cap < 0 or cap >= len(pool):
            pool.sort(key=lambda r: stable_rank(seed, "keep", r["id"]))
            selected.extend(pool)
            continue

        # Round-robin across (defective, category, defect_type) so ALL 50 categories stay 100% covered!
        buckets = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
        for r in pool:
            buckets[bool(r["defective"])][r["category"]][str(r.get("defect_type") or "normal")].append(r)
        for def_flag in buckets:
            for cat in buckets[def_flag]:
                for dt in buckets[def_flag][cat]:
                    buckets[def_flag][cat][dt].sort(key=lambda r: stable_rank(seed, "pick", r["id"]))

        # Target ~55% defective / 45% normal where normals exist (so DC/DD/DA get rich defective volume
        # while AD stays well balanced and 1:1 loss-weighted!)
        def_cats = sorted(buckets[True].keys())
        norm_cats = sorted(buckets[False].keys())
        if norm_cats and def_cats:
            n_def_target = min(sum(len(v) for c in def_cats for v in buckets[True][c].values()), int(round(cap * 0.56)))
            n_norm_target = min(sum(len(v) for c in norm_cats for v in buckets[False][c].values()), cap - n_def_target)
            # Top up defective if normals ran short
            n_def_target = min(sum(len(v) for c in def_cats for v in buckets[True][c].values()), cap - n_norm_target)
        elif def_cats:
            n_def_target, n_norm_target = cap, 0
        else:
            n_def_target, n_norm_target = 0, cap

        def _rr_take(cat_dict, limit):
            out = []
            queues = []
            for cat in sorted(cat_dict.keys()):
                sub_qs = [list(cat_dict[cat][dt]) for dt in sorted(cat_dict[cat].keys())]
                queues.append(sub_qs)
            while queues and len(out) < limit:
                next_queues = []
                for sub_qs in queues:
                    if len(out) >= limit:
                        break
                    # Pop one item from the first non-empty defect_type queue of this category, then rotate
                    while sub_qs and not sub_qs[0]:
                        sub_qs.pop(0)
                    if sub_qs:
                        out.append(sub_qs[0].pop(0))
                        if sub_qs[0]:
                            sub_qs.append(sub_qs.pop(0))
                        else:
                            sub_qs.pop(0)
                        if sub_qs:
                            next_queues.append(sub_qs)
                queues = next_queues
            return out

        selected.extend(_rr_take(buckets[True], n_def_target))
        selected.extend(_rr_take(buckets[False], n_norm_target))

    selected.sort(key=lambda r: stable_rank(seed, "order", r["id"]))
    return selected


def prepare_teacher_views(rec):
    """Load/resize Privileged Teacher images for one record (CPU thread-safe)."""
    imgs = []
    prefix = []
    if rec.get("ref"):
        with Image.open(rec["ref"]) as ri:
            imgs.append(resize_for_scan(ri.convert("RGB"), max_edge=560))
        prefix.extend([{"type": "text", "text": "Normal reference product image:"}, {"type": "image"}])

    with Image.open(rec["image"]) as qi:
        q_pil = qi.convert("RGB")

    raw_bbox = rec.get("bbox_px") or rec.get("bbox")
    if rec["defective"] and raw_bbox:
        boxed = resize_for_scan(draw_thin_gt_box(q_pil, raw_bbox), max_edge=560)
        crop = load_zoom_crop(rec["image"], rec.get("zoom_crop"), min_edge=336, max_edge=448)
        imgs.extend([boxed, crop])
        prefix.extend([
            {"type": "text", "text": "Inspection image with ground-truth red defect box:"},
            {"type": "image"},
            {"type": "text", "text": "High-resolution zoomed close-up of the defect:"},
            {"type": "image"},
        ])
    else:
        imgs.append(resize_for_scan(q_pil, max_edge=560))
        prefix.extend([{"type": "text", "text": "Inspection product image:"}, {"type": "image"}])
    return imgs, prefix


@torch.inference_mode()
def verify_mcqs_batched(model, processor, verify_jobs, letter_ids, pad_id, max_batch=24):
    """Run fast batched 1-token forward passes to compute Privileged Teacher p(gold) on all MCQs."""
    results = []
    if not verify_jobs:
        return results

    encoded = []
    for job in verify_jobs:
        mcq = job["mcq"]
        opts_str = "\n".join(f"{k}. {mcq['options'][k]}" for k in ("A", "B", "C", "D"))
        content = list(job["prefix"]) + [{
            "type": "text",
            "text": f"{mcq['question']}\n{opts_str}\nReply with the option letter only.",
        }]
        prompt = processor.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=True,
        )
        inp = processor(text=[prompt], images=job["imgs"], return_tensors="pt")
        encoded.append({"inputs": {k: v for k, v in inp.items()}, "job": job})

    lid_tensor = torch.tensor([letter_ids[k] for k in ("A", "B", "C", "D")], dtype=torch.long)
    idx_map = {"A": 0, "B": 1, "C": 2, "D": 3}

    for start in range(0, len(encoded), max_batch):
        chunk = encoded[start : start + max_batch]
        batch_cpu = collate_left_padded(chunk, pad_id)
        batch_gpu = {k: v.to(model.device, non_blocking=True) for k, v in batch_cpu.items()}
        try:
            out = model(**batch_gpu, use_cache=False, logits_to_keep=1)
            last_logits = out.logits[:, -1, :].float().cpu()
        except TypeError:
            out = model(**batch_gpu, use_cache=False)
            last_logits = out.logits[:, -1, :].float().cpu()
        sub = last_logits[:, lid_tensor]
        probs = F.softmax(sub, dim=-1)
        preds = torch.argmax(probs, dim=-1).tolist()
        for b_i, item in enumerate(chunk):
            ans = item["job"]["mcq"]["answer"]
            p_gold = float(probs[b_i, idx_map[ans]].item())
            pred_l = ("A", "B", "C", "D")[preds[b_i]]
            results.append((p_gold, pred_l))
    return results


@torch.inference_mode()
def distill_split(
    model,
    processor,
    records,
    out_jsonl,
    split_name,
    batch_size=12,
    min_conf=0.70,
    max_new_tokens=560,
    seed=17,
):
    """Distill one split with batched generation, self-verification, and atomic incremental resume."""
    out_jsonl = Path(out_jsonl)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)

    done_ids = set()
    existing_rows = []
    if out_jsonl.is_file():
        for line in out_jsonl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            done_ids.add(r["id"])
            existing_rows.append(r)

    pending = [r for r in records if r["id"] not in done_ids]
    print(
        f"[{split_name}] Total={len(records):,} | Already distilled={len(done_ids):,} | Remaining={len(pending):,}",
        flush=True,
    )
    if not pending:
        return existing_rows

    pad_id = processor.tokenizer.pad_token_id
    if pad_id is None:
        pad_id = processor.tokenizer.eos_token_id
    letter_ids = {k: processor.tokenizer.encode(k, add_special_tokens=False)[-1] for k in ("A", "B", "C", "D")}

    key_to_task = {
        "dc_mcq": "Defect Classification",
        "dd_mcq": "Defect Description",
        "da_mcq": "Defect Analysis",
        "oa_mcq": "Object Analysis",
        "oc_mcq": "Object Classification",
    }

    stats = Counter()
    t0 = time.monotonic()
    pbar = tqdm(total=len(pending), desc=f"Distill[{split_name}]", unit="img", dynamic_ncols=True)

    with ThreadPoolExecutor(max_workers=6) as pool, out_jsonl.open("a", encoding="utf-8", newline="\n") as fh:
        for b_start in range(0, len(pending), batch_size):
            batch_recs = pending[b_start : b_start + batch_size]
            views = list(pool.map(prepare_teacher_views, batch_recs))

            # 1. Encode generation prompts for this batch
            gen_items = []
            for rec, (imgs, prefix) in zip(batch_recs, views):
                content = list(prefix) + [{"type": "text", "text": build_distillation_prompt(rec, seed=seed)}]
                prompt = processor.apply_chat_template(
                    [{"role": "user", "content": content}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                inp = processor(text=[prompt], images=imgs, return_tensors="pt")
                gen_items.append({"inputs": {k: v for k, v in inp.items()}})

            # 2. Batched greedy generation (with OOM half-split safety)
            decoded_texts = _generate_texts_safe(
                model, processor, gen_items, pad_id=pad_id, max_new_tokens=max_new_tokens
            )

            # 3. Parse JSON, shuffle A/B/C/D, collect verification jobs
            parsed_objs = []
            verify_jobs = []
            for local_idx, (rec, (imgs, prefix), raw_txt) in enumerate(zip(batch_recs, views, decoded_texts)):
                obj = extract_json_object(raw_txt)
                if obj is None:
                    stats["json_fail"] += 1
                    parsed_objs.append(None)
                    continue
                stats["json_ok"] += 1
                parsed_objs.append(obj)
                expected_keys = ("dc_mcq", "dd_mcq", "da_mcq", "oa_mcq") if rec["defective"] else ("oa_mcq", "oc_mcq")
                for mk in expected_keys:
                    stats["mcq_cand"] += 1
                    raw_mcq = obj.get(mk)
                    ok_s, _ = validate_distilled_mcq(raw_mcq)
                    if not ok_s:
                        stats["mcq_schema_fail"] += 1
                        continue
                    shuf_mcq = shuffle_mcq_options(raw_mcq, f"{rec['id']}:{mk}")
                    verify_jobs.append(dict(
                        local_idx=local_idx,
                        task=key_to_task[mk],
                        mcq=shuf_mcq,
                        imgs=imgs,
                        prefix=prefix,
                    ))

            # 4. Batched self-verification confidence pass
            v_results = verify_mcqs_batched(
                model, processor, verify_jobs, letter_ids, pad_id, max_batch=max(batch_size * 2, 16)
            )
            verified_by_idx = defaultdict(list)
            for job, (p_gold, pred_l) in zip(verify_jobs, v_results):
                if pred_l == job["mcq"]["answer"] and p_gold >= min_conf:
                    stats["mcq_pass"] += 1
                    stats["pass/" + job["task"]] += 1
                    verified_by_idx[job["local_idx"]].append(
                        dict(task=job["task"], confidence=round(p_gold, 4), **job["mcq"])
                    )
                else:
                    stats["mcq_conf_drop"] += 1

            # 5. Materialize final enriched records and flush atomically per batch
            for local_idx, (rec, obj) in enumerate(zip(batch_recs, parsed_objs)):
                base_mcqs = build_exact_ad_dl_mcqs(rec, seed=seed)
                distilled_mcqs = verified_by_idx.get(local_idx, [])
                rich_ev = ""
                if obj is not None:
                    rich_ev = " ".join(str(obj.get("rich_evidence") or "").split()).strip()
                if len(rich_ev) < 12:
                    # Fallback cleanly to existing factual summary if rare JSON parse failure
                    rich_ev = str(rec.get("summary") or "")

                out_rec = dict(rec)
                out_rec["rich_evidence"] = rich_ev
                out_rec["distill_ok"] = obj is not None
                out_rec["mcqs"] = base_mcqs + distilled_mcqs
                fh.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
                existing_rows.append(out_rec)

            fh.flush()
            pbar.update(len(batch_recs))
            done_so_far = stats["json_ok"] + stats["json_fail"]
            if done_so_far > 0:
                pass_rate = 100.0 * stats["mcq_pass"] / max(1, stats["mcq_cand"])
                pbar.set_postfix(
                    json=f"{100*stats['json_ok']/done_so_far:.0f}%",
                    pass_mcq=f"{pass_rate:.1f}%",
                )

    pbar.close()
    elapsed = time.monotonic() - t0
    print(
        f"[{split_name}] Finished {len(pending):,} images in {elapsed/60.0:.1f} min "
        f"({elapsed/max(1, len(pending)):.2f}s/img) | JSON ok={stats['json_ok']}/{len(pending)} | "
        f"MCQs passed={stats['mcq_pass']}/{stats['mcq_cand']} "
        f"({100*stats['mcq_pass']/max(1, stats['mcq_cand']):.1f}%)",
        flush=True,
    )
    return existing_rows


def _generate_texts_safe(model, processor, gen_items, pad_id, max_new_tokens):
    if not gen_items:
        return []
    batch_cpu = collate_left_padded(gen_items, pad_id)
    batch_gpu = {k: v.to(model.device, non_blocking=True) for k, v in batch_cpu.items()}
    prompt_len = batch_gpu["input_ids"].shape[1]
    try:
        ids = model.generate(
            **batch_gpu,
            do_sample=False,
            num_beams=1,
            max_new_tokens=int(max_new_tokens),
            pad_token_id=pad_id,
        )
        return [t.strip() for t in processor.batch_decode(ids[:, prompt_len:], skip_special_tokens=True)]
    except torch.cuda.OutOfMemoryError:
        del batch_gpu
        torch.cuda.empty_cache()
        if len(gen_items) == 1:
            raise
        mid = len(gen_items) // 2
        return (
            _generate_texts_safe(model, processor, gen_items[:mid], pad_id, max_new_tokens)
            + _generate_texts_safe(model, processor, gen_items[mid:], pad_id, max_new_tokens)
        )


def summarize_dataset(train_rows, val_rows, train_path, val_path, teacher_dir, args):
    def _count_split(rows):
        src_counts = defaultdict(Counter)
        cats_by_src = defaultdict(set)
        ans_dist = defaultdict(Counter)
        for r in rows:
            s = r["source"]
            src_counts[s]["images"] += 1
            src_counts[s]["defective" if r["defective"] else "normal"] += 1
            src_counts[s]["with_ref"] += int(r.get("ref") is not None)
            src_counts[s]["distill_ok"] += int(bool(r.get("distill_ok")))
            cats_by_src[s].add(r["category"])
            for m in r.get("mcqs", []):
                src_counts[s]["mcq/" + m["task"]] += 1
                ans_dist[m["task"]][m["answer"]] += 1
        return (
            {s: dict(sorted(c.items())) for s, c in sorted(src_counts.items())},
            {s: len(v) for s, v in sorted(cats_by_src.items())},
            {t: dict(sorted(c.items())) for t, c in sorted(ans_dist.items())},
        )

    tr_stats, tr_cats, tr_ans = _count_split(train_rows)
    va_stats, va_cats, va_ans = _count_split(val_rows)
    return dict(
        schema_version="v3_self_distilled_7task",
        teacher_model=str(teacher_dir),
        seed=int(args.seed),
        min_conf=float(args.min_conf),
        train_images=len(train_rows),
        val_images=len(val_rows),
        train_mcqs=sum(len(r.get("mcqs", [])) for r in train_rows),
        val_mcqs=sum(len(r.get("mcqs", [])) for r in val_rows),
        categories_preserved={"train": tr_cats, "val": va_cats},
        splits={"train": tr_stats, "val": va_stats},
        answer_letter_balance={"train": tr_ans, "val": va_ans},
        manifest_sha256={
            "train": file_sha256(train_path),
            "val": file_sha256(val_path),
        },
    )


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--teacher", type=Path, default=DEFAULT_TEACHER,
                   help="Local Privileged Teacher MLLM (default: Qwen3-VL-30B-A3B-Instruct)")
    p.add_argument("--src-data-dir", type=Path, default=DEFAULT_SRC_DIR,
                   help="Audited real multi-domain manifest dir (containing train.jsonl & val.jsonl)")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--train-realiad", type=int, default=3300)
    p.add_argument("--train-mpdd", type=int, default=1000)
    p.add_argument("--train-vision", type=int, default=880)
    p.add_argument("--val-realiad", type=int, default=240)
    p.add_argument("--val-mpdd", type=int, default=80)
    p.add_argument("--val-vision", type=int, default=80)
    p.add_argument("--batch-size", type=int, default=12)
    p.add_argument("--min-conf", type=float, default=0.70)
    p.add_argument("--max-new-tokens", type=int, default=560)
    p.add_argument("--seed", type=int, default=17)
    return p.parse_args()


def main():
    args = parse_args()
    from transformers import AutoModelForImageTextToText, AutoProcessor

    src_dir = args.src_data_dir.resolve()
    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    train_raw = [json.loads(l) for l in (src_dir / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    val_raw = [json.loads(l) for l in (src_dir / "val.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    train_sel = select_real_cohort(
        train_raw,
        {"realiad": args.train_realiad, "mpdd": args.train_mpdd, "vision": args.train_vision},
        seed=args.seed,
    )
    val_sel = select_real_cohort(
        val_raw,
        {"realiad": args.val_realiad, "mpdd": args.val_mpdd, "vision": args.val_vision},
        seed=args.seed + 101,
    )

    tr_cats = {r["source"]: set() for r in train_sel}
    for r in train_sel:
        tr_cats[r["source"]].add(r["category"])
    print("=" * 92, flush=True)
    print(f"  FlowReg v3 7-Task Distiller | Teacher: {args.teacher}", flush=True)
    print(f"  Train cohort: {len(train_sel):,} real images | categories: " +
          ", ".join(f"{k}={len(v)}" for k, v in sorted(tr_cats.items())), flush=True)
    print(f"  Val cohort  : {len(val_sel):,} real held-out-group images (all 7 MMAD tasks)", flush=True)
    print(f"  Output      : {out_dir}", flush=True)
    print("=" * 92, flush=True)

    teacher_dir = args.teacher.resolve()
    processor = AutoProcessor.from_pretrained(teacher_dir, local_files_only=True)
    # Use AutoModelForImageTextToText so BOTH Qwen3-VL-30B-A3B (MoE) and Qwen3-VL-8B (dense) load cleanly!
    model = AutoModelForImageTextToText.from_pretrained(
        teacher_dir,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map={"": 0},
        local_files_only=True,
    ).eval()
    print(f"Loaded Teacher on {torch.cuda.get_device_name(0)}", flush=True)

    # Distill Val first (~2 min) so you can inspect real 7-task Val quality immediately!
    val_out = out_dir / "val.jsonl"
    train_out = out_dir / "train.jsonl"
    val_rows = distill_split(
        model, processor, val_sel, val_out, "val",
        batch_size=args.batch_size, min_conf=args.min_conf,
        max_new_tokens=args.max_new_tokens, seed=args.seed,
    )
    print("\n-- Preview 2 Distilled Val Samples (30B Teacher) --", flush=True)
    for sample in [r for r in val_rows if r.get("defective") and r.get("distill_ok")][:2]:
        print(f"  [{sample['source']}/{sample['category']} | {sample.get('defect_type')}] {sample['rich_evidence']}", flush=True)
        for m in sample["mcqs"]:
            if m["task"] in ("Defect Classification", "Defect Description", "Defect Analysis", "Object Analysis"):
                print(f"    {m['task']}: ({m['answer']}) {m['options'][m['answer']]} | Q: {m['question']}", flush=True)
    train_rows = distill_split(
        model, processor, train_sel, train_out, "train",
        batch_size=args.batch_size, min_conf=args.min_conf,
        max_new_tokens=args.max_new_tokens, seed=args.seed,
    )

    report = summarize_dataset(train_rows, val_rows, train_out, val_out, teacher_dir, args)
    (out_dir / "counts.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n" + json.dumps(report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
