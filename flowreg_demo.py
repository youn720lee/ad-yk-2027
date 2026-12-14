"""Generate DeepSeek-VL2-style qualitative demos comparing Qwen3-VL Baseline vs FlowReg.

Runs authentic inference on the GPU server over diverse industrial examples (default >= 4 per
task across AD, DL, DC, DD on held-out val and/or all 7 MMAD tasks: AD, DL, DC, DD, DA, OA, OC).
For each selected example, records:
  - Exact MCQ prediction, option probabilities, and Baseline vs FlowReg outcome
  - Layer-l Flow transport magnitude ||Delta R||_rms
  - Open-ended qualitative visual inspection response from both Baseline and FlowReg
  - Saved image assets (normal reference, query, GT bounding box + 3x3 grid overlay, zoom crop)
  - Portable `demo_cases.json` + standalone DeepSeek-VL2-style `demo_gallery.html`
"""
import argparse
from collections import defaultdict
from datetime import datetime
import html as html_lib
import json
from pathlib import Path
import random
import re
import time

from PIL import Image, ImageDraw
import torch
from tqdm import tqdm

from flowreg_model import FlowRegModule, FlowRegWrapper, build_student_chat


CORE_TASKS = (
    "Anomaly Detection",
    "Defect Localization",
    "Defect Classification",
    "Defect Description",
)
EXTENDED_MMAD_TASKS = (
    "Defect Analysis",
    "Object Analysis",
    "Object Classification",
)
ALL_TASKS = CORE_TASKS + EXTENDED_MMAD_TASKS

TASK_SHORT = {
    "Anomaly Detection": "AD",
    "Defect Localization": "DL",
    "Defect Classification": "DC",
    "Defect Description": "DD",
    "Defect Analysis": "DA",
    "Object Analysis": "OA",
    "Object Classification": "OC",
}

OPEN_PROMPTS = {
    "Anomaly Detection": (
        "Compare the inspection product image against the normal reference image (if provided). "
        "State whether the product is normal or defective, and briefly explain the specific visual evidence in 2-3 sentences."
    ),
    "Defect Localization": (
        "Locate the primary manufacturing defect in the inspection product image. "
        "Specify its 3x3 grid region (e.g., top left, center, bottom right) and describe its exact visual position on the object in 2-3 sentences."
    ),
    "Defect Classification": (
        "Identify the exact type of manufacturing defect visible in the inspection image, "
        "and explain the distinguishing visual cues compared with the normal reference in 2-3 sentences."
    ),
    "Defect Description": (
        "Describe the manufacturing defect in the inspection image in detail, covering its size, shape, "
        "color/tone, brightness contrast against the surrounding surface, and spatial location."
    ),
    "Defect Analysis": (
        "Analyze the visible anomaly in the inspection image: explain its likely physical cause or functional impact on product quality in 2-3 sentences."
    ),
    "Object Analysis": (
        "Describe the industrial object's key structural components, surface material, and layout visible in the inspection image in 2-3 sentences."
    ),
    "Object Classification": (
        "Identify the industrial product or component shown in the inspection image and state its distinguishing visual characteristics in 2 sentences."
    ),
}


def canonical_mmad_source(image_rel):
    src = str(image_rel).split("/", 1)[0]
    return "MVTec-AD" if src == "DS-MVTec" else src


def canonical_mmad_task(task_name):
    if task_name in ("Object Structure", "Object Details"):
        return "Object Analysis"
    return task_name


def parse_mmad_category(image_rel):
    parts = Path(image_rel).parts
    return parts[1] if len(parts) > 1 else "unknown"


def load_val_candidates(val_jsonl, tasks, scan_per_task, seed):
    """Load stratified held-out FlowReg val candidates with GT bbox/mask facts."""
    rng = random.Random(seed)
    by_task = defaultdict(list)
    with Path(val_jsonl).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            for mcq in row.get("mcqs", []):
                task = mcq["task"]
                if task not in tasks:
                    continue
                by_task[task].append({
                    "dataset_split": "heldout_val",
                    "id": f"{row['id']}::{TASK_SHORT.get(task, task)}",
                    "source": row["source"],
                    "category": row["category"],
                    "defective": bool(row["defective"]),
                    "image": row["image"],
                    "ref": row.get("ref"),
                    "task": task,
                    "question": mcq["question"],
                    "options": mcq["options"],
                    "gold": mcq["answer"],
                    "gold_text": mcq["options"][mcq["answer"]],
                    "defect_type": row.get("defect_type"),
                    "location": row.get("location"),
                    "bbox_px": row.get("bbox_px"),
                    "bbox_norm": row.get("bbox_norm"),
                    "zoom_crop": row.get("zoom_crop"),
                    "size_label": row.get("size_label"),
                    "shape": row.get("shape"),
                    "orientation": row.get("orientation"),
                    "contrast": row.get("contrast"),
                    "tone": row.get("tone"),
                    "gt_summary": row.get("summary"),
                })
    return _stratify_candidates(by_task, scan_per_task, rng)


def load_mmad_candidates(mmad_json, mmad_images, tasks, scan_per_task, seed):
    """Load stratified official MMAD candidates across MVTec-AD, MVTec-LOCO, VisA, GoodsAD."""
    rng = random.Random(seed + 101)
    data = json.loads(Path(mmad_json).read_text(encoding="utf-8"))
    images_root = Path(mmad_images).resolve()
    by_task = defaultdict(list)
    for image_rel, row in data.items():
        ref_rel = row["random_templates"][0] if row.get("random_templates") else None
        src = canonical_mmad_source(image_rel)
        cat = parse_mmad_category(image_rel)
        defective = "good" not in image_rel
        img_path = str(images_root / image_rel)
        ref_path = str(images_root / ref_rel) if ref_rel else None
        for idx, q in enumerate(row.get("conversation", [])):
            task = canonical_mmad_task(q["type"])
            if task not in tasks:
                continue
            by_task[task].append({
                "dataset_split": "mmad",
                "id": f"mmad:{image_rel}#{idx}",
                "source": src,
                "category": cat,
                "defective": defective,
                "image": img_path,
                "ref": ref_path,
                "task": task,
                "question": q["Question"],
                "options": q["Options"],
                "gold": q["Answer"],
                "gold_text": q["Options"].get(q["Answer"], ""),
                "defect_type": None,
                "location": None,
                "bbox_px": None,
                "bbox_norm": None,
                "zoom_crop": None,
                "size_label": None,
                "shape": None,
                "orientation": None,
                "contrast": None,
                "tone": None,
                "gt_summary": None,
            })
    return _stratify_candidates(by_task, scan_per_task, rng)


def _stratify_candidates(by_task, limit_per_task, rng):
    """Round-robin sample across (source, category, defective) for wide visual diversity."""
    out = {}
    for task, items in by_task.items():
        buckets = defaultdict(list)
        for item in items:
            key = (item["source"], item["category"], bool(item["defective"]))
            buckets[key].append(item)
        keys = sorted(buckets.keys())
        rng.shuffle(keys)
        for k in keys:
            rng.shuffle(buckets[k])
        picked = []
        idx = 0
        while len(picked) < limit_per_task and any(buckets[k] for k in keys):
            k = keys[idx % len(keys)]
            if buckets[k]:
                picked.append(buckets[k].pop())
            idx += 1
        out[task] = picked
    return out


def option_token_ids(tokenizer, letters=("A", "B", "C", "D", "E")):
    ids = {}
    for letter in letters:
        toks = tokenizer.encode(letter, add_special_tokens=False)
        ids[letter] = int(toks[-1])
    return ids


def score_mcq_candidate(model, processor, letter_ids, cand, is_flowreg=False):
    """Run one forward pass for exact MCQ choice + option probabilities (+ transport norm)."""
    chat = build_student_chat(cand["image"], cand.get("ref"), cand["question"], cand["options"])
    inputs = processor.apply_chat_template(
        chat, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
    ).to(model.device)
    transport_norm = 0.0
    with torch.inference_mode():
        if is_flowreg:
            outputs, ctx, _ = model.forward_with_registers(inputs, use_cache=False)
            transport_norm = float(ctx.get("transport_norm", 0.0))
        else:
            outputs = model(**inputs, use_cache=False)
    last_logits = outputs.logits[0, -1, :].float()
    valid_letters = [k for k in sorted(cand["options"].keys()) if k in letter_ids]
    opt_logits = torch.stack([last_logits[letter_ids[k]] for k in valid_letters])
    probs = torch.softmax(opt_logits, dim=0)
    best_idx = int(torch.argmax(opt_logits).item())
    pred = valid_letters[best_idx]
    prob_map = {k: round(float(probs[i].item()), 4) for i, k in enumerate(valid_letters)}
    return {
        "pred": pred,
        "pred_text": cand["options"].get(pred, ""),
        "correct": pred == cand["gold"],
        "confidence": prob_map[pred],
        "option_probs": prob_map,
        "transport_norm": round(transport_norm, 4),
    }


def generate_open_response(model, processor, cand, max_new_tokens=192):
    """Generate a rich open-ended qualitative inspection explanation (greedy, deterministic)."""
    content = []
    if cand.get("ref") is not None:
        content.extend([
            {"type": "text", "text": "Inspect the product using this normal reference image."},
            {"type": "image", "image": str(cand["ref"])},
        ])
    prompt_body = OPEN_PROMPTS.get(cand["task"], OPEN_PROMPTS["Defect Description"])
    if cand["task"] in EXTENDED_MMAD_TASKS:
        opts = "\n".join(f"{k}. {v}" for k, v in cand["options"].items())
        prompt_text = f"{cand['question']}\n{opts}\n{prompt_body}"
    else:
        prompt_text = prompt_body
    content.extend([
        {"type": "text", "text": "Here is the product image to inspect."},
        {"type": "image", "image": str(cand["image"])},
        {"type": "text", "text": prompt_text},
    ])
    inputs = processor.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
    ).to(model.device)
    with torch.inference_mode():
        ids = model.generate(**inputs, do_sample=False, num_beams=1, max_new_tokens=int(max_new_tokens))
    text = processor.decode(ids[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    return prompt_text, text


def classify_outcome(base_ok, flow_ok):
    if (not base_ok) and flow_ok:
        return "flowreg_fixed"
    if base_ok and flow_ok:
        return "both_correct"
    if base_ok and (not flow_ok):
        return "baseline_only"
    return "both_wrong"


def select_diverse_cases(scored_items, per_task, task_name):
    """Select diverse showcase cases per task with transparent outcome mix."""
    priority = {
        "flowreg_fixed": 0,
        "both_correct": 1,
        "both_wrong": 2,
        "baseline_only": 3,
    }
    ordered = sorted(
        scored_items,
        key=lambda x: (
            priority[x["outcome"]],
            -(x["flowreg"]["confidence"] - x["baseline"]["confidence"]),
            x["id"],
        ),
    )

    selected = []
    used_ids = set()
    used_cats = set()

    def try_pick(pool, require_new_cat=True):
        for item in pool:
            if item["id"] in used_ids:
                continue
            cat_key = (item["source"], item["category"])
            if require_new_cat and cat_key in used_cats:
                continue
            selected.append(item)
            used_ids.add(item["id"])
            used_cats.add(cat_key)
            return True
        return False

    # For AD, guarantee at least 1 normal-pass example and at least 2 defective examples when per_task >= 3.
    if task_name == "Anomaly Detection" and per_task >= 3:
        normals = [x for x in ordered if not x["defective"]]
        defects = [x for x in ordered if x["defective"]]
        try_pick(normals, require_new_cat=True) or try_pick(normals, require_new_cat=False)
        for _ in range(2):
            try_pick(defects, require_new_cat=True) or try_pick(defects, require_new_cat=False)

    # Fill remaining slots prioritizing distinct categories first, then highest priority overall.
    while len(selected) < per_task:
        if not try_pick(ordered, require_new_cat=True):
            if not try_pick(ordered, require_new_cat=False):
                break
    return selected


def save_case_assets(case, assets_dir, case_slug, thumb_max=640):
    """Export compressed reference, query, GT-bbox+3x3-grid overlay, and zoomed defect crop."""
    assets_dir = Path(assets_dir)
    assets_dir.mkdir(parents=True, exist_ok=True)
    saved = {}

    def export_thumb(src_path, dst_name):
        with Image.open(src_path) as im:
            rgb = im.convert("RGB")
            rgb.thumbnail((thumb_max, thumb_max), Image.Resampling.LANCZOS)
            out_path = assets_dir / dst_name
            rgb.save(out_path, quality=92)
        return f"assets/{dst_name}"

    if case.get("ref") and Path(case["ref"]).is_file():
        saved["ref_img"] = export_thumb(case["ref"], f"{case_slug}_ref.jpg")
    if case.get("image") and Path(case["image"]).is_file():
        saved["query_img"] = export_thumb(case["image"], f"{case_slug}_query.jpg")

        bbox = case.get("bbox_px")
        if bbox:
            with Image.open(case["image"]) as im:
                rgb = im.convert("RGB")
                w, h = rgb.size
                # Draw 3x3 dashed-style grid + crisp red GT bbox
                ov = rgb.copy()
                draw = ImageDraw.Draw(ov)
                for frac in (1 / 3, 2 / 3):
                    gx, gy = int(w * frac), int(h * frac)
                    draw.line([(gx, 0), (gx, h)], fill=(255, 255, 255), width=max(2, w // 400))
                    draw.line([(0, gy), (w, gy)], fill=(255, 255, 255), width=max(2, h // 400))
                x1, y1, x2, y2 = [int(v) for v in bbox]
                bw = max(4, min(w, h) // 160)
                draw.rectangle([x1, y1, x2, y2], outline=(235, 52, 52), width=bw)
                ov.thumbnail((thumb_max, thumb_max), Image.Resampling.LANCZOS)
                ov_path = assets_dir / f"{case_slug}_bbox.jpg"
                ov.save(ov_path, quality=92)
                saved["bbox_img"] = f"assets/{case_slug}_bbox.jpg"

                # Zoom crop around bbox
                zc = case.get("zoom_crop") or [
                    max(0, x1 - (x2 - x1)),
                    max(0, y1 - (y2 - y1)),
                    min(w, x2 + (x2 - x1)),
                    min(h, y2 + (y2 - y1)),
                ]
                crop = rgb.crop(tuple(int(v) for v in zc))
                crop.thumbnail((420, 420), Image.Resampling.LANCZOS)
                zp_path = assets_dir / f"{case_slug}_zoom.jpg"
                crop.save(zp_path, quality=92)
                saved["zoom_img"] = f"assets/{case_slug}_zoom.jpg"
    return saved


def render_standalone_html(report, out_html):
    """Write a self-contained DeepSeek-VL2-style qualitative demo gallery HTML."""
    meta = report["meta"]
    sections = []
    for task_name, task_data in report["tasks"].items():
        cards = []
        for idx, c in enumerate(task_data["cases"], start=1):
            badge_cls = {
                "flowreg_fixed": ("#15803D", "#DCFCE7", "FlowReg Fixed (Base Wrong -> FlowReg Correct)"),
                "both_correct": ("#1B73B8", "#E9F3FC", "Both Correct"),
                "baseline_only": ("#B45309", "#FEF3C7", "Baseline Only"),
                "both_wrong": ("#B91C1C", "#FEE2E2", "Hard Case (Both Wrong)"),
            }[c["outcome"]]
            imgs_html = []
            if c["assets"].get("ref_img"):
                imgs_html.append(
                    f'<figure><img src="{html_lib.escape(c["assets"]["ref_img"])}"/><figcaption>Normal Reference</figcaption></figure>'
                )
            q_src = c["assets"].get("bbox_img") or c["assets"].get("query_img", "")
            q_cap = "Inspection Query + GT Box / 3×3" if c["assets"].get("bbox_img") else "Inspection Query"
            if q_src:
                imgs_html.append(
                    f'<figure><img src="{html_lib.escape(q_src)}"/><figcaption>{q_cap}</figcaption></figure>'
                )
            if c["assets"].get("zoom_img"):
                imgs_html.append(
                    f'<figure><img src="{html_lib.escape(c["assets"]["zoom_img"])}"/><figcaption>Defect Zoom Crop</figcaption></figure>'
                )
            opts_html = "".join(
                f'<li class="{"gold" if k == c["gold"] else ""}"><b>{html_lib.escape(k)}.</b> {html_lib.escape(v)}</li>'
                for k, v in c["options"].items()
            )
            base_mark = "✓" if c["baseline"]["correct"] else "✗"
            flow_mark = "✓" if c["flowreg"]["correct"] else "✗"
            cards.append(f"""
            <div class="case-card">
              <div class="case-head">
                <span class="case-id">Case #{idx} · {html_lib.escape(c['source'])} / {html_lib.escape(c['category'])} ({html_lib.escape(c['dataset_split'])})</span>
                <span class="outcome-pill" style="color:{badge_cls[0]};background:{badge_cls[1]};">{badge_cls[2]}</span>
              </div>
              <div class="img-strip">{''.join(imgs_html)}</div>
              <div class="prompt-box">
                <div class="q-text">{html_lib.escape(c['question'])}</div>
                <ul class="opt-list">{opts_html}</ul>
              </div>
              <div class="cmp-grid">
                <div class="ans-col base">
                  <div class="ans-title">Qwen3-VL-8B Baseline · <b>{base_mark} {html_lib.escape(c['baseline']['pred'])}</b> (p={c['baseline']['confidence']:.2f})</div>
                  <p>{html_lib.escape(c['baseline'].get('open_response', ''))}</p>
                </div>
                <div class="ans-col flow">
                  <div class="ans-title">FlowReg (L{meta['layer_idx']}, K={meta['num_registers']}, S={meta['ode_steps']}) · <b>{flow_mark} {html_lib.escape(c['flowreg']['pred'])}</b> (p={c['flowreg']['confidence']:.2f} · ‖ΔR‖={c['flowreg']['transport_norm']:.3f})</div>
                  <p>{html_lib.escape(c['flowreg'].get('open_response', ''))}</p>
                </div>
              </div>
            </div>
            """)
        st = task_data["scan_stats"]
        sections.append(f"""
        <section class="fig-panel">
          <div class="fig-tab">{html_lib.escape(task_name)} ({TASK_SHORT.get(task_name, task_name)})</div>
          <div class="fig-box">
            <div class="scan-bar">
              Scanned {st['scanned']} stratified candidates · Baseline {st['base_acc']:.1f}% vs FlowReg {st['flow_acc']:.1f}%
              (Fixed: +{st['fixed']}, Regressed: -{st['regressed']}) · Showing {len(task_data['cases'])} diverse examples
            </div>
            <div class="case-grid">{''.join(cards)}</div>
          </div>
        </section>
        """)

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>FlowReg Qualitative Demo Gallery ({html_lib.escape(meta['checkpoint_name'])})</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #F8FAFC; color: #1E293B; margin: 0; padding: 28px; }}
  header {{ max-width: 1440px; margin: 0 auto 24px; border-bottom: 2px solid #0F172A; padding-bottom: 14px; }}
  h1 {{ margin: 0 0 6px; font-size: 24px; }}
  .meta {{ font-size: 13px; color: #475569; }}
  .fig-panel {{ max-width: 1440px; margin: 0 auto 28px; }}
  .fig-tab {{ display: inline-block; background: #111827; color: #FFFFFF; font-weight: 700; font-size: 13px; padding: 6px 16px; border-radius: 6px 6px 0 0; }}
  .fig-box {{ background: #FFFFFF; border: 1.5px solid #1E293B; border-radius: 0 8px 8px 8px; padding: 16px; }}
  .scan-bar {{ font-size: 12px; color: #475569; background: #F1F5F9; padding: 8px 12px; border-radius: 6px; margin-bottom: 14px; }}
  .case-grid {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 16px; }}
  .case-card {{ border: 1px solid #CBD5E1; border-radius: 8px; padding: 12px; background: #FFFFFF; display: flex; flex-direction: column; gap: 10px; }}
  .case-head {{ display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap; }}
  .case-id {{ font-weight: 700; font-size: 13px; color: #0F172A; }}
  .outcome-pill {{ font-size: 11px; font-weight: 700; padding: 3px 9px; border-radius: 999px; }}
  .img-strip {{ display: flex; gap: 8px; justify-content: flex-start; }}
  .img-strip figure {{ margin: 0; flex: 1; text-align: center; }}
  .img-strip img {{ width: 100%; max-height: 170px; object-fit: contain; border-radius: 6px; border: 1px solid #E2E8F0; background: #0F172A; }}
  .img-strip figcaption {{ font-size: 11px; color: #64748B; margin-top: 3px; }}
  .prompt-box {{ background: #EFF6FF; border: 1px solid #BFDBFE; border-radius: 6px; padding: 8px 10px; font-size: 12px; }}
  .q-text {{ font-weight: 600; color: #1E3A8A; margin-bottom: 4px; }}
  .opt-list {{ margin: 0; padding-left: 16px; display: grid; grid-template-columns: 1fr 1fr; gap: 2px 12px; }}
  .opt-list li.gold {{ color: #15803D; font-weight: 700; }}
  .cmp-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }}
  .ans-col {{ border-radius: 6px; padding: 8px 10px; font-size: 12px; line-height: 1.48; }}
  .ans-col.base {{ background: #F8FAFC; border: 1px solid #CBD5E1; }}
  .ans-col.flow {{ background: #F5F3FF; border: 1px solid #C4B5FD; }}
  .ans-title {{ font-size: 11.5px; margin-bottom: 5px; color: #334155; }}
  .ans-col.flow .ans-title {{ color: #5B21B6; }}
  .ans-col p {{ margin: 0; white-space: pre-wrap; }}
</style>
</head>
<body>
  <header>
    <h1>FlowReg Qualitative Demo Gallery — DeepSeek-VL2 Style Multi-Task Inspection</h1>
    <div class="meta">
      Checkpoint: <b>{html_lib.escape(meta['checkpoint'])}</b> |
      Layer={meta['layer_idx']}, K={meta['num_registers']}, ODE={meta['ode_steps']} ({html_lib.escape(meta['solver'])}) |
      Generated: {html_lib.escape(meta['generated_at'])}
    </div>
  </header>
  {''.join(sections)}
</body>
</html>
"""
    Path(out_html).write_text(doc, encoding="utf-8")


def run_demo(args):
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    ckpt = args.flowreg.resolve(strict=True)
    out_dir = args.out.resolve() if args.out else (Path("runs/flowreg-v1/demos") / ckpt.parent.name).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    assets_dir = out_dir / "assets"

    tasks = list(ALL_TASKS) if args.tasks == "all" else [t.strip() for t in args.tasks.split(",") if t.strip()]
    cand_by_task = defaultdict(list)

    if args.source in ("val", "both") and args.val_jsonl.is_file():
        val_cands = load_val_candidates(args.val_jsonl, tasks, args.scan_per_task, args.seed)
        for t, items in val_cands.items():
            cand_by_task[t].extend(items)
    if args.source in ("mmad", "both") and args.mmad_json.is_file():
        mmad_cands = load_mmad_candidates(args.mmad_json, args.mmad_images, tasks, args.scan_per_task, args.seed)
        for t, items in mmad_cands.items():
            # For tasks already covered by val (with GT masks/bboxes), blend half val + half MMAD.
            if cand_by_task[t]:
                half = max(args.per_task, args.scan_per_task // 2)
                cand_by_task[t] = cand_by_task[t][:half] + items[:half]
            else:
                cand_by_task[t].extend(items)

    active_tasks = [t for t in tasks if cand_by_task.get(t)]
    if not active_tasks:
        raise SystemExit("No candidate examples found. Check --val-jsonl / --mmad-json paths.")

    print("=" * 90, flush=True)
    print(f"  FlowReg Qualitative Demo Generator | ckpt={ckpt}", flush=True)
    print(f"  Tasks ({len(active_tasks)}): {', '.join(active_tasks)} | per_task={args.per_task} | scan_per_task={args.scan_per_task}", flush=True)
    print(f"  Output: {out_dir}", flush=True)
    print("=" * 90, flush=True)

    processor = AutoProcessor.from_pretrained(args.base, local_files_only=True)
    base_model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.base, dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": 0}, local_files_only=True
    ).eval()
    device = next(base_model.parameters()).device
    module = FlowRegModule.from_pretrained(ckpt, map_location=device).to(device).eval()
    if args.ode_steps is not None:
        module.config["ode_steps"] = int(args.ode_steps)
    wrapper = FlowRegWrapper(base_model, module, tokenizer=processor.tokenizer).eval()
    letter_ids = option_token_ids(processor.tokenizer)

    report = {
        "meta": {
            "mode": "verified_server_inference",
            "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "base_model": str(args.base.resolve()),
            "checkpoint": str(ckpt),
            "checkpoint_name": f"{ckpt.parent.name}/{ckpt.name}",
            "layer_idx": int(module.config["layer_idx"]),
            "num_registers": int(module.config["num_registers"]),
            "ode_steps": int(module.config["ode_steps"]),
            "solver": str(module.config["solver"]),
            "per_task": int(args.per_task),
            "scan_per_task": int(args.scan_per_task),
            "seed": int(args.seed),
        },
        "tasks": {},
    }

    t0 = time.time()
    for task_name in active_tasks:
        cands = cand_by_task[task_name]
        print(f"\n[{task_name}] Scanning {len(cands)} stratified candidates (Baseline vs FlowReg MCQ)...", flush=True)
        scored = []
        for cand in tqdm(cands, desc=f"Scan {TASK_SHORT.get(task_name, task_name)}", leave=False):
            base_res = score_mcq_candidate(base_model, processor, letter_ids, cand, is_flowreg=False)
            flow_res = score_mcq_candidate(wrapper, processor, letter_ids, cand, is_flowreg=True)
            item = dict(cand)
            item["baseline"] = base_res
            item["flowreg"] = flow_res
            item["outcome"] = classify_outcome(base_res["correct"], flow_res["correct"])
            scored.append(item)

        n = max(1, len(scored))
        base_acc = 100.0 * sum(x["baseline"]["correct"] for x in scored) / n
        flow_acc = 100.0 * sum(x["flowreg"]["correct"] for x in scored) / n
        fixed_n = sum(x["outcome"] == "flowreg_fixed" for x in scored)
        regr_n = sum(x["outcome"] == "baseline_only" for x in scored)
        print(
            f"  -> Scanned {len(scored)}: Baseline {base_acc:.1f}% vs FlowReg {flow_acc:.1f}% "
            f"(fixed=+{fixed_n}, regressed=-{regr_n})",
            flush=True,
        )

        selected = select_diverse_cases(scored, args.per_task, task_name)
        print(f"  -> Generating open-ended qualitative explanations for {len(selected)} selected cases...", flush=True)
        for idx, case in enumerate(selected, start=1):
            open_prompt, base_open = generate_open_response(base_model, processor, case, max_new_tokens=args.max_new_tokens)
            _, flow_open = generate_open_response(wrapper, processor, case, max_new_tokens=args.max_new_tokens)
            case["open_prompt"] = open_prompt
            case["baseline"]["open_response"] = base_open
            case["flowreg"]["open_response"] = flow_open
            slug = f"{TASK_SHORT.get(task_name, 'T').lower()}_{idx:02d}_{re.sub(r'[^a-zA-Z0-9]+', '_', case['category'])[:24]}"
            case["assets"] = save_case_assets(case, assets_dir, slug)

        report["tasks"][task_name] = {
            "scan_stats": {
                "scanned": len(scored),
                "base_acc": round(base_acc, 2),
                "flow_acc": round(flow_acc, 2),
                "fixed": fixed_n,
                "regressed": regr_n,
            },
            "cases": selected,
        }

    json_path = out_dir / "demo_cases.json"
    html_path = out_dir / "demo_gallery.html"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    render_standalone_html(report, html_path)
    elapsed = time.time() - t0
    print("\n" + "=" * 90, flush=True)
    print(f"  DONE in {elapsed:.1f}s!", flush=True)
    print(f"  JSON    : {json_path}", flush=True)
    print(f"  Gallery : {html_path}", flush=True)
    print("=" * 90, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flowreg", type=Path, default=Path("runs/flowreg-v1/flow-L4-K24/best"))
    parser.add_argument("--base", type=Path, default=Path("models/Qwen3-VL-8B-Instruct"))
    parser.add_argument("--source", choices=("val", "mmad", "both"), default="both")
    parser.add_argument("--val-jsonl", type=Path, default=Path("runs/flowreg-v1/data/val.jsonl"))
    parser.add_argument("--mmad-json", type=Path, default=Path("data/mmad/official-20261022/mmad.json"))
    parser.add_argument("--mmad-images", type=Path, default=Path("data/mmad/images"))
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--tasks", type=str, default="all", help="'all' or comma-separated task names")
    parser.add_argument("--per-task", type=int, default=4, help="Showcase examples saved per task (>=3 recommended)")
    parser.add_argument("--scan-per-task", type=int, default=24, help="Stratified candidates scanned per task")
    parser.add_argument("--ode-steps", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=192)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    run_demo(args)


if __name__ == "__main__":
    main()
