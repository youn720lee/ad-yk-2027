"""Step-1 Diagnostic Probe for FlowReg v3 (Zero-Training Lever Ceiling & Teacher VQA Check).

Runs three fast, strictly zero-MMAD-leakage diagnostics on one GPU (~5-8 min on B300):
  Part 1 (Held-Out Val Discrepancy Audit):
      Measures zero-shot Cross-Image Patch Discrepancy Map localization & anomaly AUROC
      across L0 (post-ViT merger, before LLM layers), L4, L8, and L0+L4 fusion on
      Real-IAD/MPDD held-out validation images with ground-truth boxes.
  Part 2 (Zero-Shot MMAD Lever Ceiling Probe):
      Compares official saved Baseline / FlowReg v1 / FlowReg v2 against 3 zero-training
      conditions on the exact same stratified MMAD slice (native resolution, 0 GT info):
        C1: Zero-Shot Discrepancy Self-Zoom (strict 1-token direct-letter format)
        C2: Zero-Shot Brief Evidence Reasoning (no zoom, 1-2 sentences + Answer: X)
        C3: Zero-Shot Discrepancy Self-Zoom + Brief Evidence Reasoning
      Also logs exact per-source native image sizes and token counts (diagnosing GoodsAD).
  Part 3 (Self-Privileged 7-Task Open-Vocabulary VQA Distillation Prototype):
      Prompts frozen Qwen3-VL-8B with [Ref, Query+RedGTBox, Upscaled GT Defect Crop] on
      Real-IAD/MPDD/VISION training images to generate natural-language rich_evidence +
      DC/DD/DA/OA/OC MCQs and runs self-consistency confidence verification.

Example:
    python -u scripts/ad-yk-2027/flowreg_v3_probe.py --mmad-per-source 20
"""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import random
import re
import sqlite3
import time

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F
from tqdm import tqdm

from flowreg_eval_fast import (
    _split_after_last_vision_end,
    collate_left_padded,
    compute_scores_table,
    parse_prediction,
    select_stratified_mmad_images,
)
from flowreg_model import (
    _StopAfterLayer,
    _config_vision_ids,
    _decoder_layers,
    load_zoom_crop,
    locate_visual_spans,
)


DEFAULT_BASE = Path("models/Qwen3-VL-8B-Instruct")
DEFAULT_VAL = Path("runs/flowreg-v2/data/val.jsonl")
DEFAULT_TRAIN = Path("runs/flowreg-v2/data/train.jsonl")
DEFAULT_ANN = Path("data/mmad/official-20261022/mmad.json")
DEFAULT_IMAGES = Path("data/mmad/images")
DEFAULT_BASE_DB = Path("runs/mmad-full-qwen3vl8b-1shot-v1/answers.sqlite")
DEFAULT_V1_DB = Path("runs/flowreg-v1/mmad/flow-L4-K24-best-S4/answers.sqlite")
DEFAULT_V2_DB = Path("runs/flowreg-v2/mmad/flow-L4-K24-S4G-best-S4/answers.sqlite")
DEFAULT_OUT = Path("runs/flowreg-v3/probe")

TASK_SHORT = {
    "Anomaly Detection": "AD",
    "Defect Analysis": "DA",
    "Defect Classification": "DC",
    "Defect Description": "DD",
    "Defect Localization": "DL",
    "Object Analysis": "OA",
    "Object Classification": "OC",
}
TASK_ORDER = list(TASK_SHORT.keys())


# ---------------------------------------------------------------------------
# Core Reusable Geometry & Cross-Image Patch Discrepancy Utilities (FlowReg v3)
# ---------------------------------------------------------------------------

def infer_spatial_grid(num_tokens, grid_thw_row, default_merge=2):
    """Recover exact 2D (H_grid, W_grid) spatial token layout from Qwen3-VL image_grid_thw."""
    t_raw, h_raw, w_raw = [int(v) for v in grid_thw_row]
    t_raw = max(1, t_raw)
    if default_merge > 0 and h_raw % default_merge == 0 and w_raw % default_merge == 0:
        hg, wg = h_raw // default_merge, w_raw // default_merge
        if t_raw * hg * wg == int(num_tokens):
            return hg, wg
    ratio = (t_raw * h_raw * w_raw) / float(max(1, num_tokens))
    m = max(1, int(round(math.sqrt(ratio))))
    if h_raw % m == 0 and w_raw % m == 0 and t_raw * (h_raw // m) * (w_raw // m) == int(num_tokens):
        return h_raw // m, w_raw // m
    # Fallback factorization near aspect ratio
    aspect = h_raw / float(max(1, w_raw))
    hg = max(1, int(round(math.sqrt(max(1, num_tokens) * aspect))))
    while hg > 1 and num_tokens % hg != 0:
        hg -= 1
    wg = max(1, num_tokens // hg)
    return hg, wg


def compute_patch_discrepancy_map(
    query_feats,
    ref_feats,
    query_hw,
    ref_hw=None,
    chunk_size=2048,
    smooth_kernel=3,
    top_frac=0.03,
):
    """Compute translation/viewpoint-invariant nearest-neighbor cosine discrepancy map.

    Args:
        query_feats: [N_q, D] visual token features of query image.
        ref_feats: [N_r, D] visual token features of normal reference image.
        query_hw: (H_q, W_q) grid shape with H_q * W_q == N_q.
        ref_hw: optional (H_r, W_r) grid shape with H_r * W_r == N_r.

    Returns:
        dict with:
            score_map_2d: [H_q, W_q] float32 smoothed cosine distance map
            raw_map_2d: [H_q, W_q] float32 raw nearest-neighbor cosine distance
            nn_idx_2d: [H_q, W_q] long nearest-neighbor index in ref_feats
            image_score: float (mean of top_frac highest smoothed patches)
            peak_rc: (peak_row, peak_col)
            peak_xy_norm: (cx, cy) in [0, 1]
    """
    hq, wq = int(query_hw[0]), int(query_hw[1])
    nq = query_feats.shape[0]
    nr = ref_feats.shape[0]
    if nq == 0 or nr == 0 or hq * wq != nq:
        z = torch.zeros((max(1, hq), max(1, wq)), dtype=torch.float32)
        return dict(
            score_map_2d=z,
            raw_map_2d=z,
            nn_idx_2d=torch.zeros_like(z, dtype=torch.long),
            image_score=0.0,
            peak_rc=(0, 0),
            peak_xy_norm=(0.5, 0.5),
        )

    fq = F.normalize(query_feats.float(), dim=-1)
    fr = F.normalize(ref_feats.float(), dim=-1)

    max_sims = torch.empty((nq,), dtype=torch.float32, device=fq.device)
    nn_idx = torch.empty((nq,), dtype=torch.long, device=fq.device)
    for start in range(0, nq, chunk_size):
        end = min(nq, start + chunk_size)
        sim = torch.matmul(fq[start:end], fr.transpose(0, 1))
        vals, idxs = sim.max(dim=-1)
        max_sims[start:end] = vals
        nn_idx[start:end] = idxs

    raw_dist = (1.0 - max_sims).clamp(min=0.0, max=2.0)
    raw_2d = raw_dist.view(hq, wq)
    nn_2d = nn_idx.view(hq, wq)

    if smooth_kernel > 1 and hq >= 3 and wq >= 3:
        pad = smooth_kernel // 2
        sm_2d = F.avg_pool2d(
            raw_2d.unsqueeze(0).unsqueeze(0),
            kernel_size=smooth_kernel,
            stride=1,
            padding=pad,
            count_include_pad=False,
        )[0, 0]
    else:
        sm_2d = raw_2d

    flat_sm = sm_2d.reshape(-1)
    k_top = max(1, min(flat_sm.numel(), int(math.ceil(flat_sm.numel() * top_frac))))
    image_score = float(torch.topk(flat_sm, k=k_top).values.mean().item())

    peak_flat = int(torch.argmax(flat_sm).item())
    pr, pc = divmod(peak_flat, wq)
    cx = (pc + 0.5) / float(wq)
    cy = (pr + 0.5) / float(hq)

    return dict(
        score_map_2d=sm_2d.detach().cpu(),
        raw_map_2d=raw_2d.detach().cpu(),
        nn_idx_2d=nn_2d.detach().cpu(),
        image_score=image_score,
        peak_rc=(pr, pc),
        peak_xy_norm=(cx, cy),
        ref_hw=ref_hw,
    )


def discrepancy_map_to_crop_boxes(
    disc,
    min_box=0.30,
    max_box=0.55,
    rel_thresh=0.65,
    margin=0.08,
):
    """Convert a 2D discrepancy map into normalized [x1, y1, x2, y2] query & matched-ref crop boxes."""
    sm = disc["score_map_2d"]
    nn_2d = disc["nn_idx_2d"]
    hq, wq = sm.shape
    pr, pc = disc["peak_rc"]
    cx_p, cy_p = disc["peak_xy_norm"]

    s_min = float(sm.min().item())
    s_max = float(sm.max().item())
    span = s_max - s_min

    if span > 1e-6:
        thr = s_min + rel_thresh * span
        # Keep only anomalous patches within a local radius of the peak so background artifacts don't expand box
        ys = torch.arange(hq, dtype=torch.float32).unsqueeze(1).expand(hq, wq)
        xs = torch.arange(wq, dtype=torch.float32).unsqueeze(0).expand(hq, wq)
        dist_norm = torch.sqrt(((ys - pr) / max(1.0, hq)) ** 2 + ((xs - pc) / max(1.0, wq)) ** 2)
        hot = (sm >= thr) & (dist_norm <= 0.30)
        coords = hot.nonzero(as_tuple=False)
    else:
        coords = torch.empty((0, 2), dtype=torch.long)

    if coords.numel() > 0:
        r0 = int(coords[:, 0].min().item())
        r1 = int(coords[:, 0].max().item()) + 1
        c0 = int(coords[:, 1].min().item())
        c1 = int(coords[:, 1].max().item()) + 1
        x1 = c0 / float(wq) - margin
        y1 = r0 / float(hq) - margin
        x2 = c1 / float(wq) + margin
        y2 = r1 / float(hq) + margin
    else:
        x1, y1 = cx_p - min_box / 2.0, cy_p - min_box / 2.0
        x2, y2 = cx_p + min_box / 2.0, cy_p + min_box / 2.0

    # Enforce [min_box, max_box] around center while clamping inside [0, 1]
    bw = max(min_box, min(max_box, x2 - x1))
    bh = max(min_box, min(max_box, y2 - y1))
    # Keep crop roughly balanced so zoomed view is easy to read
    bw = max(bw, 0.7 * bh)
    bh = max(bh, 0.7 * bw)
    bw = min(max_box, bw)
    bh = min(max_box, bh)

    bx = 0.5 * (x1 + x2)
    by = 0.5 * (y1 + y2)
    qx1 = max(0.0, min(1.0 - bw, bx - 0.5 * bw))
    qy1 = max(0.0, min(1.0 - bh, by - 0.5 * bh))
    q_box = (qx1, qy1, min(1.0, qx1 + bw), min(1.0, qy1 + bh))

    # Locate matched reference region via nearest-neighbor indices of intact context patches inside/around q_box
    ref_hw = disc.get("ref_hw")
    if ref_hw is not None and ref_hw[0] > 0 and ref_hw[1] > 0:
        hr, wr = int(ref_hw[0]), int(ref_hw[1])
        cr0 = max(0, int(math.floor(q_box[1] * hq)))
        cr1 = min(hq, int(math.ceil(q_box[3] * hq)))
        cc0 = max(0, int(math.floor(q_box[0] * wq)))
        cc1 = min(wq, int(math.ceil(q_box[2] * wq)))
        sub_sm = sm[cr0:cr1, cc0:cc1]
        sub_nn = nn_2d[cr0:cr1, cc0:cc1]
        if sub_sm.numel() > 0:
            # Prefer lower-discrepancy context patches inside the crop so matched ref center is accurate
            med = float(sub_sm.median().item())
            ctx_mask = sub_sm <= med
            ref_ids = sub_nn[ctx_mask] if ctx_mask.any() else sub_nn.reshape(-1)
            ref_rs = (ref_ids // wr).float()
            ref_cs = (ref_ids % wr).float()
            rcx = float((ref_cs.median().item() + 0.5) / float(wr))
            rcy = float((ref_rs.median().item() + 0.5) / float(hr))
            rx1 = max(0.0, min(1.0 - bw, rcx - 0.5 * bw))
            ry1 = max(0.0, min(1.0 - bh, rcy - 0.5 * bh))
            r_box = (rx1, ry1, min(1.0, rx1 + bw), min(1.0, ry1 + bh))
        else:
            r_box = q_box
    else:
        r_box = q_box

    return q_box, r_box


def crop_pil_normalized(img, box_norm, out_max_edge=512, out_min_edge=336):
    """Crop normalized [x1, y1, x2, y2] from native PIL image and resize cleanly for inspection."""
    w, h = img.size
    x1 = max(0, min(w - 1, int(round(box_norm[0] * w))))
    y1 = max(0, min(h - 1, int(round(box_norm[1] * h))))
    x2 = max(x1 + 1, min(w, int(round(box_norm[2] * w))))
    y2 = max(y1 + 1, min(h, int(round(box_norm[3] * h))))
    crop = img.crop((x1, y1, x2, y2))
    longest = max(crop.size)
    if longest < out_min_edge:
        scale = out_min_edge / float(max(1, longest))
    elif longest > out_max_edge:
        scale = out_max_edge / float(longest)
    else:
        scale = 1.0
    if abs(scale - 1.0) > 1e-3:
        crop = crop.resize(
            (max(1, round(crop.width * scale)), max(1, round(crop.height * scale))),
            Image.Resampling.BICUBIC,
        )
    return crop


def resize_for_scan(img, max_edge=1024):
    """Downscale ultra-high-res images ONLY for fast discrepancy-coordinate scanning."""
    longest = max(img.size)
    if longest <= max_edge:
        return img
    scale = max_edge / float(longest)
    return img.resize(
        (max(1, round(img.width * scale)), max(1, round(img.height * scale))),
        Image.Resampling.BICUBIC,
    )


def compute_auroc(scores, labels):
    """Exact rank-based ROC-AUC without external sklearn dependency."""
    pairs = sorted(zip(scores, labels), key=lambda x: x[0])
    n_pos = sum(1 for _, y in pairs if y)
    n_neg = len(pairs) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    # Average ranks for ties
    rank_sum = 0.0
    i = 0
    while i < len(pairs):
        j = i
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        for k in range(i, j):
            if pairs[k][1]:
                rank_sum += avg_rank
        i = j
    auc = (rank_sum - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)
    return 100.0 * auc


def grid_cell_from_xy(cx, cy):
    """Map normalized (cx, cy) in [0, 1] to FlowReg/MMAD 3x3 grid cell name."""
    row = "top" if cy < 1.0 / 3.0 else ("middle" if cy < 2.0 / 3.0 else "bottom")
    col = "left" if cx < 1.0 / 3.0 else ("center" if cx < 2.0 / 3.0 else "right")
    if row == "middle" and col == "center":
        return "center"
    return f"{row} {col}"


def box_containment(pred_box, gt_box_norm):
    """Fraction of GT defect area contained inside predicted self-zoom crop box."""
    ix1 = max(pred_box[0], gt_box_norm[0])
    iy1 = max(pred_box[1], gt_box_norm[1])
    ix2 = min(pred_box[2], gt_box_norm[2])
    iy2 = min(pred_box[3], gt_box_norm[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    gt_area = max(1e-9, (gt_box_norm[2] - gt_box_norm[0]) * (gt_box_norm[3] - gt_box_norm[1]))
    return inter / gt_area


def parse_cot_prediction(raw_text, options):
    """Parse 'Answer: X' from brief CoT output, falling back to official regex if bare letter."""
    text = (raw_text or "").strip()
    valid = set(options.keys())
    # 1. Explicit Answer: X (take last match in case rationale mentions options earlier)
    matches = re.findall(r"(?i)answer\s*[:\-]\s*\(?([A-E])\)?(?:\b|$|[.)])", text)
    if matches:
        cand = matches[-1].upper()
        if cand in valid:
            return cand, text
    # 2. Official leading regex
    pred, clean = parse_prediction(text, options)
    if pred:
        return pred, clean
    # 3. Last standalone option letter at end of final line
    last_line = text.splitlines()[-1].strip() if text else ""
    m_end = re.search(r"\b([A-E])\.?$", last_line)
    if m_end and m_end.group(1) in valid:
        return m_end.group(1), text
    return "", text


def extract_json_object(raw_text):
    """Robustly extract first JSON object from model output (handles ```json fences)."""
    text = (raw_text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        return None
    snippet = text[start : end + 1]
    try:
        obj = json.loads(snippet)
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def validate_distilled_mcq(mcq):
    """Check strict structural validity of a distilled 4-way A-D MCQ."""
    if not isinstance(mcq, dict):
        return False, "not_dict"
    q = str(mcq.get("question", "")).strip()
    opts = mcq.get("options")
    ans = str(mcq.get("answer", "")).strip().upper()
    if len(q) < 10:
        return False, "short_question"
    if not isinstance(opts, dict) or set(opts.keys()) != {"A", "B", "C", "D"}:
        return False, "bad_option_keys"
    vals = [str(opts[k]).strip() for k in ("A", "B", "C", "D")]
    if any(len(v) < 2 for v in vals):
        return False, "empty_option"
    if len({v.lower() for v in vals}) < 4:
        return False, "duplicate_options"
    if ans not in {"A", "B", "C", "D"}:
        return False, "bad_answer"
    return True, "ok"


# ---------------------------------------------------------------------------
# Multi-Depth Discrepancy Feature Extractor (Single Pass up to Layer 8)
# ---------------------------------------------------------------------------

@torch.inference_mode()
def extract_multidepth_discrepancy(
    model,
    processor,
    ref_pil,
    query_pil,
    depths=(0, 4, 8),
    scan_max_edge=1024,
):
    """Extract ref/query visual features at L0 (pre-LLM ViT), L4, L8 in ONE truncated forward pass."""
    ref_s = resize_for_scan(ref_pil, max_edge=scan_max_edge)
    qry_s = resize_for_scan(query_pil, max_edge=scan_max_edge)

    content = [
        {"type": "text", "text": "Reference normal image:"},
        {"type": "image"},
        {"type": "text", "text": "Inspection image:"},
        {"type": "image"},
    ]
    prompt = processor.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=False,
        add_generation_prompt=False,
    )
    raw_inputs = processor(text=[prompt], images=[ref_s, qry_s], return_tensors="pt")
    inputs = {k: (v.to(model.device) if torch.is_tensor(v) else v) for k, v in raw_inputs.items()}
    ids_1d = inputs["input_ids"][0]
    vs, ve, im = _config_vision_ids(model, processor.tokenizer)
    _, roles = locate_visual_spans(ids_1d, vs, ve, im)
    roles_t = torch.tensor(roles, dtype=torch.long, device=model.device)
    ref_mask = roles_t == 1
    qry_mask = roles_t == 2

    grid_thw = inputs["image_grid_thw"]
    merge = getattr(getattr(model.config, "vision_config", None), "spatial_merge_size", 2)
    ref_hw = infer_spatial_grid(int(ref_mask.sum().item()), grid_thw[0].tolist(), default_merge=merge)
    qry_hw = infer_spatial_grid(int(qry_mask.sum().item()), grid_thw[1].tolist(), default_merge=merge)

    layers = _decoder_layers(model)
    max_layer = max(d for d in depths if d > 0) if any(d > 0 for d in depths) else 0
    captured = {}
    handles = []

    if 0 in depths:
        def pre_hook(_m, args, kwargs):
            h = args[0] if args else kwargs.get("hidden_states")
            if h is not None and h.shape[1] > 1:
                captured[0] = h[0].detach()
                if max_layer == 0:
                    raise _StopAfterLayer()
        handles.append(layers[0].register_forward_pre_hook(pre_hook, with_kwargs=True))

    for d in sorted(set(d for d in depths if d > 0)):
        def make_hook(layer_i):
            def hook(_m, _args, output):
                h = output[0] if isinstance(output, tuple) else output
                if h.shape[1] > 1:
                    captured[layer_i] = h[0].detach()
                    if layer_i == max_layer:
                        raise _StopAfterLayer()
                return output
            return hook
        handles.append(layers[d].register_forward_hook(make_hook(d)))

    try:
        try:
            model(**inputs, use_cache=False)
        except _StopAfterLayer:
            pass
    finally:
        for h in handles:
            h.remove()

    maps = {}
    for d in depths:
        if d not in captured:
            continue
        h_d = captured[d]
        maps[f"L{d}"] = compute_patch_discrepancy_map(
            h_d[qry_mask], h_d[ref_mask], query_hw=qry_hw, ref_hw=ref_hw
        )

    # Also build normalized L0 + L4 fusion map when both exist
    if "L0" in maps and "L4" in maps:
        m0 = maps["L0"]["score_map_2d"]
        m4 = maps["L4"]["score_map_2d"]
        n0 = (m0 - m0.mean()) / m0.std().clamp_min(1e-5)
        n4 = (m4 - m4.mean()) / m4.std().clamp_min(1e-5)
        fused = 0.5 * (n0 + n4)
        flat = fused.reshape(-1)
        k_top = max(1, min(flat.numel(), int(math.ceil(flat.numel() * 0.03))))
        peak_flat = int(torch.argmax(flat).item())
        pr, pc = divmod(peak_flat, fused.shape[1])
        maps["L0+L4"] = dict(
            score_map_2d=fused,
            raw_map_2d=fused,
            nn_idx_2d=maps["L0"]["nn_idx_2d"],
            image_score=0.5 * (maps["L0"]["image_score"] + maps["L4"]["image_score"]),
            peak_rc=(pr, pc),
            peak_xy_norm=((pc + 0.5) / float(fused.shape[1]), (pr + 0.5) / float(fused.shape[0])),
            ref_hw=ref_hw,
        )
    return maps, (qry_hw, ref_hw)


# ---------------------------------------------------------------------------
# Part 1: Held-Out Val Discrepancy Localization & AD AUROC Audit
# ---------------------------------------------------------------------------

def run_part1_val_discrepancy(model, processor, val_path, max_images=160, scan_max_edge=1024):
    print("\n" + "=" * 94, flush=True)
    print("  PART 1: Zero-Shot Cross-Image Patch Discrepancy Audit (Real-IAD + MPDD Held-Out Val)", flush=True)
    print("=" * 94, flush=True)

    rows = [json.loads(line) for line in Path(val_path).read_text(encoding="utf-8").splitlines() if line.strip()]
    # Only images with a normal reference support cross-image patch discrepancy
    paired = [r for r in rows if r.get("ref") and Path(r["ref"]).is_file() and Path(r["image"]).is_file()]
    buckets = defaultdict(list)
    for r in paired:
        regime = r.get("anomaly_regime", "physical") if r["defective"] else "normal"
        buckets[(r["source"], regime)].append(r)

    rng = random.Random(17)
    selected = []
    per_bucket = max(1, max_images // max(1, len(buckets)))
    for key in sorted(buckets.keys()):
        pool = list(buckets[key])
        rng.shuffle(pool)
        selected.extend(pool[:per_bucket])
    selected = selected[:max_images]

    t0 = time.monotonic()
    stats = defaultdict(lambda: dict(
        scores_real=[], labels_real=[],
        scores_log=[], labels_log=[],
        point_hits=[], crop_hits=[], grid_hits=[],
        point_hits_log=[], crop_hits_log=[],
    ))

    for rec in tqdm(selected, desc="Part1[Val-Disc]", unit="img", dynamic_ncols=True):
        with Image.open(rec["image"]) as qi:
            q_pil = qi.convert("RGB")
        with Image.open(rec["ref"]) as ri:
            r_pil = ri.convert("RGB")
        w, h = q_pil.size
        maps, _ = extract_multidepth_discrepancy(
            model, processor, r_pil, q_pil, depths=(0, 4, 8), scan_max_edge=scan_max_edge
        )
        is_def = bool(rec["defective"])
        is_log = is_def and rec.get("anomaly_regime") == "logical"
        gt_box = None
        raw_bbox = rec.get("bbox_px") or rec.get("bbox")
        if is_def and raw_bbox:
            bx1, by1, bx2, by2 = raw_bbox
            gt_box = (bx1 / float(w), by1 / float(h), bx2 / float(w), by2 / float(h))
        gt_cell = (rec.get("location") or "").replace("-", " ").strip() if is_def else None

        for key, disc in maps.items():
            st = stats[key]
            sc = disc["image_score"]
            if not is_def:
                st["scores_real"].append(sc)
                st["labels_real"].append(0)
                st["scores_log"].append(sc)
                st["labels_log"].append(0)
            elif is_log:
                st["scores_log"].append(sc)
                st["labels_log"].append(1)
            else:
                st["scores_real"].append(sc)
                st["labels_real"].append(1)

            if is_def and gt_box is not None:
                cx, cy = disc["peak_xy_norm"]
                q_box, _ = discrepancy_map_to_crop_boxes(disc)
                # Pointing hit with 1-patch (~0.04) tolerance around GT box
                pad = 0.04
                p_hit = int(
                    (gt_box[0] - pad) <= cx <= (gt_box[2] + pad)
                    and (gt_box[1] - pad) <= cy <= (gt_box[3] + pad)
                )
                c_hit = int(box_containment(q_box, gt_box) >= 0.50)
                if is_log:
                    st["point_hits_log"].append(p_hit)
                    st["crop_hits_log"].append(c_hit)
                else:
                    st["point_hits"].append(p_hit)
                    st["crop_hits"].append(c_hit)
                    if gt_cell:
                        st["grid_hits"].append(int(grid_cell_from_xy(cx, cy) == gt_cell))

    elapsed = time.monotonic() - t0
    print(f"Evaluated {len(selected)} held-out paired Val images in {elapsed:.1f}s ({len(selected)/max(1e-3, elapsed):.2f} img/s)", flush=True)
    print(f"{'Depth':<8} | {'AUROC(Real)':>11} | {'AUROC(Log)':>10} | {'PointHit':>9} | {'CropRec@50':>10} | {'Grid3x3':>8} | {'LogCrop@50':>10}", flush=True)
    print("-" * 82, flush=True)

    summary = {}
    best_key, best_score = "L0", -1.0
    for key in ("L0", "L4", "L8", "L0+L4"):
        if key not in stats:
            continue
        st = stats[key]
        auc_r = compute_auroc(st["scores_real"], st["labels_real"])
        auc_l = compute_auroc(st["scores_log"], st["labels_log"])
        ph = 100.0 * sum(st["point_hits"]) / max(1, len(st["point_hits"]))
        ch = 100.0 * sum(st["crop_hits"]) / max(1, len(st["crop_hits"]))
        gh = 100.0 * sum(st["grid_hits"]) / max(1, len(st["grid_hits"]))
        lch = 100.0 * sum(st["crop_hits_log"]) / max(1, len(st["crop_hits_log"]))
        print(f"{key:<8} | {auc_r:10.2f}% | {auc_l:9.2f}% | {ph:8.2f}% | {ch:9.2f}% | {gh:7.2f}% | {lch:9.2f}%", flush=True)
        summary[key] = dict(
            auroc_real=auc_r, auroc_logical=auc_l,
            pointing_hit=ph, crop_recall_50=ch, grid_3x3_acc=gh, logical_crop_recall_50=lch,
        )
        # Rank depth primarily by CropRec@50 + PointHit + AUROC(Real)
        rank_val = 0.5 * ch + 0.3 * ph + 0.2 * (0.0 if math.isnan(auc_r) else auc_r)
        if rank_val > best_score:
            best_score = rank_val
            best_key = key

    print(f"--> Best zero-shot discrepancy depth selected for Part 2: {best_key}", flush=True)
    return summary, best_key


# ---------------------------------------------------------------------------
# Part 2: Zero-Shot MMAD Lever Ceiling Probe (C1: Zoom, C2: CoT, C3: Zoom+CoT)
# ---------------------------------------------------------------------------

def load_saved_db_subset(db_path, target_images):
    """Load exact official predictions for target_images from an existing MMAD SQLite DB."""
    p = Path(db_path)
    if not p.is_file():
        return None
    con = sqlite3.connect(f"file:{p.resolve()}?mode=ro", uri=True)
    try:
        df = pd.read_sql_query("SELECT image, idx, task, gold, pred FROM answers", con)
    finally:
        con.close()
    keep = set(target_images)
    df = df[df["image"].isin(keep)].copy()
    return df if len(df) > 0 else None


def build_probe_content(ref_pil, query_pil, q, mode="direct", ref_crop=None, query_crop=None):
    """Build chat content for C1 (zoom+direct), C2 (base+cot), C3 (zoom+cot)."""
    opts = "\n".join(f"{k}. {v}" for k, v in q["Options"].items())
    if mode == "direct":
        tail = "Reply with the option letter only."
    else:
        tail = (
            "First compare the inspection image against the normal reference in 1-2 short, "
            "factual sentences focused on the question, then finish on the last line with "
            "'Answer: <letter>' where <letter> is one of the option letters."
        )

    images = [ref_pil, query_pil]
    content = [
        {"type": "text", "text": "Inspect the product using this normal reference image."},
        {"type": "image"},
        {"type": "text", "text": "Here is the product image to inspect."},
        {"type": "image"},
    ]
    if query_crop is not None:
        if ref_crop is not None:
            content.append({
                "type": "text",
                "text": (
                    "For fine-grained defect inspection, here is a zoomed-in close-up of the region "
                    "with the largest visual difference from the reference (left: matching normal reference "
                    "close-up, right: inspection image close-up; ignore these close-ups if the question "
                    "asks about the whole intact object or if no real defect is present)."
                ),
            })
            content.append({"type": "image"})
            content.append({"type": "image"})
            images.extend([ref_crop, query_crop])
        else:
            content.append({
                "type": "text",
                "text": "Close-up of the region with the largest difference from the normal reference:",
            })
            content.append({"type": "image"})
            images.append(query_crop)

    content.append({"type": "text", "text": f"{q['Question']}\n{opts}\n{tail}"})
    return content, images


@torch.inference_mode()
def eval_mmad_condition(
    model,
    processor,
    data,
    images_root,
    target_images,
    cond_name,
    use_zoom,
    use_cot,
    crop_cache,
    max_new_tokens_direct=12,
    max_new_tokens_cot=96,
):
    """Evaluate one zero-shot condition across all questions of target_images (native resolution)."""
    t0 = time.monotonic()
    rows = []
    mode = "cot" if use_cot else "direct"
    max_new = max_new_tokens_cot if use_cot else max_new_tokens_direct
    pad_id = processor.tokenizer.pad_token_id
    if pad_id is None:
        pad_id = processor.tokenizer.eos_token_id

    src_timings = defaultdict(list)
    src_tokens = defaultdict(list)

    total_qas = sum(len(data[im]["conversation"]) for im in target_images)
    with tqdm(total=total_qas, desc=f"Part2[{cond_name}]", unit="QA", dynamic_ncols=True) as bar:
        for img_rel in target_images:
            row = data[img_rel]
            ref_rel = row["random_templates"][0]
            src = img_rel.split("/", 1)[0]
            src = "MVTec-AD" if src == "DS-MVTec" else src

            t_img = time.monotonic()
            with Image.open(images_root / ref_rel) as r_im:
                ref_pil = r_im.convert("RGB")
            with Image.open(images_root / img_rel) as q_im:
                query_pil = q_im.convert("RGB")

            ref_crop, query_crop = (None, None)
            if use_zoom:
                q_box, r_box = crop_cache[img_rel]
                query_crop = crop_pil_normalized(query_pil, q_box, out_max_edge=448, out_min_edge=336)
                ref_crop = crop_pil_normalized(ref_pil, r_box, out_max_edge=448, out_min_edge=336)

            conv = row["conversation"]
            # Encode images ONCE per image (bit-exact prefix reuse across all questions of this image)
            prompts = []
            imgs = None
            for q in conv:
                content, imgs_q = build_probe_content(
                    ref_pil, query_pil, q, mode=mode, ref_crop=ref_crop, query_crop=query_crop
                )
                imgs = imgs_q
                prompts.append(processor.apply_chat_template(
                    [{"role": "user", "content": content}],
                    tokenize=False,
                    add_generation_prompt=True,
                ))

            enc0 = processor(text=[prompts[0]], images=imgs, return_tensors="pt")
            seq_len0 = int(enc0["input_ids"].shape[1])
            src_tokens[src].append(seq_len0)

            ve_id = processor.tokenizer.convert_tokens_to_ids("<|vision_end|>")
            prefix0_str, _ = _split_after_last_vision_end(prompts[0])
            ids0 = enc0["input_ids"][0]
            ve_pos = (ids0 == ve_id).nonzero(as_tuple=False)
            can_reuse = prefix0_str is not None and ve_pos.numel() >= 2

            img_items = [{
                "idx": 0, "q": conv[0], "inputs": {k: v for k, v in enc0.items()},
            }]
            if len(conv) > 1:
                if can_reuse:
                    cut_tok = int(ve_pos[-1].item()) + 1
                    prefix_ids = ids0[:cut_tok]
                    extra_keys = [k for k in ("mm_token_type_ids", "token_type_ids") if k in enc0]
                    prefix_extras = {k: enc0[k][0, :cut_tok] for k in extra_keys}
                    for idx in range(1, len(conv)):
                        p_str, suf_str = _split_after_last_vision_end(prompts[idx])
                        if p_str != prefix0_str or suf_str is None:
                            enc_i = processor(text=[prompts[idx]], images=imgs, return_tensors="pt")
                            inp_i = {k: v for k, v in enc_i.items()}
                        else:
                            suf_t = torch.tensor(
                                processor.tokenizer.encode(suf_str, add_special_tokens=False),
                                dtype=prefix_ids.dtype,
                            )
                            full_ids = torch.cat([prefix_ids, suf_t], dim=0).unsqueeze(0)
                            inp_i = {
                                "input_ids": full_ids,
                                "attention_mask": torch.ones_like(full_ids),
                                "pixel_values": enc0["pixel_values"],
                                "image_grid_thw": enc0["image_grid_thw"],
                            }
                            for k in extra_keys:
                                pe = prefix_extras[k]
                                inp_i[k] = torch.cat([pe, pe.new_zeros(suf_t.shape)], dim=0).unsqueeze(0)
                        img_items.append({"idx": idx, "q": conv[idx], "inputs": inp_i})
                else:
                    for idx in range(1, len(conv)):
                        enc_i = processor(text=[prompts[idx]], images=imgs, return_tensors="pt")
                        img_items.append({"idx": idx, "q": conv[idx], "inputs": {k: v for k, v in enc_i.items()}})

            # Batch all QAs of this image when total tokens fit comfortably; else run 1-by-1 safely
            max_l = max(it["inputs"]["input_ids"].shape[1] for it in img_items)
            sub_batches = [img_items] if (len(img_items) * max_l <= 49152) else [[it] for it in img_items]
            for sub in sub_batches:
                batch_cpu = collate_left_padded(sub, pad_id)
                batch_gpu = {k: v.to(model.device, non_blocking=True) for k, v in batch_cpu.items()}
                prompt_len = batch_gpu["input_ids"].shape[1]
                ids = model.generate(
                    **batch_gpu,
                    do_sample=False,
                    num_beams=1,
                    max_new_tokens=max_new,
                    pad_token_id=pad_id,
                )
                decoded = processor.batch_decode(ids[:, prompt_len:], skip_special_tokens=True)
                for it, raw_txt in zip(sub, decoded):
                    q = it["q"]
                    if use_cot:
                        pred, clean = parse_cot_prediction(raw_txt, q["Options"])
                    else:
                        pred, clean = parse_prediction(raw_txt, q["Options"])
                    rows.append((img_rel, it["idx"], q["type"], q["Answer"], pred, clean))
                    bar.update(1)
            src_timings[src].append((time.monotonic() - t_img) / max(1, len(conv)))

    elapsed = time.monotonic() - t0
    df = pd.DataFrame(rows, columns=["image", "idx", "task", "gold", "pred", "raw"])
    meta = dict(
        elapsed_s=elapsed,
        qa_per_s=len(df) / max(1e-3, elapsed),
        per_source_sec_per_qa={k: float(np.mean(v)) for k, v in src_timings.items()},
        per_source_avg_tokens={k: float(np.mean(v)) for k, v in src_tokens.items()},
    )
    return df, meta


def summarize_mmad_df(df):
    table, df2 = compute_scores_table(df)
    out = {TASK_SHORT[t]: float(table.at["Average", t]) for t in TASK_ORDER if t in table.columns}
    out["Avg"] = float(table.at["Average", "Average"])
    out["Micro"] = float(100.0 * df2["correct"].mean())
    out["Invalid"] = int(df2["pred"].eq("").sum())
    out["Sources"] = {
        s: float(table.at[s, "Average"])
        for s in ("GoodsAD", "MVTec-AD", "MVTec-LOCO", "VisA")
        if s in table.index
    }
    return out


def run_part2_mmad_probe(
    model,
    processor,
    ann_path,
    images_root,
    best_depth,
    per_source=20,
    base_db=DEFAULT_BASE_DB,
    v1_db=DEFAULT_V1_DB,
    v2_db=DEFAULT_V2_DB,
    scan_max_edge=1024,
):
    print("\n" + "=" * 94, flush=True)
    print(f"  PART 2: Zero-Shot MMAD Lever Ceiling Probe ({per_source}/source = {4*per_source} images, depth={best_depth})", flush=True)
    print("=" * 94, flush=True)

    data = json.loads(Path(ann_path).read_text(encoding="utf-8"))
    target_images = select_stratified_mmad_images(data, per_source)

    # 1. Inspect native image dimensions per source & precompute zero-shot discrepancy self-zoom boxes
    size_stats = defaultdict(list)
    crop_cache = {}
    t_scan = time.monotonic()
    depths_needed = (0, 4) if best_depth == "L0+L4" else (int(best_depth[1:]),)
    for img_rel in tqdm(target_images, desc=f"Part2[Scan-{best_depth}]", unit="img", dynamic_ncols=True):
        ref_rel = data[img_rel]["random_templates"][0]
        src = img_rel.split("/", 1)[0]
        src = "MVTec-AD" if src == "DS-MVTec" else src
        with Image.open(images_root / ref_rel) as r_im:
            ref_pil = r_im.convert("RGB")
        with Image.open(images_root / img_rel) as q_im:
            query_pil = q_im.convert("RGB")
        size_stats[src].append((query_pil.size[0], query_pil.size[1], ref_pil.size[0], ref_pil.size[1]))
        maps, _ = extract_multidepth_discrepancy(
            model, processor, ref_pil, query_pil, depths=depths_needed, scan_max_edge=scan_max_edge
        )
        disc = maps[best_depth]
        crop_cache[img_rel] = discrepancy_map_to_crop_boxes(disc)

    scan_s = time.monotonic() - t_scan
    print(f"Discrepancy scan finished in {scan_s:.1f}s ({len(target_images)/max(1e-3, scan_s):.2f} img/s)", flush=True)
    print("Native image resolution audit per source (query WxH):", flush=True)
    for src in ("GoodsAD", "MVTec-AD", "MVTec-LOCO", "VisA"):
        arr = size_stats[src]
        if arr:
            ws = [a[0] for a in arr]
            hs = [a[1] for a in arr]
            print(f"  {src:<12}: median={int(np.median(ws))}x{int(np.median(hs))}, max={max(ws)}x{max(hs)} (n={len(arr)})", flush=True)

    results = {}
    # Load official saved reference runs on the exact same stratified images (0 GPU cost!)
    for label, db_p in (
        ("Baseline (saved)", base_db),
        ("FlowReg v1 (saved)", v1_db),
        ("FlowReg v2 (saved)", v2_db),
    ):
        df_s = load_saved_db_subset(db_p, target_images)
        if df_s is not None:
            results[label] = summarize_mmad_df(df_s)

    # Run the 3 zero-shot experimental lever conditions
    conds = [
        ("C1: Zoom (direct)", True, False),
        ("C2: Brief-CoT", False, True),
        ("C3: Zoom + Brief-CoT", True, True),
    ]
    timing_meta = {}
    sample_cots = []
    for cname, use_zoom, use_cot in conds:
        df_c, meta_c = eval_mmad_condition(
            model, processor, data, images_root, target_images, cname, use_zoom, use_cot, crop_cache
        )
        results[cname] = summarize_mmad_df(df_c)
        timing_meta[cname] = meta_c
        if cname == "C3: Zoom + Brief-CoT":
            dc_rows = df_c[df_c["task"].isin(["Defect Classification", "Defect Description", "Defect Analysis"])]
            for _, rr in dc_rows.head(4).iterrows():
                sample_cots.append(dict(
                    image=rr["image"], task=rr["task"], gold=rr["gold"], pred=rr["pred"], raw=rr["raw"]
                ))

    # Print clean comparison table
    print("\n" + "-" * 102, flush=True)
    print(f"{'Condition':<24} | {'AD':>5} | {'DA':>5} | {'DC':>5} | {'DD':>5} | {'DL':>5} | {'OA':>5} | {'OC':>5} | {'Avg':>6} | {'Inv':>3}", flush=True)
    print("-" * 102, flush=True)
    base_avg = results.get("Baseline (saved)", {}).get("Avg", None)
    for name, sc in results.items():
        d_str = f" ({sc['Avg'] - base_avg:+5.2f})" if base_avg is not None and name != "Baseline (saved)" else ""
        print(
            f"{name:<24} | {sc.get('AD', 0):5.1f} | {sc.get('DA', 0):5.1f} | {sc.get('DC', 0):5.1f} | "
            f"{sc.get('DD', 0):5.1f} | {sc.get('DL', 0):5.1f} | {sc.get('OA', 0):5.1f} | {sc.get('OC', 0):5.1f} | "
            f"{sc['Avg']:6.2f} | {sc['Invalid']:3d}{d_str}",
            flush=True,
        )
    print("-" * 102, flush=True)
    print("Per-Source Average:", flush=True)
    for name, sc in results.items():
        ss = sc.get("Sources", {})
        print(
            f"  {name:<24} | GoodsAD={ss.get('GoodsAD', 0):5.1f} | MVTec-AD={ss.get('MVTec-AD', 0):5.1f} | "
            f"LOCO={ss.get('MVTec-LOCO', 0):5.1f} | VisA={ss.get('VisA', 0):5.1f}",
            flush=True,
        )
    if "C1: Zoom (direct)" in timing_meta:
        m = timing_meta["C1: Zoom (direct)"]
        print("\nPer-Source Token & Speed Audit (C1: Zoom direct):", flush=True)
        for src in ("GoodsAD", "MVTec-AD", "MVTec-LOCO", "VisA"):
            if src in m["per_source_avg_tokens"]:
                print(
                    f"  {src:<12}: avg_prompt_tokens={m['per_source_avg_tokens'][src]:7.0f} | "
                    f"sec/QA={m['per_source_sec_per_qa'][src]:.2f}s",
                    flush=True,
                )
    return dict(results=results, timing=timing_meta, sample_cots=sample_cots)


# ---------------------------------------------------------------------------
# Part 3: Self-Privileged 7-Task Open-Vocabulary VQA Distillation Prototype
# ---------------------------------------------------------------------------

def draw_thin_gt_box(img, bbox):
    """Draw a thin bright red bounding box on a copy of the full query image for Teacher grounding."""
    vis = img.copy().convert("RGB")
    draw = ImageDraw.Draw(vis)
    x1, y1, x2, y2 = [int(round(v)) for v in bbox]
    width = max(2, min(vis.size) // 250)
    draw.rectangle([x1, y1, x2, y2], outline=(255, 32, 32), width=width)
    return vis


def build_teacher_vqa_prompt(rec):
    """Build strict JSON distillation prompt for our frozen Privileged Self-Teacher."""
    prod = rec.get("category") or "industrial product"
    if rec.get("defective"):
        hint_type = rec.get("defect_type") or "surface anomaly"
        hint_loc = rec.get("location") or "surface"
        regime = rec.get("anomaly_regime", "physical")
        return (
            f"You are an expert industrial quality-control annotator creating rich training VQA data.\n"
            f"Product category: {prod}. Ground-truth defect hint: {hint_type} ({regime} defect) located near {hint_loc}.\n"
            f"Inspect the normal reference (if provided), the full inspection image with the red ground-truth box, "
            f"and the high-resolution zoomed close-up of the defect.\n"
            f"Return ONLY ONE valid JSON object (no markdown fences) with these exact keys:\n"
            f'  "rich_evidence": 1-2 concise factual English sentences describing the exact visual appearance, '
            f'texture, shape, color/contrast, location, and functional implication of the defect.\n'
            f'  "dc_mcq": {{"question": "There is a defect in the object. What is the type of the defect?", '
            f'"options": {{"A": ..., "B": ..., "C": ..., "D": ...}}, "answer": "A|B|C|D"}} '
            f'(Use natural, fine-grained, mutually exclusive defect types appropriate for this product; DO NOT repeat the exact same distractor pattern.)\n'
            f'  "dd_mcq": {{"question": "There is a defect in the object. What is the appearance of the defect?", '
            f'"options": {{"A": ..., "B": ..., "C": ..., "D": ...}}, "answer": "A|B|C|D"}} '
            f'(Use vivid natural-language visual descriptions of shape, texture, edges, and color.)\n'
            f'  "da_mcq": {{"question": "What is the likely impact of this defect on the product?", '
            f'"options": {{"A": ..., "B": ..., "C": ..., "D": ...}}, "answer": "A|B|C|D"}} '
            f'(Contrast realistic functional/structural/safety consequences vs minor/unrelated impacts.)\n'
            f'  "oa_mcq": {{"question": <a specific question about an intact visual property, structure, material, color, or layout of the whole object>, '
            f'"options": {{"A": ..., "B": ..., "C": ..., "D": ...}}, "answer": "A|B|C|D"}}\n'
            f"Ensure every MCQ has 4 clearly distinct, plausible options and exactly ONE unambiguous correct answer."
        )
    return (
        f"You are an expert industrial quality-control annotator creating training VQA data for an INTACT (normal) product.\n"
        f"Product category: {prod}. There is NO defect in the inspection image.\n"
        f"Return ONLY ONE valid JSON object (no markdown fences) with these exact keys:\n"
        f'  "rich_evidence": 1 concise factual sentence confirming the intact surface, shape, and alignment match the normal reference.\n'
        f'  "oa_mcq": {{"question": <a specific question about the intact object color, texture, geometry, components, or layout>, '
        f'"options": {{"A": ..., "B": ..., "C": ..., "D": ...}}, "answer": "A|B|C|D"}}\n'
        f'  "oc_mcq": {{"question": "What type of object is shown in the inspection image?", '
        f'"options": {{"A": ..., "B": ..., "C": ..., "D": ...}}, "answer": "A|B|C|D"}}\n'
        f"Ensure every MCQ has 4 distinct, plausible industrial options and exactly ONE unambiguous correct answer."
    )


@torch.inference_mode()
def verify_mcq_confidence(model, processor, imgs, content_prefix, mcq):
    """Compute Privileged Teacher's 1-token probability p(gold | zoomed views) over A-D."""
    opts_str = "\n".join(f"{k}. {mcq['options'][k]}" for k in ("A", "B", "C", "D"))
    content = list(content_prefix) + [{
        "type": "text",
        "text": f"{mcq['question']}\n{opts_str}\nReply with the option letter only.",
    }]
    prompt = processor.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=False,
        add_generation_prompt=True,
    )
    inp = processor(text=[prompt], images=imgs, return_tensors="pt").to(model.device)
    out = model(**inp, use_cache=False, logits_to_keep=1)
    logits = out.logits[0, -1].float()
    letter_ids = {k: processor.tokenizer.encode(k, add_special_tokens=False)[-1] for k in ("A", "B", "C", "D")}
    sub = torch.tensor([logits[letter_ids[k]].item() for k in ("A", "B", "C", "D")])
    probs = F.softmax(sub, dim=0)
    idx_map = {"A": 0, "B": 1, "C": 2, "D": 3}
    p_gold = float(probs[idx_map[mcq["answer"]]].item())
    pred_letter = ("A", "B", "C", "D")[int(torch.argmax(probs).item())]
    return p_gold, pred_letter


@torch.inference_mode()
def run_part3_teacher_vqa_prototype(model, processor, train_path, num_samples=12):
    print("\n" + "=" * 94, flush=True)
    print(f"  PART 3: Self-Privileged 7-Task Natural-Language VQA Distillation Prototype (n={num_samples})", flush=True)
    print("=" * 94, flush=True)

    rows = [json.loads(line) for line in Path(train_path).read_text(encoding="utf-8").splitlines() if line.strip()]
    buckets = defaultdict(list)
    for r in rows:
        if not Path(r["image"]).is_file():
            continue
        if r.get("ref") and not Path(r["ref"]).is_file():
            continue
        # Sample real defects & normals across realiad, mpdd, vision
        if r.get("anomaly_regime") == "logical":
            continue
        buckets[(r["source"], bool(r["defective"]))].append(r)

    rng = random.Random(17)
    picked = []
    quota = [
        (("realiad", True), 3),
        (("mpdd", True), 3),
        (("vision", True), 3),
        (("realiad", False), 2),
        (("mpdd", False), 1),
    ]
    for key, k in quota:
        pool = list(buckets.get(key, []))
        rng.shuffle(pool)
        picked.extend(pool[:k])
    picked = picked[:num_samples]

    pad_id = processor.tokenizer.pad_token_id or processor.tokenizer.eos_token_id
    t0 = time.monotonic()
    json_ok = 0
    mcq_total = 0
    mcq_schema_ok = 0
    mcq_conf_pass = 0
    examples = []

    for rec in tqdm(picked, desc="Part3[Self-VQA]", unit="img", dynamic_ncols=True):
        imgs = []
        prefix = []
        if rec.get("ref"):
            with Image.open(rec["ref"]) as ri:
                imgs.append(resize_for_scan(ri.convert("RGB"), max_edge=640))
            prefix.extend([{"type": "text", "text": "Normal reference image:"}, {"type": "image"}])

        with Image.open(rec["image"]) as qi:
            q_pil = qi.convert("RGB")
        raw_bbox = rec.get("bbox_px") or rec.get("bbox")
        if rec["defective"] and raw_bbox:
            boxed = resize_for_scan(draw_thin_gt_box(q_pil, raw_bbox), max_edge=640)
            crop = load_zoom_crop(rec["image"], rec.get("zoom_crop"), min_edge=384, max_edge=512)
            imgs.extend([boxed, crop])
            prefix.extend([
                {"type": "text", "text": "Inspection image with ground-truth red defect box:"},
                {"type": "image"},
                {"type": "text", "text": "High-resolution zoomed close-up of the defect:"},
                {"type": "image"},
            ])
        else:
            imgs.append(resize_for_scan(q_pil, max_edge=640))
            prefix.extend([{"type": "text", "text": "Inspection image:"}, {"type": "image"}])

        content = list(prefix) + [{"type": "text", "text": build_teacher_vqa_prompt(rec)}]
        prompt = processor.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=True,
        )
        inp = processor(text=[prompt], images=imgs, return_tensors="pt").to(model.device)
        ids = model.generate(
            **inp,
            do_sample=False,
            num_beams=1,
            max_new_tokens=512,
            pad_token_id=pad_id,
        )
        raw = processor.decode(ids[0, inp["input_ids"].shape[1] :], skip_special_tokens=True).strip()
        obj = extract_json_object(raw)
        if obj is None:
            examples.append(dict(source=rec["source"], defective=rec["defective"], parse_ok=False, raw=raw[:300]))
            continue
        json_ok += 1

        expected_keys = ("dc_mcq", "dd_mcq", "da_mcq", "oa_mcq") if rec["defective"] else ("oa_mcq", "oc_mcq")
        verified = {}
        for k in expected_keys:
            mcq_total += 1
            mcq = obj.get(k)
            ok_schema, reason = validate_distilled_mcq(mcq)
            if not ok_schema:
                verified[k] = dict(ok=False, reason=reason)
                continue
            mcq_schema_ok += 1
            p_gold, pred_l = verify_mcq_confidence(model, processor, imgs, prefix, mcq)
            passed = (pred_l == mcq["answer"]) and (p_gold >= 0.70)
            if passed:
                mcq_conf_pass += 1
            verified[k] = dict(ok=passed, p_gold=round(p_gold, 3), pred=pred_l, mcq=mcq)

        examples.append(dict(
            source=rec["source"],
            category=rec.get("category"),
            defect_type=rec.get("defect_type"),
            defective=rec["defective"],
            parse_ok=True,
            rich_evidence=obj.get("rich_evidence", ""),
            verified=verified,
        ))

    elapsed = time.monotonic() - t0
    print(
        f"Distilled {len(picked)} images in {elapsed:.1f}s ({elapsed/max(1, len(picked)):.2f}s/img) | "
        f"JSON valid: {json_ok}/{len(picked)} ({100*json_ok/max(1, len(picked)):.0f}%) | "
        f"MCQ schema: {mcq_schema_ok}/{mcq_total} | "
        f"Self-Verified (p>=0.70): {mcq_conf_pass}/{mcq_total} ({100*mcq_conf_pass/max(1, mcq_total):.1f}%)",
        flush=True,
    )
    print("\n-- Sample Verbatim Self-Distilled VQA Examples --", flush=True)
    shown = 0
    for ex in examples:
        if not ex.get("parse_ok") or shown >= 4:
            continue
        shown += 1
        print(f"\n[{ex['source']} / {ex.get('category')} | def={ex['defective']} | native={ex.get('defect_type')}]", flush=True)
        print(f"  rich_evidence: {ex['rich_evidence']}", flush=True)
        for mk, mv in ex["verified"].items():
            if "mcq" not in mv:
                print(f"  {mk}: FAILED ({mv.get('reason')})", flush=True)
                continue
            m = mv["mcq"]
            opts_inline = " | ".join(f"{k}:{m['options'][k]}" for k in ("A", "B", "C", "D"))
            tag = "PASS" if mv["ok"] else "DROP"
            print(f"  {mk} [{tag}, p={mv['p_gold']:.2f}, ans={m['answer']}]: {m['question']}", flush=True)
            print(f"      {opts_inline}", flush=True)

    return dict(
        elapsed_s=elapsed,
        sec_per_image=elapsed / max(1, len(picked)),
        json_ok=json_ok,
        total_images=len(picked),
        mcq_total=mcq_total,
        mcq_schema_ok=mcq_schema_ok,
        mcq_conf_pass=mcq_conf_pass,
        examples=examples,
    )


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=DEFAULT_BASE)
    p.add_argument("--val-jsonl", type=Path, default=DEFAULT_VAL)
    p.add_argument("--train-jsonl", type=Path, default=DEFAULT_TRAIN)
    p.add_argument("--ann", type=Path, default=DEFAULT_ANN)
    p.add_argument("--images", type=Path, default=DEFAULT_IMAGES)
    p.add_argument("--base-db", type=Path, default=DEFAULT_BASE_DB)
    p.add_argument("--v1-db", type=Path, default=DEFAULT_V1_DB)
    p.add_argument("--v2-db", type=Path, default=DEFAULT_V2_DB)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--val-max-images", type=int, default=160)
    p.add_argument("--mmad-per-source", type=int, default=20, help="Images per MMAD source (default 20 -> 80 total)")
    p.add_argument("--vqa-samples", type=int, default=12)
    p.add_argument("--scan-max-edge", type=int, default=1024)
    p.add_argument("--skip-part1", action="store_true")
    p.add_argument("--skip-part2", action="store_true")
    p.add_argument("--skip-part3", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    args.out.mkdir(parents=True, exist_ok=True)
    model_dir = args.base.resolve()
    processor = AutoProcessor.from_pretrained(model_dir, local_files_only=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_dir,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map={"": 0},
        local_files_only=True,
    ).eval()
    print(f"GPU: {torch.cuda.get_device_name(0)} | Model: {model_dir}", flush=True)

    report = {}
    best_depth = "L0"

    if not args.skip_part1 and args.val_jsonl.is_file():
        p1, best_depth = run_part1_val_discrepancy(
            model, processor, args.val_jsonl,
            max_images=args.val_max_images,
            scan_max_edge=args.scan_max_edge,
        )
        report["part1_val_discrepancy"] = p1
        report["best_depth"] = best_depth

    if not args.skip_part2 and args.ann.is_file():
        p2 = run_part2_mmad_probe(
            model, processor, args.ann, args.images.resolve(),
            best_depth=best_depth,
            per_source=args.mmad_per_source,
            base_db=args.base_db,
            v1_db=args.v1_db,
            v2_db=args.v2_db,
            scan_max_edge=args.scan_max_edge,
        )
        report["part2_mmad_lever_probe"] = p2

    if not args.skip_part3 and args.train_jsonl.is_file():
        p3 = run_part3_teacher_vqa_prototype(
            model, processor, args.train_jsonl, num_samples=args.vqa_samples
        )
        report["part3_teacher_vqa_prototype"] = p3

    out_file = args.out / "v3_probe_report.json"
    out_file.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved full Step-1 probe report: {out_file.resolve()}", flush=True)


if __name__ == "__main__":
    main()
