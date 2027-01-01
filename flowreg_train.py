"""Train FlowReg v3 (Latent-to-Explicit Evidence Flow) optimized for NVIDIA B300 (275 GB VRAM).

Co-adapts Layer-4 FlowReg (with Learnable L0 Cross-Image Comparison + Adaptive Full-Evidence
K=24 Register Resampling) and Upper-Decoder LoRA (Layers 5..35), leaving ViT + Layers 0..4
100% frozen so the Privileged Teacher manifold stays strictly stationary across all epochs.

B300 High-Throughput & Variance-Reduction Engine:
  1. Single-pass per-image vision decoding & ViT prefix reuse across all 7-task MCQs of an image,
     streamed asynchronously via lock-free multi-threaded CPU workers (thread-local processors).
  2. In-RAM Frozen Teacher Target Cache (~1.0 GB CPU RAM for 5,180 images): computes Layer-4
     Teacher targets once in Epoch 1 and serves Epochs 2..N in 0 ms with zero disk/GPU overhead.
  3. Left-padded Multi-Image / Multi-QA GPU Batching (--micro-batch-images 3, ~12-14 QAs/call)
     with dynamic token-cap splitting and 74-us gradient-snapshot OOM auto-fallback.
  4. Stratified Antithetic Multi-Timestep Flow Matching (--stratified-fm): supervises M stratified
     ODE bridge timesteps t_m in [(m)/M, (m+1)/M] simultaneously across an image's M MCQs (~4.5x
     lower Monte-Carlo Flow Matching gradient variance at near-zero extra cost).
  5. Batched Format-Matched OA/OC Self-Distillation KL + Batched Direct & Thinking Validation.

Example (run directly from the project root):
    python -u scripts/ad-yk-2027/flowreg_train.py flow --layer-idx 4 --data-dir runs/flowreg-v3/data
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import copy
import gc
import json
import math
import os
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
from queue import Queue
import random
import re
import shutil
import sys
import tempfile
import threading
import time

from PIL import Image
import torch
import torch.nn.functional as F

from evaluate_adapter import file_hash
from flowreg_eval_fast import (
    _split_after_last_vision_end,
    collate_left_padded,
    parse_thinking_prediction,
)
from flowreg_model import (
    FlowRegModule,
    validate_patch_contribution,
    FlowRegWrapper,
    PlatonicAlignmentBank,
    RegisterDispersionBank,
    SOLVERS,
    SOURCES,
    build_student_chat,
    build_teacher_inputs,
    compute_effective_rank,
    compute_slot_orthogonality_loss,
    compute_spatial_aperture_loss,
    concise_summary,
    default_placeholder_token_id,
    get_text_hidden_size,
    resolve_region_9_index,
    slice_spatial_prediction,
)
from flowreg_oracle_check import (
    TASKS,
    encode_student,
    option_token_ids,
    predict_option_letter,
    select_eval_subset,
    summarize_scores,
)


LEGACY_V3_TASK_WEIGHTS = {
    "Anomaly Detection": 1.0,
    "Defect Localization": 1.0,
    "Defect Classification": 1.90,
    "Defect Description": 1.35,
    "Defect Analysis": 1.25,
    "Object Analysis": 0.85,
    "Object Classification": 0.70,
}


_SHORT_LABEL_MAX_WORDS = 4
_OPTION_STOPWORDS = frozenset({
    "a", "an", "as", "at", "by", "in", "of", "on", "or", "to",
    "the", "and", "for", "with", "from", "into", "onto", "near", "that", "this",
    "are", "was", "were", "has", "have",
})


def normalize_option_concept(text):
    """Canonicalize option text via standard alphanumeric casefolding (zero domain keywords)."""
    return re.sub(r"[^a-z0-9]+", " ", str(text or "").casefold()).strip()


def _extract_short_label_tokens(norm_key):
    """Extract informative tokens from a short category/taxonomy label (includes 'no'/'yes')."""
    if not norm_key:
        return ()
    seen = []
    for tok in norm_key.split():
        if len(tok) >= 2 and tok not in _OPTION_STOPWORDS and tok not in seen:
            seen.append(tok)
    return tuple(seen)


def _is_short_label_mcq(opts):
    """True when every option in an MCQ is a concise taxonomy/category label (<= 4 words)."""
    if not opts:
        return False
    max_w = 0
    for txt in opts.values():
        w_cnt = len(normalize_option_concept(txt).split())
        if w_cnt > _SHORT_LABEL_MAX_WORDS:
            return False
        if w_cnt > max_w:
            max_w = w_cnt
    return max_w >= 1


def build_corpus_option_stats(train_rows):
    """Count phrase-level and short-label token-level appearances/wins across real empirical MCQs.

    For synthetic post-ViT latent twins (`is_latent_logical` / `_latent_op`), counts ONLY their binary
    `Anomaly Detection` (`Yes.`/`No.`) MCQ so epoch `AD` prior stays 100% 50:50 calibrated while excluding
    synthetic `DC / DL / DD` distractor templates from distorting real taxonomy LOO priors.
    """
    appear_counts = Counter()
    gold_counts = Counter()
    tok_appear_counts = Counter()
    tok_gold_counts = Counter()
    for rec in train_rows:
        is_syn_twin = bool(rec.get("is_latent_logical")) or (rec.get("_latent_op") is not None)
        for mcq in rec.get("mcqs", ()):
            if is_syn_twin and mcq.get("task") != "Anomaly Detection":
                continue
            opts = mcq.get("options") or {}
            ans = str(mcq.get("answer") or "").strip().upper()
            is_short = _is_short_label_mcq(opts)
            for letter, txt in opts.items():
                key = normalize_option_concept(txt)
                if not key:
                    continue
                is_gold = str(letter).strip().upper() == ans
                appear_counts[key] += 1
                if is_gold:
                    gold_counts[key] += 1
                if is_short:
                    for tok in _extract_short_label_tokens(key):
                        tok_appear_counts[tok] += 1
                        if is_gold:
                            tok_gold_counts[tok] += 1
    return {
        "appear": appear_counts,
        "gold": gold_counts,
        "tok_appear": tok_appear_counts,
        "tok_gold": tok_gold_counts,
    }


def compute_mcq_prior_offsets(mcq, option_stats, token_id_map, alpha=8.0, tau=1.0):
    """Leave-One-Out Prior-Neutral Logit Adjustment (Menon et al., ICLR 2021).

    Combines exact-phrase LOO prior with short-label (<= 4 words) token-concept LOO prior:
      - Open-ended multi-word sentences (DD, DA, OA; > 4 words, appear == 1) -> exact 0.000000.
      - Balanced options (DL, OC) -> ~0.000.
      - Binary AD (Yes/No) -> exact symmetric 50:50 prior calibration.
      - Skewed taxonomy nouns & slash-synonyms (e.g. 'Discoloration' + 'Discoloration / tint shift',
        'Deformation' + 'Deformation / warp', 'Missing material/part') -> cancels corpus skew.
    """
    if not option_stats or tau <= 0.0 or not token_id_map:
        return None
    opts = mcq.get("options") or {}
    m_choices = len(opts)
    if m_choices < 2:
        return None
    ans = str(mcq.get("answer") or "").strip().upper()
    appear_counts = option_stats["appear"]
    gold_counts = option_stats["gold"]
    tok_appear_counts = option_stats.get("tok_appear")
    tok_gold_counts = option_stats.get("tok_gold")
    is_short = _is_short_label_mcq(opts) and (tok_appear_counts is not None) and (tok_gold_counts is not None)
    alpha = max(1e-3, float(alpha))
    tok_alpha = 2.0 * alpha
    tau = float(tau)
    offsets = {}
    any_nonzero = False
    for letter, txt in opts.items():
        let_u = str(letter).strip().upper()
        tok_id = token_id_map.get(let_u)
        if tok_id is None:
            continue
        key = normalize_option_concept(txt)
        if not key:
            continue
        is_gold = 1 if let_u == ans else 0
        n_app_loo = max(0, int(appear_counts.get(key, 0)) - 1)
        n_gold_loo = max(0, int(gold_counts.get(key, 0)) - is_gold)
        pi_phrase = (n_gold_loo + alpha / float(m_choices)) / (n_app_loo + alpha)
        log_prior = math.log(max(1e-6, float(m_choices) * pi_phrase))

        if is_short:
            toks = _extract_short_label_tokens(key)
            if toks:
                tok_logs = []
                for tok in toks:
                    t_app_loo = max(0, int(tok_appear_counts.get(tok, 0)) - 1)
                    t_gold_loo = max(0, int(tok_gold_counts.get(tok, 0)) - is_gold)
                    pi_tok = (t_gold_loo + tok_alpha / float(m_choices)) / (t_app_loo + tok_alpha)
                    tok_logs.append(math.log(max(1e-6, float(m_choices) * pi_tok)))
                log_tok_mean = sum(tok_logs) / float(len(tok_logs))
                log_prior = 0.5 * log_prior + 0.5 * log_tok_mean

        val = tau * log_prior
        if abs(val) > 1e-7:
            any_nonzero = True
            offsets[int(tok_id)] = float(val)
    return offsets if any_nonzero else None


def compute_universal_focal_ce(logits_1d, target_id, gamma=0.75, prior_offsets=None):
    """Task-agnostic & class-agnostic (Logit-Adjusted) Cross-Entropy; returns (loss, raw_log_probs)."""
    raw_f = logits_1d.float().unsqueeze(0)
    raw_log_probs = F.log_softmax(raw_f, dim=-1)
    if prior_offsets:
        adj_f = raw_f.clone()
        for tok_id, delta_val in prior_offsets.items():
            if 0 <= int(tok_id) < adj_f.shape[1]:
                adj_f[0, int(tok_id)] = adj_f[0, int(tok_id)] + float(delta_val)
        ce_log_probs = F.log_softmax(adj_f, dim=-1)
    else:
        ce_log_probs = raw_log_probs
    log_pt = ce_log_probs[0, int(target_id)]
    nll = -log_pt
    if gamma <= 0.0:
        return nll, raw_log_probs
    pt = log_pt.exp().clamp(0.0, 1.0)
    mod = (1.0 - pt).clamp_min(0.0).pow(float(gamma))
    return mod * nll, raw_log_probs

OBJECT_PRESERVATION_PROMPTS = (
    "What is the primary color of the intact object shown in the inspection image?",
    "Describe the surface texture and finish of the intact industrial object.",
    "What type of industrial product or component is shown in the inspection image?",
    "How are the main structural elements of the object arranged?",
    "What material does the inspected product appear to be made of?",
    "Describe the overall geometric shape and layout of the object.",
    "Where is the main functional opening or connector positioned on the object?",
    "Does the intact surface of the product appear smooth, metallic, matte, or patterned?",
    "What is the intended function of this industrial object?",
    "How are the sub-parts aligned in the intact product?",
)


def encode_object_probe(processor, record, prompt_text, device):
    chat = build_student_chat(record["image"], record.get("ref"), prompt_text, options=None)
    return processor.apply_chat_template(
        chat, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
    ).to(device)


def _concise_first_clause(text, max_words=22):
    raw = str(text or "").strip()
    if not raw:
        return ""
    first = re.split(r"(?<=[.!?])\s+", raw, maxsplit=1)[0].strip().rstrip(".")
    words = first.split()
    if len(words) > int(max_words):
        first = " ".join(words[: int(max_words)])
    return first + "."


def build_thinking_rationale(record, task, mcq=None, grounded=False):
    """Select concise grounded <think> evidence matched to defect vs intact-object task.

    When ``grounded=True``, builds the strictly Pre-Verdict (~25-token) Spatially-Grounded
    Deductive format: ``Box: [x1, y1, x2, y2] (loc) | none | global. Cue: <visual evidence>.``
    Never embeds ``mcq['answer']`` or verbatim option text inside ``<think>``, ensuring 0%
    teacher-forcing copy shortcut so ``</think>\\nAnswer: X`` sends 100% calibrated gradients to ``R_1``.
    """
    prod = str(record.get("category") or "product").replace("_", " ")
    if not grounded:
        if task in ("Object Analysis", "Object Classification"):
            if (not record.get("defective")) and record.get("rich_evidence"):
                return str(record["rich_evidence"]).strip()
            return f"Focusing on the intact overall attributes and structure of the {prod} rather than any localized anomaly."
        ev = str(record.get("rich_evidence") or "").strip()
        return ev if ev else concise_summary(record)

    if task in ("Object Analysis", "Object Classification"):
        if (not record.get("defective")) and record.get("rich_evidence"):
            cue_obj = _concise_first_clause(record["rich_evidence"], max_words=22)
            return f"Box: global. Cue: {cue_obj}"
        return f"Box: global. Cue: intact overall structure, geometry, and attributes of the {prod}."

    if not record.get("defective"):
        return f"Box: none. Cue: all components, layout, and surfaces of the {prod} match the normal reference."

    bbox_n = record.get("bbox_norm")
    loc = str(record.get("location") or "").strip()
    if isinstance(bbox_n, (list, tuple)) and len(bbox_n) == 4:
        b4 = [max(0, min(1000, int(round(float(v))))) for v in bbox_n]
        box_str = f"[{b4[0]}, {b4[1]}, {b4[2]}, {b4[3]}]" + (f" ({loc})" if loc else "")
    elif loc:
        box_str = f"({loc})"
    else:
        box_str = "detected"

    ev_raw = str(record.get("rich_evidence") or "").strip()
    cue = _concise_first_clause(ev_raw if ev_raw else concise_summary(record), max_words=22)
    return f"Box: {box_str}. Cue: {cue}"


_THUMB_FG_BG_CACHE = {}
_LOGICAL_REGIONS = (
    "top left", "top center", "top right",
    "middle left", "center", "middle right",
    "bottom left", "bottom center", "bottom right",
)


def _region_from_norm_box(box_1000):
    cx = 0.5 * (float(box_1000[0]) + float(box_1000[2])) / 1000.0
    cy = 0.5 * (float(box_1000[1]) + float(box_1000[3])) / 1000.0
    col = min(2, max(0, int(3.0 * cx)))
    row = min(2, max(0, int(3.0 * cy)))
    return _LOGICAL_REGIONS[3 * row + col]


def _estimate_fg_bg_norm_boxes(image_path):
    """Fast (<0.2ms, cached) 24x24 thumbnail foreground vs background box finder on real normal images."""
    key = str(image_path)
    cached = _THUMB_FG_BG_CACHE.get(key)
    if cached is not None:
        return cached
    default_res = (
        [[300, 300, 560, 560], [440, 280, 700, 540], [280, 440, 540, 700]],
        [40, 40, 280, 280],
    )
    try:
        import numpy as np
        p = Path(key)
        if not p.is_file():
            _THUMB_FG_BG_CACHE[key] = default_res
            return default_res
        with Image.open(p) as im:
            arr = np.asarray(im.convert("RGB").resize((24, 24), Image.Resampling.BILINEAR), dtype=np.float32)
        border = np.concatenate([arr[0, :], arr[-1, :], arr[1:-1, 0], arr[1:-1, -1]], axis=0)
        bg_mean = border.mean(axis=0)
        dist = np.linalg.norm(arr - bg_mean[None, None, :], axis=-1)  # [24, 24]
        if float(dist.max()) < 3.0:
            _THUMB_FG_BG_CACHE[key] = default_res
            return default_res

        win = 6  # 25% of image width/height (~250 in [0, 1000])
        scored = []
        for r in range(0, 24 - win + 1, 2):
            for c in range(0, 24 - win + 1, 2):
                sc = float(dist[r : r + win, c : c + win].mean())
                box = [
                    int(round(c * 1000.0 / 24.0)),
                    int(round(r * 1000.0 / 24.0)),
                    int(round((c + win) * 1000.0 / 24.0)),
                    int(round((r + win) * 1000.0 / 24.0)),
                ]
                scored.append((sc, box))
        scored.sort(key=lambda x: x[0])
        bg_box = scored[0][1]
        fg_top = [b for _, b in scored[-6:]][::-1]
        res = (fg_top if fg_top else default_res[0], bg_box)
        _THUMB_FG_BG_CACHE[key] = res
        return res
    except Exception:
        _THUMB_FG_BG_CACHE[key] = default_res
        return default_res


def _build_shuffled_mcq(task, question, gold_text, distractors, rng):
    letters = ("A", "B", "C", "D") if len(distractors) == 3 else ("A", "B")
    pool = [gold_text] + list(distractors[: len(letters) - 1])
    rng.shuffle(pool)
    opts = {k: v for k, v in zip(letters, pool)}
    ans = next(k for k, v in opts.items() if v == gold_text)
    return {"task": task, "question": question, "options": opts, "answer": ans}


_LATENT_PHYSICAL_TAXONOMY = (
    "Scratch", "Hairline crack", "Deep fracture", "Chipped edge", "Dent",
    "Pit or pinhole", "Perforation / hole", "Surface abrasion", "Deformation / warp",
    "Bent lead or pin", "Loose or broken seal", "Surface contamination",
    "Oil or liquid stain", "Discoloration / tint shift", "Corrosion / rust",
    "Oxidation", "Burn or scorch mark", "Foreign debris", "Peeling / delamination",
    "Blister or bulge", "Tear or cut", "Burr or excess flash",
)

_LOGICAL_SUBTYPE_TAXONOMY = (
    "Missing component",
    "Incomplete assembly",
    "Extra component",
    "Misalignment",
)

_COMPOSITIONAL_DEFECT_KEYWORDS = (
    "logical", "missing", "misalign", "extra", "incomplete",
    "assembly", "omission", "duplicat", "misplace",
)


def _is_surface_physical_record(record):
    """True when `record` is a real non-compositional physical surface anomaly (`0%` logical ambiguity)."""
    if not isinstance(record, dict) or not bool(record.get("defective")):
        return False
    if bool(record.get("is_latent_logical")) or str(record.get("anomaly_regime") or "").lower() == "logical":
        return False
    dtype = str(record.get("defect_type") or "").casefold()
    if any(kw in dtype for kw in _COMPOSITIONAL_DEFECT_KEYWORDS):
        return False
    for m in record.get("mcqs", ()):
        if m.get("task") == "Defect Classification":
            opts = m.get("options") or {}
            ans = str(m.get("answer") or "").strip().upper()
            g_txt = str(opts.get(ans) or "").casefold()
            if any(kw in g_txt for kw in _COMPOSITIONAL_DEFECT_KEYWORDS):
                return False
    return True


def _build_umbrella_physical_dc_mcq(rng):
    """Build a head-to-head `'Physical defect'` vs `'Logical anomaly'` DC MCQ for a surface-physical image."""
    return _build_shuffled_mcq(
        "Defect Classification",
        "There is a defect in the object. What is the type of the defect?",
        "Physical defect",
        ["Logical anomaly", *rng.sample(_LOGICAL_SUBTYPE_TAXONOMY, 2)],
        rng,
    )


def _inject_logical_negative_into_dc_mcq(mcq, rng):
    """Clone `mcq` and replace 1 non-gold distractor with `'Logical anomaly'` (if not already present)."""
    opts = mcq.get("options") or {}
    if len(opts) < 2:
        return None
    if any(normalize_option_concept(v) == "logical anomaly" for v in opts.values()):
        return None
    ans = str(mcq.get("answer") or "").strip().upper()
    wrong_keys = [k for k in sorted(opts.keys()) if str(k).strip().upper() != ans]
    if not wrong_keys:
        return None
    rep_k = rng.choice(wrong_keys)
    new_opts = dict(opts)
    new_opts[rep_k] = "Logical anomaly"
    new_mcq = dict(mcq)
    new_mcq["options"] = new_opts
    return new_mcq


def plan_seam_free_latent_episode(record, rng, episode_tag="ep"):
    """Create a zero-pixel-seam post-ViT latent compositional anomaly episode from a real paired normal record."""
    fg_boxes, bg_box = _estimate_fg_bg_norm_boxes(record["image"])
    op_kind = rng.choice(("omission", "duplication", "misplacement"))
    use_umbrella_logical = (rng.random() < (1.0 / 3.0))
    if op_kind == "omission":
        dst_box = list(rng.choice(fg_boxes))
        src_box = list(bg_box)
        dc_gold = "Logical anomaly" if use_umbrella_logical else rng.choice(("Missing component", "Incomplete assembly"))
        other_logical = ("Extra component", "Misalignment")
        cue_noun = "missing structural component leaving an unexpected gap"
    elif op_kind == "duplication":
        src_box = list(fg_boxes[0])
        # Place duplicated component on background or distinct region
        alt_candidates = [b for b in ([bg_box] + fg_boxes[1:]) if abs(b[0] - src_box[0]) + abs(b[1] - src_box[1]) >= 220]
        dst_box = list(rng.choice(alt_candidates)) if alt_candidates else [1000 - src_box[2], 1000 - src_box[3], 1000 - src_box[0], 1000 - src_box[1]]
        dc_gold = "Logical anomaly" if use_umbrella_logical else "Extra component"
        other_logical = ("Missing component", "Misalignment", "Incomplete assembly")
        cue_noun = "duplicated extra component violating expected part count"
    else:
        src_box = list(fg_boxes[0])
        far = [b for b in fg_boxes[1:] if abs(b[0] - src_box[0]) + abs(b[1] - src_box[1]) >= 200]
        dst_box = list(rng.choice(far)) if far else list(bg_box)
        dc_gold = "Logical anomaly" if use_umbrella_logical else "Misalignment"
        other_logical = ("Missing component", "Extra component", "Incomplete assembly")
        cue_noun = "misplaced component shifted from its normal reference layout"

    loc = _region_from_norm_box(dst_box)
    rich_ev = (
        f"Compared with the normal reference, the {loc} region exhibits a {cue_noun} "
        f"while local surface finish remains free of scratches or stains."
    )

    ad_mcq = _build_shuffled_mcq(
        "Anomaly Detection",
        rng.choice((
            "Is there any defect in the object?",
            "Is there any visible manufacturing or assembly defect in the inspection image?",
        )),
        "Yes.",
        ["No."],
        rng,
    )
    alt_locs = rng.sample([r for r in _LOGICAL_REGIONS if r != loc], 3)
    dl_mcq = _build_shuffled_mcq(
        "Defect Localization",
        "There is a defect in the object. Where is the defect?",
        loc.capitalize(),
        [r.capitalize() for r in alt_locs],
        rng,
    )
    # Semantic Hypernym Consistency: NEVER put 'Logical anomaly' as a wrong distractor on a logical episode!
    # Contrast 'Logical anomaly' (and subtypes) against 'Physical defect' + concrete physical defects;
    # 1:3 corpus prior neutrality is paired symmetrically onto real surface-physical records.
    if use_umbrella_logical:
        dc_distractors = ["Physical defect", *rng.sample(_LATENT_PHYSICAL_TAXONOMY, 2)]
    else:
        phys_two = rng.sample(_LATENT_PHYSICAL_TAXONOMY, 2)
        if rng.random() < (2.0 / 3.0):
            dc_distractors = ["Physical defect", rng.choice(other_logical), phys_two[0]]
        else:
            dc_distractors = [rng.choice(other_logical), phys_two[0], phys_two[1]]
    dc_mcq = _build_shuffled_mcq(
        "Defect Classification",
        "There is a defect in the object. What is the type of the defect?",
        dc_gold,
        dc_distractors,
        rng,
    )
    dd_mcq = _build_shuffled_mcq(
        "Defect Description",
        "How does the anomaly appear on the inspected object compared with the normal reference?",
        f"A {cue_noun} in the {loc} region with intact surface texture",
        [
            f"A fine linear surface scratch across the {alt_locs[0]} region",
            f"A dark circular contamination stain in the {alt_locs[1]} region",
            f"A jagged surface crack with chipped coating in the {alt_locs[2]} region",
        ],
        rng,
    )
    kept_obj_mcqs = [
        m for m in record.get("mcqs", ()) if m.get("task") in ("Object Analysis", "Object Classification")
    ][:1]

    ep = dict(record)
    base_id = str(record.get("id") or record["image"])
    ep["id"] = f"{base_id}::latlog_{episode_tag}"
    ep["defective"] = True
    ep["anomaly_regime"] = "logical"
    ep["is_latent_logical"] = True
    ep["defect_type"] = dc_gold.lower()
    ep["bbox_norm"] = dst_box
    ep["location"] = loc
    ep["zoom_crop"] = None
    ep["rich_evidence"] = rich_ev
    ep["_latent_op"] = {"op": op_kind, "dst_box": dst_box, "src_box": src_box}
    ep["mcqs"] = [ad_mcq, dl_mcq, dc_mcq, dd_mcq] + kept_obj_mcqs
    return ep


def _teacher_cache_key(record):
    """Build stationary canonical teacher RAM-cache key (`build_teacher_inputs` always reads `_canonical_ref`)."""
    return str(record.get("id") or record.get("image") or "")


def build_stage1_normal_ref_index(train_rows):
    """Index intact real normal image paths in `train_rows` by `(source, category)` across all views (0 external data)."""
    by_cat = defaultdict(list)
    seen_per_cat = defaultdict(set)
    for rec in train_rows:
        if not isinstance(rec, dict) or bool(rec.get("defective")):
            continue
        if (
            bool(rec.get("synthetic"))
            or bool(rec.get("is_latent_logical"))
            or str(rec.get("anomaly_regime") or "").lower() == "logical"
        ):
            continue
        im_p = str(rec.get("image") or "").strip()
        if not im_p:
            continue
        key = (
            str(rec.get("source") or "").strip().lower(),
            str(rec.get("category") or "").strip().lower(),
        )
        if im_p not in seen_per_cat[key]:
            seen_per_cat[key].add(im_p)
            by_cat[key].append(im_p)
    return dict(by_cat)


def maybe_swap_stage1_normal_ref(record, norm_by_cat, rng, prob=0.0):
    """Re-pair `record['ref']` with another intact normal image from the SAME `(source, category)` across views/instances."""
    p_jit = float(prob or 0.0)
    if p_jit <= 0.0 or not norm_by_cat or not isinstance(record, dict):
        return record
    if record.get("ref") is None or record.get("_latent_op") is not None or bool(record.get("is_latent_logical")):
        return record
    key = (
        str(record.get("source") or "").strip().lower(),
        str(record.get("category") or "").strip().lower(),
    )
    cands = norm_by_cat.get(key)
    if not cands or len(cands) < 2:
        return record
    q_im = str(record.get("image") or "").strip()
    cur_ref = str(record.get("ref") or "").strip()
    alt_pool = [p for p in cands if p != q_im and p != cur_ref]
    if not alt_pool:
        alt_pool = [p for p in cands if p != q_im]
    if not alt_pool or rng.random() >= p_jit:
        return record
    chosen_ref = rng.choice(alt_pool)
    out = dict(record)
    if "_canonical_ref" not in out:
        out["_canonical_ref"] = record.get("ref")
    out["ref"] = chosen_ref
    if chosen_ref != cur_ref:
        out["_jittered_ref"] = str(chosen_ref)
    return out


def build_epoch_records(train_rows, latent_logical_prob=0.0, seed=17, epoch=0, intra_cat_ref_prob=0.0):
    """Build deterministic per-epoch record stream preserving 100% of intact Normal records.

    Appends seam-free latent compositional anomalies as **paired counterfactual twins** alongside
    their intact normal originals, re-pairs Student normal/physical references across views/instances
    inside `(source, category)` (`intra_cat_ref_prob`, 0 external data) while preserving `_canonical_ref`
    for stationary Teacher Flow Matching targets $x_1^*$, and never injects synthetic `'Logical anomaly'`
    negatives onto real photographs (preventing real-vs-synthetic domain shortcuts).
    """
    prob = float(latent_logical_prob or 0.0)
    ref_prob = float(intra_cat_ref_prob or 0.0)
    norm_by_cat = build_stage1_normal_ref_index(train_rows) if ref_prob > 0.0 else None
    ep_rng = random.Random(int(seed) + int(epoch))
    order = list(range(len(train_rows)))
    ep_rng.shuffle(order)
    if prob <= 0.0 and ref_prob <= 0.0:
        return [train_rows[idx] for idx in order]

    records = []
    for idx in order:
        raw_rec = train_rows[idx]
        rec_use = raw_rec
        if ref_prob > 0.0 and norm_by_cat:
            ref_rng = random.Random(int(seed) * 13007 + int(epoch) * 1009 + int(idx))
            rec_use = maybe_swap_stage1_normal_ref(raw_rec, norm_by_cat, ref_rng, prob=ref_prob)
        records.append(rec_use)
        if prob > 0.0 and (not raw_rec.get("defective")) and raw_rec.get("ref") is not None:
            twin_rng = random.Random(int(seed) * 10007 + int(epoch) * 997 + int(idx))
            if twin_rng.random() < prob:
                tw = plan_seam_free_latent_episode(raw_rec, twin_rng, episode_tag=f"e{epoch}_r{idx}")
                records.append(tw)

    ep_rng.shuffle(records)
    return records


def encode_student_thinking(processor, record, mcq, device, grounded=False):
    """Build teacher-forced <think>evidence</think>\\nAnswer: X + EOS inputs with exact answer index."""
    chat = build_student_chat(
        record["image"], record.get("ref"), mcq["question"], mcq["options"], thinking=True
    )
    raw_prompt = processor.apply_chat_template(
        chat, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
    )
    prompt_inputs = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in raw_prompt.items()}

    rationale = build_thinking_rationale(record, mcq["task"], mcq=mcq, grounded=grounded)
    ans_letter = str(mcq["answer"]).strip().upper()
    full_target_str = f"<think>{rationale}</think>\nAnswer: {ans_letter}"
    full_ids = processor.tokenizer.encode(full_target_str, add_special_tokens=False)
    if len(full_ids) < 2:
        raise ValueError(f"Unexpected short thinking target tokenization: {full_ids}")
    ans_pos_in_target = len(full_ids) - 1  # exact BPE token for ' <letter>'

    eos_id = processor.tokenizer.eos_token_id
    target_list = list(full_ids) + ([int(eos_id)] if eos_id is not None else [])
    target_t = torch.tensor([target_list], dtype=prompt_inputs["input_ids"].dtype, device=device)

    full_inputs = dict(prompt_inputs)
    full_inputs["input_ids"] = torch.cat([prompt_inputs["input_ids"], target_t], dim=1)
    full_inputs["attention_mask"] = torch.cat(
        [prompt_inputs["attention_mask"], torch.ones_like(target_t)], dim=1
    )
    for key in ("mm_token_type_ids", "token_type_ids"):
        if key in full_inputs:
            full_inputs[key] = torch.cat([full_inputs[key], full_inputs[key].new_zeros(target_t.shape)], dim=1)
    full_inputs.pop("position_ids", None)
    return full_inputs, target_t[0], ans_pos_in_target


def compute_decoupled_thinking_loss(tail_logits_2d, target_1d, ans_idx, lambda_ev=0.35, return_live_ans=False):
    """Compute decoupled Option-Answer CE (full weight) + Rationale/EOS CE (lambda_ev).

    Args:
        tail_logits_2d: [T + 1, V] logits from ``logits_to_keep = len(target_1d) + 1``.
        target_1d: [T] target token IDs ``[ev_0, ..., ev_{E-1}, ans_tok, eos_tok]``.
        ans_idx: index ``E`` of ``ans_tok`` inside ``target_1d``.
        return_live_ans: if True, returns live float32 ``pred_logits[ans_idx]`` (with grad)
            for format-matched OA/OC Self-KL; otherwise returns detached tensor.
    """
    t_len = int(target_1d.shape[0])
    if tail_logits_2d.shape[0] != t_len + 1:
        raise ValueError(f"Expected tail_logits length {t_len + 1}, got {tail_logits_2d.shape[0]}")
    pred_logits = tail_logits_2d[:-1].float()  # [T, V]: pred_logits[i] predicts target_1d[i]
    ans_logit = pred_logits[ans_idx : ans_idx + 1]
    ans_target = target_1d[ans_idx : ans_idx + 1]
    ans_loss = F.cross_entropy(ans_logit, ans_target)

    ev_mask = torch.ones((t_len,), dtype=torch.bool, device=target_1d.device)
    ev_mask[ans_idx] = False
    if ev_mask.any() and lambda_ev > 0.0:
        ev_loss = F.cross_entropy(pred_logits[ev_mask], target_1d[ev_mask])
    else:
        ev_loss = ans_loss.new_zeros(())
    ans_vec = pred_logits[ans_idx] if return_live_ans else pred_logits[ans_idx].detach()
    return ans_loss, ev_loss, ans_vec


def encode_text_only_mcq(processor, mcq):
    """Tokenize image-free text-only MCQ prompt Q for Null-Visual Language-Prior KL."""
    opts = "\n".join(f"{k}. {v}" for k, v in mcq["options"].items())
    prompt_text = f"{mcq['question']}\n{opts}\nReply with the option letter only."
    chat = [{"role": "user", "content": [{"type": "text", "text": prompt_text}]}]
    rendered = processor.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
    ids = processor.tokenizer.encode(rendered, add_special_tokens=False)
    if not ids:
        ids = [0]
    t_ids = torch.tensor([ids], dtype=torch.long)
    return {"input_ids": t_ids, "attention_mask": torch.ones_like(t_ids)}


def _resolve_prior_inputs(item, wrapper):
    """Return pre-tokenized text-only prompt inputs (with post-vision fallback for synthetic tests)."""
    prior_inp = item.get("prior_inputs")
    if prior_inp is not None:
        return prior_inp
    ids_1d = item["inputs"]["input_ids"][0]
    t_len = int(item["target_1d"].shape[0]) if (item.get("is_think") and item.get("target_1d") is not None) else 0
    end_pos = max(1, int(ids_1d.shape[0]) - t_len)
    ve_matches = (ids_1d[:end_pos] == int(wrapper.vision_end_id)).nonzero(as_tuple=False)
    start_pos = int(ve_matches[-1].item()) + 1 if ve_matches.numel() > 0 else 0
    if start_pos >= end_pos:
        start_pos = max(0, end_pos - 1)
    sliced = ids_1d[start_pos:end_pos].unsqueeze(0)
    return {"input_ids": sliced, "attention_mask": torch.ones_like(sliced)}


def preprocess_record_mcqs(
    processor,
    record,
    letter_ids=None,
    use_think_flags=None,
    allow_prefix_cache=True,
    for_generation=False,
    grounded_think=False,
):
    """Single-pass per-image CPU preprocessing for all MCQs of one record (paired or VISION).

    Decodes `(ref, query)` PIL images ONCE and runs ViT patchification ONCE on MCQ 0,
    splicing the bit-exact `<|vision_end|>` prefix across MCQs 1..M-1 (handling mixed
    Direct + Thinking prompts seamlessly).
    """
    mcqs = record["mcqs"]
    if not mcqs:
        return []
    if use_think_flags is None:
        use_think_flags = [False] * len(mcqs)
    if len(use_think_flags) != len(mcqs):
        raise ValueError(f"use_think_flags length ({len(use_think_flags)}) != mcqs ({len(mcqs)})")

    ref_path = record.get("ref")
    query_path = record["image"]
    if ref_path is not None:
        with Image.open(ref_path) as r_im:
            ref_pil = r_im.convert("RGB")
        with Image.open(query_path) as q_im:
            query_pil = q_im.convert("RGB")
        imgs = [ref_pil, query_pil]
        expected_ve = 2
    else:
        with Image.open(query_path) as q_im:
            query_pil = q_im.convert("RGB")
        imgs = [query_pil]
        expected_ve = 1

    prompts = []
    for mcq, is_think in zip(mcqs, use_think_flags):
        chat = build_student_chat(query_path, ref_path, mcq["question"], mcq["options"], thinking=bool(is_think))
        prompts.append(
            processor.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
        )

    enc0 = processor(text=[prompts[0]], images=imgs, return_tensors="pt")
    prompt_inps = [{k: v for k, v in enc0.items()}]

    if len(prompts) > 1:
        prefix0_str, _ = _split_after_last_vision_end(prompts[0])
        ve_id = processor.tokenizer.convert_tokens_to_ids("<|vision_end|>")
        ids0 = enc0["input_ids"][0]
        ve_positions = (ids0 == ve_id).nonzero(as_tuple=False)
        can_reuse = (
            allow_prefix_cache
            and prefix0_str is not None
            and ve_positions.numel() >= expected_ve
        )
        if can_reuse:
            cut_tok = int(ve_positions[-1].item()) + 1
            prefix_ids = ids0[:cut_tok]
            extra_seq_keys = [k for k in ("mm_token_type_ids", "token_type_ids") if k in enc0]
            prefix_extras = {k: enc0[k][0, :cut_tok] for k in extra_seq_keys}
            pv = enc0["pixel_values"]
            grid = enc0["image_grid_thw"]
            for idx in range(1, len(prompts)):
                p_str, suf_str = _split_after_last_vision_end(prompts[idx])
                if p_str != prefix0_str or suf_str is None:
                    enc_i = processor(text=[prompts[idx]], images=imgs, return_tensors="pt")
                    inp_i = {k: v for k, v in enc_i.items()}
                else:
                    suf_ids = processor.tokenizer.encode(suf_str, add_special_tokens=False)
                    suf_t = torch.tensor(suf_ids, dtype=prefix_ids.dtype)
                    full_ids = torch.cat([prefix_ids, suf_t], dim=0).unsqueeze(0)
                    inp_i = {
                        "input_ids": full_ids,
                        "attention_mask": torch.ones_like(full_ids),
                        "pixel_values": pv,
                        "image_grid_thw": grid,
                    }
                    for k in extra_seq_keys:
                        pe = prefix_extras[k]
                        inp_i[k] = torch.cat([pe, pe.new_zeros(suf_t.shape)], dim=0).unsqueeze(0)
                prompt_inps.append(inp_i)
        else:
            for idx in range(1, len(prompts)):
                enc_i = processor(text=[prompts[idx]], images=imgs, return_tensors="pt")
                prompt_inps.append({k: v for k, v in enc_i.items()})

    eos_id = processor.tokenizer.eos_token_id
    is_defective = bool(record.get("defective"))
    items = []
    for idx, (mcq, is_think, p_inp) in enumerate(zip(mcqs, use_think_flags, prompt_inps)):
        task = mcq["task"]
        inp = dict(p_inp)
        inp.pop("position_ids", None)
        target_1d = None
        ans_idx = -1
        gold_id = int(letter_ids[mcq["answer"]]) if (letter_ids is not None and mcq["answer"] in letter_ids) else -1

        if is_think and not for_generation:
            rationale = build_thinking_rationale(record, task, mcq=mcq, grounded=grounded_think)
            ans_letter = str(mcq["answer"]).strip().upper()
            full_target_str = f"<think>{rationale}</think>\nAnswer: {ans_letter}"
            full_ids = processor.tokenizer.encode(full_target_str, add_special_tokens=False)
            if len(full_ids) < 2:
                raise ValueError(f"Unexpected short thinking target tokenization: {full_ids}")
            ans_idx = len(full_ids) - 1
            target_list = list(full_ids) + ([int(eos_id)] if eos_id is not None else [])
            target_t = torch.tensor([target_list], dtype=inp["input_ids"].dtype)
            inp["input_ids"] = torch.cat([inp["input_ids"], target_t], dim=1)
            inp["attention_mask"] = torch.cat([inp["attention_mask"], torch.ones_like(target_t)], dim=1)
            for key in ("mm_token_type_ids", "token_type_ids"):
                if key in inp:
                    inp[key] = torch.cat([inp[key], inp[key].new_zeros(target_t.shape)], dim=1)
            target_1d = target_t[0]
        if record.get("_latent_op") is not None:
            inp["_latent_op"] = record["_latent_op"]

        prior_inp = encode_text_only_mcq(processor, mcq) if not for_generation else None
        items.append({
            "mcq_idx": idx,
            "record": record,
            "mcq": mcq,
            "task": task,
            "is_obj_task": task in ("Object Analysis", "Object Classification"),
            "is_defective": is_defective,
            "is_logical": record.get("anomaly_regime") == "logical",
            "is_latent_logical": bool(record.get("is_latent_logical", False)),
            "is_think": bool(is_think),
            "gold_id": gold_id,
            "target_1d": target_1d,
            "ans_idx": int(ans_idx),
            "inputs": inp,
            "prior_inputs": prior_inp,
        })
    return items


def verify_train_prefix_bit_exact(processor, sample_rows, letter_ids, grounded_think=False):
    """Startup self-check verifying prefix reuse matches full apply_chat_template bit-for-bit."""
    checked = 0
    for rec in sample_rows:
        if len(rec.get("mcqs", ())) < 2:
            continue
        flags = [False, True] + [False] * (len(rec["mcqs"]) - 2)
        fast = preprocess_record_mcqs(
            processor, rec, letter_ids=letter_ids, use_think_flags=flags,
            allow_prefix_cache=True, for_generation=False, grounded_think=grounded_think,
        )
        slow_inp, slow_tgt, slow_ans = encode_student_thinking(
            processor, rec, rec["mcqs"][1], device="cpu", grounded=grounded_think
        )
        fast_inp = fast[1]["inputs"]
        for key in ("input_ids", "attention_mask", "pixel_values", "image_grid_thw"):
            if key not in fast_inp or key not in slow_inp or not torch.equal(fast_inp[key], slow_inp[key]):
                return False
        if not torch.equal(fast[1]["target_1d"], slow_tgt) or fast[1]["ans_idx"] != slow_ans:
            return False
        checked += 1
        if checked >= 2:
            break
    return True


def split_qa_subbatches(qa_items, max_tokens):
    """Group QA items into sub-batches whose padded `B * max_seq_len` respects `max_tokens`."""
    if len(qa_items) <= 1 or max_tokens <= 0:
        return [qa_items] if qa_items else []
    batches = []
    cur = []
    cur_max = 0
    for it in qa_items:
        seq_l = int(it["inputs"]["input_ids"].shape[1])
        cand_max = max(cur_max, seq_l)
        if cur and (len(cur) + 1) * cand_max > max_tokens:
            batches.append(cur)
            cur = [it]
            cur_max = seq_l
        else:
            cur.append(it)
            cur_max = cand_max
    if cur:
        batches.append(cur)
    return batches


def prepare_training_job(
    proc,
    job,
    num_registers,
    placeholder_id,
    teacher_mode="visual_semantic",
    num_slots=1,
    include_full_query=False,
    letter_ids=None,
    allow_prefix_cache=True,
    grounded_think=False,
):
    """Worker entry point unpacking 6-tuple epoch job and preprocessing Teacher + Student MCQs on CPU."""
    rec, think_flags, need_t, build_t_inp, pres_prompt, cur_idx = job
    t_inp = (
        build_teacher_inputs(
            proc,
            rec,
            num_registers,
            placeholder_id,
            teacher_mode=teacher_mode,
            num_slots=int(num_slots),
            include_full_query=bool(include_full_query),
            device="cpu",
        )
        if build_t_inp
        else None
    )
    qas = preprocess_record_mcqs(
        proc,
        rec,
        letter_ids=letter_ids,
        use_think_flags=think_flags,
        allow_prefix_cache=allow_prefix_cache,
        for_generation=False,
        grounded_think=grounded_think,
    )
    return {
        "cursor": int(cur_idx),
        "record": rec,
        "qa_items": qas,
        "need_teacher": bool(need_t),
        "teacher_inputs": t_inp,
        "preserve_prompt": pres_prompt,
    }


def format_duration(seconds):
    """Format seconds into compact human-readable duration (e.g. '1h 12m', '4m 32s')."""
    seconds = max(0, int(round(float(seconds))))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h}h {m:02d}m"
    if m > 0:
        return f"{m}m {s:02d}s"
    return f"{s}s"


def format_step_line(step, total_steps, epoch, total_epochs, log_row, task_acc, elapsed_s, eta_s, mode):
    pct = 100.0 * step / max(1, total_steps)
    align_tag = f"fm={log_row['align_loss']:.3f}" if mode == "flow" else (
        f"mse={log_row['align_loss']:.3f}" if mode == "mse" else "align=off"
    )
    all_pairs = (
        ("AD", "Anomaly Detection"), ("DL", "Defect Localization"),
        ("DC", "Defect Classification"), ("DD", "Defect Description"),
        ("DA", "Defect Analysis"), ("OA", "Object Analysis"), ("OC", "Object Classification"),
    )
    parts = []
    for short, full in all_pairs:
        val = task_acc.get(full)
        if val is not None:
            parts.append(f"{short}:{val:3.0f}%")
        elif short in ("AD", "DL", "DC", "DD"):
            parts.append(f"{short}:-- ")
    acc_str = " ".join(parts)
    anti_str = (
        f"kl={log_row.get('kl_loss', 0.0):.3f}"
        + (f", plat={log_row['plat_loss']:.3f}" if log_row.get("plat_loss", 0.0) > 0 else "")
        + (f", spat={log_row['spat_loss']:.3f}" if log_row.get("spat_loss", 0.0) > 0 else "")
        + (f", pkl={log_row['prior_kl_loss']:.3f}" if log_row.get("prior_kl_loss", 0.0) > 0 else "")
        + (f", anti={log_row['anti_loss']:.3f}" if log_row.get("anti_loss", 0.0) > 0 else "")
        + f" | erank={log_row.get('erank', 0.0):.1f}"
    )
    return (
        f"[Step {step:4d}/{total_steps} ({pct:5.1f}%) | Ep {epoch + 1}/{total_epochs}] "
        f"loss={log_row['loss']:.3f} (qa={log_row['qa_loss']:.3f}, {align_tag}, {anti_str}) | "
        f"tr {acc_str} | norm={log_row['transport_norm']:.3f} | grad={log_row['grad_norm']:.2f} | "
        f"lr={log_row['lr']:.1e} | {log_row['seconds']:.1f}s/st | {format_duration(elapsed_s)} | ETA {format_duration(eta_s)}"
    )


def format_val_block(step, total_steps, val_sc, base_sc, best_val, is_new_best, eval_seconds, label="VALIDATION"):
    def _delta(key):
        if base_sc is None or key not in base_sc or math.isnan(base_sc[key]) or math.isnan(val_sc.get(key, float("nan"))):
            return ""
        return f"({val_sc[key] - base_sc[key]:+5.1f})"

    n_norm = val_sc.get("transport_norm_normal", 0.0)
    d_norm = val_sc.get("transport_norm_defective", 0.0)
    ratio = d_norm / max(1e-6, n_norm) if n_norm > 0 else 0.0
    star = "  <<< NEW BEST!" if is_new_best else ""
    has_7 = any(
        t in val_sc and not math.isnan(val_sc[t])
        for t in ("Defect Analysis", "Object Analysis", "Object Classification")
    )
    lines = [
        "=" * 112,
        f"  {label} @ Step {step}/{total_steps} ({eval_seconds:.1f}s){star}",
        "-" * 112,
    ]
    if has_7:
        cols = (
            ("AD", "Anomaly Detection"), ("DL", "Defect Localization"),
            ("DC", "Defect Classification"), ("DD", "Defect Description"),
            ("DA", "Defect Analysis"), ("OA", "Object Analysis"),
            ("OC", "Object Classification"), ("Macro7", "Macro Avg"),
        )
        hdr = " | ".join(f"{s:^11s}" for s, _ in cols)
        vals = " | ".join(
            f"{val_sc.get(k, float('nan')):5.1f}{_delta(k):>6s}"
            if not math.isnan(val_sc.get(k, float("nan"))) else f"{'--':^11s}"
            for _, k in cols
        )
        lines.append(f"  {hdr}")
        lines.append(f"  {vals}")
    else:
        lines.append("  Task    |    AD          |    DL          |    DC          |    DD          |   Macro")
        lines.append(
            f"  Score   | {val_sc['Anomaly Detection']:5.2f}% {_delta('Anomaly Detection'):>7s} "
            f"| {val_sc['Defect Localization']:5.2f}% {_delta('Defect Localization'):>7s} "
            f"| {val_sc['Defect Classification']:5.2f}% {_delta('Defect Classification'):>7s} "
            f"| {val_sc['Defect Description']:5.2f}% {_delta('Defect Description'):>7s} "
            f"| {val_sc['Macro Avg']:5.2f}% {_delta('Macro Avg'):>7s}"
        )
    ad_n = val_sc.get("AD_normal", float("nan"))
    ad_d = val_sc.get("AD_defective", float("nan"))
    log_ad = val_sc.get("AD_logical", float("nan"))
    log_str = f", logical={log_ad:.1f}%" if not math.isnan(log_ad) else ""
    lines.append(
        f"  Detail  | AD(norm={ad_n:.1f}%, def={ad_d:.1f}%{log_str}) | Best Macro={best_val:.2f}%"
    )
    gate_str = (
        f" | Gate(def={val_sc.get('gate_def', 1.0):.2f}, obj={val_sc.get('gate_obj', 1.0):.2f})"
        if ("gate_def" in val_sc or "gate_obj" in val_sc)
        else ""
    )
    lines.append(
        f"  Geom    | Norm(norm={n_norm:.4f}, def={d_norm:.4f}, {ratio:.2f}x){gate_str} | "
        f"ObjKL={val_sc.get('obj_kl', 0.0):.4f} | erank={val_sc.get('erank', 0.0):.1f}"
    )
    if val_sc.get("patch_dl_n"):
        lines.append(
            f"  Patch   | DL n={val_sc['patch_dl_n']} | grid9={val_sc['patch_grid9']:.2%} | "
            f"Box IoU={val_sc['patch_iou']:.4f} | map TV={val_sc['patch_tv']:.4f} | "
            f"fallback={val_sc['patch_fallback']:.2%}"
        )
    lines.append("=" * 112)
    return "\n".join(lines)


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("static", "mse", "flow"))
    parser.add_argument("--base", type=Path, default=Path("models/Qwen3-VL-8B-Instruct"))
    parser.add_argument("--data-dir", type=Path, default=Path("runs/flowreg-v3/data"))
    parser.add_argument("--out", type=Path, default=None,
                        help="Output dir (default: <data-dir>/../<mode>-L<layer>-K<K>[-L0C][-LoRA<r>])")
    parser.add_argument("--layer-idx", type=int, default=4)
    parser.add_argument("--num-registers", type=int, default=24,
                        help="K=24 adaptively resampled full-evidence registers (zero pad/truncation loss)")
    parser.add_argument("--num-slots", type=int, default=1, help="1 = full rich_evidence adaptive resampling (v3 default)")
    parser.add_argument("--flow-dim", type=int, default=1024)
    parser.add_argument("--num-blocks", type=int, default=4)
    parser.add_argument("--num-heads", type=int, default=8)
    parser.add_argument("--ode-steps", type=int, default=4)
    parser.add_argument("--solver", choices=SOLVERS, default="euler")
    parser.add_argument("--flow-source", choices=SOURCES, default="bridge")
    parser.add_argument("--noise-sigma", type=float, default=0.35,
                        help="Bridge source noise scale (0.35 prevents x_t shortcut attenuation under NullEqFM)")
    parser.add_argument("--teacher-mode", choices=("register_aligned", "visual_semantic", "visual_only"), default="visual_semantic")
    parser.add_argument("--grounded-flow", action="store_true", default=False,
                        help="Unified 4-Pillar Platonic Spatial-Zoom FlowReg preset: DeepStack Multi-Scale L0 + Self-Context & Spatial-Mass + Mid-ODE SpatialApertureHead + Platonic 3-Subspace Alignment")
    parser.add_argument("--platonic-flow", action="store_true", default=False,
                        help="Explicit alias for the 4-Pillar Platonic Multi-Scale Spatial-Zoom FlowReg preset")

    # Universal task-agnostic & class-agnostic FlowReg architecture switches
    parser.add_argument("--deepstack-l0", dest="deepstack_l0", action="store_true", default=False,
                        help="Capture Qwen3-VL ViT DeepStack multi-scale visual features and fuse into L0 comparison & fine stream")
    parser.add_argument("--no-deepstack-l0", dest="deepstack_l0", action="store_false")
    parser.add_argument("--self-context-l0", dest="self_context_l0", action="store_true", default=False,
                        help="Radius-excluded intra-query local self-contextual innovation (cancels cross-SKU brand clashes)")
    parser.add_argument("--no-self-context-l0", dest="self_context_l0", action="store_false")
    parser.add_argument("--spatial-mass-l0", dest="spatial_mass_l0", action="store_true", default=False,
                        help="Bidirectional 2D optimal-transport centroid shift inside MassL0 (detects zero-count part swaps)")
    parser.add_argument("--no-spatial-mass-l0", dest="spatial_mass_l0", action="store_false")
    parser.add_argument("--platonic-subspaces", dest="platonic_subspaces", action="store_true", default=False,
                        help="Partition K registers into (R_eq, R_sp, R_mo) with mid-depth SpatialApertureHead progressive zoom")
    parser.add_argument("--no-platonic-subspaces", dest="platonic_subspaces", action="store_false")
    parser.add_argument("--patch-contribution", action="store_true",
                        help="Use a shared patch contribution map for the spatial box and morphology read.")
    parser.add_argument("--patch-delta", action="store_true",
                        help="Use the Flow density for region supervision and write only the change in spatial contrast after Layer 4.")
    parser.add_argument("--paired-scatter", action="store_true",
                        help="Use one scatter map per Spatial/Morphology pair and a pooled map for the box.")
    parser.add_argument("--use-l0-comparison", dest="use_l0_comparison", action="store_true", default=True)
    parser.add_argument("--no-l0-comparison", dest="use_l0_comparison", action="store_false")
    parser.add_argument("--robust-snr-l0", dest="robust_snr_l0", action="store_true", default=True,
                        help="Outlier-centered median-MAD SNR gating on Query->Ref L0 residual")
    parser.add_argument("--no-robust-snr-l0", dest="robust_snr_l0", action="store_false")
    parser.add_argument("--max-transport-ratio", type=float, default=1.15,
                        help="Calibrated Trust-Ball bound ||Delta R||_rms < ratio * ||R_0||_rms (~0.48 RMS; preserves erank>3 while blocking sinks)")
    parser.add_argument("--null-eq-flow", dest="null_eq_flow", action="store_true", default=True,
                        help="Null-Equilibrium Flow Matching: supervise normal images toward R_1* = R_0 (u_target = 0) inside L_FM")
    parser.add_argument("--no-null-eq-flow", dest="null_eq_flow", action="store_false")
    parser.add_argument("--bidirectional-l0", dest="bidirectional_l0", action="store_true", default=False,
                        help="Symmetric reverse Ref->Query L0 path (now protected by Robust-SNR outlier gate)")
    parser.add_argument("--no-bidirectional-l0", dest="bidirectional_l0", action="store_false")
    parser.add_argument("--mass-l0", dest="mass_l0", action="store_true", default=False,
                        help="Viewpoint-invariant L0 attention mass-conservation heads for missing/extra component counts")
    parser.add_argument("--no-mass-l0", dest="mass_l0", action="store_false")
    parser.add_argument("--pos2d", dest="pos2d", action="store_true", default=False,
                        help="Inject 2D multiscale Fourier patch coordinates (u, v) into Layer-4 RegisterVelocityNet")
    parser.add_argument("--no-pos2d", dest="pos2d", action="store_false")
    parser.add_argument("--grounded-think", dest="grounded_think", action="store_true", default=False,
                        help="Compact ~35-token Box + Cue + Verdict <think> deductive format")
    parser.add_argument("--no-grounded-think", dest="grounded_think", action="store_false")
    parser.add_argument("--latent-logical-prob", type=float, default=0.0,
                        help="Fraction of paired normal training episodes converted to seam-free post-ViT latent count/missing anomalies")
    parser.add_argument("--intra-cat-ref-prob", type=float, default=0.0,
                        help="Per-epoch probability of re-pairing query with another intact normal reference from the SAME (source, category) across views/instances (0 external data)")
    parser.add_argument("--spatial-l0", dest="spatial_l0", action="store_true", default=False,
                        help="Optional 2D coordinate L0 term (default False to preserve 3D viewpoint rotation invariance)")
    parser.add_argument("--no-spatial-l0", dest="spatial_l0", action="store_false")
    parser.add_argument("--query-readout", dest="query_readout", action="store_true", default=False,
                        help="Optional Layer-l post-ODE prompt readout (default False to avoid option-text shortcut)")
    parser.add_argument("--no-query-readout", dest="query_readout", action="store_false")
    parser.add_argument("--multi-scale-teacher", dest="multi_scale_teacher", action="store_true", default=True,
                        help="Provide both full query image and zoomed crop to frozen Teacher R* to preserve defect scale")
    parser.add_argument("--no-multi-scale-teacher", dest="multi_scale_teacher", action="store_false")
    parser.add_argument("--prompt-cross-attn", dest="prompt_cross_attn", action="store_true", default=False,
                        help="Optional in-ODE prompt cross-attn (default False)")
    parser.add_argument("--no-prompt-cross-attn", dest="prompt_cross_attn", action="store_false")
    parser.add_argument("--saliency-topk", type=int, default=0,
                        help="Optional hard Top-K patch mask (default 0=off to avoid truncating large anomalies)")
    parser.add_argument("--condition-on-question", dest="condition_on_question", action="store_true", default=False)
    parser.add_argument("--no-condition-on-question", dest="condition_on_question", action="store_false")
    parser.add_argument("--use-gate", dest="use_gate", action="store_true", default=False)
    parser.add_argument("--no-gate", dest="use_gate", action="store_false")
    parser.add_argument("--null-normal-flow", dest="null_normal_flow", action="store_true", default=False)
    parser.add_argument("--no-null-normal-flow", dest="null_normal_flow", action="store_false")
    parser.add_argument("--v1-compat", action="store_true", help="Reproduce v1 exactly")
    parser.add_argument("--v2-compat", action="store_true", help="Reproduce v2 settings exactly")
    parser.add_argument("--v3-compat", action="store_true", help="Reproduce v3 settings exactly")

    # Co-Adapted Upper-Decoder LoRA (default r=16 on layers >= 5; ViT & Layers 0..4 stay 100% frozen!)
    parser.add_argument("--lora-r", type=int, default=16,
                        help="Upper-decoder LoRA rank on layers >= lora-start-layer (0 = 100%% frozen ablation)")
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-start-layer", type=int, default=5)
    parser.add_argument("--lora-lr", type=float, default=3e-5)

    # Training-only auxiliary evidence readout (0.35 recovers dense 70-token DD/OA representation; 100% 1-token Direct eval!)
    parser.add_argument("--think-prob", type=float, default=0.35,
                        help="Training-only auxiliary <think> evidence readout prob (eval stays 1-token Direct)")
    parser.add_argument("--lambda-ev", type=float, default=0.35,
                        help="Weight on <think> rationale CE when think-prob > 0")
    parser.add_argument("--val-think-images", type=int, default=0,
                        help="Stratified val images for Thinking evaluation (0 = skip slow Thinking val)")

    # Principled Objective: Phrase+Concept LOO LA-CE + Null-Equilibrium FM + Universal Multimodal Trust-Region KL
    parser.add_argument("--uniform-loss", dest="uniform_loss", action="store_true", default=True,
                        help="Identical unit task weight (1.0) across all 7 tasks")
    parser.add_argument("--no-uniform-loss", dest="uniform_loss", action="store_false")
    parser.add_argument("--logit-adjust-tau", type=float, default=1.0,
                        help="Menon et al. (ICLR 2021) Leave-One-Out Prior-Neutral Logit Adjustment temperature (0=off)")
    parser.add_argument("--logit-adjust-alpha", type=float, default=8.0,
                        help="Dirichlet smoothing concentration centered at uniform 1/M chance for LOO option prior")
    parser.add_argument("--balance-ad-prior", dest="balance_ad_prior", action="store_true", default=False,
                        help="Optional loss-weight AD balance (False when logit-adjust-tau > 0 already calibrates AD in logit space)")
    parser.add_argument("--no-balance-ad-prior", dest="balance_ad_prior", action="store_false")
    parser.add_argument("--universal-kl", dest="universal_kl", action="store_true", default=True,
                        help="Apply multimodal trust-region KL(p_base || p_theta) uniformly across ALL 7 tasks")
    parser.add_argument("--no-universal-kl", dest="universal_kl", action="store_false")
    parser.add_argument("--focal-gamma", type=float, default=0.0,
                        help="Optional Focal CE exponent (0.0 = full-gradient Cross-Entropy)")
    parser.add_argument("--lambda-align", type=float, default=1.0)
    parser.add_argument("--lambda-prior-kl", type=float, default=0.0,
                        help="Optional Null-Visual text-only KL (default 0.0; covered cleanly by universal-kl)")
    parser.add_argument("--lambda-kl", type=float, default=0.18,
                        help="Unified multimodal trust-region KL weight across all 7 tasks (calibrated ObjKL ~0.11)")
    parser.add_argument("--lambda-gate", type=float, default=0.0)
    parser.add_argument("--lambda-null", type=float, default=0.0)
    parser.add_argument("--lambda-ortho", type=float, default=0.0)
    parser.add_argument("--lambda-disp", type=float, default=0.0)
    parser.add_argument("--disp-margin", type=float, default=0.25)
    parser.add_argument("--lambda-platonic", type=float, default=0.0,
                        help="Platonic 3-Subspace Directional + Relational Neighborhood KL + Token Gram Matching loss weight")
    parser.add_argument("--lambda-spatial", type=float, default=0.0,
                        help="Mid-ODE SpatialApertureHead supervision weight (Presence BCE + Box L1/GIoU + 3x3 Region CE)")
    parser.add_argument("--preserve-prob", type=float, default=0.0,
                        help="Legacy v2 open-ended KL pass (0.0)")

    # Optimization, schedule & B300 High-Throughput Engine
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--max-steps", type=int, default=0, help="0 = full epochs")
    parser.add_argument("--grad-accum", type=int, default=12, help="Images per optimizer step")
    parser.add_argument("--micro-batch-images", type=int, default=3,
                        help="Images batched together per GPU forward/backward on B300 (~12-14 Direct QAs/call)")
    parser.add_argument("--max-micro-tokens", type=int, default=24576,
                        help="Dynamic padded token budget B*L per GPU sub-batch (~155/268 GiB on B300 in Direct mode)")
    parser.add_argument("--workers", type=int, default=6,
                        help="Lock-free background CPU image/tokenizer prefetch threads")
    parser.add_argument("--prefetch", type=int, default=12,
                        help="Preprocessed images buffered ahead in CPU RAM queue")
    parser.add_argument("--cache-teacher", dest="cache_teacher", action="store_true", default=True,
                        help="Cache frozen Layer-4 Teacher targets in CPU RAM (~1.0 GB for 5,180 imgs)")
    parser.add_argument("--no-cache-teacher", dest="cache_teacher", action="store_false")
    parser.add_argument("--stratified-fm", dest="stratified_fm", action="store_true", default=True,
                        help="Supervise M stratified Flow Matching timesteps across each image's M MCQs")
    parser.add_argument("--no-stratified-fm", dest="stratified_fm", action="store_false")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-pixels", type=int, default=1048576)
    parser.add_argument("--log-every", type=int, default=5, help="Print readable summary every N steps")
    parser.add_argument("--eval-every", type=int, default=150, help="Optimizer steps between val evals")
    parser.add_argument("--val-max-images", type=int, default=300)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args(argv)

    if args.v1_compat:
        args.noise_sigma = 0.05
        args.use_l0_comparison = False
        args.robust_snr_l0 = False
        args.max_transport_ratio = 0.0
        args.null_eq_flow = False
        args.bidirectional_l0 = False
        args.mass_l0 = False
        args.spatial_l0 = False
        args.query_readout = False
        args.multi_scale_teacher = False
        args.prompt_cross_attn = False
        args.saliency_topk = 0
        args.condition_on_question = False
        args.use_gate = False
        args.num_slots = 1
        args.null_normal_flow = False
        args.lora_r = 0
        args.think_prob = 0.0
        args.uniform_loss = True
        args.logit_adjust_tau = 0.0
        args.balance_ad_prior = False
        args.universal_kl = False
        args.focal_gamma = 0.0
        args.lambda_prior_kl = 0.0
        args.lambda_kl = 0.0
        args.lambda_gate = 0.0
        args.lambda_null = 0.0
        args.lambda_ortho = 0.0
        args.lambda_disp = 0.0
        args.deepstack_l0 = False
        args.self_context_l0 = False
        args.spatial_mass_l0 = False
        args.platonic_subspaces = False
        args.lambda_platonic = 0.0
        args.lambda_spatial = 0.0
        args.preserve_prob = 0.0
    elif args.v2_compat:
        args.noise_sigma = 0.05
        args.use_l0_comparison = False
        args.robust_snr_l0 = False
        args.max_transport_ratio = 0.0
        args.null_eq_flow = False
        args.bidirectional_l0 = False
        args.mass_l0 = False
        args.spatial_l0 = False
        args.query_readout = False
        args.multi_scale_teacher = False
        args.prompt_cross_attn = False
        args.saliency_topk = 0
        args.condition_on_question = True
        args.use_gate = True
        args.num_slots = 4
        args.null_normal_flow = True
        args.lora_r = 0
        args.think_prob = 0.0
        args.uniform_loss = True
        args.logit_adjust_tau = 0.0
        args.balance_ad_prior = False
        args.universal_kl = False
        args.focal_gamma = 0.0
        args.lambda_prior_kl = 0.0
        args.lambda_kl = 0.5
        args.lambda_gate = 0.15
        args.lambda_null = 0.15
        args.lambda_ortho = 0.25
        args.lambda_disp = 0.25
        args.deepstack_l0 = False
        args.self_context_l0 = False
        args.spatial_mass_l0 = False
        args.platonic_subspaces = False
        args.lambda_platonic = 0.0
        args.lambda_spatial = 0.0
        args.preserve_prob = 0.5
    elif args.v3_compat:
        args.noise_sigma = 0.05
        args.use_l0_comparison = True
        args.robust_snr_l0 = False
        args.max_transport_ratio = 0.0
        args.null_eq_flow = False
        args.bidirectional_l0 = False
        args.mass_l0 = False
        args.pos2d = False
        args.grounded_think = False
        args.latent_logical_prob = 0.0
        args.spatial_l0 = False
        args.query_readout = False
        args.multi_scale_teacher = False
        args.prompt_cross_attn = False
        args.saliency_topk = 0
        args.condition_on_question = False
        args.use_gate = False
        args.num_slots = 1
        args.null_normal_flow = False
        args.think_prob = 0.60
        args.val_think_images = 72
        args.uniform_loss = False
        args.logit_adjust_tau = 0.0
        args.balance_ad_prior = True
        args.universal_kl = False
        args.focal_gamma = 0.0
        args.lambda_prior_kl = 0.0
        args.lambda_kl = 0.35
        args.deepstack_l0 = False
        args.self_context_l0 = False
        args.spatial_mass_l0 = False
        args.platonic_subspaces = False
        args.lambda_platonic = 0.0
        args.lambda_spatial = 0.0
    elif args.grounded_flow or args.platonic_flow:
        # Confound-Free Unified 4-Pillar Platonic Multi-Scale Spatial-Zoom FlowReg:
        # DeepStack Multi-Scale L0 + Self-Context & Spatial-Mass + Mid-ODE SpatialApertureHead + Platonic 3-Subspace Alignment
        explicit_cli = {tok.split("=")[0] for tok in (sys.argv[1:] if argv is None else argv) if tok.startswith("--")}
        args.grounded_flow = True
        args.use_l0_comparison = True
        args.robust_snr_l0 = True
        args.bidirectional_l0 = True
        args.mass_l0 = True
        args.pos2d = True
        if "--no-deepstack-l0" not in explicit_cli:
            args.deepstack_l0 = True
        if "--no-self-context-l0" not in explicit_cli:
            args.self_context_l0 = True
        if "--no-spatial-mass-l0" not in explicit_cli:
            args.spatial_mass_l0 = True
        if "--no-platonic-subspaces" not in explicit_cli:
            args.platonic_subspaces = True
        if "--lambda-platonic" not in explicit_cli:
            args.lambda_platonic = 0.30
        if "--lambda-spatial" not in explicit_cli:
            args.lambda_spatial = 0.35
        if "--saliency-topk" not in explicit_cli:
            args.saliency_topk = 0
        if "--teacher-mode" not in explicit_cli:
            args.teacher_mode = "register_aligned"
        if "--no-query-readout" not in explicit_cli and "--query-readout" not in explicit_cli:
            args.query_readout = False
        if "--intra-cat-ref-prob" not in explicit_cli:
            args.intra_cat_ref_prob = 0.75
        if "--no-multi-scale-teacher" not in explicit_cli:
            args.multi_scale_teacher = True
        if "--no-grounded-think" not in explicit_cli:
            args.grounded_think = True
        if "--latent-logical-prob" not in explicit_cli:
            args.latent_logical_prob = 0.20
        if "--think-prob" not in explicit_cli:
            args.think_prob = 0.35
        if "--val-think-images" not in explicit_cli:
            args.val_think_images = 72
        if "--lambda-kl" not in explicit_cli:
            args.lambda_kl = 0.22
        if "--max-pixels" not in explicit_cli:
            args.max_pixels = 1003520

    if args.prompt_cross_attn:
        args.condition_on_question = True

    if args.patch_delta:
        args.paired_scatter = True
    if args.paired_scatter:
        args.patch_contribution = True
    if args.patch_contribution:
        try:
            validate_patch_contribution(**vars(args))
        except ValueError as exc:
            parser.error(str(exc))
    if args.out is None:
        tag = f"{args.mode}-L{args.layer_idx}-K{args.num_registers}"
        if args.use_l0_comparison:
            if args.spatial_l0 and args.bidirectional_l0:
                tag += "-GeoL0"
            elif args.bidirectional_l0 and args.robust_snr_l0 and args.mass_l0:
                tag += "-BiSNRMassL0"
            elif args.bidirectional_l0 and args.robust_snr_l0:
                tag += "-BiSNRL0"
            elif args.bidirectional_l0:
                tag += "-BiL0"
            elif args.robust_snr_l0:
                tag += "-SNRL0"
            else:
                tag += "-L0C"
        if getattr(args, "pos2d", False):
            tag += "-Pos2D"
        if getattr(args, "grounded_think", False):
            tag += "-GThink"
            if args.mass_l0 and not args.bidirectional_l0:
                tag += "-MassL0"
        if getattr(args, "platonic_subspaces", False) or getattr(args, "deepstack_l0", False):
            tag += "-PlatZoom"
        if args.null_eq_flow:
            tag += "-NullFM"
        if abs(args.noise_sigma - 0.05) > 1e-6:
            tag += f"-S{int(round(100 * args.noise_sigma))}"
        if args.max_transport_ratio > 0.0:
            tag += f"-TB{int(round(100 * args.max_transport_ratio))}"
        if args.logit_adjust_tau > 0.0:
            tag += "-LA"
        if args.think_prob > 0.0 and not args.v3_compat:
            tag += f"-Th{int(round(100 * args.think_prob))}"
        if args.query_readout:
            tag += "-QRead"
        if args.prompt_cross_attn:
            tag += f"-PK{args.saliency_topk}" if args.saliency_topk > 0 else "-PAttn"
        elif args.saliency_topk > 0:
            tag += f"-TopK{args.saliency_topk}"
        if args.use_gate and args.num_slots > 1:
            tag += f"-S{args.num_slots}G"
        if args.lora_r > 0:
            tag += f"-LoRA{args.lora_r}"
        suffix = "-paired-scatter" if args.paired_scatter else "-patch" if args.patch_contribution else ""
        if args.patch_delta:
            suffix = "-patch-delta"
        args.out = args.data_dir.parent / (tag + suffix)
    if args.mode == "static":
        args.lambda_align = 0.0
    if (
        args.grad_accum < 1
        or args.micro_batch_images < 1
        or args.epochs < 1
        or args.lr <= 0
        or args.num_registers < 1
        or args.log_every < 1
    ):
        parser.error("Invalid training hyperparameters")
    return args


def write_json(path, payload):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def save_checkpoint(path, flowreg: FlowRegModule, optimizer=None, step=0, epoch=0, image_cursor=0, best_val=-1.0, base_model=None):
    tmp = Path(tempfile.mkdtemp(prefix=".writing-", dir=path.parent))
    flowreg.save_pretrained(tmp)
    if base_model is not None and hasattr(base_model, "peft_config"):
        base_model.save_pretrained(tmp / "lora_adapter")
    if optimizer is not None:
        torch.save(
            dict(
                optimizer=optimizer.state_dict(),
                step=step,
                epoch=epoch,
                image_cursor=image_cursor,
                best_val=best_val,
                cpu_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
                python_rng=random.getstate(),
            ),
            tmp / "trainer.pt",
        )
    if path.exists():
        shutil.rmtree(path)
    tmp.rename(path)


def lr_multiplier(step, total_steps, warmup_steps):
    if total_steps <= 0:
        return 1.0
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    progress = min(1.0, max(0.0, (step - warmup_steps) / max(1, total_steps - warmup_steps)))
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))


def _make_pbar(total, initial=0, desc="", unit="step", leave=True):
    try:
        from tqdm import tqdm
        return tqdm(
            total=total,
            initial=initial,
            desc=desc,
            unit=unit,
            dynamic_ncols=True,
            leave=leave,
            disable=not sys.stderr.isatty(),
        )
    except Exception:
        return None


def _base_no_adapter_ctx(base_model):
    if hasattr(base_model, "disable_adapter"):
        return base_model.disable_adapter()
    return nullcontext()


def _iter_preprocessed_records(jobs, master_processor, workers, prefetch, worker_fn):
    """Bounded sliding-window multi-threaded CPU prefetcher using lock-free thread-local processors."""
    if not jobs:
        return
    if workers <= 1 or len(jobs) <= 1:
        for job in jobs:
            yield worker_fn(master_processor, job)
        return

    tls = threading.local()
    max_in_flight = max(int(workers) * 2, int(prefetch))
    out_q = Queue(maxsize=max(2, int(prefetch)))
    stop_evt = threading.Event()
    sentinel = object()

    def _run_one(job_payload):
        proc = getattr(tls, "proc", None)
        if proc is None:
            proc = copy.deepcopy(master_processor)
            tls.proc = proc
        return worker_fn(proc, job_payload)

    def _producer():
        from collections import deque
        pending = deque()
        job_iter = iter(jobs)
        exhausted = False
        try:
            with ThreadPoolExecutor(max_workers=int(workers)) as pool:
                while not stop_evt.is_set():
                    while not exhausted and len(pending) < max_in_flight and not stop_evt.is_set():
                        try:
                            nxt = next(job_iter)
                        except StopIteration:
                            exhausted = True
                            break
                        pending.append(pool.submit(_run_one, nxt))
                    if not pending:
                        break
                    fut = pending.popleft()
                    res = fut.result()
                    out_q.put((True, res))
        except BaseException as exc:
            out_q.put((False, exc))
        finally:
            out_q.put((True, sentinel))

    feeder = threading.Thread(target=_producer, daemon=True)
    feeder.start()
    try:
        while True:
            ok, payload = out_q.get()
            if not ok:
                raise payload
            if payload is sentinel:
                break
            yield payload
    finally:
        stop_evt.set()


def _validation_patch_stats(sp, record):
    """External DL only, after decoding. These fields do not enter model selection."""
    box = record.get("bbox_norm")
    region = resolve_region_9_index(record.get("location"), box)
    if region is None or not isinstance(box, (tuple, list)) or len(box) != 4:
        return None
    gt = sp["box_xyxy"].new_tensor([float(v) for v in box], dtype=torch.float32)
    if max(abs(float(v)) for v in box) > 1.5:
        gt = gt / 1000.
    pred = sp["box_xyxy"].float()
    area_gt = (gt[2:] - gt[:2]).clamp_min(0).prod()
    area_pred = (pred[2:] - pred[:2]).clamp_min(0).prod()
    overlap = (gt[2:].minimum(pred[2:]) - gt[:2].maximum(pred[:2])).clamp_min(0).prod()
    iou = overlap / (area_pred + area_gt - overlap).clamp_min(1e-12)
    grid_ok = sp["grid_logits"].argmax() == region
    tv = .5 * (sp["patch_map"] - sp["patch_prior"]).abs().sum()
    return torch.stack((grid_ok.float(), iou, tv, sp["patch_fallback"].float()))


@torch.inference_mode()
def evaluate_validation(
    wrapper,
    processor,
    val_subset,
    letter_ids,
    device,
    desc="Val",
    num_obj_probes=32,
    workers=4,
    allow_prefix_cache=True,
    val_batch_images=8,
    max_batch_tokens=98304,
):
    wrapper.flowreg.eval()
    wrapper.base_model.eval()
    num_slots = int(wrapper.flowreg.config.get("num_slots", 1))
    pad_id = processor.tokenizer.pad_token_id
    if pad_id is None:
        pad_id = processor.tokenizer.eos_token_id

    records = []
    norms = {False: [], True: []}
    logical_ad, logical_dc = [], []
    patch_stats = []
    gate_defs, eranks, slot_coss = [], [], []
    obj_kls, gate_objs = [], []
    obj_probe_queue = []
    has_obj_mcqs = any(
        mcq["task"] in ("Object Analysis", "Object Classification")
        for rec in val_subset for mcq in rec["mcqs"]
    )

    def _prep_val(proc, rec):
        return rec, preprocess_record_mcqs(
            proc, rec, letter_ids=letter_ids,
            use_think_flags=[False] * len(rec["mcqs"]),
            allow_prefix_cache=allow_prefix_cache,
            for_generation=False,
        )

    def _eval_val_subbatch(sub_items):
        if not sub_items:
            return
        batch_cpu = collate_left_padded(sub_items, pad_id)
        batch_gpu = {k: v.to(device, non_blocking=True) for k, v in batch_cpu.items()}
        out = ctx = None
        oom_hit = False
        try:
            out, ctx, _ = wrapper.forward_with_registers(batch_gpu, use_cache=False, logits_to_keep=1)
        except torch.cuda.OutOfMemoryError:
            if len(sub_items) == 1:
                raise
            oom_hit = True

        if oom_hit:
            out = ctx = batch_gpu = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            mid = len(sub_items) // 2
            _eval_val_subbatch(sub_items[:mid])
            _eval_val_subbatch(sub_items[mid:])
            return

        delta_all = ctx.get("delta_tensor")
        gate_all = ctx.get("gate_tensor")
        for b, it in enumerate(sub_items):
            mcq = it["mcq"]
            flow_logits = out.logits[b, -1].float()
            pred = predict_option_letter(flow_logits, mcq["options"], letter_ids)
            ok = (pred == mcq["answer"])
            is_def = it["is_defective"]
            records.append((mcq["task"], is_def, ok))
            if wrapper.flowreg.config.get("patch_delta") and mcq["task"] == "Defect Localization":
                row = _validation_patch_stats(slice_spatial_prediction(ctx["spatial_pred"], b), it["record"])
                if row is not None:
                    patch_stats.append(row)
            if it["is_logical"]:
                if mcq["task"] == "Anomaly Detection":
                    logical_ad.append(int(ok))
                elif mcq["task"] == "Defect Classification":
                    logical_dc.append(int(ok))

            gate_b = float(gate_all[b : b + 1].mean().item()) if gate_all is not None else 1.0
            if mcq["task"] == "Anomaly Detection":
                if delta_all is not None:
                    delta_b = delta_all[b : b + 1]
                    norm_b = float(delta_b.detach().pow(2).mean().sqrt().item())
                else:
                    delta_b = None
                    norm_b = float(ctx.get("transport_norm", 0.0))
                norms[is_def].append(norm_b)
                if is_def:
                    gate_defs.append(gate_b)
                    if delta_b is not None:
                        eranks.append(compute_effective_rank(delta_b))
                        _, scos = compute_slot_orthogonality_loss(delta_b, num_slots=num_slots)
                        slot_coss.append(scos)
            elif it["is_obj_task"] and len(obj_probe_queue) < num_obj_probes:
                obj_probe_queue.append((it, flow_logits.detach(), gate_b))

    pbar = _make_pbar(len(val_subset), desc=desc, unit="img", leave=False)
    pending_items = []
    pending_imgs = 0
    stream = _iter_preprocessed_records(
        val_subset, processor, workers=workers, prefetch=max(4, val_batch_images * 2), worker_fn=_prep_val
    )
    for _rec, rec_items in stream:
        pending_items.extend(rec_items)
        pending_imgs += 1
        if pending_imgs >= val_batch_images:
            for sub in split_qa_subbatches(pending_items, max_batch_tokens):
                _eval_val_subbatch(sub)
            if pbar is not None:
                pbar.update(pending_imgs)
            pending_items = []
            pending_imgs = 0
    if pending_items:
        for sub in split_qa_subbatches(pending_items, max_batch_tokens):
            _eval_val_subbatch(sub)
        if pbar is not None:
            pbar.update(pending_imgs)
    if pbar is not None:
        pbar.close()

    # Batched base_model KL evaluation on collected OA/OC MCQ probes
    if obj_probe_queue:
        probe_items = [x[0] for x in obj_probe_queue]
        probe_flow_logits = [x[1] for x in obj_probe_queue]
        probe_gates = [x[2] for x in obj_probe_queue]
        cursor_p = 0
        for sub in split_qa_subbatches(probe_items, max_batch_tokens):
            n_sub = len(sub)
            b_cpu = collate_left_padded(sub, pad_id)
            b_gpu = {k: v.to(device, non_blocking=True) for k, v in b_cpu.items()}
            with _base_no_adapter_ctx(wrapper.base_model):
                base_out = wrapper.base_model(**b_gpu, use_cache=False, logits_to_keep=1).logits
            for j in range(n_sub):
                f_log = probe_flow_logits[cursor_p + j]
                b_log = base_out[j, -1].float()
                kl = F.kl_div(
                    F.log_softmax(f_log.unsqueeze(0), dim=-1),
                    F.softmax(b_log.unsqueeze(0), dim=-1),
                    reduction="batchmean",
                ).item()
                obj_kls.append(float(kl))
                gate_objs.append(float(probe_gates[cursor_p + j]))
            cursor_p += n_sub

    # Fallback to legacy open-ended object probes ONLY on 4-task v1/v2 data lacking OA/OC MCQs
    if not has_obj_mcqs:
        probe_imgs = val_subset[:min(num_obj_probes, len(val_subset))]
        for idx_p, record in enumerate(probe_imgs):
            prompt = OBJECT_PRESERVATION_PROMPTS[idx_p % len(OBJECT_PRESERVATION_PROMPTS)]
            o_inputs = encode_object_probe(processor, record, prompt, device)
            with _base_no_adapter_ctx(wrapper.base_model):
                base_logits = wrapper.base_model(**o_inputs, use_cache=False, logits_to_keep=1).logits[0, -1].float()
            flow_out, o_ctx, _ = wrapper.forward_with_registers(o_inputs, use_cache=False, logits_to_keep=1)
            flow_logits = flow_out.logits[0, -1].float()
            kl = F.kl_div(
                F.log_softmax(flow_logits.unsqueeze(0), dim=-1),
                F.softmax(base_logits.unsqueeze(0), dim=-1),
                reduction="batchmean",
            ).item()
            obj_kls.append(float(kl))
            gate_objs.append(float(o_ctx.get("gate_mean", 1.0)))

    sc = summarize_scores(records)
    sc["transport_norm_normal"] = sum(norms[False]) / max(1, len(norms[False]))
    sc["transport_norm_defective"] = sum(norms[True]) / max(1, len(norms[True]))
    sc["AD_logical"] = 100.0 * sum(logical_ad) / len(logical_ad) if logical_ad else float("nan")
    sc["DC_logical"] = 100.0 * sum(logical_dc) / len(logical_dc) if logical_dc else float("nan")
    sc["gate_def"] = sum(gate_defs) / max(1, len(gate_defs))
    sc["gate_obj"] = sum(gate_objs) / max(1, len(gate_objs))
    sc["obj_kl"] = sum(obj_kls) / max(1, len(obj_kls))
    sc["erank"] = sum(eranks) / max(1, len(eranks))
    sc["slot_cos"] = sum(slot_coss) / max(1, len(slot_coss))
    if patch_stats:
        sc["patch_dl_n"] = len(patch_stats)
        sc["patch_grid9"], sc["patch_iou"], sc["patch_tv"], sc["patch_fallback"] = (
            torch.stack(patch_stats).mean(0).tolist()
        )
    return sc


@torch.inference_mode()
def evaluate_thinking_validation(
    wrapper,
    processor,
    val_subset,
    device,
    max_new_tokens=128,
    desc="Val-Think",
    workers=4,
    allow_prefix_cache=True,
    think_batch_images=4,
    max_batch_tokens=32768,
):
    """Batched autoregressive <think>...</think>\\nAnswer: X evaluation on stratified 7-task Val subset."""
    wrapper.flowreg.eval()
    wrapper.base_model.eval()
    pad_id = processor.tokenizer.pad_token_id
    if pad_id is None:
        pad_id = processor.tokenizer.eos_token_id

    def _prep_think_val(proc, rec):
        return rec, preprocess_record_mcqs(
            proc, rec, letter_ids=None,
            use_think_flags=[True] * len(rec["mcqs"]),
            allow_prefix_cache=allow_prefix_cache,
            for_generation=True,
        )

    records = []

    def _gen_think_subbatch(sub_items):
        if not sub_items:
            return
        b_cpu = collate_left_padded(sub_items, pad_id)
        b_gpu = {k: v.to(device, non_blocking=True) for k, v in b_cpu.items()}
        prompt_len = b_gpu["input_ids"].shape[1]
        ids = None
        oom_hit = False
        try:
            ids = wrapper.generate(
                **b_gpu,
                do_sample=False,
                num_beams=1,
                max_new_tokens=int(max_new_tokens),
                pad_token_id=pad_id,
            )
        except torch.cuda.OutOfMemoryError:
            if len(sub_items) == 1:
                raise
            oom_hit = True

        if oom_hit:
            ids = b_gpu = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            mid = len(sub_items) // 2
            _gen_think_subbatch(sub_items[:mid])
            _gen_think_subbatch(sub_items[mid:])
            return

        decoded = processor.batch_decode(ids[:, prompt_len:], skip_special_tokens=True)
        for it, raw_txt in zip(sub_items, decoded):
            mcq = it["mcq"]
            pred, _ = parse_thinking_prediction(raw_txt, mcq["options"])
            records.append((mcq["task"], it["is_defective"], pred == mcq["answer"]))

    pbar = _make_pbar(len(val_subset), desc=desc, unit="img", leave=False)
    pending_items = []
    pending_imgs = 0
    stream = _iter_preprocessed_records(
        val_subset, processor, workers=workers, prefetch=max(4, think_batch_images * 2), worker_fn=_prep_think_val
    )
    for _rec, rec_items in stream:
        pending_items.extend(rec_items)
        pending_imgs += 1
        if pending_imgs >= think_batch_images:
            for sub in split_qa_subbatches(pending_items, max_batch_tokens):
                _gen_think_subbatch(sub)
            if pbar is not None:
                pbar.update(pending_imgs)
            pending_items = []
            pending_imgs = 0
    if pending_items:
        for sub in split_qa_subbatches(pending_items, max_batch_tokens):
            _gen_think_subbatch(sub)
        if pbar is not None:
            pbar.update(pending_imgs)
    if pbar is not None:
        pbar.close()
    return summarize_scores(records)


def backward_micro_batch(
    wrapper,
    processor,
    prepared_records,
    trainable_params,
    letter_ids,
    space_letter_ids,
    pad_token_id,
    args,
    dispersion_bank,
    rng,
    device,
    ad_norm_weight=1.0,
    teacher_cache=None,
    adaptive_state=None,
    platonic_bank=None,
):
    """High-throughput batched Multi-Image / Multi-QA forward+backward with Stratified Flow Matching."""
    if adaptive_state is None:
        adaptive_state = {"token_cap": int(args.max_micro_tokens)}
    num_slots = int(wrapper.flowreg.config.get("num_slots", 1))
    k_reg = int(wrapper.flowreg.config["num_registers"])
    h_dim = int(wrapper.flowreg.config["hidden_size"])
    qa_scale = 4.0 * float(args.grad_accum)
    n_images = len(prepared_records)

    # 1. Resolve Stationary Frozen Layer-4 Teacher Targets (or 0-ms Null-Equilibrium R_0 on normal images)
    null_eq_flow = bool(getattr(args, "null_eq_flow", False))
    qa_items = []
    n_teacher_imgs = 0
    for p_rec in prepared_records:
        record = p_rec["record"]
        rec_id = _teacher_cache_key(record)
        rec_qas = p_rec["qa_items"]
        need_teacher = p_rec["need_teacher"]
        is_null_eq = bool(need_teacher and null_eq_flow and (not bool(record.get("defective"))))
        x1 = None
        if need_teacher:
            n_teacher_imgs += 1
            if not is_null_eq:
                if teacher_cache is not None and rec_id in teacher_cache:
                    x1 = teacher_cache[rec_id].to(device=device, dtype=torch.float32, non_blocking=True)
                else:
                    t_cpu = p_rec["teacher_inputs"]
                    t_gpu = {
                        k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v)
                        for k, v in t_cpu.items()
                    }
                    with _base_no_adapter_ctx(wrapper.base_model):
                        x1 = wrapper.extract_teacher_target(t_gpu)
                    if teacher_cache is not None:
                        teacher_cache[rec_id] = x1.detach().to(device="cpu", dtype=torch.bfloat16)

        m_total = len(rec_qas)
        if (x1 is not None or is_null_eq) and m_total > 0:
            if getattr(args, "stratified_fm", True) and args.mode == "flow" and m_total > 1:
                perm = list(range(m_total))
                rng.shuffle(perm)
                t_vals = [(perm[i] + rng.random()) / float(m_total) for i in range(m_total)]
                w_vals = [1.0 / float(m_total)] * m_total
            elif args.mode == "mse":
                t_vals = [0.0] * m_total
                w_vals = [1.0 / float(m_total)] * m_total
            else:
                t0_single = rng.random()
                t_vals = [t0_single] * m_total
                w_vals = [1.0 if i == 0 else 0.0 for i in range(m_total)]
        else:
            t_vals = [0.5] * m_total
            w_vals = [0.0] * m_total

        for i, q_it in enumerate(rec_qas):
            item = dict(q_it)
            item["teacher_x1"] = x1 if (w_vals[i] > 0.0 and not is_null_eq) else None
            item["teacher_x1_ref"] = x1 if (i == 0 and not is_null_eq) else None
            item["teacher_is_null"] = bool(is_null_eq and w_vals[i] > 0.0)
            item["teacher_w"] = float(w_vals[i])
            item["teacher_t"] = float(t_vals[i])
            item["is_first_of_rec"] = (i == 0)
            qa_items.append(item)

    qa_loss_w_sum = 0.0
    qa_weight_sum = 0.0
    align_loss_img_sum = 0.0
    anti_loss_img_sum = 0.0
    plat_loss_img_sum = 0.0
    spat_loss_img_sum = 0.0
    ds_hits_sum = 0
    kl_loss_sum = 0.0
    kl_count = 0
    prior_kl_loss_sum = 0.0
    prior_kl_count = 0
    t_norm_img_sum = 0.0
    eranks, slot_coss, gate_defs, gate_objs = [], [], [], []
    correct_counts = Counter()
    total_counts = Counter()
    has_trainable_base = any(p.requires_grad for p in wrapper.base_model.parameters())

    def _exec_subbatch(sub_items):
        nonlocal qa_loss_w_sum, qa_weight_sum, align_loss_img_sum, anti_loss_img_sum
        nonlocal plat_loss_img_sum, spat_loss_img_sum, ds_hits_sum
        nonlocal kl_loss_sum, kl_count, prior_kl_loss_sum, prior_kl_count, t_norm_img_sum

        if not sub_items:
            return
        token_cap = max(1, int(adaptive_state["token_cap"]))
        if len(sub_items) > 1:
            max_seq = max(int(it["inputs"]["input_ids"].shape[1]) for it in sub_items)
            if len(sub_items) * max_seq > token_cap:
                for chunk in split_qa_subbatches(sub_items, token_cap):
                    if len(chunk) < len(sub_items):
                        _exec_subbatch(chunk)
                    else:
                        mid = len(chunk) // 2
                        _exec_subbatch(chunk[:mid])
                        _exec_subbatch(chunk[mid:])
                return

        batch_cpu = collate_left_padded(sub_items, pad_token_id)
        batch_gpu = {
            k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v)
            for k, v in batch_cpu.items()
        }
        prompt_seq_len = int(batch_gpu["input_ids"].shape[1])
        max_keep = max((int(it["target_1d"].shape[0]) + 1 if it["is_think"] else 1) for it in sub_items)

        has_any_teacher = any(it["teacher_w"] > 0.0 for it in sub_items)
        if has_any_teacher:
            dummy_x1 = torch.ones((1, k_reg, h_dim), device=device, dtype=torch.float32)
            t_target_b = torch.cat(
                [it["teacher_x1"] if it["teacher_x1"] is not None else dummy_x1 for it in sub_items],
                dim=0,
            )
            t_null_b = torch.tensor(
                [bool(it.get("teacher_is_null", False)) for it in sub_items],
                device=device,
                dtype=torch.bool,
            )
            t_weights_b = torch.tensor([it["teacher_w"] for it in sub_items], device=device, dtype=torch.float32)
            t_time_b = torch.tensor([it["teacher_t"] for it in sub_items], device=device, dtype=torch.float32)
        else:
            t_target_b = t_null_b = t_weights_b = t_time_b = None

        lam_kl = float(getattr(args, "lambda_kl", 0.0))
        lam_prior_kl = float(getattr(args, "lambda_prior_kl", 0.0))
        universal_kl = bool(getattr(args, "universal_kl", False))
        uniform_loss = bool(getattr(args, "uniform_loss", False))
        balance_ad_prior = bool(getattr(args, "balance_ad_prior", False))
        focal_gamma = float(getattr(args, "focal_gamma", 0.0))
        la_tau = float(getattr(args, "logit_adjust_tau", 0.0))
        la_alpha = float(getattr(args, "logit_adjust_alpha", 8.0))
        option_stats = getattr(args, "_option_stats", None)
        ad_def_weight = float(getattr(args, "_ad_def_weight", 1.0))

        kl_indices = (
            [b for b, it in enumerate(sub_items) if (not it.get("is_latent_logical", False) or it["is_obj_task"])]
            if (universal_kl and lam_kl > 0.0)
            else ([b for b, it in enumerate(sub_items) if it["is_obj_task"]] if lam_kl > 0.0 else [])
        )
        run_prior_kl = (lam_prior_kl > 0.0) and has_trainable_base
        target_lengths_b = [
            int(it["target_1d"].shape[0]) if (it["is_think"] and it["target_1d"] is not None) else 0
            for it in sub_items
        ]
        grad_backup = None
        plat_bank_backup = None
        if len(sub_items) > 1:
            grad_backup = [p.grad.detach().clone() if p.grad is not None else None for p in trainable_params]
            if platonic_bank is not None:
                plat_bank_backup = list(platonic_bank.bank)

        out = ctx = oa_gpu = base_oa_logits = prior_gpu = base_prior_logits = curr_prior_logits = None
        sub_loss = delta_all = gate_all = None
        oom_hit = False
        try:
            base_oa_logits = None
            if kl_indices:
                if len(kl_indices) == len(sub_items):
                    raw_base_gpu = {k: v for k, v in batch_gpu.items() if not k.startswith("_")}
                    with torch.no_grad(), _base_no_adapter_ctx(wrapper.base_model):
                        base_oa_logits = wrapper.base_model(**raw_base_gpu, use_cache=False, logits_to_keep=max_keep).logits
                else:
                    oa_sub = [sub_items[b] for b in kl_indices]
                    oa_cpu = collate_left_padded(oa_sub, pad_token_id)
                    oa_gpu = {
                        k: v.to(device, non_blocking=True)
                        for k, v in oa_cpu.items()
                        if not k.startswith("_") and torch.is_tensor(v)
                    }
                    oa_keep = max((int(it["target_1d"].shape[0]) + 1 if it["is_think"] else 1) for it in oa_sub)
                    with torch.no_grad(), _base_no_adapter_ctx(wrapper.base_model):
                        base_oa_logits = wrapper.base_model(**oa_gpu, use_cache=False, logits_to_keep=oa_keep).logits

            if run_prior_kl:
                prior_wrapped = [{"inputs": _resolve_prior_inputs(it, wrapper)} for it in sub_items]
                prior_cpu = collate_left_padded(prior_wrapped, pad_token_id)
                prior_gpu = {k: v.to(device, non_blocking=True) for k, v in prior_cpu.items()}
                with torch.no_grad(), _base_no_adapter_ctx(wrapper.base_model):
                    base_prior_logits = wrapper.base_model(**prior_gpu, use_cache=False, logits_to_keep=1).logits[:, -1, :].float()

            out, ctx, _ = wrapper.forward_with_registers(
                batch_gpu,
                teacher_target=t_target_b,
                teacher_weights=t_weights_b,
                teacher_t=t_time_b,
                teacher_is_null=t_null_b,
                target_lengths=target_lengths_b,
                use_cache=False,
                logits_to_keep=max_keep,
            )

            if run_prior_kl:
                curr_prior_logits = wrapper.base_model(**prior_gpu, use_cache=False, logits_to_keep=1).logits[:, -1, :].float()

            oa_pos_map = {b: j for j, b in enumerate(kl_indices)}
            sub_loss = out.logits.new_zeros((), dtype=torch.float32)

            local_qa_w_sum = 0.0
            local_qa_weight = 0.0
            local_align = 0.0
            local_anti = 0.0
            local_plat = 0.0
            local_spat = 0.0
            local_ds_hits = 1 if (ctx.get("h_vis_deepstack") is not None) else 0
            local_kl_sum = 0.0
            local_kl_cnt = 0
            local_prior_kl_sum = 0.0
            local_prior_kl_cnt = 0
            local_tnorm_sum = 0.0
            local_eranks, local_scoss, local_gdefs, local_gobjs = [], [], [], []
            local_correct = Counter()
            local_total = Counter()

            delta_all = ctx.get("delta_tensor")
            gate_all = ctx.get("gate_tensor")
            spatial_all = ctx.get("spatial_pred")
            h_r0_all = ctx.get("captured_reg_before")
            lam_plat = float(getattr(args, "lambda_platonic", 0.0))
            lam_spat = float(getattr(args, "lambda_spatial", 0.0))

            for b, it in enumerate(sub_items):
                task = it["task"]
                mcq = it["mcq"]
                is_def = it["is_defective"]
                if uniform_loss:
                    w_task = 1.0
                    if balance_ad_prior and task == "Anomaly Detection":
                        w_task = float(ad_def_weight) if is_def else float(ad_norm_weight)
                else:
                    w_task = float(LEGACY_V3_TASK_WEIGHTS.get(task, 1.0))
                    if task == "Anomaly Detection" and not is_def:
                        w_task = w_task * float(ad_norm_weight)

                use_prior_b = (
                    (la_tau > 0.0)
                    and (option_stats is not None)
                    and ((not it.get("is_latent_logical", False)) or (task == "Anomaly Detection"))
                )
                if it["is_think"]:
                    tgt_gpu = it["target_1d"].to(device, non_blocking=True)
                    t_keep = int(tgt_gpu.shape[0]) + 1
                    tail_b = out.logits[b, -t_keep:, :]
                    ans_loss, ev_loss, ans_logit_live = compute_decoupled_thinking_loss(
                        tail_b, tgt_gpu, it["ans_idx"], lambda_ev=args.lambda_ev, return_live_ans=True
                    )
                    prior_off_b = (
                        compute_mcq_prior_offsets(mcq, option_stats, space_letter_ids, alpha=la_alpha, tau=la_tau)
                        if use_prior_b
                        else None
                    )
                    if focal_gamma > 0.0 or prior_off_b is not None:
                        ans_loss, student_log_probs = compute_universal_focal_ce(
                            ans_logit_live,
                            int(tgt_gpu[it["ans_idx"]].item()),
                            gamma=focal_gamma,
                            prior_offsets=prior_off_b,
                        )
                    else:
                        student_log_probs = F.log_softmax(ans_logit_live.unsqueeze(0), dim=-1)
                    qa_loss_b = ans_loss + args.lambda_ev * ev_loss
                    pred = predict_option_letter(ans_logit_live.detach(), mcq["options"], space_letter_ids)
                    local_qa_w_sum += float(ans_loss.detach().item()) * w_task
                else:
                    logits_last = out.logits[b, -1, :].float()
                    prior_off_b = (
                        compute_mcq_prior_offsets(mcq, option_stats, letter_ids, alpha=la_alpha, tau=la_tau)
                        if use_prior_b
                        else None
                    )
                    qa_loss_b, student_log_probs = compute_universal_focal_ce(
                        logits_last, it["gold_id"], gamma=focal_gamma, prior_offsets=prior_off_b
                    )
                    pred = predict_option_letter(logits_last.detach(), mcq["options"], letter_ids)
                    local_qa_w_sum += float(qa_loss_b.detach().item()) * w_task

                local_qa_weight += w_task
                sub_loss = sub_loss + (w_task / qa_scale) * qa_loss_b
                local_total[task] += 1
                local_correct[task] += int(pred == mcq["answer"])

                gate_b_val = float(gate_all[b : b + 1].detach().mean().item()) if gate_all is not None else 1.0
                if it["is_obj_task"]:
                    local_gobjs.append(gate_b_val)
                    if args.lambda_gate > 0.0 and gate_all is not None:
                        sub_loss = sub_loss + (args.lambda_gate / qa_scale) * gate_all[b : b + 1].pow(2).mean()

                if lam_kl > 0.0 and base_oa_logits is not None and b in oa_pos_map:
                    j_kl = oa_pos_map[b]
                    if it["is_think"]:
                        t_keep = int(it["target_1d"].shape[0]) + 1
                        base_ans = base_oa_logits[j_kl, -t_keep:, :][it["ans_idx"]].float()
                    else:
                        base_ans = base_oa_logits[j_kl, -1, :].float()
                    base_probs = F.softmax(base_ans.unsqueeze(0), dim=-1)
                    kl_b = F.kl_div(student_log_probs, base_probs, reduction="batchmean")
                    sub_loss = sub_loss + (lam_kl / qa_scale) * kl_b
                    local_kl_sum += float(kl_b.detach().item())
                    local_kl_cnt += 1

                if run_prior_kl and base_prior_logits is not None and curr_prior_logits is not None:
                    pkl_b = F.kl_div(
                        F.log_softmax(curr_prior_logits[b : b + 1], dim=-1),
                        F.softmax(base_prior_logits[b : b + 1], dim=-1),
                        reduction="batchmean",
                    )
                    sub_loss = sub_loss + (lam_prior_kl / qa_scale) * pkl_b
                    local_prior_kl_sum += float(pkl_b.detach().item())
                    local_prior_kl_cnt += 1

                if it["is_first_of_rec"]:
                    delta_b = delta_all[b : b + 1] if delta_all is not None else None
                    if delta_b is not None:
                        local_tnorm_sum += float(delta_b.detach().pow(2).mean().sqrt().item())
                    if lam_spat > 0.0 and spatial_all is not None:
                        sp_b = slice_spatial_prediction(spatial_all, b)
                        spat_l = compute_spatial_aperture_loss(sp_b, it["record"])
                        if spat_l is not None:
                            w_spat = lam_spat * spat_l
                            local_spat += float(w_spat.detach().item())
                            sub_loss = sub_loss + w_spat / float(args.grad_accum)
                    if is_def and delta_b is not None:
                        local_gdefs.append(gate_b_val)
                        local_eranks.append(compute_effective_rank(delta_b))
                        if (
                            lam_plat > 0.0
                            and platonic_bank is not None
                            and it.get("teacher_x1_ref") is not None
                            and h_r0_all is not None
                        ):
                            delta_star_b = it["teacher_x1_ref"] - h_r0_all[b : b + 1]
                            plat_l = platonic_bank.loss_and_update(delta_b, delta_star_b)
                            w_plat = lam_plat * plat_l
                            local_plat += float(w_plat.detach().item())
                            sub_loss = sub_loss + w_plat / float(args.grad_accum)
                        anti_term = delta_b.new_zeros(())
                        if args.lambda_ortho > 0.0 and num_slots > 1:
                            ortho_l, scos = compute_slot_orthogonality_loss(delta_b, num_slots=num_slots)
                            local_scoss.append(scos)
                            anti_term = anti_term + args.lambda_ortho * ortho_l
                        if args.lambda_disp > 0.0 and dispersion_bank is not None:
                            rec = it["record"]
                            cls_key = f"{rec.get('anomaly_regime', 'phys')}:{rec.get('defect_type') or 'unknown'}"
                            disp_l = dispersion_bank.loss_and_update(delta_b, cls_key)
                            anti_term = anti_term + args.lambda_disp * disp_l
                        if anti_term.requires_grad:
                            local_anti += float(anti_term.detach().item())
                            sub_loss = sub_loss + anti_term / float(args.grad_accum)
                    elif (not is_def) and args.null_normal_flow and delta_b is not None and args.lambda_null > 0.0:
                        null_l = delta_b.pow(2).mean()
                        local_anti += float((args.lambda_null * null_l).detach().item())
                        sub_loss = sub_loss + (args.lambda_null / float(args.grad_accum)) * null_l

            if has_any_teacher and "align_loss_weighted_sum" in ctx:
                align_ws = ctx["align_loss_weighted_sum"]
                local_align += float(align_ws.detach().item())
                sub_loss = sub_loss + (args.lambda_align / float(args.grad_accum)) * align_ws

            sub_loss.backward()

        except torch.cuda.OutOfMemoryError:
            if len(sub_items) == 1:
                raise
            oom_hit = True
            if grad_backup is not None:
                for p, g_prev in zip(trainable_params, grad_backup):
                    p.grad = g_prev
            if platonic_bank is not None and plat_bank_backup is not None:
                from collections import deque
                platonic_bank.bank = deque(plat_bank_backup, maxlen=platonic_bank.max_size)

        # IMPORTANT: recurse OUTSIDE `except` so Python clears exc.__traceback__ frames holding
        # multi-GB intermediate layer activations before allocating the split sub-batches!
        if oom_hit:
            out = ctx = batch_gpu = oa_gpu = base_oa_logits = sub_loss = delta_all = gate_all = None
            prior_gpu = base_prior_logits = curr_prior_logits = None
            t_target_b = t_weights_b = t_time_b = grad_backup = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            failed_toks = len(sub_items) * prompt_seq_len
            new_cap = max(prompt_seq_len, int(failed_toks * 0.5))
            if new_cap < adaptive_state["token_cap"]:
                adaptive_state["token_cap"] = new_cap
                print(
                    f"\n[Train OOM adapt] Batch ({len(sub_items)}x{prompt_seq_len} tok) -> "
                    f"lowering micro token_cap to {new_cap:,}",
                    flush=True,
                )
            mid = len(sub_items) // 2
            _exec_subbatch(sub_items[:mid])
            _exec_subbatch(sub_items[mid:])
            return

        qa_loss_w_sum += local_qa_w_sum
        qa_weight_sum += local_qa_weight
        align_loss_img_sum += local_align
        anti_loss_img_sum += local_anti
        plat_loss_img_sum += local_plat
        spat_loss_img_sum += local_spat
        ds_hits_sum += local_ds_hits
        kl_loss_sum += local_kl_sum
        kl_count += local_kl_cnt
        prior_kl_loss_sum += local_prior_kl_sum
        prior_kl_count += local_prior_kl_cnt
        t_norm_img_sum += local_tnorm_sum
        eranks.extend(local_eranks)
        slot_coss.extend(local_scoss)
        gate_defs.extend(local_gdefs)
        gate_objs.extend(local_gobjs)
        correct_counts.update(local_correct)
        total_counts.update(local_total)

    _exec_subbatch(qa_items)

    # Legacy v2 open-ended object-preservation pass (ONLY when --v2-compat / --preserve-prob > 0)
    for p_rec in prepared_records:
        pres_prompt = p_rec.get("preserve_prompt")
        if pres_prompt:
            o_inputs = encode_object_probe(processor, p_rec["record"], pres_prompt, device)
            with torch.no_grad(), _base_no_adapter_ctx(wrapper.base_model):
                base_logits = wrapper.base_model(**o_inputs, use_cache=False, logits_to_keep=1).logits[0, -1].float()
                base_probs = F.softmax(base_logits.unsqueeze(0), dim=-1)
            flow_out, o_ctx, _ = wrapper.forward_with_registers(o_inputs, use_cache=False, logits_to_keep=1)
            flow_logits = flow_out.logits[0, -1].float()
            kl = F.kl_div(F.log_softmax(flow_logits.unsqueeze(0), dim=-1), base_probs, reduction="batchmean")
            pres_term = args.lambda_kl * kl
            if args.lambda_gate > 0.0 and o_ctx.get("gate_tensor") is not None:
                pres_term = pres_term + args.lambda_gate * o_ctx["gate_tensor"].pow(2).mean()
            if args.lambda_null > 0.0 and o_ctx.get("delta_tensor") is not None:
                pres_term = pres_term + args.lambda_null * o_ctx["delta_tensor"].pow(2).mean()
            (pres_term / float(args.grad_accum)).backward()
            kl_loss_sum += float(kl.detach().item())
            kl_count += 1
            gate_objs.append(float(o_ctx.get("gate_mean", 1.0)))

    mean_qa = qa_loss_w_sum / max(1e-6, qa_weight_sum)
    mean_align = align_loss_img_sum / max(1, n_teacher_imgs) if n_teacher_imgs > 0 else 0.0
    mean_kl = kl_loss_sum / max(1, kl_count)
    mean_prior_kl = prior_kl_loss_sum / max(1, prior_kl_count)
    lam_prior_val = float(getattr(args, "lambda_prior_kl", 0.0))
    mean_anti = anti_loss_img_sum / max(1, n_images)
    mean_plat = plat_loss_img_sum / max(1, n_images)
    mean_spat = spat_loss_img_sum / max(1, n_images)
    total_per_img = (
        mean_qa
        + args.lambda_align * mean_align
        + args.lambda_kl * mean_kl
        + lam_prior_val * mean_prior_kl
        + mean_anti
        + mean_plat
        + mean_spat
    )
    return dict(
        n_images=n_images,
        loss_sum=total_per_img * n_images,
        qa_loss_sum=mean_qa * n_images,
        align_loss_sum=mean_align * n_images,
        kl_loss_sum=mean_kl * n_images,
        prior_kl_loss_sum=mean_prior_kl * n_images,
        anti_loss_sum=anti_loss_img_sum,
        plat_loss_sum=plat_loss_img_sum,
        spat_loss_sum=spat_loss_img_sum,
        ds_hits=ds_hits_sum,
        transport_norm_sum=t_norm_img_sum,
        eranks=eranks,
        slot_coss=slot_coss,
        gate_defs=gate_defs,
        gate_objs=gate_objs,
        correct=dict(correct_counts),
        total=dict(total_counts),
    )


def backward_image_losses(
    wrapper,
    processor,
    record,
    letter_ids,
    space_letter_ids,
    placeholder_id,
    args,
    dispersion_bank,
    rng,
    device,
    ad_norm_weight=1.0,
):
    """Single-image backward wrapper built atop `preprocess_record_mcqs` + `backward_micro_batch`."""
    pad_id = processor.tokenizer.pad_token_id
    if pad_id is None:
        pad_id = processor.tokenizer.eos_token_id
    use_think_flags = [
        (args.think_prob > 0.0) and (rng.random() < args.think_prob)
        for _ in record["mcqs"]
    ]
    is_def_rec = bool(record["defective"])
    use_null_eq_rec = bool(getattr(args, "null_eq_flow", False)) and (not is_def_rec)
    need_teacher = (
        args.mode in ("mse", "flow")
        and args.lambda_align > 0.0
        and (is_def_rec or use_null_eq_rec or not args.null_normal_flow)
    )
    t_inp = (
        build_teacher_inputs(
            processor,
            record,
            wrapper.flowreg.config["num_registers"],
            placeholder_id,
            teacher_mode=args.teacher_mode,
            num_slots=int(wrapper.flowreg.config.get("num_slots", 1)),
            include_full_query=bool(getattr(args, "multi_scale_teacher", False)),
            device="cpu",
        )
        if (need_teacher and not use_null_eq_rec)
        else None
    )
    has_obj_mcq = any(m["task"] in ("Object Analysis", "Object Classification") for m in record["mcqs"])
    do_preserve = (
        (not has_obj_mcq)
        and args.preserve_prob > 0.0
        and (args.lambda_kl > 0.0 or args.lambda_gate > 0.0 or args.lambda_null > 0.0)
        and rng.random() < args.preserve_prob
    )
    pres_prompt = rng.choice(OBJECT_PRESERVATION_PROMPTS) if do_preserve else None
    qa_items = preprocess_record_mcqs(
        processor, record, letter_ids=letter_ids, use_think_flags=use_think_flags,
        allow_prefix_cache=True, for_generation=False,
    )
    trainable = [
        p for p in list(wrapper.flowreg.parameters()) + list(wrapper.base_model.parameters())
        if p.requires_grad
    ]
    st = backward_micro_batch(
        wrapper=wrapper,
        processor=processor,
        prepared_records=[{
            "record": record,
            "qa_items": qa_items,
            "need_teacher": need_teacher,
            "teacher_inputs": t_inp,
            "preserve_prompt": pres_prompt,
        }],
        trainable_params=trainable,
        letter_ids=letter_ids,
        space_letter_ids=space_letter_ids,
        pad_token_id=pad_id,
        args=args,
        dispersion_bank=dispersion_bank,
        rng=rng,
        device=device,
        ad_norm_weight=ad_norm_weight,
        teacher_cache=None,
    )
    return dict(
        loss=st["loss_sum"],
        qa_loss=st["qa_loss_sum"],
        align_loss=st["align_loss_sum"],
        kl_loss=st["kl_loss_sum"],
        anti_loss=st["anti_loss_sum"],
        transport_norm=st["transport_norm_sum"],
        erank=st["eranks"][0] if st["eranks"] else 0.0,
        slot_cos=st["slot_coss"][0] if st["slot_coss"] else 0.0,
        gate_def=st["gate_defs"][0] if st["gate_defs"] else None,
        gate_obj=st["gate_objs"][0] if st["gate_objs"] else None,
        correct=st["correct"],
        total=st["total"],
    )


def _print(msg, pbar=None):
    if pbar is not None:
        pbar.write(msg)
    else:
        print(msg, flush=True)


def run(args):
    import transformers
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration, set_seed

    data_dir = args.data_dir.resolve()
    train_path = data_dir / "train.jsonl"
    val_path = data_dir / "val.jsonl"
    counts = json.loads((data_dir / "counts.json").read_text(encoding="utf-8"))
    if file_hash(train_path) != counts["manifest_sha256"]["train"]:
        raise ValueError("train.jsonl hash does not match counts.json")
    if file_hash(val_path) != counts["manifest_sha256"]["val"]:
        raise ValueError("val.jsonl hash does not match counts.json")

    train_rows = [json.loads(line) for line in train_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    val_rows = [json.loads(line) for line in val_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    val_subset = select_eval_subset(val_rows, args.val_max_images)
    think_val_subset = (
        select_eval_subset(val_rows, args.val_think_images)
        if (args.think_prob > 0.0 and args.val_think_images > 0)
        else []
    )

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise ValueError("Requires one CUDA GPU with bfloat16 support")

    args.out.mkdir(parents=True, exist_ok=True)
    code_dir = Path(__file__).resolve().parent
    provenance_args = {
        k: (str(v) if isinstance(v, Path) else v)
        for k, v in vars(args).items()
        if (not k.startswith("_")) and k not in ("log_every", "workers", "prefetch", "micro_batch_images", "max_micro_tokens")
    }
    settings = dict(
        args=provenance_args,
        train_sha256=counts["manifest_sha256"]["train"],
        val_sha256=counts["manifest_sha256"]["val"],
        versions=[str(torch.__version__), transformers.__version__],
        code={name: file_hash(code_dir / name) for name in ("flowreg_model.py", "flowreg_train.py", "flowreg_data.py")},
    )
    if args.patch_delta:
        settings["code"]["flowreg_contrast.py"] = file_hash(code_dir / "flowreg_contrast.py")
    final_dir = args.out / "final"
    checkpoints = sorted(p for p in args.out.glob("checkpoint-*") if (p / "trainer.pt").is_file())
    run_file = args.out / "run.json"
    if run_file.is_file():
        prev_settings = json.loads(run_file.read_text(encoding="utf-8"))
        if prev_settings != settings:
            if not checkpoints and not (final_dir / "flowreg_weights.pt").is_file():
                # Keep already-computed Step-0 val JSONs if data, model code, and val subset settings match!
                prev_args = prev_settings.get("args", {})
                can_keep_val0 = (
                    prev_settings.get("val_sha256") == settings["val_sha256"]
                    and prev_settings.get("code", {}).get("flowreg_model.py") == settings["code"]["flowreg_model.py"]
                    and prev_args.get("layer_idx") == provenance_args.get("layer_idx")
                    and prev_args.get("num_registers") == provenance_args.get("num_registers")
                    and prev_args.get("patch_contribution", False) == args.patch_contribution
                    and prev_args.get("paired_scatter", False) == args.paired_scatter
                    and prev_args.get("patch_delta", False) == args.patch_delta
                    and prev_settings.get("code", {}).get("flowreg_contrast.py") == settings["code"].get("flowreg_contrast.py")
                    and prev_args.get("val_max_images") == provenance_args.get("val_max_images")
                    and prev_args.get("val_think_images") == provenance_args.get("val_think_images")
                    and prev_args.get("seed") == provenance_args.get("seed")
                )
                if can_keep_val0:
                    print(f"[Auto-Reset] Updating run.json while reusing cached Step-0 validation in {args.out}", flush=True)
                else:
                    print(f"[Auto-Reset] Cleaning aborted Step-0 directory (no checkpoints found): {args.out}", flush=True)
                    for sub_name in ("metrics", "best", "best_direct", "best_think"):
                        sub_p = args.out / sub_name
                        if sub_p.is_dir():
                            shutil.rmtree(sub_p)
                write_json(run_file, settings)
            else:
                raise ValueError(f"Settings or data changed; choose a fresh --out directory: {args.out}")
    else:
        write_json(run_file, settings)

    if (final_dir / "flowreg_weights.pt").is_file():
        print(f"Already complete: {final_dir}", flush=True)
        return

    set_seed(args.seed)
    processor = AutoProcessor.from_pretrained(args.base, local_files_only=True)
    if args.max_pixels > 0:
        processor.image_processor.size = dict(processor.image_processor.size, longest_edge=args.max_pixels)
    last_ckpt = checkpoints[-1] if checkpoints else None

    base_model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.base, dtype=torch.bfloat16, attn_implementation="sdpa",
        device_map={"": 0}, local_files_only=True,
    ).eval()
    for p in base_model.parameters():
        p.requires_grad_(False)

    # Co-Adapted Upper-Layer LoRA (strictly language_model.layers.{>=lora_start_layer}; ViT & Layers 0..4 stay 100% frozen!)
    if args.lora_r > 0:
        from peft import LoraConfig, PeftModel, get_peft_model
        if last_ckpt is not None and (last_ckpt / "lora_adapter").is_dir():
            base_model = PeftModel.from_pretrained(base_model, last_ckpt / "lora_adapter", is_trainable=True)
        else:
            pat = re.compile(r"(?:^|\.)language_model\.layers\.(\d+)\.self_attn\.(?:q|k|v|o)_proj$")
            target_names = [
                n for n, _ in base_model.named_modules()
                if (m := pat.search(n)) and int(m.group(1)) >= int(args.lora_start_layer)
            ]
            if not target_names:
                raise RuntimeError(
                    f"No Qwen3-VL language_model.layers.>={args.lora_start_layer}.self_attn.(q|k|v|o)_proj found"
                )
            lora_cfg = LoraConfig(
                r=int(args.lora_r),
                lora_alpha=int(args.lora_alpha),
                lora_dropout=0.05,
                bias="none",
                task_type="CAUSAL_LM",
                target_modules=target_names,
            )
            base_model = get_peft_model(base_model, lora_cfg)
        for p in base_model.parameters():
            if p.requires_grad and p.is_floating_point() and p.dtype != torch.float32:
                p.data = p.data.float()

    device = next(base_model.parameters()).device
    hidden_size = get_text_hidden_size(base_model)
    placeholder_id = default_placeholder_token_id(processor.tokenizer)
    letter_ids = option_token_ids(processor.tokenizer)
    space_letter_ids = {
        ch: processor.tokenizer.encode(f"Answer: {ch}", add_special_tokens=False)[-1]
        for ch in ("A", "B", "C", "D")
    }
    pad_token_id = processor.tokenizer.pad_token_id
    if pad_token_id is None:
        pad_token_id = processor.tokenizer.eos_token_id
    allow_prefix_cache = verify_train_prefix_bit_exact(
        processor, train_rows[:8], letter_ids, grounded_think=bool(args.grounded_think)
    )

    with torch.no_grad():
        tok_t = torch.tensor([placeholder_id], dtype=torch.long, device=device)
        base_emb = base_model.get_input_embeddings()(tok_t)[0].detach().float()
        init_reg = base_emb.unsqueeze(0).repeat(args.num_registers, 1)
        init_reg = init_reg + 0.005 * torch.randn_like(init_reg)

    if last_ckpt is not None:
        flowreg = FlowRegModule.from_pretrained(last_ckpt, map_location=device).to(device)
        for key in ("patch_contribution", "paired_scatter", "patch_delta"):
            if flowreg.config.get(key, False) != getattr(args, key):
                raise ValueError(f"Stage 1 {key} mismatch in {last_ckpt}. Use a fresh --out directory.")
    else:
        flowreg = FlowRegModule(
            hidden_size=hidden_size,
            num_registers=args.num_registers,
            layer_idx=args.layer_idx,
            mode=args.mode,
            flow_dim=args.flow_dim,
            num_blocks=args.num_blocks,
            num_heads=args.num_heads,
            ode_steps=args.ode_steps,
            solver=args.solver,
            flow_source=args.flow_source,
            noise_sigma=args.noise_sigma,
            condition_on_question=args.condition_on_question,
            use_gate=args.use_gate,
            num_slots=args.num_slots,
            use_l0_comparison=args.use_l0_comparison,
            bidirectional_l0=args.bidirectional_l0,
            spatial_l0=args.spatial_l0,
            robust_snr_l0=args.robust_snr_l0,
            mass_l0=args.mass_l0,
            pos2d=args.pos2d,
            max_transport_ratio=args.max_transport_ratio,
            query_readout=args.query_readout,
            prompt_cross_attn=args.prompt_cross_attn,
            saliency_topk=args.saliency_topk,
            deepstack_l0=args.deepstack_l0,
            self_context_l0=args.self_context_l0,
            spatial_mass_l0=args.spatial_mass_l0,
            platonic_subspaces=args.platonic_subspaces,
            patch_contribution=args.patch_contribution,
            paired_scatter=args.paired_scatter,
            patch_delta=args.patch_delta,
            placeholder_token_id=placeholder_id,
            init_register_embeds=init_reg,
        ).to(device)

    wrapper = FlowRegWrapper(base_model, flowreg, tokenizer=processor.tokenizer)
    flow_params = [p for p in flowreg.parameters() if p.requires_grad]
    lora_params = [p for p in base_model.parameters() if p.requires_grad]
    trainable = flow_params + lora_params
    n_flow = sum(p.numel() for p in flow_params)
    n_lora = sum(p.numel() for p in lora_params)
    n_params = n_flow + n_lora
    n_total = sum(p.numel() for p in base_model.parameters()) + sum(p.numel() for p in flowreg.parameters())
    param_groups = [{"params": flow_params, "lr": args.lr, "base_lr": args.lr}]
    if lora_params:
        param_groups.append({"params": lora_params, "lr": args.lora_lr, "base_lr": args.lora_lr})
    optimizer = torch.optim.AdamW(param_groups, weight_decay=args.weight_decay)

    epoch_schedules = [
        build_epoch_records(
            train_rows,
            args.latent_logical_prob,
            args.seed,
            ep,
            intra_cat_ref_prob=getattr(args, "intra_cat_ref_prob", 0.0),
        )
        for ep in range(args.epochs)
    ]
    total_steps = (
        args.max_steps
        if args.max_steps > 0
        else sum(math.ceil(len(recs) / args.grad_accum) for recs in epoch_schedules)
    )
    warmup_steps = int(round(total_steps * args.warmup_ratio))
    dispersion_bank = RegisterDispersionBank(max_size=48, margin=args.disp_margin) if args.lambda_disp > 0.0 else None
    platonic_bank = (
        PlatonicAlignmentBank(max_size=256)
        if float(getattr(args, "lambda_platonic", 0.0)) > 0.0
        else None
    )

    step = 0
    start_epoch = 0
    start_cursor = 0
    best_val = -1.0
    if last_ckpt is not None:
        state = torch.load(last_ckpt / "trainer.pt", map_location="cpu", weights_only=True)
        optimizer.load_state_dict(state["optimizer"])
        step = int(state["step"])
        start_epoch = int(state["epoch"])
        start_cursor = int(state["image_cursor"])
        best_val = float(state.get("best_val", -1.0))
        torch.set_rng_state(state["cpu_rng"])
        if state.get("cuda_rng") is not None:
            torch.cuda.set_rng_state(state["cuda_rng"])
        random.setstate(state["python_rng"])

    def _calibrate_epoch_priors(ep_rows):
        n_n = sum(not r["defective"] for r in ep_rows)
        n_d = sum(bool(r["defective"]) for r in ep_rows)
        if args.uniform_loss:
            if args.balance_ad_prior and n_n > 0 and n_d > 0:
                n_tot = float(n_n + n_d)
                norm_w = 0.5 * n_tot / float(n_n)
                args._ad_def_weight = 0.5 * n_tot / float(n_d)
            else:
                norm_w = 1.0
                args._ad_def_weight = 1.0
        else:
            norm_w = (float(n_d) / float(max(1, n_n))) if n_n > 0 else 1.0
            args._ad_def_weight = 1.0
        args._option_stats = (
            build_corpus_option_stats(ep_rows)
            if float(getattr(args, "logit_adjust_tau", 0.0)) > 0.0
            else None
        )
        return norm_w

    ep0_rows = epoch_schedules[0] if epoch_schedules else train_rows
    ad_norm_weight = _calibrate_epoch_priors(ep0_rows)
    n_norm = sum(not r["defective"] for r in train_rows)
    n_phys = sum(r["defective"] and r.get("anomaly_regime", "physical") != "logical" for r in train_rows)
    n_logi = sum(r.get("anomaly_regime") == "logical" for r in train_rows)
    n_twins_ep0 = max(0, len(ep0_rows) - len(train_rows))
    backbone_desc = (
        f"backbone 100% frozen"
        if n_lora == 0
        else f"flow={n_flow:,} + upper-LoRA(r={args.lora_r}, L>={args.lora_start_layer})={n_lora:,}"
    )
    print("=" * 112, flush=True)
    print(f"  FlowReg Training | mode={args.mode.upper()} | GPU={torch.cuda.get_device_name(0)}", flush=True)
    print(
        f"  Arch   : Layer={args.layer_idx} | K={args.num_registers} (plat_sub={args.platonic_subspaces}, patch={args.patch_contribution}, paired_scatter={args.paired_scatter}, delta={args.patch_delta}, topk={args.saliency_topk}, q_read={args.query_readout}) | "
        f"L0_CrossAttn={args.use_l0_comparison} (ds={args.deepstack_l0}, self={args.self_context_l0}, sp_mass={args.spatial_mass_l0}, snr={args.robust_snr_l0}, bidir={args.bidirectional_l0}, mass={args.mass_l0}, pos2d={args.pos2d}) | "
        f"Teacher={args.teacher_mode} | NullEqFM={args.null_eq_flow} | TrustBall={args.max_transport_ratio:.2f} | "
        f"ref_jit={getattr(args, 'intra_cat_ref_prob', 0.0):.2f} | lat_logical={args.latent_logical_prob:.2f} | "
        f"think={args.think_prob:.2f} (grounded={args.grounded_think}) | ODE={args.ode_steps} ({args.solver}, {args.flow_source})",
        flush=True,
    )
    print(
        f"  Losses : LA_tau={args.logit_adjust_tau} (alpha={args.logit_adjust_alpha}, phrases={len(args._option_stats['appear']) if args._option_stats else 0:,}) | "
        f"uniform_tasks={args.uniform_loss} | vis_kl={args.lambda_kl} (univ={args.universal_kl}) | "
        f"align={args.lambda_align} | plat={args.lambda_platonic} | spat={args.lambda_spatial} | prior_kl={args.lambda_prior_kl}",
        flush=True,
    )
    print(
        f"  Params : {n_params:,} trainable ({100.0 * n_params / n_total:.2f}% of {n_total / 1e9:.2f}B; {backbone_desc})",
        flush=True,
    )
    twin_desc = f" + cf_twins={n_twins_ep0:,}/ep -> {len(ep0_rows):,}/ep" if n_twins_ep0 > 0 else ""
    print(
        f"  Data   : train={len(train_rows):,} img (norm={n_norm:,}, phys={n_phys:,}, logical={n_logi:,}{twin_desc}; "
        f"{sum(len(r['mcqs']) for r in ep0_rows):,} MCQs/ep) | val={len(val_subset):,} img "
        f"({sum(len(r['mcqs']) for r in val_subset):,} MCQs)",
        flush=True,
    )
    print(
        f"  B300   : micro_batch={args.micro_batch_images} img (~{args.micro_batch_images * 4} QAs/call, "
        f"max_tok={args.max_micro_tokens:,}) | workers={args.workers} (prefix_exact={allow_prefix_cache}) | "
        f"teacher_ram_cache={args.cache_teacher} | stratified_fm={args.stratified_fm}",
        flush=True,
    )
    print(
        f"  Budget : {args.epochs} epochs = {total_steps} steps (grad_accum={args.grad_accum} img/step, "
        f"lr={args.lr:.1e}, lora_lr={args.lora_lr:.1e}, eval_every={args.eval_every}, log_every={args.log_every})",
        flush=True,
    )
    print(f"  Output : {args.out.resolve()}", flush=True)
    if last_ckpt is not None:
        print(f"  Resume : {last_ckpt.name} (step {step}/{total_steps}, best val Macro={best_val:.2f}%)", flush=True)
    print("=" * 112, flush=True)

    metrics_dir = args.out / "metrics"
    metrics_dir.mkdir(exist_ok=True)
    val0_path = metrics_dir / "val-0000000.json"
    val0_think_path = metrics_dir / "val-think-0000000.json"
    base_val_sc = json.loads(val0_path.read_text(encoding="utf-8")) if val0_path.is_file() else None
    base_think_sc = json.loads(val0_think_path.read_text(encoding="utf-8")) if val0_think_path.is_file() else None
    best_direct_val = max(
        [json.loads(p.read_text(encoding="utf-8")).get("Macro Avg", -1.0) for p in metrics_dir.glob("val-[0-9]*.json")] or [-1.0]
    )
    best_think_val = max(
        [json.loads(p.read_text(encoding="utf-8")).get("Macro Avg", -1.0) for p in metrics_dir.glob("val-think-*.json")] or [-1.0]
    )

    def _atomic_save_named(subdir_name):
        target_d = args.out / subdir_name
        tmp_d = Path(tempfile.mkdtemp(prefix=f".{subdir_name}-", dir=args.out))
        flowreg.save_pretrained(tmp_d)
        if args.patch_contribution:
            write_json(tmp_d / "selection.json", dict(tag=subdir_name, step=int(step)))
        if hasattr(base_model, "peft_config"):
            base_model.save_pretrained(tmp_d / "lora_adapter")
        if target_d.exists():
            shutil.rmtree(target_d)
        tmp_d.rename(target_d)

    if step == 0:
        if base_val_sc is not None:
            best_direct_val = base_val_sc["Macro Avg"]
            print(format_val_block(0, total_steps, base_val_sc, None, best_direct_val, True, 0.0, label="DIRECT VAL (cached)"), flush=True)
        else:
            t_v0 = time.monotonic()
            val0 = evaluate_validation(
                wrapper, processor, val_subset, letter_ids, device,
                desc="Val-Direct @ 0", workers=args.workers, allow_prefix_cache=allow_prefix_cache,
            )
            write_json(val0_path, dict(step=0, **val0))
            base_val_sc = val0
            best_direct_val = val0["Macro Avg"]
            print(format_val_block(0, total_steps, val0, None, best_direct_val, True, time.monotonic() - t_v0, label="DIRECT VAL"), flush=True)

        if think_val_subset:
            if base_think_sc is not None:
                best_think_val = base_think_sc["Macro Avg"]
                print(format_val_block(0, total_steps, base_think_sc, None, best_think_val, True, 0.0, label="THINKING VAL (cached)"), flush=True)
            else:
                t_vt0 = time.monotonic()
                tval0 = evaluate_thinking_validation(
                    wrapper, processor, think_val_subset, device,
                    desc="Val-Think @ 0", workers=args.workers, allow_prefix_cache=allow_prefix_cache,
                )
                write_json(val0_think_path, dict(step=0, **tval0))
                base_think_sc = tval0
                best_think_val = tval0["Macro Avg"]
                print(format_val_block(0, total_steps, tval0, None, best_think_val, True, time.monotonic() - t_vt0, label="THINKING VAL"), flush=True)
            best_val = 0.5 * (float(best_direct_val) + float(best_think_val))
        else:
            best_val = best_direct_val
        for dname in ("best", "best_direct", *(["best_think"] if think_val_subset else [])):
            if not (args.out / dname).exists():
                _atomic_save_named(dname)

    accum_count = 0
    accum_stats = defaultdict(float)
    accum_counts = Counter()
    win_correct = Counter()
    win_total = Counter()
    probe_rng = random.Random(args.seed + 999)
    teacher_cache = {} if args.cache_teacher else None
    adaptive_micro_state = {"token_cap": int(args.max_micro_tokens)}
    t_run_start = time.monotonic()
    steps_done_this_session = 0
    t_step = time.monotonic()
    pbar = _make_pbar(total_steps, initial=step, desc=f"Train[{args.mode}]", unit="step", leave=True)

    def _prep_train_job(proc, job):
        return prepare_training_job(
            proc,
            job,
            num_registers=args.num_registers,
            placeholder_id=placeholder_id,
            teacher_mode=args.teacher_mode,
            num_slots=int(args.num_slots),
            include_full_query=bool(args.multi_scale_teacher),
            letter_ids=letter_ids,
            allow_prefix_cache=allow_prefix_cache,
            grounded_think=bool(args.grounded_think),
        )

    try:
        for epoch in range(start_epoch, args.epochs):
            epoch_records = epoch_schedules[epoch]
            ad_norm_weight = _calibrate_epoch_priors(epoch_records)
            cursor_begin = start_cursor if epoch == start_epoch else 0

            # Pre-decide per-image RNG choices deterministically on main thread so multi-threaded
            # prefetch is 100% deterministic across any --workers setting!
            epoch_jobs = []
            for cur_idx in range(cursor_begin, len(epoch_records)):
                rec = epoch_records[cur_idx]
                rec_id = _teacher_cache_key(rec)
                think_flags = [
                    (args.think_prob > 0.0) and (probe_rng.random() < args.think_prob)
                    for _ in rec["mcqs"]
                ]
                is_def_job = bool(rec["defective"])
                use_null_eq_job = bool(getattr(args, "null_eq_flow", False)) and (not is_def_job)
                need_t = (
                    args.mode in ("mse", "flow")
                    and args.lambda_align > 0.0
                    and (is_def_job or use_null_eq_job or not args.null_normal_flow)
                )
                build_t_inp = (
                    need_t
                    and (not use_null_eq_job)
                    and not (teacher_cache is not None and rec_id in teacher_cache)
                )
                has_obj_mcq = any(m["task"] in ("Object Analysis", "Object Classification") for m in rec["mcqs"])
                do_pres = (
                    (not has_obj_mcq)
                    and args.preserve_prob > 0.0
                    and (args.lambda_kl > 0.0 or args.lambda_gate > 0.0 or args.lambda_null > 0.0)
                    and (probe_rng.random() < args.preserve_prob)
                )
                pres_prompt = probe_rng.choice(OBJECT_PRESERVATION_PROMPTS) if do_pres else None
                epoch_jobs.append((rec, think_flags, need_t, build_t_inp, pres_prompt, cur_idx))

            stream = iter(
                _iter_preprocessed_records(
                    epoch_jobs, processor, workers=args.workers, prefetch=args.prefetch, worker_fn=_prep_train_job
                )
            )
            while step < total_steps:
                need_imgs = min(int(args.micro_batch_images), int(args.grad_accum) - accum_count)
                micro_recs = []
                for _ in range(max(1, need_imgs)):
                    nxt = next(stream, None)
                    if nxt is None:
                        break
                    micro_recs.append(nxt)
                if not micro_recs:
                    break

                flowreg.train()
                if args.lora_r > 0:
                    base_model.train()

                st = backward_micro_batch(
                    wrapper=wrapper,
                    processor=processor,
                    prepared_records=micro_recs,
                    trainable_params=trainable,
                    letter_ids=letter_ids,
                    space_letter_ids=space_letter_ids,
                    pad_token_id=pad_token_id,
                    args=args,
                    dispersion_bank=dispersion_bank,
                    rng=probe_rng,
                    device=device,
                    ad_norm_weight=ad_norm_weight,
                    teacher_cache=teacher_cache,
                    adaptive_state=adaptive_micro_state,
                    platonic_bank=platonic_bank,
                )

                last_cursor = int(micro_recs[-1]["cursor"])
                accum_count += int(st["n_images"])
                accum_stats["loss"] += st["loss_sum"]
                accum_stats["qa_loss"] += st["qa_loss_sum"]
                accum_stats["align_loss"] += st["align_loss_sum"]
                accum_stats["kl_loss"] += st["kl_loss_sum"]
                accum_stats["prior_kl_loss"] += st.get("prior_kl_loss_sum", 0.0)
                accum_stats["anti_loss"] += st["anti_loss_sum"]
                accum_stats["plat_loss"] += st.get("plat_loss_sum", 0.0)
                accum_stats["spat_loss"] += st.get("spat_loss_sum", 0.0)
                accum_counts["ds_hits"] += int(st.get("ds_hits", 0))
                accum_stats["transport_norm"] += st["transport_norm_sum"]
                for v_er in st["eranks"]:
                    if v_er > 0.0:
                        accum_stats["erank"] += v_er
                        accum_counts["erank"] += 1
                for v_sc in st["slot_coss"]:
                    if v_sc > 0.0:
                        accum_stats["slot_cos"] += v_sc
                        accum_counts["slot_cos"] += 1
                for v_gd in st["gate_defs"]:
                    accum_stats["gate_def"] += v_gd
                    accum_counts["gate_def"] += 1
                for v_go in st["gate_objs"]:
                    accum_stats["gate_obj"] += v_go
                    accum_counts["gate_obj"] += 1
                win_correct.update(st["correct"])
                win_total.update(st["total"])

                is_last_in_epoch = (last_cursor + 1 == len(epoch_records))
                if accum_count >= args.grad_accum or is_last_in_epoch:
                    if accum_count < args.grad_accum:
                        scale_fix = float(args.grad_accum) / float(accum_count)
                        for p in trainable:
                            if p.grad is not None:
                                p.grad.mul_(scale_fix)
                    mult = lr_multiplier(step, total_steps, warmup_steps)
                    cur_lr = args.lr * mult
                    for group in optimizer.param_groups:
                        group["lr"] = group.get("base_lr", args.lr) * mult
                    grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True).item())
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    step += 1
                    steps_done_this_session += 1
                    step_sec = time.monotonic() - t_step

                    log_row = dict(
                        step=step,
                        epoch=epoch,
                        lr=cur_lr,
                        loss=accum_stats["loss"] / accum_count,
                        qa_loss=accum_stats["qa_loss"] / accum_count,
                        align_loss=accum_stats["align_loss"] / accum_count,
                        kl_loss=accum_stats["kl_loss"] / accum_count,
                        prior_kl_loss=accum_stats["prior_kl_loss"] / accum_count,
                        anti_loss=accum_stats["anti_loss"] / accum_count,
                        plat_loss=accum_stats["plat_loss"] / accum_count,
                        spat_loss=accum_stats["spat_loss"] / accum_count,
                        ds_hits=int(accum_counts["ds_hits"]),
                        transport_norm=accum_stats["transport_norm"] / accum_count,
                        erank=accum_stats["erank"] / max(1, accum_counts["erank"]),
                        slot_cos=accum_stats["slot_cos"] / max(1, accum_counts["slot_cos"]),
                        gate_def=accum_stats["gate_def"] / max(1, accum_counts["gate_def"]) if accum_counts["gate_def"] else 1.0,
                        gate_obj=accum_stats["gate_obj"] / max(1, accum_counts["gate_obj"]) if accum_counts["gate_obj"] else 1.0,
                        grad_norm=grad_norm,
                        seconds=round(step_sec, 2),
                    )
                    write_json(metrics_dir / f"step-{step:07d}.json", log_row)

                    if pbar is not None:
                        pbar.update(1)
                        pbar.set_postfix(
                            loss=f"{log_row['loss']:.3f}",
                            qa=f"{log_row['qa_loss']:.3f}",
                            kl=f"{log_row['kl_loss']:.3f}",
                            er=f"{log_row['erank']:.1f}",
                            cache=len(teacher_cache) if teacher_cache is not None else 0,
                            best=f"{best_val:.1f}%",
                            refresh=False,
                        )

                    if step == 1 or step % args.log_every == 0 or step == total_steps:
                        elapsed = time.monotonic() - t_run_start
                        sec_per_step = elapsed / max(1, steps_done_this_session)
                        eta = sec_per_step * max(0, total_steps - step)
                        task_acc = {
                            t: 100.0 * win_correct[t] / win_total[t]
                            for t in TASKS
                            if win_total[t] > 0
                        }
                        _print(
                            format_step_line(step, total_steps, epoch, args.epochs, log_row, task_acc, elapsed, eta, args.mode),
                            pbar=pbar,
                        )
                        win_correct.clear()
                        win_total.clear()

                    accum_count = 0
                    accum_stats = defaultdict(float)
                    accum_counts.clear()
                    t_step = time.monotonic()

                    if step % args.eval_every == 0 or step == total_steps:
                        t_val = time.monotonic()
                        val_sc = evaluate_validation(
                            wrapper, processor, val_subset, letter_ids, device,
                            desc=f"Val-Direct @ {step}", workers=args.workers,
                            allow_prefix_cache=allow_prefix_cache,
                        )
                        val_sec = time.monotonic() - t_val
                        write_json(metrics_dir / f"val-{step:07d}.json", dict(step=step, **val_sc))
                        is_new_direct = val_sc["Macro Avg"] > best_direct_val
                        if is_new_direct:
                            best_direct_val = val_sc["Macro Avg"]
                            _atomic_save_named("best_direct")
                        _print(
                            format_val_block(step, total_steps, val_sc, base_val_sc, best_direct_val, is_new_direct, val_sec, label="DIRECT VAL"),
                            pbar=pbar,
                        )

                        if think_val_subset:
                            t_tval = time.monotonic()
                            tval_sc = evaluate_thinking_validation(
                                wrapper, processor, think_val_subset, device,
                                desc=f"Val-Think @ {step}", workers=args.workers,
                                allow_prefix_cache=allow_prefix_cache,
                            )
                            tval_sec = time.monotonic() - t_tval
                            write_json(metrics_dir / f"val-think-{step:07d}.json", dict(step=step, **tval_sc))
                            is_new_think = tval_sc["Macro Avg"] > best_think_val
                            if is_new_think:
                                best_think_val = tval_sc["Macro Avg"]
                                _atomic_save_named("best_think")
                            _print(
                                format_val_block(step, total_steps, tval_sc, base_think_sc, best_think_val, is_new_think, tval_sec, label="THINKING VAL"),
                                pbar=pbar,
                            )
                            primary_now = 0.5 * (float(val_sc["Macro Avg"]) + float(tval_sc["Macro Avg"]))
                        else:
                            primary_now = val_sc["Macro Avg"]

                        if primary_now > best_val:
                            best_val = primary_now
                            _atomic_save_named("best")

                        next_epoch = epoch + 1 if is_last_in_epoch else epoch
                        next_cursor = 0 if is_last_in_epoch else (last_cursor + 1)
                        ckpt_path = args.out / f"checkpoint-{step:07d}"
                        if not ckpt_path.exists():
                            save_checkpoint(ckpt_path, flowreg, optimizer, step, next_epoch, next_cursor, best_val, base_model=base_model)
                        t_step = time.monotonic()
            if step >= total_steps:
                break
    finally:
        if pbar is not None:
            pbar.close()

    save_checkpoint(final_dir, flowreg, base_model=base_model)
    total_elapsed = time.monotonic() - t_run_start
    print("=" * 102, flush=True)
    print(f"  DONE ({format_duration(total_elapsed)}) | Best Val Macro Avg: {best_val:.2f}%", flush=True)
    print(f"  Best  ckpt : {args.out / 'best'}", flush=True)
    print(f"  Final ckpt : {final_dir}", flush=True)
    print("=" * 102, flush=True)


def main():
    args = options()
    import fcntl
    args.out.mkdir(parents=True, exist_ok=True)
    lock_path = args.out / "train.lock"
    with lock_path.open("a+", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            lock.seek(0)
            holder = lock.read().strip() or "unknown process"
            raise RuntimeError(
                f"Output directory lock is currently held ({lock_path} -> {holder}). "
                f"Check `ps -ef | grep flowreg_train.py` and terminate any hung process before retrying."
            ) from exc
        lock.seek(0)
        lock.truncate()
        lock.write(f"pid={os.getpid()}\n")
        lock.flush()
        run(args)


if __name__ == "__main__":
    main()
