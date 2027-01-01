"""Stage-2 Coupled Bilevel Flow-GRPO (`CF-FlowGRPO`) for FlowReg on NVIDIA B300 (275 GB VRAM).

Unifies mid-layer continuous visual evidence transport and upper-layer discrete decision/reasoning
under a single bilevel trajectory policy:
    Pi_theta(tau_reg, y | I, Q) = pi_theta^flow(tau_reg | C_vis) * pi_theta^tok(y | R_1, H_<=4, Q)

Key Mechanisms (Domain-General, Zero Task/Class Heuristics, Zero Extra BBox/GPT Supervision):
  1. Early-Branching Trust-Ball Flow-SDE (TempFlow-GRPO, ICLR 2026):
     Converts the deterministic 4-step Layer-4 Euler ODE into a scale-calibrated early-branching SDE
     on steps s in B={0, 1}, yielding exact closed-form Gaussian log-likelihoods and zero-variance
     analytical velocity KL against the Stage-1 FlowReg reference policy (sending RL gradients
     directly into Layer-4 RegisterVelocityNet and Layer-0 CrossImageComparisonBlock).
  2. Coupled Dual-Mode Bilevel Optimization (Option 2):
     Simultaneously optimizes 1-Token Direct rollouts (`FlowReg`, zero test-time CoT latency) and
     concise `<think>...</think>\\nAnswer: X` rollouts (`FlowReg+`) with Dr.GRPO length-unbiased
     token normalization and logits_to_keep=L_c+1 memory efficiency.
  3. Counterfactual Visual-Gain Reward (VGS / IC-VCO, ICML 2026):
     Contrasts the ground-truth decision log-margin under transported registers R_1^(g) against the
     untransported null-register baseline R_0 (skip_velocity=True), eliminating blind language-prior
     reward hacking without any task-specific branching or bounding-box annotations.

Example (run directly from project root on B300):
    python -u scripts/ad-yk-2027/flowreg_grpo.py \
      --init-ckpt runs/flowreg-v3/flow-L4-K24-SNRL0-NullFM-S35-TB115-LA-Th35-LoRA16/best_direct \
      --data-dir runs/flowreg-v3/data \
      --out runs/flowreg-v3/flow-L4-K24-CF-FlowGRPO
"""
import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
import copy
import gc
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import sys
import tempfile
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn.functional as F

from evaluate_adapter import file_hash
from flowreg_eval_fast import (
    collate_left_padded,
    parse_thinking_prediction,
    resolve_space_option_letter_ids,
)
from flowreg_action import FlowAction, cat_actions
from flowreg_model import (
    FlowRegModule,
    FlowRegWrapper,
    apply_trust_ball_bound,
    resolve_region_9_index,
    slice_spatial_prediction,
    validate_shared_defect_evidence,
)
from flowreg_oracle_check import TASKS, option_token_ids, select_eval_subset
from flowreg_train import (
    _build_umbrella_physical_dc_mcq,
    _inject_logical_negative_into_dc_mcq,
    _is_surface_physical_record,
    _make_pbar,
    build_corpus_option_stats,
    compute_mcq_prior_offsets,
    evaluate_thinking_validation,
    evaluate_validation,
    format_duration,
    format_val_block,
    lr_multiplier,
    normalize_option_concept,
    plan_seam_free_latent_episode,
    preprocess_record_mcqs,
    save_checkpoint,
    verify_train_prefix_bit_exact,
    write_json,
)


_THINK_FORMAT_RE = re.compile(
    r"^\s*<think>(?P<think>.+?)</think>\s*Answer\s*:\s*\(?\s*(?P<ans>[A-E])\s*\)?\s*$",
    re.IGNORECASE | re.DOTALL,
)


def save_grpo_checkpoint(
    path,
    flowreg: FlowRegModule,
    optimizer=None,
    step=0,
    epoch=0,
    image_cursor=0,
    best_val=-1.0,
    base_model=None,
    frozen_lora_src_dir=None,
):
    """Atomically save FlowReg + either trainable PEFT LoRA or bit-identical frozen Stage-1 lora_adapter."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=".writing-", dir=path.parent))
    flowreg.save_pretrained(tmp)
    if frozen_lora_src_dir is not None and Path(frozen_lora_src_dir).is_dir():
        shutil.copytree(Path(frozen_lora_src_dir), tmp / "lora_adapter")
    elif base_model is not None and hasattr(base_model, "peft_config"):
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


def parse_branch_steps(spec_str, ode_steps):
    """Parse comma-separated SDE branching step indices (e.g. '0,1') clamped to [0, ode_steps)."""
    if not str(spec_str).strip():
        return ()
    out = []
    for part in str(spec_str).split(","):
        part = part.strip()
        if not part:
            continue
        idx = int(part)
        if idx < 0 or idx >= int(ode_steps):
            raise ValueError(f"Branch step {idx} out of range for ode_steps={ode_steps}")
        if idx not in out:
            out.append(idx)
    return tuple(sorted(out))


def check_clean_thinking_format(raw_text, min_words=6, max_words=110):
    """Verify concise, closed `<think>...</think>\\nAnswer: <letter>` output format."""
    m = _THINK_FORMAT_RE.match(str(raw_text or ""))
    if not m:
        return False
    body = m.group("think").strip()
    if "<think>" in body.lower() or "</think>" in body.lower():
        return False
    n_words = len(body.split())
    return int(min_words) <= n_words <= int(max_words)


def compute_option_gold_margin(logits_1d, valid_option_ids, gold_id, prior_offsets=None):
    """Compute prior-calibrated gold log-margin m(a*) = l(a*) - logsumexp_{c != a*} l(c)."""
    if len(valid_option_ids) < 2 or int(gold_id) not in valid_option_ids:
        return 0.0
    adj = []
    gold_pos = -1
    for idx, tok_id in enumerate(valid_option_ids):
        val = float(logits_1d[int(tok_id)].item())
        if prior_offsets and int(tok_id) in prior_offsets:
            val -= float(prior_offsets[int(tok_id)])
        adj.append(val)
        if int(tok_id) == int(gold_id):
            gold_pos = idx
    if gold_pos < 0:
        return 0.0
    gold_val = adj[gold_pos]
    rival_t = torch.tensor([v for i, v in enumerate(adj) if i != gold_pos], dtype=torch.float32)
    return float(gold_val - float(torch.logsumexp(rival_t, dim=0).item()))


_THINK_BOX_XYXY_RE = re.compile(
    r"(?:Box\s*:\s*)?\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]",
    re.IGNORECASE,
)
_THINK_BOX_NONE_RE = re.compile(r"Box\s*:\s*none\b", re.IGNORECASE)
_THINK_BOX_GLOBAL_RE = re.compile(r"Box\s*:\s*global\b", re.IGNORECASE)


def parse_think_box(raw_text):
    """Extract spatial commitment (`('box', [x1,y1,x2,y2])`, `('none', None)`, `('global', None)`) from `<think>`."""
    txt = str(raw_text or "")
    m_th = _THINK_FORMAT_RE.match(txt)
    body = m_th.group("think") if m_th else txt
    if _THINK_BOX_NONE_RE.search(body):
        return "none", None
    if _THINK_BOX_GLOBAL_RE.search(body):
        return "global", None
    m_box = _THINK_BOX_XYXY_RE.search(body)
    if m_box:
        vals = [max(0.0, min(1000.0, float(m_box.group(k)))) for k in range(1, 5)]
        x1, x2 = min(vals[0], vals[2]), max(vals[0], vals[2])
        y1, y2 = min(vals[1], vals[3]), max(vals[1], vals[3])
        return "box", [x1, y1, x2, y2]
    return "missing", None


def compute_box_iou_1000(box_a, box_b):
    """Compute [0, 1000]-normalized 2D bounding-box IoU + smooth center proximity in [0, 1]."""
    ax1, ay1, ax2, ay2 = [float(v) for v in box_a]
    bx1, by1, bx2, by2 = [float(v) for v in box_b]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(1.0, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1.0, (bx2 - bx1) * (by2 - by1))
    union = max(1.0, area_a + area_b - inter)
    iou = inter / union
    acx, acy = 0.5 * (ax1 + ax2), 0.5 * (ay1 + ay2)
    bcx, bcy = 0.5 * (bx1 + bx2), 0.5 * (by1 + by2)
    dist = math.hypot(acx - bcx, acy - bcy)
    prox = math.exp(-dist / 250.0)
    return float(iou), float(0.65 * iou + 0.35 * prox)


def compute_box_grounding_score(raw_text, record, task):
    """Score `<think>` spatial commitment against GT `bbox_norm` / normal `Box: none` / object `Box: global`."""
    if not isinstance(record, dict):
        return 0.0
    kind, pred_box = parse_think_box(raw_text)
    if task in ("Object Analysis", "Object Classification"):
        if kind in ("global", "none"):
            return 1.0
        return 0.0 if kind == "box" else 0.2
    if not record.get("defective"):
        return 1.0 if kind == "none" else 0.0
    gt_box = record.get("bbox_norm")
    if isinstance(gt_box, (list, tuple)) and len(gt_box) == 4:
        if kind != "box" or pred_box is None:
            return 0.0
        _, shaped = compute_box_iou_1000(pred_box, gt_box)
        return shaped
    loc = str(record.get("location") or "").strip().lower()
    if loc and kind != "none" and loc in str(raw_text or "").lower():
        return 0.75
    if kind == "box":
        return 0.35
    return 0.0


def compute_aperture_grounding_bonus(spatial_pred_g, record, task, is_correct, lambda_aperture=0.0):
    """Bayes-Symmetric Answer-Gated Internal Spatial-Aperture Bonus (works in BOTH Direct & `<think>` RL).

    - Zero on `OA / OC / DD / DA` and `0.0` whenever `is_correct == False` (zero reward farming).
    - On intact Normal `AD` (`is_correct == True`): `+lambda_aperture * (1 - focus_gate)` in `[0, lambda_ap]`.
    - On Defective `AD / DL / DC` (`is_correct == True`): `+lambda_aperture * IoU_or_Region * (0.5 + 0.5 * focus_gate)` in `[0, lambda_ap]`.
    """
    w_ap = float(lambda_aperture)
    if w_ap <= 0.0 or (not bool(is_correct)) or not isinstance(spatial_pred_g, dict) or not isinstance(record, dict):
        return 0.0
    if str(task or "") in ("Object Analysis", "Object Classification", "Defect Description", "Defect Analysis"):
        return 0.0
    if "focus_gate" in spatial_pred_g and torch.is_tensor(spatial_pred_g["focus_gate"]):
        fg_val = float(spatial_pred_g["focus_gate"].detach().float().mean().item())
    elif "anom_logit" in spatial_pred_g and torch.is_tensor(spatial_pred_g["anom_logit"]):
        fg_val = float(torch.sigmoid(spatial_pred_g["anom_logit"].detach().float()).mean().item())
    else:
        return 0.0
    fg_val = min(1.0, max(0.0, fg_val))

    if not record.get("defective"):
        return w_ap * (1.0 - fg_val)

    gt_box = record.get("bbox_norm")
    if isinstance(gt_box, (list, tuple)) and len(gt_box) == 4 and torch.is_tensor(spatial_pred_g.get("box_xyxy")):
        pred_1000 = [1000.0 * float(v) for v in spatial_pred_g["box_xyxy"].detach().float().view(4).tolist()]
        scale = 1000.0 if max(abs(float(v)) for v in gt_box) > 1.5 else 1.0
        gt_1000 = [float(v) * (1000.0 / scale) for v in gt_box]
        _, shaped = compute_box_iou_1000(pred_1000, gt_1000)
        return w_ap * shaped * (0.5 + 0.5 * fg_val)

    reg_idx = resolve_region_9_index(location=record.get("location"), bbox_norm=gt_box)
    if reg_idx is not None and torch.is_tensor(spatial_pred_g.get("grid_logits")):
        probs_9 = torch.softmax(spatial_pred_g["grid_logits"].detach().float().view(-1), dim=0)
        if int(reg_idx) < int(probs_9.numel()):
            p_reg = float(probs_9[int(reg_idx)].item())
            return w_ap * p_reg * (0.5 + 0.5 * fg_val)
    return w_ap * fg_val


def find_think_decision_token_index(
    comp_1d,
    pred_letter="",
    letter_ids=None,
    space_letter_ids=None,
    eos_token_id=None,
    tail_window=8,
):
    """Locate the terminal `'Answer: X'` option token index inside a 1D generated `<think>` completion."""
    if not torch.is_tensor(comp_1d) or int(comp_1d.numel()) < 2:
        return None
    pred_u = str(pred_letter or "").strip().upper()
    if not pred_u:
        return None
    cand_ids = set()
    for mapping in (space_letter_ids, letter_ids):
        if isinstance(mapping, dict) and pred_u in mapping:
            cand_ids.add(int(mapping[pred_u]))
    if not cand_ids:
        return None
    toks = comp_1d.tolist()
    end_pos = len(toks) - 1
    if eos_token_id is not None and end_pos >= 1 and int(toks[end_pos]) == int(eos_token_id):
        end_pos -= 1
    low_pos = max(0, end_pos - max(1, int(tail_window)) + 1)
    for idx in range(end_pos, low_pos - 1, -1):
        if int(toks[idx]) in cand_ids:
            return int(idx)
    return None


def compute_think_token_weights(
    comp_1d,
    pred_letter="",
    letter_ids=None,
    space_letter_ids=None,
    eos_token_id=None,
    ans_weight=0.55,
):
    """Build an exact convex token-weight vector (`sum == 1.0`) decoupling `<think>` rationale from `Answer: X`.

    Eliminates 1/L (~2.2%) terminal decision credit dilution in `<think>` sequences while matching
    surrogate and token-KL weights at every token position so the analytical KL temperature stays
    invariant (`pi*(y_t) \\propto pi_ref(y_t) * exp(A / beta_tok)` for all t).
    """
    n_tok = int(comp_1d.numel()) if torch.is_tensor(comp_1d) else 0
    if n_tok <= 0:
        return torch.zeros((0,), dtype=torch.float32)
    if n_tok == 1 or float(ans_weight) <= 0.0:
        return torch.full((n_tok,), 1.0 / float(n_tok), dtype=torch.float32)
    t_ans = find_think_decision_token_index(
        comp_1d,
        pred_letter=pred_letter,
        letter_ids=letter_ids,
        space_letter_ids=space_letter_ids,
        eos_token_id=eos_token_id,
    )
    if t_ans is None:
        return torch.full((n_tok,), 1.0 / float(n_tok), dtype=torch.float32)
    a_w = min(0.90, max(0.0, float(ans_weight)))
    rem_w = (1.0 - a_w) / float(n_tok - 1)
    weights = torch.full((n_tok,), rem_w, dtype=torch.float32)
    weights[int(t_ans)] = a_w
    return weights


def effective_task_box_weight(task, lambda_box=0.0):
    """Gate spatial box reward by task role: active on spatial/taxonomy tasks, 0 on pure attribute/functional tasks (`DD`, `DA`)."""
    if str(task or "") in ("Defect Description", "Defect Analysis"):
        return 0.0
    return float(lambda_box)


def compute_null_spatial_penalty(raw_text, record, task, is_correct, fp_penalty=0.0):
    """Bayes-Symmetric Null-Hypothesis & Spatial-Consistency Penalty (Direct & `<think>` parity).

    - On `OA / OC`: returns `0.0`.
    - On `DD / DA` (non-spatial appearance/functional tasks): penalizes wrong answers (`-0.75 * pen_w`) without
      forcing pixel-box formatting penalties when the answer is right.
    - On Normal images (`defective == False`): penalizes Type-I false alarms (`is_correct == False`)
      and hallucinated localized `Box: [x1, y1, x2, y2]` coordinates (`-pen_w` if both, `-0.75 * pen_w` if one).
    - On Defective images (`defective == True`): symmetrically penalizes Type-II missed defects
      (`is_correct == False`) and premature `Box: none` collapse (`-pen_w` if both, `-0.75 * pen_w` if one),
      eliminating Direct-mode `"No."` drift while enforcing `<think>` box-verdict consistency.
    """
    pen_w = float(fp_penalty)
    if pen_w <= 0.0 or not isinstance(record, dict):
        return 0.0
    if task in ("Object Analysis", "Object Classification"):
        return 0.0
    if task in ("Defect Description", "Defect Analysis"):
        return 0.0 if bool(is_correct) else (-0.75 * pen_w)
    kind, _ = parse_think_box(raw_text)
    if not record.get("defective"):
        if (not bool(is_correct)) and kind == "box":
            return -pen_w
        if (not bool(is_correct)) or kind == "box":
            return -0.75 * pen_w
        return 0.0
    if (not bool(is_correct)) and kind == "none":
        return -pen_w
    if (not bool(is_correct)) or kind == "none":
        return -0.75 * pen_w
    return 0.0


def compute_null_quietness_bonus(delta_norm_g, delta_norm_ref, is_defective, lambda_quiet=0.0):
    """Reward quieter Layer-4 register displacement (`Delta R -> 0`) on intact Normal images."""
    w_q = float(lambda_quiet)
    if w_q <= 0.0 or is_defective is not False:
        return 0.0
    ref_n = float(delta_norm_ref)
    cur_n = float(delta_norm_g)
    denom = max(0.015, 0.25 * ref_n)
    return w_q * math.tanh((ref_n - cur_n) / denom)


_NULL_DECOY_DEFECT_NOUNS = (
    "Crack",
    "Discoloration",
    "Deformation",
    "Missing component",
    "Surface damage",
    "Leakage",
    "Loose connection",
    "Tear",
    "Contamination",
    "Misalignment",
)
_NULL_DECOY_REGIONS = (
    "top left", "top center", "top right",
    "middle left", "center", "middle right",
    "bottom left", "bottom center", "bottom right",
)


def build_null_verification_episode(record, rng, episode_tag="null"):
    """Construct an EGVLR-style Null-Hypothesis Verification / Local Decoy MCQ on a real paired Normal image.

    Trains both `FlowReg` and `<think>` (`Box: none`) to reject affirmative defect nouns (`Crack`, `Leakage`,
    `Tear`, `Missing component`) and false local regions when the query matches the normal reference.
    """
    letters = ("A", "B", "C", "D")
    if rng.random() < 0.65:
        gold_txt = "No defect; matches the normal reference"
        distractors = rng.sample(_NULL_DECOY_DEFECT_NOUNS, 3)
        q_txt = (
            "Compare the inspected object against the normal reference image. "
            "Which option accurately identifies the manufacturing defect present, if any?"
        )
        task_name = "Anomaly Detection"
    else:
        probe_reg = rng.choice(_NULL_DECOY_REGIONS)
        gold_txt = f"None; the {probe_reg} and all other regions match the normal reference"
        alt_regs = rng.sample([r for r in _NULL_DECOY_REGIONS if r != probe_reg], 2)
        distractors = [probe_reg.capitalize(), alt_regs[0].capitalize(), alt_regs[1].capitalize()]
        q_txt = (
            f"Inspect the {probe_reg} region and surrounding structure against the normal reference. "
            "Where is any manufacturing defect located?"
        )
        task_name = "Anomaly Detection"

    pool = [gold_txt] + list(distractors)
    rng.shuffle(pool)
    opts = {k: v for k, v in zip(letters, pool)}
    ans = next(k for k, v in opts.items() if v == gold_txt)

    ep = dict(record)
    base_id = str(record.get("id") or record["image"])
    ep["id"] = f"{base_id}::nullcal_{episode_tag}"
    ep["defective"] = False
    ep["bbox_norm"] = None
    ep["is_null_calibration"] = True
    ep["mcqs"] = [{"task": task_name, "question": q_txt, "options": opts, "answer": ans}]
    return ep


def compute_counterfactual_reward(
    is_correct,
    margin_transported,
    margin_null,
    alpha_cf=0.35,
    tau_margin=1.5,
    format_bonus=0.0,
    box_score=0.0,
    lambda_box=0.0,
    null_penalty=0.0,
    quiet_bonus=0.0,
    aperture_bonus=0.0,
):
    """Answer-Gated Spatial-Counterfactual & Null-Calibrated Coupled Reward (zero external SBERT models)."""
    acc = 1.0 if bool(is_correct) else 0.0
    gain = 0.0
    if float(alpha_cf) > 0.0:
        tau = max(1e-4, float(tau_margin))
        gain = float(alpha_cf) * math.tanh((float(margin_transported) - float(margin_null)) / tau)
    coupled_box = (float(lambda_box) * float(box_score)) if (bool(is_correct) and float(lambda_box) > 0.0) else 0.0
    return acc + coupled_box + float(format_bonus) + gain + float(null_penalty) + float(quiet_bonus) + float(aperture_bonus)


def standardize_group_advantages(rewards_list, eps=1e-6, flat_tol=1e-5):
    """Compute zero-mean unit-std group-relative advantages; returns (advantages_tensor, is_flat)."""
    r = torch.tensor(rewards_list, dtype=torch.float32)
    if r.numel() < 2:
        return torch.zeros_like(r), True
    std = float(r.std(unbiased=False).item())
    if std < float(flat_tol):
        return torch.zeros_like(r), True
    adv = (r - r.mean()) / (std + float(eps))
    return adv, False


def repeat_single_input(inp_dict, repeats):
    """Replicate a B=1 model input dict across `repeats` trajectories along batch dim 0."""
    repeats = int(repeats)
    if repeats == 1:
        return dict(inp_dict)
    out = {}
    for k, v in inp_dict.items():
        if k == "_latent_op":
            if v is not None:
                out["_latent_ops"] = [v] * repeats
        elif k == "_latent_ops" and isinstance(v, list) and len(v) == 1:
            out["_latent_ops"] = list(v) * repeats
        elif not torch.is_tensor(v):
            out[k] = v
        elif k in ("pixel_values", "image_grid_thw"):
            out[k] = v.repeat(repeats, *([1] * (v.ndim - 1)))
        elif v.ndim >= 1 and v.shape[0] == 1:
            out[k] = v.expand(repeats, *v.shape[1:]).contiguous()
        else:
            out[k] = v
    return out


def trim_generated_completion(gen_row_1d, pad_token_id, eos_token_id):
    """Strip trailing pad tokens while keeping up to and including the first EOS token."""
    toks = gen_row_1d.tolist()
    if eos_token_id is not None and int(eos_token_id) in toks:
        first_eos = toks.index(int(eos_token_id))
        return gen_row_1d[: first_eos + 1]
    end = len(toks)
    if pad_token_id is not None:
        while end > 1 and toks[end - 1] == int(pad_token_id):
            end -= 1
    return gen_row_1d[: max(1, end)]


def append_completion_to_prompt(prompt_inp, comp_1d):
    """Append generated 1D token tensor `comp_1d` onto a B=1 prompt dict for logprob scoring."""
    comp_clean = comp_1d.detach().clone()
    comp_2d = comp_clean.view(1, -1).to(device=prompt_inp["input_ids"].device, dtype=prompt_inp["input_ids"].dtype)
    out = dict(prompt_inp)
    out["input_ids"] = torch.cat([prompt_inp["input_ids"], comp_2d], dim=1)
    out["attention_mask"] = torch.cat(
        [prompt_inp["attention_mask"], torch.ones_like(comp_2d, dtype=prompt_inp["attention_mask"].dtype)],
        dim=1,
    )
    for key in ("mm_token_type_ids", "token_type_ids"):
        if key in prompt_inp and torch.is_tensor(prompt_inp[key]):
            out[key] = torch.cat([prompt_inp[key], prompt_inp[key].new_zeros(comp_2d.shape)], dim=1)
    out.pop("position_ids", None)
    return out


@contextmanager
def use_reference_lora_weights(base_model, ref_lora_tensors):
    """Zero-copy pointer swap to evaluate the frozen Stage-1 LoRA reference policy in O(1)."""
    if not ref_lora_tensors:
        yield
        return
    saved = []
    param_map = dict(base_model.named_parameters())
    try:
        for name, ref_t in ref_lora_tensors.items():
            p = param_map.get(name)
            if p is not None:
                saved.append((p, p.data))
                p.data = ref_t
        yield
    finally:
        for p, orig_data in saved:
            p.data = orig_data


def extract_sequence_logprobs(logits_3d, target_1d):
    """Extract per-token log-probabilities for the final `len(target_1d)` target tokens."""
    idx_clean = target_1d.detach().clone().long()
    n_tok = int(idx_clean.numel())
    # When called with logits_to_keep = n_tok + 1 (or full logits), slice [-n_tok - 1 : -1] predicts target_1d
    pred_logits = logits_3d[0, -n_tok - 1 : -1, :].float()
    log_probs = F.log_softmax(pred_logits, dim=-1)
    return log_probs.gather(1, idx_clean.view(-1, 1)).squeeze(1)


def slice_single_l4_context(l4_ctx_batched, row_idx):
    """Extract a single B=1 Layer-4 context dict from a batched `capture_l4_context` pass."""
    i = int(row_idx)
    span_g = l4_ctx_batched.get("span_grids")
    ds_b = l4_ctx_batched.get("h_vis_deepstack")
    return dict(
        h_r=l4_ctx_batched["h_r"][i : i + 1],
        h_vis=l4_ctx_batched["h_vis"][i : i + 1],
        vis_roles=l4_ctx_batched["vis_roles"][i : i + 1] if l4_ctx_batched["vis_roles"] is not None else None,
        vis_mask=l4_ctx_batched["vis_mask"][i : i + 1] if l4_ctx_batched["vis_mask"] is not None else None,
        h_vis_l0=l4_ctx_batched["h_vis_l0"][i : i + 1] if l4_ctx_batched["h_vis_l0"] is not None else None,
        h_vis_deepstack=ds_b[i : i + 1] if ds_b is not None else None,
        span_grids=[span_g[i]] if (span_g is not None and i < len(span_g)) else None,
        q_tokens=l4_ctx_batched["q_tokens"][i : i + 1] if l4_ctx_batched["q_tokens"] is not None else None,
        q_mask=l4_ctx_batched["q_mask"][i : i + 1] if l4_ctx_batched["q_mask"] is not None else None,
        q_summary=l4_ctx_batched["q_summary"][i : i + 1] if l4_ctx_batched["q_summary"] is not None else None,
    )


def _sample_sde_registers_from_l4(
    wrapper,
    l4_ctx,
    group_size,
    sde_eta,
    sde_decay,
    branch_steps,
    subspace_eta_mult=None,
    return_spatial=False,
):
    """Sample G Trust-Ball-bounded Flow-SDE register trajectories from a B=1 Layer-4 context."""
    cfg = wrapper.flowreg.config
    vnet = wrapper.flowreg.velocity_net
    q_readout = wrapper.flowreg.query_readout
    ode_steps = int(cfg["ode_steps"])
    solver = str(cfg["solver"])
    max_ratio = float(cfg.get("max_transport_ratio", 0.0))
    eff_sub_mult = subspace_eta_mult if cfg.get("platonic_subspaces", False) else None

    h_r0 = l4_ctx["h_r"].expand(int(group_size), -1, -1).contiguous()
    x_sde, old_flow_logp, sde_traj, _, spatial_g = vnet.rollout_sde(
        h_r0,
        h_vis=l4_ctx["h_vis"],
        vis_roles=l4_ctx["vis_roles"],
        vis_mask=l4_ctx["vis_mask"],
        q_summary=l4_ctx["q_summary"],
        h_vis_l0=l4_ctx["h_vis_l0"],
        span_grids=l4_ctx["span_grids"],
        q_tokens=l4_ctx["q_tokens"],
        q_mask=l4_ctx["q_mask"],
        steps=ode_steps,
        solver=solver,
        sde_eta=sde_eta,
        sde_decay=sde_decay,
        branch_steps=branch_steps,
        antithetic=True,
        h_vis_deepstack=l4_ctx.get("h_vis_deepstack"),
        subspace_eta_mult=eff_sub_mult,
        return_spatial=True,
    )
    if q_readout is not None and l4_ctx["q_tokens"] is not None:
        vis_enc_1, _ = vnet.encode_visual_with_saliency(
            l4_ctx["h_vis"],
            vis_roles=l4_ctx["vis_roles"],
            h_vis_l0=l4_ctx["h_vis_l0"],
            vis_mask=l4_ctx["vis_mask"],
            span_grids=l4_ctx["span_grids"],
            h_vis_deepstack=l4_ctx.get("h_vis_deepstack"),
        )
        q_tok_g = l4_ctx["q_tokens"].expand(int(group_size), -1, -1)
        q_msk_g = l4_ctx["q_mask"].expand(int(group_size), -1) if l4_ctx["q_mask"] is not None else None
        vis_g = vis_enc_1.expand(int(group_size), -1, -1) if vis_enc_1 is not None else None
        vm_g = l4_ctx["vis_mask"].expand(int(group_size), -1) if l4_ctx["vis_mask"] is not None else None
        x_sde = x_sde + q_readout(x_sde, q_tok_g, q_mask=q_msk_g, vis_encoded=vis_g, vis_mask=vm_g)

    r1_group, delta_group = apply_trust_ball_bound(h_r0, x_sde - h_r0, max_ratio)
    if cfg.get("patch_delta"):
        r1_group = FlowAction.from_spatial(r1_group, spatial_g)
    delta_norms_1d = delta_group.pow(2).mean(dim=(1, 2)).sqrt().detach()
    tnorm = float(delta_group.pow(2).mean().sqrt().item())
    if return_spatial:
        return r1_group, old_flow_logp, sde_traj, tnorm, delta_norms_1d, spatial_g
    return r1_group, old_flow_logp, sde_traj, tnorm, delta_norms_1d


def _recompute_live_group_registers(wrapper, grp, traj_indices, device, flowreg_override=None):
    """Recompute differentiable (or reference) Layer-4 transported registers `R_1` for `traj_indices`."""
    fmod = flowreg_override if flowreg_override is not None else wrapper.flowreg
    cfg = fmod.config
    vnet = fmod.velocity_net
    q_readout = fmod.query_readout
    ode_steps = int(cfg["ode_steps"])
    solver = str(cfg["solver"])
    max_ratio = float(cfg.get("max_transport_ratio", 0.0))

    l4 = {
        k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v)
        for k, v in grp["l4_context"].items()
    }
    idx_list = [int(i) for i in traj_indices]
    m_bsz = len(idx_list)
    h_r0 = l4["h_r"].expand(m_bsz, -1, -1).contiguous()
    needs_map = bool(cfg.get("patch_delta"))
    x_live = vnet.recompute_sde_endpoint(
        l4["h_r"],
        grp.get("sde_traj", ()),
        traj_indices=idx_list,
        h_vis=l4["h_vis"],
        vis_roles=l4["vis_roles"],
        vis_mask=l4["vis_mask"],
        q_summary=l4["q_summary"],
        h_vis_l0=l4["h_vis_l0"],
        span_grids=l4["span_grids"],
        q_tokens=l4["q_tokens"],
        q_mask=l4["q_mask"],
        steps=ode_steps,
        solver=solver,
        h_vis_deepstack=l4.get("h_vis_deepstack"),
        return_spatial=needs_map,
    )
    if needs_map:
        x_live, spatial = x_live
    if q_readout is not None and l4["q_tokens"] is not None:
        vis_enc_1, _ = vnet.encode_visual_with_saliency(
            l4["h_vis"],
            vis_roles=l4["vis_roles"],
            h_vis_l0=l4["h_vis_l0"],
            vis_mask=l4["vis_mask"],
            span_grids=l4["span_grids"],
            h_vis_deepstack=l4.get("h_vis_deepstack"),
        )
        q_tok_m = l4["q_tokens"].expand(m_bsz, -1, -1)
        q_msk_m = l4["q_mask"].expand(m_bsz, -1) if l4["q_mask"] is not None else None
        vis_m = vis_enc_1.expand(m_bsz, -1, -1) if vis_enc_1 is not None else None
        vm_m = l4["vis_mask"].expand(m_bsz, -1) if l4["vis_mask"] is not None else None
        x_live = x_live + q_readout(x_live, q_tok_m, q_mask=q_msk_m, vis_encoded=vis_m, vis_mask=vm_m)

    r1_live, _ = apply_trust_ball_bound(h_r0, x_live - h_r0, max_ratio)
    return FlowAction.from_spatial(r1_live, spatial) if needs_map else r1_live


@torch.no_grad()
def rollout_think_groups_batched(
    wrapper,
    processor,
    prepared_think_prompts,
    letter_ids,
    group_size,
    pad_token_id,
    eos_token_id,
    device,
    max_new_tokens=96,
    think_temp=0.90,
    sde_eta=0.18,
    sde_decay=0.70,
    branch_steps=(0, 1),
    alpha_cf=0.35,
    tau_margin=1.5,
    format_bonus_weight=0.15,
    lambda_box=0.0,
    fp_penalty=0.0,
    lambda_quiet=0.0,
    space_letter_ids=None,
    think_ans_weight=0.55,
    subspace_eta_mult=None,
    lambda_aperture=0.0,
):
    """Batched multi-prompt `<think>` rollout: runs M*G autoregressive sequences in ONE B300 generate() call."""
    if not prepared_think_prompts:
        return []
    if space_letter_ids is None and hasattr(processor, "tokenizer"):
        space_letter_ids = resolve_space_option_letter_ids(processor.tokenizer)
    if len(prepared_think_prompts) == 1:
        p0 = prepared_think_prompts[0]
        d_gpu = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in p0["dir_inputs"].items()}
        t_gpu = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in p0["think_inputs"].items()}
        return [
            rollout_think_group(
                wrapper, processor, d_gpu, t_gpu, p0["mcq"], letter_ids, p0["prior_offsets"],
                group_size=group_size, pad_token_id=pad_token_id, eos_token_id=eos_token_id,
                max_new_tokens=max_new_tokens, think_temp=think_temp, sde_eta=sde_eta,
                sde_decay=sde_decay, branch_steps=branch_steps, alpha_cf=alpha_cf,
                tau_margin=tau_margin, format_bonus_weight=format_bonus_weight,
                record=p0.get("record"), lambda_box=lambda_box,
                fp_penalty=fp_penalty, lambda_quiet=lambda_quiet,
                is_anchor=bool(p0.get("is_anchor", False)),
                space_letter_ids=space_letter_ids,
                think_ans_weight=think_ans_weight,
                subspace_eta_mult=subspace_eta_mult,
                lambda_aperture=lambda_aperture,
            )
        ]

    wrapper.flowreg.eval()
    wrapper.base_model.eval()
    g_sz = int(group_size)
    m_prompts = len(prepared_think_prompts)

    # 1. Batched Null-Transport Direct margins + Batched Layer-4 Think context capture
    dir_batch_cpu = collate_left_padded([{"inputs": p["dir_inputs"]} for p in prepared_think_prompts], pad_token_id)
    dir_batch_gpu = {
        k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in dir_batch_cpu.items()
    }
    null_out, _, _ = wrapper.forward_with_registers(
        dir_batch_gpu, skip_velocity=False, use_cache=False, logits_to_keep=1
    )
    null_logits_m = null_out.logits[:, -1, :].float()

    th_batch_cpu = collate_left_padded([{"inputs": p["think_inputs"]} for p in prepared_think_prompts], pad_token_id)
    th_batch_gpu = {
        k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in th_batch_cpu.items()
    }
    _, th_ctx_m, _ = wrapper.forward_with_registers(
        th_batch_gpu, capture_l4_context=True, stop_at_l4=True, use_cache=False
    )
    l4_m = th_ctx_m["l4_context"]

    # 2. Sample G Flow-SDE register trajectories per prompt & batch Direct margin evaluation
    per_prompt_meta = []
    rep_dir_items = []
    rep_think_items = []
    r1_chunks = []
    for i, p in enumerate(prepared_think_prompts):
        mcq = p["mcq"]
        opts = mcq["options"]
        gold_letter = str(mcq["answer"]).strip().upper()
        gold_id = int(letter_ids[gold_letter])
        valid_ids = [int(letter_ids[ch]) for ch in sorted(opts.keys()) if ch in letter_ids]
        m_null = compute_option_gold_margin(null_logits_m[i], valid_ids, gold_id, prior_offsets=p["prior_offsets"])

        l4_i = slice_single_l4_context(l4_m, i)
        r1_i, old_lp_i, traj_i, tnorm_i, dnorms_i, sp_i = _sample_sde_registers_from_l4(
            wrapper, l4_i, g_sz, sde_eta, sde_decay, branch_steps,
            subspace_eta_mult=subspace_eta_mult, return_spatial=True,
        )
        per_prompt_meta.append({
            "mcq": mcq,
            "record": p.get("record"),
            "is_anchor": bool(p.get("is_anchor", False)),
            "prior_offsets": p["prior_offsets"],
            "gold_letter": gold_letter,
            "gold_id": gold_id,
            "valid_ids": valid_ids,
            "m_null": m_null,
            "l4_ctx": l4_i,
            "r1_group": r1_i,
            "old_flow_logp": old_lp_i,
            "sde_traj": traj_i,
            "tnorm": tnorm_i,
            "delta_norms": dnorms_i,
            "spatial_pred": sp_i,
            "think_inp_cpu": p["think_inputs"],
        })
        r1_chunks.append(r1_i)
        for _ in range(g_sz):
            rep_dir_items.append({"inputs": p["dir_inputs"]})
            rep_think_items.append({"inputs": p["think_inputs"]})

    r1_all = cat_actions(r1_chunks)
    rep_dir_cpu = collate_left_padded(rep_dir_items, pad_token_id)
    rep_dir_gpu = {
        k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in rep_dir_cpu.items()
    }
    dir_out_all, _, _ = wrapper.forward_with_registers(
        rep_dir_gpu, override_registers=r1_all, use_cache=False, logits_to_keep=1
    )
    dir_logits_all = dir_out_all.logits[:, -1, :].float()

    # 3. Single Batched M*G `<think>` generate() call (with automatic OOM half-split fallback)
    def _gen_chunk(items_slice, r1_slice):
        b_cpu = collate_left_padded(items_slice, pad_token_id)
        b_gpu = {
            k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in b_cpu.items()
        }
        p_len = int(b_gpu["input_ids"].shape[1])
        try:
            g_ids = wrapper.generate(
                override_registers=r1_slice,
                **b_gpu,
                do_sample=True,
                temperature=float(think_temp),
                top_p=0.95,
                top_k=0,
                num_beams=1,
                max_new_tokens=int(max_new_tokens),
                pad_token_id=pad_token_id,
            )
            return [g_ids[r, p_len:] for r in range(g_ids.shape[0])]
        except torch.cuda.OutOfMemoryError:
            if len(items_slice) == 1:
                raise
            b_gpu = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            mid = len(items_slice) // 2
            return _gen_chunk(items_slice[:mid], r1_slice[:mid]) + _gen_chunk(items_slice[mid:], r1_slice[mid:])

    raw_comp_rows = _gen_chunk(rep_think_items, r1_all)
    trimmed_comps = [trim_generated_completion(row, pad_token_id, eos_token_id) for row in raw_comp_rows]
    decoded_all = [processor.tokenizer.decode(c.tolist(), skip_special_tokens=True) for c in trimmed_comps]

    results = []
    for i, meta in enumerate(per_prompt_meta):
        base_idx = i * g_sz
        mcq = meta["mcq"]
        opts = mcq["options"]
        rewards, comp_tensors, tok_weight_tensors, correct_flags, fmt_flags, cf_gains, box_scores, ap_scores = [], [], [], [], [], [], [], []
        gen_tok_count = 0
        for g in range(g_sz):
            flat_idx = base_idx + g
            c_1d = trimmed_comps[flat_idx]
            c_cpu = c_1d.detach().cpu().clone()
            comp_tensors.append(c_cpu)
            gen_tok_count += int(c_1d.numel())

            raw_txt = decoded_all[flat_idx]
            pred_letter, _ = parse_thinking_prediction(raw_txt, opts)
            tok_weight_tensors.append(
                compute_think_token_weights(
                    c_cpu,
                    pred_letter=pred_letter,
                    letter_ids=letter_ids,
                    space_letter_ids=space_letter_ids,
                    eos_token_id=eos_token_id,
                    ans_weight=think_ans_weight,
                )
            )
            is_ok = (pred_letter == meta["gold_letter"])
            fmt_ok = check_clean_thinking_format(raw_txt)
            rec_meta = meta.get("record")
            is_def_meta = bool(rec_meta["defective"]) if (isinstance(rec_meta, dict) and "defective" in rec_meta) else None
            b_sc = compute_box_grounding_score(raw_txt, rec_meta, mcq["task"])
            null_pen = compute_null_spatial_penalty(raw_txt, rec_meta, mcq["task"], is_ok, fp_penalty=fp_penalty)
            q_bon = compute_null_quietness_bonus(
                float(meta["delta_norms"][g].item()), meta["tnorm"], is_def_meta, lambda_quiet=lambda_quiet
            )
            ap_bon = compute_aperture_grounding_bonus(
                slice_spatial_prediction(meta.get("spatial_pred"), g),
                rec_meta,
                mcq["task"],
                is_ok,
                lambda_aperture=lambda_aperture,
            )
            m_g = compute_option_gold_margin(
                dir_logits_all[flat_idx], meta["valid_ids"], meta["gold_id"], prior_offsets=meta["prior_offsets"]
            )
            eff_lbox = effective_task_box_weight(mcq["task"], lambda_box)
            rew = compute_counterfactual_reward(
                is_ok,
                m_g,
                meta["m_null"],
                alpha_cf=alpha_cf,
                tau_margin=tau_margin,
                format_bonus=(float(format_bonus_weight) if fmt_ok else 0.0),
                box_score=b_sc,
                lambda_box=eff_lbox,
                null_penalty=null_pen,
                quiet_bonus=q_bon,
                aperture_bonus=ap_bon,
            )
            rewards.append(rew)
            correct_flags.append(int(is_ok))
            fmt_flags.append(int(fmt_ok))
            cf_gains.append(m_g - meta["m_null"])
            box_scores.append(b_sc)
            ap_scores.append(ap_bon)

        advantages, is_flat = standardize_group_advantages(rewards)
        results.append({
            "kind": "think",
            "task": mcq["task"],
            "is_anchor": meta["is_anchor"],
            "sde_eta": float(sde_eta),
            "l4_context": meta["l4_ctx"],
            "sde_traj": meta["sde_traj"],
            "old_flow_logp": meta["old_flow_logp"].detach(),
            "r1_group": meta["r1_group"].detach(),
            "completions_cpu": comp_tensors,
            "token_weights_cpu": tok_weight_tensors,
            "think_inp_cpu": meta["think_inp_cpu"],
            "rewards": rewards,
            "advantages": advantages.to(device),
            "is_flat": is_flat,
            "correct_mean": sum(correct_flags) / float(len(correct_flags)),
            "fmt_mean": sum(fmt_flags) / float(len(fmt_flags)),
            "box_mean": sum(box_scores) / float(len(box_scores)),
            "aperture_mean": sum(ap_scores) / float(len(ap_scores)),
            "cf_gain_mean": sum(cf_gains) / float(len(cf_gains)),
            "gen_tokens": gen_tok_count,
            "transport_norm": meta["tnorm"],
        })
    return results


def _score_direct_trajectory_group(
    logits_g,
    valid_ids,
    gold_id,
    m_null,
    prior_offsets=None,
    alpha_cf=0.35,
    tau_margin=1.5,
    action_temp=1.0,
    is_defective=None,
    delta_norms=None,
    base_tnorm=None,
    fp_penalty=0.0,
    lambda_quiet=0.0,
    quiet_norm_tol=0.14,
    spatial_pred=None,
    record=None,
    task=None,
    lambda_aperture=0.0,
):
    """Compute zero-variance Rao-Blackwellized Flow rewards + unbiased discrete Token rewards."""
    g_sz = int(logits_g.shape[0])
    gold_pos = valid_ids.index(int(gold_id))
    temp = max(1e-3, float(action_temp))
    tau_m = max(1e-4, float(tau_margin))
    a_cf = float(alpha_cf)
    # Bayes-Symmetric Type-I / Type-II error sensitivity across Normal (False) and Defective (True)
    err_w = float(fp_penalty) if (is_defective is not None) else 0.0
    ref_tn = float(base_tnorm) if (base_tnorm is not None) else (
        float(delta_norms.mean().item()) if torch.is_tensor(delta_norms) else 0.0
    )

    rewards_flow = []
    rewards_tok = []
    action_ids = []
    greedy_flags = []
    p_golds = []
    cf_gains = []
    ap_bonuses = []
    cand_probs_rows = []
    act_adv_rows = []
    m_opts = len(valid_ids)
    r_opt_vec = torch.full((m_opts,), -err_w, dtype=torch.float32)
    r_opt_vec[gold_pos] = 1.0

    for g in range(g_sz):
        row_logits = logits_g[g]
        cand_raw = []
        for tok_id in valid_ids:
            v = float(row_logits[tok_id].item())
            if prior_offsets and tok_id in prior_offsets:
                v -= float(prior_offsets[tok_id])
            cand_raw.append(v)
        cand_t = torch.tensor(cand_raw, dtype=torch.float32)
        probs_1 = F.softmax(cand_t, dim=0)
        p_gold = float(probs_1[gold_pos].item())
        greedy_ok = (int(probs_1.argmax().item()) == gold_pos)

        probs_act = F.softmax(cand_t / temp, dim=0)
        pick_idx = int(torch.multinomial(probs_act, num_samples=1).item())
        act_id = valid_ids[pick_idx]
        act_ok = (act_id == int(gold_id))

        m_g = compute_option_gold_margin(row_logits, valid_ids, gold_id, prior_offsets=prior_offsets)
        cf_bonus = (a_cf * math.tanh((m_g - float(m_null)) / tau_m)) if a_cf > 0.0 else 0.0
        q_bonus = (
            compute_null_quietness_bonus(float(delta_norms[g].item()), ref_tn, is_defective, lambda_quiet=lambda_quiet)
            if torch.is_tensor(delta_norms)
            else 0.0
        )
        ap_bonus = (
            compute_aperture_grounding_bonus(
                slice_spatial_prediction(spatial_pred, g),
                record,
                task,
                greedy_ok,
                lambda_aperture=lambda_aperture,
            )
            if (spatial_pred is not None and float(lambda_aperture) > 0.0)
            else 0.0
        )
        err_flow_pen = -err_w * (1.0 - p_gold) if err_w > 0.0 else 0.0
        err_tok_pen = (-err_w if (err_w > 0.0 and not act_ok) else 0.0)

        # Rao-Blackwellized zero-coin-flip reward for continuous Layer-0/4 Flow-SDE velocity update
        r_flow = (0.5 if greedy_ok else 0.0) + p_gold + cf_bonus + q_bonus + ap_bonus + err_flow_pen
        # Unbiased discrete sample reward for legacy single-action token policy update
        r_tok = (1.0 if act_ok else 0.0) + cf_bonus + ap_bonus + err_tok_pen

        # Exact All-Option Rao-Blackwellized Action Advantages (0 coin-flip dropout on hard wrong prompts!)
        r_mean_g = float((probs_1 * r_opt_vec).sum().item())
        r_var_g = float((probs_1 * (r_opt_vec - r_mean_g).pow(2)).sum().clamp_min(0.0).item())
        r_std_g = math.sqrt(r_var_g)
        traj_w = max(0.35, min(2.2, 1.0 + cf_bonus + q_bonus + ap_bonus))
        if r_std_g > 1e-6:
            adv_m = (traj_w / float(g_sz)) * ((r_opt_vec - r_mean_g) / max(r_std_g, 0.15))
        else:
            adv_m = torch.zeros_like(r_opt_vec)
        cand_probs_rows.append(probs_1)
        act_adv_rows.append(adv_m)

        rewards_flow.append(r_flow)
        rewards_tok.append(r_tok)
        action_ids.append(act_id)
        greedy_flags.append(int(greedy_ok))
        p_golds.append(p_gold)
        cf_gains.append(m_g - float(m_null))
        ap_bonuses.append(ap_bonus)

    # Hard-Boundary Probability Saturation Gate:
    # CRITICAL Bayes-Symmetry Invariant: `act_adv_t` (Pathwise all-option classification gradient) and `adv_tok`
    # MUST gate identically on `is_prob_saturated` for BOTH Normal (`False`) and Defective (`True`) prompts!
    # Letting `has_quiet_drive` un-gate `act_adv_t` on solved Normal prompts (`p("No.") >= 0.92`) while skipping
    # solved Defective prompts (`p("Yes.") >= 0.92`) induced a 3.3:1 `"No."` threshold drift (+10p Norm / -12p Def).
    is_prob_saturated = (
        all(greedy_flags)
        and min(p_golds) >= 0.92
        and (max(p_golds) - min(p_golds)) < 0.04
    )
    has_quiet_drive = (
        (is_defective is False)
        and (float(lambda_quiet) > 0.0)
        and (delta_norms is not None)
        and (ref_tn > float(quiet_norm_tol))
    )
    is_flow_saturated = (not has_quiet_drive) and is_prob_saturated

    cand_probs_t = torch.stack(cand_probs_rows, dim=0)
    act_adv_t = torch.stack(act_adv_rows, dim=0)
    if is_prob_saturated or float(act_adv_t.abs().max().item()) <= 1e-6:
        act_adv_t = torch.zeros_like(act_adv_t)
        flat_pathwise = True
    else:
        flat_pathwise = False

    rf_t = torch.tensor(rewards_flow, dtype=torch.float32)
    rf_std = float(rf_t.std(unbiased=False).item()) if g_sz > 1 else 0.0
    if is_flow_saturated or rf_std <= 1e-6:
        adv_flow = torch.zeros(g_sz, dtype=torch.float32)
        flat_flow = True
    elif all(greedy_flags) and min(p_golds) >= 0.80:
        adv_flow = (rf_t - rf_t.mean()) / max(rf_std, 0.04)
        flat_flow = False
    else:
        adv_flow = (rf_t - rf_t.mean()) / (rf_std + 1e-6)
        flat_flow = False
    if is_prob_saturated:
        adv_tok = torch.zeros(g_sz, dtype=torch.float32)
        flat_tok = True
    else:
        adv_tok, flat_tok = standardize_group_advantages(rewards_tok, flat_tol=1e-5)
    return {
        "rewards": rewards_flow,
        "rewards_tok": rewards_tok,
        "advantages_flow": adv_flow.to(logits_g.device),
        "advantages": adv_tok.to(logits_g.device),
        "action_ids": torch.tensor(action_ids, device=logits_g.device, dtype=torch.long),
        "valid_ids": [int(x) for x in valid_ids],
        "prior_offsets": dict(prior_offsets) if prior_offsets else None,
        "cand_probs": cand_probs_t.to(logits_g.device),
        "act_advantages": act_adv_t.to(logits_g.device),
        "is_flat_pathwise": flat_pathwise,
        "is_flat_flow": flat_flow,
        "is_flat_tok": flat_tok,
        "is_flat": bool(flat_flow and flat_tok and flat_pathwise),
        "correct_mean": sum(greedy_flags) / float(max(1, len(greedy_flags))),
        "cf_gain_mean": sum(cf_gains) / float(max(1, len(cf_gains))),
        "aperture_mean": sum(ap_bonuses) / float(max(1, len(ap_bonuses))),
    }


@torch.no_grad()
def rollout_direct_groups_batched(
    wrapper,
    prepared_direct_prompts,
    letter_ids,
    group_size,
    pad_token_id,
    device,
    sde_eta=0.16,
    sde_decay=0.70,
    branch_steps=(0, 1),
    alpha_cf=0.35,
    tau_margin=1.5,
    action_temp=1.0,
    readout_chunk_size=24,
    fp_penalty=0.0,
    lambda_quiet=0.0,
    subspace_eta_mult=None,
    lambda_aperture=0.0,
):
    """Batched multi-prompt 1-Token Direct Flow-SDE rollout across M*G trajectories on B300."""
    if not prepared_direct_prompts:
        return []
    if len(prepared_direct_prompts) == 1:
        p0 = prepared_direct_prompts[0]
        d_gpu = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in p0["dir_inputs"].items()}
        return [
            rollout_direct_group(
                wrapper, d_gpu, p0["mcq"], letter_ids, p0["prior_offsets"],
                group_size=group_size, sde_eta=sde_eta, sde_decay=sde_decay,
                branch_steps=branch_steps, alpha_cf=alpha_cf, tau_margin=tau_margin,
                action_temp=action_temp, record=p0.get("record"),
                fp_penalty=fp_penalty, lambda_quiet=lambda_quiet,
                is_anchor=bool(p0.get("is_anchor", False)),
                subspace_eta_mult=subspace_eta_mult,
                lambda_aperture=lambda_aperture,
            )
        ]

    wrapper.flowreg.eval()
    wrapper.base_model.eval()
    g_sz = int(group_size)

    # 1. Single batched Deterministic-ODE Baseline + Layer-4 pre-transport context capture across all M prompts
    dir_batch_cpu = collate_left_padded([{"inputs": p["dir_inputs"]} for p in prepared_direct_prompts], pad_token_id)
    dir_batch_gpu = {
        k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in dir_batch_cpu.items()
    }
    null_out, null_ctx_m, _ = wrapper.forward_with_registers(
        dir_batch_gpu, skip_velocity=False, capture_l4_context=True, use_cache=False, logits_to_keep=1
    )
    null_logits_m = null_out.logits[:, -1, :].float()
    l4_m = null_ctx_m["l4_context"]

    # 2. Antithetic Flow-SDE branching at Layer 4 per prompt
    per_meta = []
    rep_items = []
    r1_chunks = []
    for i, p in enumerate(prepared_direct_prompts):
        mcq = p["mcq"]
        opts = mcq["options"]
        gold_letter = str(mcq["answer"]).strip().upper()
        gold_id = int(letter_ids[gold_letter])
        valid_ids = [int(letter_ids[ch]) for ch in sorted(opts.keys()) if ch in letter_ids]
        m_null = compute_option_gold_margin(null_logits_m[i], valid_ids, gold_id, prior_offsets=p["prior_offsets"])

        l4_i = slice_single_l4_context(l4_m, i)
        r1_i, old_lp_i, traj_i, tnorm_i, dnorms_i, sp_i = _sample_sde_registers_from_l4(
            wrapper, l4_i, g_sz, sde_eta, sde_decay, branch_steps,
            subspace_eta_mult=subspace_eta_mult, return_spatial=True,
        )
        rec_i = p.get("record")
        is_def_i = (
            bool(rec_i["defective"])
            if (isinstance(rec_i, dict) and "defective" in rec_i and mcq["task"] not in ("Object Analysis", "Object Classification"))
            else None
        )
        per_meta.append({
            "mcq": mcq,
            "record": rec_i,
            "is_defective": is_def_i,
            "is_anchor": bool(p.get("is_anchor", False)),
            "prior_offsets": p["prior_offsets"],
            "gold_id": gold_id,
            "valid_ids": valid_ids,
            "m_null": m_null,
            "l4_ctx": l4_i,
            "r1_group": r1_i,
            "old_flow_logp": old_lp_i,
            "sde_traj": traj_i,
            "tnorm": tnorm_i,
            "delta_norms": dnorms_i,
            "spatial_pred": sp_i,
            "direct_inp_cpu": p["dir_inputs"],
        })
        r1_chunks.append(r1_i)
        for _ in range(g_sz):
            rep_items.append({"inputs": p["dir_inputs"]})

    r1_all = cat_actions(r1_chunks)

    # 3. Batched 1-Token Direct readout in bounded chunks (with OOM half-split safety)
    def _eval_direct_slice(items_sl, r1_sl):
        b_cpu = collate_left_padded(items_sl, pad_token_id)
        b_gpu = {
            k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in b_cpu.items()
        }
        try:
            out_sl, _, _ = wrapper.forward_with_registers(
                b_gpu, override_registers=r1_sl, use_cache=False, logits_to_keep=1
            )
            return out_sl.logits[:, -1, :].float()
        except torch.cuda.OutOfMemoryError:
            if len(items_sl) == 1:
                raise
            b_gpu = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            mid = len(items_sl) // 2
            return torch.cat(
                [_eval_direct_slice(items_sl[:mid], r1_sl[:mid]), _eval_direct_slice(items_sl[mid:], r1_sl[mid:])],
                dim=0,
            )

    c_sz = max(4, int(readout_chunk_size))
    logit_parts = []
    for st in range(0, len(rep_items), c_sz):
        logit_parts.append(_eval_direct_slice(rep_items[st : st + c_sz], r1_all[st : st + c_sz]))
    logits_all = torch.cat(logit_parts, dim=0)

    results = []
    for i, meta in enumerate(per_meta):
        sl_logits = logits_all[i * g_sz : (i + 1) * g_sz]
        sc = _score_direct_trajectory_group(
            sl_logits,
            meta["valid_ids"],
            meta["gold_id"],
            meta["m_null"],
            prior_offsets=meta["prior_offsets"],
            alpha_cf=alpha_cf,
            tau_margin=tau_margin,
            action_temp=action_temp,
            is_defective=meta["is_defective"],
            delta_norms=meta["delta_norms"],
            base_tnorm=meta["tnorm"],
            fp_penalty=fp_penalty,
            lambda_quiet=lambda_quiet,
            spatial_pred=meta.get("spatial_pred"),
            record=meta.get("record"),
            task=meta["mcq"]["task"],
            lambda_aperture=lambda_aperture,
        )
        results.append({
            "kind": "direct",
            "task": meta["mcq"]["task"],
            "is_anchor": meta["is_anchor"],
            "sde_eta": float(sde_eta),
            "l4_context": meta["l4_ctx"],
            "sde_traj": meta["sde_traj"],
            "old_flow_logp": meta["old_flow_logp"].detach(),
            "r1_group": meta["r1_group"].detach(),
            "direct_inp_cpu": meta["direct_inp_cpu"],
            "transport_norm": meta["tnorm"],
            **sc,
        })
    return results


@torch.no_grad()
def rollout_direct_group(
    wrapper,
    direct_inp_gpu,
    mcq,
    letter_ids,
    prior_offsets,
    group_size,
    sde_eta=0.18,
    sde_decay=0.70,
    branch_steps=(0, 1),
    alpha_cf=0.35,
    tau_margin=1.5,
    action_temp=1.0,
    record=None,
    fp_penalty=0.0,
    lambda_quiet=0.0,
    is_anchor=False,
    subspace_eta_mult=None,
    lambda_aperture=0.0,
):
    """Roll out 1 Null baseline + G Antithetic Flow-SDE trajectories for a 1-Token Direct VQA prompt."""
    wrapper.flowreg.eval()
    wrapper.base_model.eval()
    opts = mcq["options"]
    gold_letter = str(mcq["answer"]).strip().upper()
    gold_id = int(letter_ids[gold_letter])
    valid_letters = [ch for ch in sorted(opts.keys()) if ch in letter_ids]
    valid_ids = [int(letter_ids[ch]) for ch in valid_letters]

    # 1. Single-pass Deterministic-ODE Baseline + Layer-4 pre-transport context capture
    null_out, null_ctx, _ = wrapper.forward_with_registers(
        direct_inp_gpu,
        skip_velocity=False,
        capture_l4_context=True,
        use_cache=False,
        logits_to_keep=1,
    )
    l4_ctx = null_ctx["l4_context"]
    null_logits = null_out.logits[0, -1].float()
    m_null = compute_option_gold_margin(null_logits, valid_ids, gold_id, prior_offsets=prior_offsets)

    # 2. Vectorized Antithetic Early-Branching Flow-SDE rollout at Layer 4
    r1_group, old_flow_logp, sde_traj, tnorm, dnorms, sp_g = _sample_sde_registers_from_l4(
        wrapper, l4_ctx, group_size, sde_eta, sde_decay, branch_steps,
        subspace_eta_mult=subspace_eta_mult, return_spatial=True,
    )

    # 3. Batched 1-Token Direct readout across G trajectories
    batch_g = repeat_single_input(direct_inp_gpu, int(group_size))
    grp_out, _, _ = wrapper.forward_with_registers(
        batch_g,
        override_registers=r1_group,
        use_cache=False,
        logits_to_keep=1,
    )
    logits_g = grp_out.logits[:, -1, :].float()  # [G, V]
    is_def = (
        bool(record["defective"])
        if (isinstance(record, dict) and "defective" in record and mcq["task"] not in ("Object Analysis", "Object Classification"))
        else None
    )

    sc = _score_direct_trajectory_group(
        logits_g,
        valid_ids,
        gold_id,
        m_null,
        prior_offsets=prior_offsets,
        alpha_cf=alpha_cf,
        tau_margin=tau_margin,
        action_temp=action_temp,
        is_defective=is_def,
        delta_norms=dnorms,
        base_tnorm=tnorm,
        fp_penalty=fp_penalty,
        lambda_quiet=lambda_quiet,
        spatial_pred=sp_g,
        record=record,
        task=mcq["task"],
        lambda_aperture=lambda_aperture,
    )
    return {
        "kind": "direct",
        "task": mcq["task"],
        "is_anchor": bool(is_anchor),
        "sde_eta": float(sde_eta),
        "l4_context": l4_ctx,
        "sde_traj": sde_traj,
        "old_flow_logp": old_flow_logp.detach(),
        "r1_group": r1_group.detach(),
        "direct_inp_cpu": {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in direct_inp_gpu.items()},
        "transport_norm": tnorm,
        **sc,
    }


@torch.no_grad()
def rollout_think_group(
    wrapper,
    processor,
    direct_inp_gpu,
    think_inp_gpu,
    mcq,
    letter_ids,
    prior_offsets,
    group_size,
    pad_token_id,
    eos_token_id,
    max_new_tokens=96,
    think_temp=0.85,
    sde_eta=0.18,
    sde_decay=0.70,
    branch_steps=(0, 1),
    alpha_cf=0.35,
    tau_margin=1.5,
    format_bonus_weight=0.15,
    record=None,
    lambda_box=0.0,
    fp_penalty=0.0,
    lambda_quiet=0.0,
    is_anchor=False,
    space_letter_ids=None,
    think_ans_weight=0.55,
    subspace_eta_mult=None,
    lambda_aperture=0.0,
):
    """Roll out G coupled (Flow-SDE register + `<think>` token sequence) trajectories."""
    if space_letter_ids is None and hasattr(processor, "tokenizer"):
        space_letter_ids = resolve_space_option_letter_ids(processor.tokenizer)
    wrapper.flowreg.eval()
    wrapper.base_model.eval()

    opts = mcq["options"]
    gold_letter = str(mcq["answer"]).strip().upper()
    gold_id = int(letter_ids[gold_letter])
    valid_letters = [ch for ch in sorted(opts.keys()) if ch in letter_ids]
    valid_ids = [int(letter_ids[ch]) for ch in valid_letters]

    # 1. Deterministic-ODE baseline margin on Direct prompt + Layer-4 context capture on Think prompt
    null_out, _, _ = wrapper.forward_with_registers(
        direct_inp_gpu, skip_velocity=False, use_cache=False, logits_to_keep=1
    )
    m_null = compute_option_gold_margin(
        null_out.logits[0, -1].float(), valid_ids, gold_id, prior_offsets=prior_offsets
    )
    _, think_ctx, _ = wrapper.forward_with_registers(
        think_inp_gpu, capture_l4_context=True, stop_at_l4=True, use_cache=False
    )
    l4_ctx = think_ctx["l4_context"]

    # 2. Sample G Flow-SDE register trajectories at Layer 4
    r1_group, old_flow_logp, sde_traj, tnorm, delta_norms_1d, sp_g = _sample_sde_registers_from_l4(
        wrapper, l4_ctx, group_size, sde_eta, sde_decay, branch_steps,
        subspace_eta_mult=subspace_eta_mult, return_spatial=True,
    )

    # Ground-truth visual-evidence margin gain of the sampled registers (immune to text gaming!)
    dir_batch_g = repeat_single_input(direct_inp_gpu, int(group_size))
    dir_out_g, _, _ = wrapper.forward_with_registers(
        dir_batch_g, override_registers=r1_group, use_cache=False, logits_to_keep=1
    )
    dir_logits_g = dir_out_g.logits[:, -1, :].float()

    # 3. Batched `<think>` autoregressive rollout conditioned on r1_group
    think_batch_g = repeat_single_input(think_inp_gpu, int(group_size))
    prompt_len = int(think_batch_g["input_ids"].shape[1])
    gen_ids = wrapper.generate(
        override_registers=r1_group,
        **think_batch_g,
        do_sample=True,
        temperature=float(think_temp),
        top_p=0.95,
        top_k=0,
        num_beams=1,
        max_new_tokens=int(max_new_tokens),
        pad_token_id=pad_token_id,
    )
    raw_comps = gen_ids[:, prompt_len:]
    if hasattr(processor, "batch_decode"):
        decoded = processor.batch_decode(raw_comps, skip_special_tokens=True)
    else:
        decoded = [processor.tokenizer.decode(row, skip_special_tokens=True) for row in raw_comps]

    rewards = []
    comp_tensors = []
    tok_weight_tensors = []
    correct_flags = []
    fmt_flags = []
    cf_gains = []
    box_scores = []
    ap_scores = []
    gen_tok_count = 0
    for g in range(int(group_size)):
        comp_1d = trim_generated_completion(raw_comps[g], pad_token_id, eos_token_id)
        c_cpu = comp_1d.detach().cpu().clone()
        comp_tensors.append(c_cpu)
        gen_tok_count += int(comp_1d.numel())

        raw_txt = decoded[g]
        pred_letter, _ = parse_thinking_prediction(raw_txt, opts)
        tok_weight_tensors.append(
            compute_think_token_weights(
                c_cpu,
                pred_letter=pred_letter,
                letter_ids=letter_ids,
                space_letter_ids=space_letter_ids,
                eos_token_id=eos_token_id,
                ans_weight=think_ans_weight,
            )
        )
        is_ok = (pred_letter == gold_letter)
        fmt_ok = check_clean_thinking_format(raw_txt)
        is_def_rec = bool(record["defective"]) if (isinstance(record, dict) and "defective" in record) else None
        b_sc = compute_box_grounding_score(raw_txt, record, mcq["task"])
        null_pen = compute_null_spatial_penalty(raw_txt, record, mcq["task"], is_ok, fp_penalty=fp_penalty)
        q_bon = compute_null_quietness_bonus(
            float(delta_norms_1d[g].item()), tnorm, is_def_rec, lambda_quiet=lambda_quiet
        )
        ap_bon = compute_aperture_grounding_bonus(
            slice_spatial_prediction(sp_g, g), record, mcq["task"], is_ok, lambda_aperture=lambda_aperture
        )
        m_g = compute_option_gold_margin(dir_logits_g[g], valid_ids, gold_id, prior_offsets=prior_offsets)
        eff_lbox = effective_task_box_weight(mcq["task"], lambda_box)
        rew = compute_counterfactual_reward(
            is_ok,
            m_g,
            m_null,
            alpha_cf=alpha_cf,
            tau_margin=tau_margin,
            format_bonus=(float(format_bonus_weight) if fmt_ok else 0.0),
            box_score=b_sc,
            lambda_box=eff_lbox,
            null_penalty=null_pen,
            quiet_bonus=q_bon,
            aperture_bonus=ap_bon,
        )
        rewards.append(rew)
        correct_flags.append(int(is_ok))
        fmt_flags.append(int(fmt_ok))
        cf_gains.append(m_g - m_null)
        box_scores.append(b_sc)
        ap_scores.append(ap_bon)

    advantages, is_flat = standardize_group_advantages(rewards)
    return {
        "kind": "think",
        "task": mcq["task"],
        "is_anchor": bool(is_anchor),
        "sde_eta": float(sde_eta),
        "l4_context": l4_ctx,
        "sde_traj": sde_traj,
        "old_flow_logp": old_flow_logp.detach(),
        "r1_group": r1_group.detach(),
        "completions_cpu": comp_tensors,
        "token_weights_cpu": tok_weight_tensors,
        "think_inp_cpu": {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in think_inp_gpu.items()},
        "rewards": rewards,
        "advantages": advantages.to(dir_logits_g.device),
        "is_flat": is_flat,
        "correct_mean": sum(correct_flags) / float(len(correct_flags)),
        "fmt_mean": sum(fmt_flags) / float(len(fmt_flags)),
        "box_mean": sum(box_scores) / float(len(box_scores)),
        "aperture_mean": sum(ap_scores) / float(len(ap_scores)),
        "cf_gain_mean": sum(cf_gains) / float(len(cf_gains)),
        "gen_tokens": gen_tok_count,
        "transport_norm": tnorm,
    }


def update_bilevel_policy(
    wrapper,
    flowreg_ref,
    ref_lora_tensors,
    rollouts,
    optimizer,
    trainable_params,
    pad_token_id,
    args,
    device,
):
    """Run `ppo_epochs` of Coupled Bilevel GRPO updates across collected Direct & `<think>` groups."""
    cfg = wrapper.flowreg.config
    ode_steps = int(cfg["ode_steps"])
    solver = str(cfg["solver"])
    vnet = wrapper.flowreg.velocity_net
    ref_vnet = flowreg_ref.velocity_net
    eps_clip = float(args.clip_eps)
    beta_flow = float(args.beta_flow)
    beta_tok = float(args.beta_tok)

    pathwise_flow = bool(getattr(args, "pathwise_flow", False))
    train_tok_policy = bool(ref_lora_tensors) and any(
        p.requires_grad for p in wrapper.base_model.parameters()
    )
    run_readout_policy = train_tok_policy or pathwise_flow

    active_groups = [r for r in rollouts if not r["is_flat"]]
    anchor_groups_flat = [
        r for r in rollouts if r.get("is_anchor", False) and r["is_flat"]
    ]
    has_anchor_kl_drive = bool(
        (pathwise_flow or train_tok_policy) and anchor_groups_flat and (beta_flow > 0.0 or beta_tok > 0.0)
    )
    if not active_groups and not has_anchor_kl_drive:
        return {
            "updated": 0,
            "active_groups": 0,
            "anchor_kl_groups": 0,
            "loss_flow": 0.0,
            "loss_tok": 0.0,
            "flow_kl": 0.0,
            "tok_kl": 0.0,
            "grad_norm": 0.0,
        }

    # Collect active individual trajectories (`pathwise_flow` routes BOTH Direct all-option & `<think>` gradients end-to-end into L4+L0!)
    direct_samples = []
    think_samples = []
    active_group_ids = set()
    if run_readout_policy:
        for grp in active_groups:
            adv_vec = grp["advantages"]
            r1_grp = grp["r1_group"]
            if grp["kind"] == "direct":
                has_all_opt = (
                    pathwise_flow
                    and ("act_advantages" in grp)
                    and ("valid_ids" in grp)
                )
                if has_all_opt:
                    if grp.get("is_flat_pathwise", False):
                        continue
                    act_adv_mat = grp["act_advantages"].detach().cpu()
                    v_ids = list(grp["valid_ids"])
                    for g in range(int(act_adv_mat.shape[0])):
                        if float(act_adv_mat[g].abs().max().item()) <= 1e-7:
                            continue
                        active_group_ids.add(id(grp))
                        direct_samples.append({
                            "inputs": grp["direct_inp_cpu"],
                            "grp": grp,
                            "g_idx": g,
                            "r1": r1_grp[g : g + 1],
                            "all_opt": True,
                            "kl_only": False,
                            "kl_weight": 1.0,
                            "valid_ids": v_ids,
                            "prior_offsets": grp.get("prior_offsets"),
                            "act_adv": act_adv_mat[g],
                        })
                else:
                    if grp.get("is_flat_tok", False):
                        continue
                    for g in range(int(adv_vec.numel())):
                        adv_val = float(adv_vec[g].item())
                        if abs(adv_val) <= 1e-7:
                            continue
                        active_group_ids.add(id(grp))
                        direct_samples.append({
                            "inputs": grp["direct_inp_cpu"],
                            "grp": grp,
                            "g_idx": g,
                            "r1": r1_grp[g : g + 1],
                            "all_opt": False,
                            "kl_only": False,
                            "kl_weight": 1.0,
                            "act_id": int(grp["action_ids"][g].item()),
                            "adv": adv_val,
                        })
            else:
                tok_w_list = grp.get("token_weights_cpu")
                for g in range(int(adv_vec.numel())):
                    adv_val = float(adv_vec[g].item())
                    if abs(adv_val) <= 1e-7:
                        continue
                    active_group_ids.add(id(grp))
                    c_1d_g = grp["completions_cpu"][g]
                    w_1d_g = (
                        tok_w_list[g]
                        if (isinstance(tok_w_list, list) and g < len(tok_w_list) and torch.is_tensor(tok_w_list[g]))
                        else torch.full((max(1, int(c_1d_g.numel())),), 1.0 / float(max(1, int(c_1d_g.numel()))), dtype=torch.float32)
                    )
                    think_samples.append({
                        "prompt_inputs": grp["think_inp_cpu"],
                        "grp": grp,
                        "g_idx": g,
                        "comp_1d": c_1d_g,
                        "tok_w": w_1d_g,
                        "r1": r1_grp[g : g + 1],
                        "kl_only": False,
                        "kl_weight": 1.0,
                        "adv": adv_val,
                    })

        # Active KL Manifold Preservation on Saturated Replay Anchor Prompts (`OA / OC / DA / DD`):
        # Even when p_gold >= 0.92 or all <think> rollouts tie (zero reward advantage), evaluate the
        # antithetic pair (+eps_0, -eps_0) with group-equivalent KL weight so BOTH Direct AND <think>
        # non-target task representations cannot drift off Pi_ref!
        if (pathwise_flow or train_tok_policy) and beta_tok > 0.0:
            for grp in anchor_groups_flat:
                r1_grp = grp["r1_group"]
                g_tot = int(r1_grp.shape[0])
                if g_tot <= 0:
                    continue
                anchor_g_idxs = [0, g_tot // 2] if g_tot >= 2 else [0]
                kl_w = float(g_tot) / float(len(anchor_g_idxs))
                if grp.get("kind") == "direct":
                    for g_idx in anchor_g_idxs:
                        direct_samples.append({
                            "inputs": grp["direct_inp_cpu"],
                            "grp": grp,
                            "g_idx": int(g_idx),
                            "r1": r1_grp[g_idx : g_idx + 1],
                            "all_opt": False,
                            "kl_only": True,
                            "kl_weight": kl_w,
                        })
                elif grp.get("kind") == "think":
                    tok_w_list = grp.get("token_weights_cpu")
                    for g_idx in anchor_g_idxs:
                        c_1d_g = grp["completions_cpu"][int(g_idx)]
                        w_1d_g = (
                            tok_w_list[int(g_idx)]
                            if (isinstance(tok_w_list, list) and int(g_idx) < len(tok_w_list) and torch.is_tensor(tok_w_list[int(g_idx)]))
                            else torch.full((max(1, int(c_1d_g.numel())),), 1.0 / float(max(1, int(c_1d_g.numel()))), dtype=torch.float32)
                        )
                        think_samples.append({
                            "prompt_inputs": grp["think_inp_cpu"],
                            "grp": grp,
                            "g_idx": int(g_idx),
                            "comp_1d": c_1d_g,
                            "tok_w": w_1d_g,
                            "r1": r1_grp[g_idx : g_idx + 1],
                            "kl_only": True,
                            "kl_weight": kl_w,
                            "adv": 0.0,
                        })

    if pathwise_flow:
        flow_active_groups = [g for g in active_groups if (id(g) in active_group_ids) or not g.get("is_flat_flow", False)]
        flow_active_ids = {id(x) for x in flow_active_groups}
        kl_flow_groups = [
            g for g in rollouts
            if bool(g.get("sde_traj")) and ((id(g) in flow_active_ids) or bool(g.get("is_anchor", False)))
        ]
        n_active_direct_grps_raw = sum(1 for g in active_groups if g["kind"] == "direct" and id(g) in active_group_ids)
    else:
        flow_active_groups = [g for g in active_groups if not g.get("is_flat_flow", False)]
        kl_flow_groups = flow_active_groups
        n_active_direct_grps_raw = 0
    n_reward_direct = sum(1 for it in direct_samples if not it.get("kl_only", False))
    n_reward_think = sum(1 for it in think_samples if not it.get("kl_only", False))
    reward_norm_denom = float(max(1, n_active_direct_grps_raw + n_reward_think))
    total_active_trajs = max(1, n_reward_direct + n_reward_think)
    total_kl_weight = max(
        1.0,
        sum(float(it.get("kl_weight", 1.0)) for it in direct_samples)
        + sum(float(it.get("kl_weight", 1.0)) for it in think_samples),
    )
    if not kl_flow_groups and not direct_samples and not think_samples:
        return {
            "updated": 0,
            "active_groups": 0,
            "anchor_kl_groups": 0,
            "loss_flow": 0.0,
            "loss_tok": 0.0,
            "flow_kl": 0.0,
            "tok_kl": 0.0,
            "grad_norm": 0.0,
        }
    n_kl_flow_groups = float(max(1, len(kl_flow_groups)))

    def _assemble_chunk_registers(chunk, use_live, use_ref=False):
        if not use_live and not use_ref:
            return cat_actions([it["r1"] for it in chunk]).to(device)
        by_grp = defaultdict(list)
        for pos_j, it in enumerate(chunk):
            by_grp[id(it["grp"])].append((pos_j, it["grp"], int(it["g_idx"])))
        slots = [None] * len(chunk)
        f_ovr = flowreg_ref if use_ref else None
        for entries in by_grp.values():
            grp_obj = entries[0][1]
            g_idxs = [e[2] for e in entries]
            r1_sub = _recompute_live_group_registers(wrapper, grp_obj, g_idxs, device, flowreg_override=f_ovr)
            for k_sub, (pos_j, _, _) in enumerate(entries):
                slots[pos_j] = r1_sub[k_sub : k_sub + 1]
        return cat_actions(slots)

    # Precompute frozen Stage/Chained reference token distributions once before PPO inner epochs
    wrapper.flowreg.eval()
    wrapper.base_model.eval()
    need_ref_tok_kl = (beta_tok > 0.0) and (train_tok_policy or pathwise_flow)
    if need_ref_tok_kl and (direct_samples or think_samples):
        with torch.no_grad(), use_reference_lora_weights(wrapper.base_model, ref_lora_tensors):
            for chunk_start in range(0, len(direct_samples), int(args.token_micro_batch)):
                chunk = direct_samples[chunk_start : chunk_start + int(args.token_micro_batch)]
                b_cpu = collate_left_padded(chunk, pad_token_id)
                b_gpu = {
                    k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in b_cpu.items()
                }
                r1_ref_b = _assemble_chunk_registers(chunk, use_live=False, use_ref=pathwise_flow)
                ref_out, _, _ = wrapper.forward_with_registers(
                    b_gpu, override_registers=r1_ref_b, use_cache=False, logits_to_keep=1
                )
                ref_logp = F.log_softmax(ref_out.logits[:, -1, :].float(), dim=-1)
                for j, it in enumerate(chunk):
                    it["ref_logp"] = ref_logp[j].detach()

            think_mb = max(1, int(args.token_micro_batch) // 2)
            for chunk_start in range(0, len(think_samples), think_mb):
                chunk = think_samples[chunk_start : chunk_start + think_mb]
                full_items = [
                    {"inputs": append_completion_to_prompt(it["prompt_inputs"], it["comp_1d"])}
                    for it in chunk
                ]
                max_c = max(int(it["comp_1d"].numel()) for it in chunk)
                b_cpu = collate_left_padded(full_items, pad_token_id)
                b_gpu = {
                    k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in b_cpu.items()
                }
                r1_ref_b = _assemble_chunk_registers(chunk, use_live=False, use_ref=pathwise_flow)
                ref_out, _, _ = wrapper.forward_with_registers(
                    b_gpu, override_registers=r1_ref_b, use_cache=False, logits_to_keep=max_c + 1
                )
                for j, it in enumerate(chunk):
                    c_gpu = it["comp_1d"].to(device, non_blocking=True)
                    it["ref_seq_logp"] = extract_sequence_logprobs(ref_out.logits[j : j + 1], c_gpu).detach()

    last_grad_norm = 0.0
    mean_loss_flow = 0.0
    mean_loss_tok = 0.0
    mean_flow_kl = 0.0
    mean_tok_kl = 0.0

    for ppo_ep in range(int(args.ppo_epochs)):
        wrapper.flowreg.train()
        if train_tok_policy:
            wrapper.base_model.train()
        optimizer.zero_grad(set_to_none=True)

        ep_loss_flow = 0.0
        ep_loss_tok = 0.0
        ep_flow_kl = 0.0
        ep_tok_kl = 0.0
        ep_tok_w = 0.0

        # 1. Layer-0/4 Velocity Manifold KL Anchor (Scale-Invariant in Pathwise Mode, or Legacy Score-Function)
        scale_nd = math.sqrt(float(cfg["num_registers"] * cfg["hidden_size"]))
        ref_eta_kl = max(1e-4, float(getattr(args, "flow_kl_ref_eta", 0.16) or 0.16))
        q_read_live = wrapper.flowreg.query_readout
        q_read_ref = flowreg_ref.query_readout
        for grp in kl_flow_groups:
            if not grp.get("sde_traj"):
                continue
            l4 = {
                k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v)
                for k, v in grp["l4_context"].items()
            }
            traj_dev = [
                {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in tr.items()}
                for tr in grp["sde_traj"]
            ]
            new_lp, f_kl = vnet.evaluate_sde_logprob(
                traj_dev,
                h_vis=l4["h_vis"],
                vis_roles=l4["vis_roles"],
                vis_mask=l4["vis_mask"],
                q_summary=l4["q_summary"],
                h_vis_l0=l4["h_vis_l0"],
                span_grids=l4["span_grids"],
                q_tokens=l4["q_tokens"],
                q_mask=l4["q_mask"],
                steps=ode_steps,
                solver=solver,
                ref_velocity_net=ref_vnet,
                h_vis_deepstack=l4.get("h_vis_deepstack"),
            )
            if pathwise_flow:
                # Scale-invariant Riemannian drift anchor: cancels 1/eta_k^2 blowup (5.22x at eta_3=0.07) across C1/C2/C3!
                grp_eta = grp.get("sde_eta")
                eta_scale_sq = (
                    (float(grp_eta) / ref_eta_kl) ** 2
                    if (grp_eta is not None and float(grp_eta) > 0.0)
                    else 1.0
                )
                eff_f_kl = f_kl * eta_scale_sq
                if q_read_live is not None and q_read_ref is not None and l4.get("q_tokens") is not None:
                    vis_l_1, _ = vnet.encode_visual_with_saliency(
                        l4["h_vis"],
                        vis_roles=l4["vis_roles"],
                        h_vis_l0=l4["h_vis_l0"],
                        vis_mask=l4["vis_mask"],
                        span_grids=l4["span_grids"],
                        h_vis_deepstack=l4.get("h_vis_deepstack"),
                    )
                    qr_live = q_read_live(
                        l4["h_r"],
                        l4["q_tokens"],
                        q_mask=l4["q_mask"],
                        vis_encoded=vis_l_1,
                        vis_mask=l4["vis_mask"],
                    )
                    with torch.no_grad():
                        vis_r_1, _ = ref_vnet.encode_visual_with_saliency(
                            l4["h_vis"],
                            vis_roles=l4["vis_roles"],
                            h_vis_l0=l4["h_vis_l0"],
                            vis_mask=l4["vis_mask"],
                            span_grids=l4["span_grids"],
                            h_vis_deepstack=l4.get("h_vis_deepstack"),
                        )
                        qr_ref = q_read_ref(
                            l4["h_r"],
                            l4["q_tokens"],
                            q_mask=l4["q_mask"],
                            vis_encoded=vis_r_1,
                            vis_mask=l4["vis_mask"],
                        )
                    rms_0_sq = l4["h_r"].detach().float().pow(2).mean().clamp_min(1e-8)
                    qr_kl = 0.5 * (qr_live - qr_ref).pow(2).mean() / ((ref_eta_kl ** 2) * rms_0_sq)
                    eff_f_kl = eff_f_kl + qr_kl
                sde_pg_term = eff_f_kl.new_zeros(())
                if (
                    cfg.get("platonic_subspaces", False)
                    and float(getattr(args, "lambda_aperture", 0.0)) > 0.0
                    and (not grp.get("is_flat", False))
                    and (not grp.get("is_flat_flow", True))
                ):
                    adv_f = grp.get("advantages_flow", grp["advantages"])
                    ratio_f = torch.exp((new_lp - grp["old_flow_logp"]).clamp(-10.0, 10.0))
                    surr_f = torch.minimum(ratio_f * adv_f, ratio_f.clamp(1.0 - eps_clip, 1.0 + eps_clip) * adv_f)
                    sde_pg_term = -0.12 * surr_f.mean()
                grp_flow_loss = ((beta_flow * eff_f_kl).mean() + sde_pg_term) / n_kl_flow_groups
                if beta_flow > 0.0 or sde_pg_term.requires_grad:
                    grp_flow_loss.backward()
                ep_loss_flow += float(grp_flow_loss.detach().item())
                ep_flow_kl += float(eff_f_kl.detach().mean().item()) / n_kl_flow_groups
            else:
                adv = grp.get("advantages_flow", grp["advantages"])
                ratio_f = torch.exp((new_lp - grp["old_flow_logp"]).clamp(-10.0, 10.0))
                surr_f = torch.minimum(ratio_f * adv, ratio_f.clamp(1.0 - eps_clip, 1.0 + eps_clip) * adv)
                grp_flow_loss = (-surr_f + (beta_flow * scale_nd) * f_kl).mean() / n_kl_flow_groups
                grp_flow_loss.backward()
                ep_loss_flow += float(grp_flow_loss.detach().item())
                ep_flow_kl += float(f_kl.detach().mean().item()) / n_kl_flow_groups

        # 2a. Direct 1-Token Policy Gradient (All-Option Rao-Blackwellized Pathwise Flow+LoRA or Legacy Single-Action)
        if run_readout_policy and direct_samples:
            for chunk_start in range(0, len(direct_samples), int(args.token_micro_batch)):
                chunk = direct_samples[chunk_start : chunk_start + int(args.token_micro_batch)]
                b_cpu = collate_left_padded(chunk, pad_token_id)
                b_gpu = {
                    k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in b_cpu.items()
                }
                r1_b = _assemble_chunk_registers(chunk, use_live=pathwise_flow, use_ref=False)
                out_b, _, _ = wrapper.forward_with_registers(
                    b_gpu, override_registers=r1_b, use_cache=False, logits_to_keep=1
                )
                logits_chunk = out_b.logits[:, -1, :].float()
                logp_vocab = F.log_softmax(logits_chunk, dim=-1)

                chunk_loss = logits_chunk.new_zeros((), dtype=torch.float32)
                for j, it in enumerate(chunk):
                    if it.get("kl_only", False):
                        surr_loss_j = logits_chunk.new_zeros((), dtype=torch.float32)
                    elif it.get("all_opt", False):
                        v_idx = torch.tensor(it["valid_ids"], device=device, dtype=torch.long)
                        cand_vec = logits_chunk[j].index_select(0, v_idx)
                        p_off = it.get("prior_offsets")
                        if p_off:
                            off_t = torch.tensor(
                                [float(p_off.get(int(tid), 0.0)) for tid in it["valid_ids"]],
                                device=device,
                                dtype=cand_vec.dtype,
                            )
                            cand_vec = cand_vec - off_t
                        pi_new = F.softmax(cand_vec, dim=-1)
                        if ppo_ep == 0:
                            it["old_cand_probs"] = pi_new.detach().clamp_min(1e-7)
                        p_old = it["old_cand_probs"]
                        adv_m = it["act_adv"].to(device)
                        ratio_m = (pi_new / p_old).clamp(0.0, 10.0)
                        surr_m = torch.minimum(ratio_m * adv_m, ratio_m.clamp(1.0 - eps_clip, 1.0 + eps_clip) * adv_m)
                        # `act_adv` is already scaled by `1 / G`, so normalizing by `reward_norm_denom` keeps exact O(1) balance
                        surr_loss_j = -(p_old * surr_m).sum() / reward_norm_denom
                    else:
                        act_id_j = int(it["act_id"])
                        new_lp_j = logp_vocab[j, act_id_j]
                        if ppo_ep == 0:
                            it["old_tok_lp"] = new_lp_j.detach()
                        old_lp_j = it["old_tok_lp"]
                        adv_j = float(it["adv"])
                        ratio_j = torch.exp((new_lp_j - old_lp_j).clamp(-10.0, 10.0))
                        surr_j = torch.minimum(ratio_j * adv_j, ratio_j.clamp(1.0 - eps_clip, 1.0 + eps_clip) * adv_j)
                        surr_loss_j = -surr_j / float(total_active_trajs)

                    if "ref_logp" in it and beta_tok > 0.0:
                        kl_w = float(it.get("kl_weight", 1.0))
                        kl_j = F.kl_div(logp_vocab[j], it["ref_logp"], reduction="sum", log_target=True)
                        kl_term_j = (beta_tok * kl_w * kl_j) / total_kl_weight
                        ep_tok_kl += kl_w * float(kl_j.detach().item())
                        ep_tok_w += kl_w
                    else:
                        kl_term_j = 0.0
                    chunk_loss = chunk_loss + surr_loss_j + kl_term_j

                if chunk_loss.requires_grad:
                    chunk_loss.backward()
                ep_loss_tok += float(chunk_loss.detach().item())

        # 2b. Batched Coupled `<think>` Sequence Policy Gradient (End-to-End Pathwise into L4+L0 + Upper-LoRA)
        if run_readout_policy and think_samples:
            think_mb = max(1, int(args.token_micro_batch) // 2)
            for chunk_start in range(0, len(think_samples), think_mb):
                chunk = think_samples[chunk_start : chunk_start + think_mb]
                full_items = [
                    {"inputs": append_completion_to_prompt(it["prompt_inputs"], it["comp_1d"])}
                    for it in chunk
                ]
                max_c = max(int(it["comp_1d"].numel()) for it in chunk)
                b_cpu = collate_left_padded(full_items, pad_token_id)
                b_gpu = {
                    k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in b_cpu.items()
                }
                r1_b = _assemble_chunk_registers(chunk, use_live=pathwise_flow, use_ref=False)
                out_s, _, _ = wrapper.forward_with_registers(
                    b_gpu, override_registers=r1_b, use_cache=False, logits_to_keep=max_c + 1
                )
                chunk_loss = out_s.logits.new_zeros((), dtype=torch.float32)
                norm_denom = reward_norm_denom if pathwise_flow else float(total_active_trajs)
                for j, it in enumerate(chunk):
                    c_gpu = it["comp_1d"].to(device, non_blocking=True)
                    new_seq_lp = extract_sequence_logprobs(out_s.logits[j : j + 1], c_gpu)
                    w_raw = it.get("tok_w")
                    if torch.is_tensor(w_raw) and int(w_raw.numel()) == int(new_seq_lp.numel()):
                        w_gpu = w_raw.to(device=device, dtype=torch.float32, non_blocking=True)
                    else:
                        w_gpu = torch.full_like(new_seq_lp, 1.0 / float(max(1, int(new_seq_lp.numel()))))
                    w_gpu = w_gpu / w_gpu.sum().clamp_min(1e-8)

                    if it.get("kl_only", False):
                        surr_term = out_s.logits.new_zeros((), dtype=torch.float32)
                    else:
                        if ppo_ep == 0:
                            it["old_seq_lp"] = new_seq_lp.detach()
                        old_seq_lp = it["old_seq_lp"]
                        adv_s = float(it["adv"])
                        ratio_s = torch.exp((new_seq_lp - old_seq_lp).clamp(-10.0, 10.0))
                        surr_s = torch.minimum(ratio_s * adv_s, ratio_s.clamp(1.0 - eps_clip, 1.0 + eps_clip) * adv_s)
                        surr_term = -(w_gpu * surr_s).sum() / norm_denom

                    if "ref_seq_logp" in it and beta_tok > 0.0:
                        kl_w = float(it.get("kl_weight", 1.0))
                        ref_seq_lp = it["ref_seq_logp"]
                        log_diff = (ref_seq_lp - new_seq_lp).clamp(-10.0, 10.0)
                        kl_s = torch.exp(log_diff) - log_diff - 1.0
                        kl_val = (w_gpu * kl_s).sum()
                        kl_term = (beta_tok * kl_w * kl_val) / total_kl_weight
                        ep_tok_kl += kl_w * float(kl_val.detach().item())
                        ep_tok_w += kl_w
                    else:
                        kl_term = 0.0
                    seq_loss = surr_term + kl_term
                    chunk_loss = chunk_loss + seq_loss

                    ep_loss_tok += float(seq_loss.detach().item())
                if chunk_loss.requires_grad:
                    chunk_loss.backward()

        # Subsystem-decoupled gradient norm clipping: prevents fine-scale (1 / eta_3) Flow-SDE gradients
        # from attenuating Upper-LoRA token gradients via a shared global norm denominator!
        flow_id_set = {id(p) for p in wrapper.flowreg.parameters()}
        flow_sub = [p for p in trainable_params if id(p) in flow_id_set and p.grad is not None]
        lora_sub = [p for p in trainable_params if id(p) not in flow_id_set and p.grad is not None]
        gn_flow = (
            float(torch.nn.utils.clip_grad_norm_(flow_sub, 1.0, error_if_nonfinite=True).item())
            if flow_sub
            else 0.0
        )
        gn_lora = (
            float(torch.nn.utils.clip_grad_norm_(lora_sub, 1.0, error_if_nonfinite=True).item())
            if lora_sub
            else 0.0
        )
        last_grad_norm = float(math.hypot(gn_flow, gn_lora))
        if last_grad_norm > 1e-7:
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        mean_loss_flow = ep_loss_flow
        mean_loss_tok = ep_loss_tok
        mean_flow_kl = ep_flow_kl
        mean_tok_kl = ep_tok_kl / max(1e-6, ep_tok_w)

    return {
        "updated": 1,
        "active_groups": len(flow_active_groups) if not train_tok_policy else len(active_groups),
        "anchor_kl_groups": len(anchor_groups_flat),
        "loss_flow": mean_loss_flow,
        "loss_tok": mean_loss_tok,
        "flow_kl": mean_flow_kl,
        "tok_kl": mean_tok_kl,
        "grad_norm": last_grad_norm,
    }


def options():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=Path("models/Qwen3-VL-8B-Instruct"))
    p.add_argument("--init-ckpt", type=Path, default=None, help="Stage-0 FlowReg checkpoint dir (e.g. best_direct)")
    p.add_argument("--data-dir", type=Path, default=Path("runs/flowreg-v3/data"))
    p.add_argument("--extra-unseen-jsonl", type=Path, default=None,
                   help="Optional extra image manifest (default None = strictly controlled 5,180-image Stage-0 cohort)")
    p.add_argument("--max-unseen-images", type=int, default=0,
                   help="Extra unseen images to load when --extra-unseen-jsonl is provided (default 0 = zero extra data)")
    p.add_argument("--intra-cat-ref-prob", type=float, default=0.0,
                   help="Probability of re-pairing query with another normal reference from the SAME (source, category) inside the 5,180 training images")
    p.add_argument("--latent-logical-prob", type=float, default=0.0,
                   help="Fraction of paired normal RL prompts converted to seam-free latent compositional anomalies")
    p.add_argument("--box-coupled-think", action="store_true", default=False,
                   help="Legacy Box-Coupled Bilevel Flow-GRPO preset")
    p.add_argument("--null-calibrated-rl", action="store_true", default=False,
                   help="Legacy Null-Hypothesis & Spatial-Elimination Flow-GRPO preset")
    p.add_argument("--cascade-rl", action="store_true", default=False,
                   help="Cascaded-FlowGRPO (Exp C default: 5,180-image Sequential C1->C2->C3 Coupled Latent + <think> GRPO; add --direct-only for Exp B)")
    p.add_argument("--mixed-rl", action="store_true", default=False,
                   help="Controlled Non-Sequential Mixed i.i.d. Coupled Latent + <think> GRPO (Exp D: exact same 5,180 data/steps/rewards/LRs as --cascade-rl)")
    p.add_argument("--shared-defect-evidence", action="store_true",
                   help="Enable pre-zoom Spatial/Morphology agreement in both Stage 2 policies (K=24, platonic subspaces)")
    p.add_argument("--direct-only", action="store_true", default=False,
                   help="Ablation switch (Exp B): run 8x Direct prompts/step with 0 <think> rollouts under the exact same schedule & 5,180-image protocol")
    p.add_argument("--think-ans-weight", type=float, default=0.55,
                   help="Convex credit weight in [0, 0.9] assigned to the terminal 'Answer: X' decision token inside <think> sequences (0 = uniform 1/L)")
    p.add_argument("--pathwise-flow", dest="pathwise_flow", action="store_true", default=False,
                   help="First-order Pathwise Reparameterized Flow-GRPO + All-Option Rao-Blackwellized Direct PPO (98,304x lower variance than detached score-function)")
    p.add_argument("--no-pathwise-flow", dest="pathwise_flow", action="store_false",
                   help="Disable first-order pathwise Flow-GRPO (ablation: revert to detached zero-order Flow-SDE score-function)")
    p.add_argument("--cascade-order", choices=("coarse_to_fine", "fine_to_coarse"), default="coarse_to_fine",
                   help="Perceptual scale ordering for Cascade RL ('fine_to_coarse' provides controlled order-reversal ablation)")
    p.add_argument("--cascade-replay", type=float, default=0.25,
                   help="Fraction of prompts per step in every Cascade stage anchored uniformly on non-target tasks (full 7-task manifold support)")
    p.add_argument("--cascade-chain-alpha", type=float, default=0.0,
                   help="Dual-Anchor Geodesic Barycenter weight alpha in Pi_ref^(k+1) <- (1-alpha)*Pi_SFT + alpha*Pi_theta^(k) (0.0 keeps strict Stage-1 origin KL anchor)")
    p.add_argument("--cascade-only-stage", type=int, choices=(0, 1, 2, 3), default=0,
                   help="0 = full 3-stage cascade; 1/2/3 = train single scale stage for controlled Euclidean Task-Soup merging ablation")
    p.add_argument("--merge-ckpts", type=Path, nargs="+", default=None,
                   help="Euclidean parameter + SVD-exact LoRA soup merger across >=2 checkpoints (writes merged checkpoint to --out and exits)")
    p.add_argument("--null-verify-prob", type=float, default=0.0,
                   help="Fraction of prompts allocated to Null-Hypothesis Calibration / Local Decoy MCQs on paired normal images")
    p.add_argument("--out", type=Path, default=None)

    # Tight-KL Latent-First Rollout Budget (B300 Batched Multi-Prompt Direct Rollouts + DAPO Active Fill)
    p.add_argument("--steps", type=int, default=240)
    p.add_argument("--direct-prompts-per-step", type=int, default=8)
    p.add_argument("--group-size-direct", type=int, default=8)
    p.add_argument("--think-prompts-per-step", type=int, default=0,
                   help="0 = fast Latent-First 1-Token Direct RL (~20m on B300); >0 enables coupled <think> rollouts")
    p.add_argument("--group-size-think", type=int, default=4)
    p.add_argument("--max-extra-groups", type=int, default=6,
                   help="DAPO task-agnostic dynamic fill: resample up to N extra groups when saturated/flat groups occur")
    p.add_argument("--max-new-tokens", type=int, default=96)
    p.add_argument("--think-temp", type=float, default=0.90)
    p.add_argument("--action-temp", type=float, default=1.0)
    p.add_argument("--token-micro-batch", type=int, default=12)

    # Antithetic Early-Branching Trust-Ball Flow-SDE & Counterfactual Visual-Margin Reward
    p.add_argument("--sde-eta", type=float, default=0.16)
    p.add_argument("--sde-decay", type=float, default=0.70)
    p.add_argument("--branch-steps", type=str, default="0,1")
    p.add_argument("--alpha-cf", type=float, default=0.35)
    p.add_argument("--lambda-box", type=float, default=0.0,
                   help="Answer-gated spatial box IoU / normal-none coupling weight in <think> reward")
    p.add_argument("--fp-penalty", type=float, default=0.0,
                   help="Symmetric Null-Hypothesis penalty on normal-image false alarms/boxes & defective Box:none collapse")
    p.add_argument("--lambda-quiet", type=float, default=0.0,
                   help="Null-Equilibrium register quietness reward weight on intact normal images")
    p.add_argument("--lambda-aperture", type=float, default=0.0,
                   help="Bayes-symmetric answer-gated internal SpatialApertureHead grounding bonus weight (Direct & <think>)")
    p.add_argument("--tau-margin", type=float, default=1.5)
    p.add_argument("--format-bonus", type=float, default=0.15)
    p.add_argument("--prior-tau", type=float, default=0.0,
                   help="LOO prior offset tau (default 0.0: stratified prompt pool already 1:1 balances binary classes)")
    p.add_argument("--prior-alpha", type=float, default=8.0)

    # Tight Trust-Region PPO / KL & Optimization (prevents ObjKL drift on OA/OC/DA)
    p.add_argument("--ppo-epochs", type=int, default=2)
    p.add_argument("--clip-eps", type=float, default=0.20)
    p.add_argument("--beta-flow", type=float, default=0.08)
    p.add_argument("--beta-tok", type=float, default=0.35)
    p.add_argument("--flow-lr", type=float, default=1.5e-5)
    p.add_argument("--lora-lr", type=float, default=0.0,
                   help="Upper-LoRA LR (default 0.0 freezes LoRA for zero OA/OC/DD drift & 2.5x faster pure-latent RL)")
    p.add_argument("--warmup-steps", type=int, default=20)
    p.add_argument("--weight-decay", type=float, default=0.0)

    # Validation & Runtime
    p.add_argument("--max-pixels", type=int, default=1003520, help="~1MP standard matching EMIT/EGVLR/AD-Copilot")
    p.add_argument("--eval-every", type=int, default=60)
    p.add_argument("--val-max-images", type=int, default=200)
    p.add_argument("--val-think-images", type=int, default=72)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--log-every", type=int, default=5)
    p.add_argument("--seed", type=int, default=17)
    args = p.parse_args()
    explicit_cli = {arg.split("=")[0] for arg in sys.argv[1:] if arg.startswith("--")}
    def _set_preset(attr, flag, val):
        if flag not in explicit_cli:
            setattr(args, attr, val)

    if args.merge_ckpts:
        if args.shared_defect_evidence:
            p.error("--merge-ckpts inherits Shared Defect Evidence from its input checkpoints")
        if len(args.merge_ckpts) < 2:
            p.error("--merge-ckpts requires at least 2 checkpoint directories")
        for c_dir in args.merge_ckpts:
            if not (c_dir.resolve() / "flowreg_weights.pt").is_file():
                p.error(f"Missing flowreg_weights.pt in --merge-ckpts entry: {c_dir}")
        if args.out is None:
            p.error("--out is required when using --merge-ckpts")
        args.out = args.out.resolve()
        args.merge_ckpts = [c.resolve() for c in args.merge_ckpts]
        return args

    if args.init_ckpt is None:
        p.error("the following arguments are required: --init-ckpt")
    if args.cascade_rl and args.mixed_rl:
        p.error("Choose either --cascade-rl (Exp B/C sequential) or --mixed-rl (Exp D mixed i.i.d.), not both")

    def _apply_controlled_5180_preset(is_cascade):
        if "--no-pathwise-flow" not in explicit_cli:
            args.pathwise_flow = True
        _set_preset("max_unseen_images", "--max-unseen-images", 0)
        _set_preset("steps", "--steps", 180)
        _set_preset("eval_every", "--eval-every", 60)
        _set_preset("val_max_images", "--val-max-images", 300)
        _set_preset("val_think_images", "--val-think-images", 0 if args.direct_only else 120)
        if args.direct_only:
            _set_preset("direct_prompts_per_step", "--direct-prompts-per-step", 8)
            _set_preset("think_prompts_per_step", "--think-prompts-per-step", 0)
            _set_preset("lambda_box", "--lambda-box", 0.0)
        else:
            _set_preset("direct_prompts_per_step", "--direct-prompts-per-step", 4)
            _set_preset("think_prompts_per_step", "--think-prompts-per-step", 4)
            _set_preset("lambda_box", "--lambda-box", 0.45)
        _set_preset("group_size_direct", "--group-size-direct", 6)
        _set_preset("group_size_think", "--group-size-think", 4)
        _set_preset("max_new_tokens", "--max-new-tokens", 80)
        _set_preset("think_ans_weight", "--think-ans-weight", 0.55)
        # Step-weighted mean of C1(50*0.16) + C2(50*0.11) + C3(80*0.07) = 0.1061 ~ 0.11 for exact SDE energy parity in Exp D!
        _set_preset("sde_eta", "--sde-eta", 0.16 if is_cascade else 0.11)
        _set_preset("fp_penalty", "--fp-penalty", 0.25)
        _set_preset("lambda_quiet", "--lambda-quiet", 0.0)
        _set_preset("lambda_aperture", "--lambda-aperture", 0.25)
        _set_preset("intra_cat_ref_prob", "--intra-cat-ref-prob", 0.75)
        _set_preset("null_verify_prob", "--null-verify-prob", 0.0)
        _set_preset("alpha_cf", "--alpha-cf", 0.30)
        _set_preset("format_bonus", "--format-bonus", 0.10)
        _set_preset("latent_logical_prob", "--latent-logical-prob", 0.12)
        _set_preset("flow_lr", "--flow-lr", 1.8e-5)
        _set_preset("lora_lr", "--lora-lr", 1.2e-6)
        _set_preset("beta_flow", "--beta-flow", 0.25)
        _set_preset("beta_tok", "--beta-tok", 0.30)
        _set_preset("cascade_chain_alpha", "--cascade-chain-alpha", 0.20 if is_cascade else 0.0)
        _set_preset("prior_tau", "--prior-tau", 0.0)

    if args.cascade_rl:
        _apply_controlled_5180_preset(is_cascade=True)
    elif args.mixed_rl:
        _apply_controlled_5180_preset(is_cascade=False)
    elif args.direct_only:
        _set_preset("think_prompts_per_step", "--think-prompts-per-step", 0)
        _set_preset("val_think_images", "--val-think-images", 0)
    elif args.null_calibrated_rl:
        _set_preset("steps", "--steps", 120)
        _set_preset("eval_every", "--eval-every", 40)
        _set_preset("direct_prompts_per_step", "--direct-prompts-per-step", 4)
        _set_preset("group_size_direct", "--group-size-direct", 6)
        _set_preset("think_prompts_per_step", "--think-prompts-per-step", 4)
        _set_preset("group_size_think", "--group-size-think", 4)
        _set_preset("max_new_tokens", "--max-new-tokens", 80)
        _set_preset("lambda_box", "--lambda-box", 0.45)
        _set_preset("fp_penalty", "--fp-penalty", 0.45)
        _set_preset("lambda_quiet", "--lambda-quiet", 0.25)
        _set_preset("null_verify_prob", "--null-verify-prob", 0.25)
        _set_preset("alpha_cf", "--alpha-cf", 0.25)
        _set_preset("format_bonus", "--format-bonus", 0.10)
        _set_preset("latent_logical_prob", "--latent-logical-prob", 0.18)
        _set_preset("flow_lr", "--flow-lr", 2.0e-5)
        _set_preset("lora_lr", "--lora-lr", 4.0e-7)
        _set_preset("beta_flow", "--beta-flow", 0.06)
        _set_preset("beta_tok", "--beta-tok", 0.60)
        _set_preset("prior_tau", "--prior-tau", 0.0)
    elif args.box_coupled_think:
        _set_preset("steps", "--steps", 180)
        _set_preset("eval_every", "--eval-every", 60)
        _set_preset("direct_prompts_per_step", "--direct-prompts-per-step", 4)
        _set_preset("group_size_direct", "--group-size-direct", 6)
        _set_preset("think_prompts_per_step", "--think-prompts-per-step", 4)
        _set_preset("group_size_think", "--group-size-think", 4)
        _set_preset("max_new_tokens", "--max-new-tokens", 80)
        _set_preset("lambda_box", "--lambda-box", 0.45)
        _set_preset("alpha_cf", "--alpha-cf", 0.25)
        _set_preset("format_bonus", "--format-bonus", 0.10)
        _set_preset("latent_logical_prob", "--latent-logical-prob", 0.18)
        _set_preset("flow_lr", "--flow-lr", 1.5e-5)
        _set_preset("lora_lr", "--lora-lr", 2.5e-6)
        _set_preset("beta_flow", "--beta-flow", 0.08)
        _set_preset("beta_tok", "--beta-tok", 0.25)
        _set_preset("prior_tau", "--prior-tau", 0.0)

    args.init_ckpt = args.init_ckpt.resolve()
    if not (args.init_ckpt / "flowreg_weights.pt").is_file():
        p.error(f"Missing flowreg_weights.pt in --init-ckpt: {args.init_ckpt}")
    config_path = args.init_ckpt / "flowreg_config.json"
    args.patch_contribution = False
    args.paired_scatter = False
    args.patch_delta = False
    if args.shared_defect_evidence and not config_path.is_file():
        p.error(f"Missing FlowReg config: {config_path}")
    if config_path.is_file():
        init_config = json.loads(config_path.read_text(encoding="utf-8"))
        args.patch_contribution = bool(init_config.get("patch_contribution"))
        args.paired_scatter = bool(init_config.get("paired_scatter"))
        args.patch_delta = bool(init_config.get("patch_delta"))
        if args.patch_delta and not args.paired_scatter:
            p.error("Patch delta requires a Stage 1 checkpoint with paired_scatter")
        if args.paired_scatter and not args.patch_contribution:
            p.error("Paired scatter requires a Stage 1 checkpoint with patch_contribution enabled")
        args.shared_defect_evidence = args.shared_defect_evidence or bool(init_config.get("shared_defect_evidence"))
        if args.patch_contribution and args.shared_defect_evidence:
            p.error("Do not enable Shared Defect Evidence on a patch contribution checkpoint")
        if args.shared_defect_evidence:
            try:
                validate_shared_defect_evidence(**init_config)
            except ValueError as exc:
                p.error(str(exc))
    if args.out is None:
        if args.cascade_rl:
            if int(args.cascade_only_stage) in (1, 2, 3):
                suffix = f"CascadeStage{int(args.cascade_only_stage)}FlowGRPO"
            elif args.cascade_order == "fine_to_coarse":
                suffix = "RevCascadeFlowGRPO"
            elif args.direct_only or args.think_prompts_per_step == 0:
                suffix = "CascadeDirectFlowGRPO"
            else:
                suffix = "CascadeFlowGRPO"
        elif args.mixed_rl:
            suffix = "MixedDirectFlowGRPO" if (args.direct_only or args.think_prompts_per_step == 0) else "MixedThinkFlowGRPO"
        elif args.null_calibrated_rl or args.fp_penalty > 0.0:
            suffix = "NullCalFlowGRPO"
        elif args.box_coupled_think or args.lambda_box > 0.0:
            suffix = "BoxFlowGRPO"
        elif args.think_prompts_per_step == 0:
            suffix = "LatentFlowGRPO"
        else:
            suffix = "CF-FlowGRPO"
        if args.shared_defect_evidence:
            suffix += "-shared-evidence"
        args.out = args.init_ckpt.parent.parent / f"{args.init_ckpt.parent.name}-{suffix}"
    args.out = args.out.resolve()
    if args.out == args.init_ckpt or args.out in args.init_ckpt.parents:
        p.error("Choose a separate --out directory distinct from --init-ckpt")
    if args.steps < 1 or (args.direct_prompts_per_step + args.think_prompts_per_step) < 1:
        p.error("Require --steps >= 1 and at least 1 prompt per step")
    if args.flow_lr <= 0.0 or args.lora_lr < 0.0:
        p.error("Require --flow-lr > 0 and --lora-lr >= 0")
    if args.direct_prompts_per_step > 0 and args.group_size_direct < 2:
        p.error("--group-size-direct must be >= 2")
    if args.think_prompts_per_step > 0 and args.group_size_think < 2:
        p.error("--group-size-think must be >= 2")
    return args


def _interleave_binary_bucket(items, train_rows, rng):
    """Balance any 2-choice binary VQA bucket 1:1 across gold concept classes (zero domain rules)."""
    by_concept = defaultdict(list)
    non_binary = []
    for pair in items:
        r_idx, m_idx = pair
        mcq = train_rows[r_idx]["mcqs"][m_idx]
        opts = mcq.get("options") or {}
        ans = str(mcq.get("answer") or "").strip().upper()
        if len(opts) == 2 and ans in opts:
            concept = normalize_option_concept(opts[ans]) or ans
            by_concept[concept].append(pair)
        else:
            non_binary.append(pair)
    if len(by_concept) != 2:
        out = list(items)
        rng.shuffle(out)
        return out

    cls_lists = list(by_concept.values())
    for lst in cls_lists:
        rng.shuffle(lst)
    max_len = max(len(cls_lists[0]), len(cls_lists[1]))
    balanced = []
    for i in range(max_len):
        pair_step = [cls_lists[0][i % len(cls_lists[0])], cls_lists[1][i % len(cls_lists[1])]]
        if i % 2 == 1:
            pair_step.reverse()
        balanced.extend(pair_step)
    if non_binary:
        rng.shuffle(non_binary)
        balanced.extend(non_binary)
    return balanced


_FORBIDDEN_EVAL_SOURCES = frozenset({
    "mvtec-ad", "mvtec_ad", "mvtec",
    "mvtec-loco", "mvtec_loco",
    "visa", "goodsad", "goods-ad", "mmad",
})


def load_unseen_rl_rows(
    extra_jsonl_path,
    sft_train_rows,
    max_unseen=2600,
    seed=17,
    exclude_rows=None,
    allowed_tasks=("Anomaly Detection", "Defect Localization"),
):
    """Load audited real non-synthetic images from `extra_jsonl_path` strictly disjoint from Stage-1 `sft_train_rows` & `val`.

    Filters each unseen record's MCQs strictly to `allowed_tasks` (default: ground-truth pixel-mask `AD` & `DL`),
    excluding legacy v2 rule-template `DC` / `DD` distractors while preserving 100% clean GT spatial/detection labels.
    """
    if extra_jsonl_path is None or int(max_unseen) <= 0:
        return []
    p = Path(extra_jsonl_path)
    if not p.is_file():
        return []
    allowed_set = frozenset(str(t) for t in allowed_tasks) if allowed_tasks is not None else None
    seen_imgs = {str(r.get("image")) for r in sft_train_rows}
    if exclude_rows:
        seen_imgs.update(str(r.get("image")) for r in exclude_rows)
    by_bucket = defaultdict(list)
    with p.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("synthetic") or rec.get("anomaly_regime") == "logical":
                continue
            src_name = str(rec.get("source", "")).strip()
            if src_name.lower() in _FORBIDDEN_EVAL_SOURCES:
                continue
            im_p = str(rec.get("image") or "")
            if not im_p or im_p in seen_imgs:
                continue
            if not Path(im_p).is_file():
                continue
            ref_p = rec.get("ref")
            if ref_p is not None and not Path(str(ref_p)).is_file():
                continue
            raw_mcqs = rec.get("mcqs") or ()
            if allowed_set is not None:
                filtered_mcqs = [m for m in raw_mcqs if m.get("task") in allowed_set]
            else:
                filtered_mcqs = list(raw_mcqs)
            if not filtered_mcqs:
                continue
            clean_rec = dict(rec, mcqs=filtered_mcqs, is_unseen_gt_only=(allowed_set is not None))
            seen_imgs.add(im_p)
            by_bucket[(str(clean_rec.get("source", "")), bool(clean_rec.get("defective")))].append(clean_rec)

    if not by_bucket:
        return []
    rng = random.Random(seed + 303)
    for lst in by_bucket.values():
        rng.shuffle(lst)
    keys = sorted(by_bucket.keys())
    selected = []
    idx = 0
    while len(selected) < int(max_unseen):
        progressed = False
        for k in keys:
            lst = by_bucket[k]
            if idx < len(lst):
                selected.append(lst[idx])
                progressed = True
                if len(selected) >= int(max_unseen):
                    break
        if not progressed:
            break
        idx += 1
    return selected


def build_stratified_prompt_pool(train_rows, seed=17):
    """Build an equal-task, binary-class-balanced `(record_idx, mcq_idx)` schedule across all tasks."""
    raw_by_task = defaultdict(list)
    for r_idx, rec in enumerate(train_rows):
        for m_idx, mcq in enumerate(rec.get("mcqs", ())):
            raw_by_task[mcq["task"]].append((r_idx, m_idx))
    if not raw_by_task:
        return []
    rng = random.Random(seed)
    by_task = {
        t: _interleave_binary_bucket(lst, train_rows, rng)
        for t, lst in raw_by_task.items()
    }
    tasks_sorted = sorted(by_task.keys())
    max_bucket = max(len(v) for v in by_task.values())
    pool = []
    for step_i in range(max_bucket):
        task_ring = list(tasks_sorted)
        rng.shuffle(task_ring)
        for t in task_ring:
            bucket = by_task[t]
            pool.append(bucket[step_i % len(bucket)])
    return pool


CASCADE_SCALE_SPECS = (
    {
        "name": "C1_equilibrium",
        "label": "C1:Equilibrium(OA+OC+AD)",
        "target_weights": {"Object Classification": 1, "Object Analysis": 1, "Anomaly Detection": 1},
        "step_share": 50.0 / 180.0,
        "eta_mult": 1.00,
        "subspace_eta_mult": (1.00, 0.70, 0.50),
    },
    {
        "name": "C2_spatial",
        "label": "C2:Spatial(2xDL+AD)",
        "target_weights": {"Defect Localization": 2, "Anomaly Detection": 1},
        "step_share": 50.0 / 180.0,
        "eta_mult": 0.6875,
        "subspace_eta_mult": (0.50, 1.00, 0.60),
    },
    {
        "name": "C3_morphology",
        "label": "C3:Morphology(2xDC+2xDD+DA+AD)",
        "target_weights": {
            "Defect Classification": 2,
            "Defect Description": 2,
            "Defect Analysis": 1,
            "Anomaly Detection": 1,
        },
        "step_share": 80.0 / 180.0,
        "eta_mult": 0.4375,
        "subspace_eta_mult": (0.50, 0.55, 1.00),
    },
)


def build_cascade_schedule(
    total_steps,
    base_eta=0.16,
    replay_ratio=0.25,
    order="coarse_to_fine",
    only_stage=0,
):
    """Partition `total_steps` contiguously across perceptual margin scales with exact step conservation."""
    tot = int(total_steps)
    if tot < 1:
        raise ValueError(f"total_steps must be >= 1, got {tot}")
    base_eta = float(base_eta)
    rep = max(0.0, min(0.50, float(replay_ratio)))
    only_idx = int(only_stage or 0)

    if only_idx in (1, 2, 3):
        spec = CASCADE_SCALE_SPECS[only_idx - 1]
        prior_tasks = {}
        if only_idx >= 2:
            for prev_sp in CASCADE_SCALE_SPECS[: only_idx - 1]:
                for t_name in prev_sp["target_weights"]:
                    prior_tasks[t_name] = 1
        return [
            {
                "stage_idx": 0,
                "name": spec["name"],
                "label": spec["label"],
                "start_step": 1,
                "end_step": tot,
                "num_steps": tot,
                "sde_eta": round(base_eta * float(spec["eta_mult"]), 6),
                "subspace_eta_mult": tuple(spec["subspace_eta_mult"]),
                "target_weights": dict(spec["target_weights"]),
                "anchor_weights": prior_tasks,
                "replay_ratio": rep if prior_tasks else 0.0,
            }
        ]

    if order == "fine_to_coarse":
        specs = list(reversed(CASCADE_SCALE_SPECS))
    elif order == "coarse_to_fine":
        specs = list(CASCADE_SCALE_SPECS)
    else:
        raise ValueError(f"Unsupported cascade order: {order}")

    if tot < len(specs):
        specs = specs[:tot]

    total_share = sum(float(s["step_share"]) for s in specs)
    raw_alloc = [tot * (float(s["step_share"]) / total_share) for s in specs]
    counts = [max(1, int(math.floor(x))) for x in raw_alloc]
    diff = tot - sum(counts)
    if diff > 0:
        rema = sorted(range(len(specs)), key=lambda i: (raw_alloc[i] - counts[i]), reverse=True)
        for k in range(diff):
            counts[rema[k % len(rema)]] += 1
    elif diff < 0:
        shrink = sorted(range(len(specs)), key=lambda i: (counts[i], counts[i] - raw_alloc[i]), reverse=True)
        k = 0
        while diff < 0 and k < 1000:
            idx = shrink[k % len(shrink)]
            if counts[idx] > 1:
                counts[idx] -= 1
                diff += 1
            k += 1

    schedule = []
    cur = 1
    for st_i, (sp, n_st) in enumerate(zip(specs, counts)):
        # Maintain full 7-task manifold support in EVERY Cascade stage (C1, C2, C3):
        # eliminates multi-stage covariate-shift blackouts (e.g. 0% DC/DD/DA during C1+C2) in any stage ordering!
        non_target_w = {t_name: 1 for t_name in TASKS if t_name not in sp["target_weights"]}
        anchor_w = non_target_w if rep > 0.0 else {}
        schedule.append({
            "stage_idx": st_i,
            "name": sp["name"],
            "label": sp["label"],
            "start_step": cur,
            "end_step": cur + n_st - 1,
            "num_steps": n_st,
            "sde_eta": round(base_eta * float(sp["eta_mult"]), 6),
            "subspace_eta_mult": tuple(sp["subspace_eta_mult"]),
            "target_weights": dict(sp["target_weights"]),
            "anchor_weights": anchor_w,
            "replay_ratio": rep if anchor_w else 0.0,
        })
        cur += n_st
    return schedule


def cascade_lr_multiplier(step, cur_stage, total_steps, warmup_steps):
    """Stage-local warmup + cosine annealing so every Cascade stage converges cleanly before Pi_ref handoff.

    Guarantees:
      1. Stage 3 (`DC + DD + DA`) receives full learning-rate capacity instead of tail-of-cosine starvation.
      2. Stages 1 & 2 anneal smoothly to `0.15x` equilibrium right before `Pi_ref^(k+1) <- Pi_theta^(k)`.
      3. Exact stage LR-integral invariance between `coarse_to_fine` and `fine_to_coarse` order ablations.
    """
    if cur_stage is None:
        return lr_multiplier(int(step) - 1, int(total_steps), int(warmup_steps))
    n_st = max(1, int(cur_stage["num_steps"]))
    idx_st = max(0, min(n_st - 1, int(step) - int(cur_stage["start_step"])))
    if n_st < 4:
        return 1.0
    scaled_w = int(round(float(warmup_steps) * (float(n_st) / float(max(1, int(total_steps))))))
    w_st = min(max(1, n_st // 4), max(2, scaled_w)) if int(warmup_steps) > 0 else 0
    if w_st > 0 and idx_st < w_st:
        return float(idx_st + 1) / float(w_st)
    denom = max(1, n_st - 1 - w_st)
    prog = min(1.0, max(0.0, float(idx_st - w_st) / float(denom)))
    return 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * prog))


def build_weighted_task_pool(train_rows, task_weights, seed=17):
    """Build a binary-1:1-balanced, distinct-cursor weighted task schedule (never empty if train_rows has MCQs)."""
    raw_by_task = defaultdict(list)
    for r_idx, rec in enumerate(train_rows):
        for m_idx, mcq in enumerate(rec.get("mcqs", ())):
            raw_by_task[mcq["task"]].append((r_idx, m_idx))
    if not raw_by_task:
        return []

    active_weights = {
        t: max(1, int(round(float(w))))
        for t, w in (task_weights or {}).items()
        if float(w) > 0 and raw_by_task.get(t)
    }
    if not active_weights:
        active_weights = {t: 1 for t in sorted(raw_by_task.keys())}

    rng = random.Random(seed)
    by_task = {
        t: _interleave_binary_bucket(raw_by_task[t], train_rows, rng)
        for t in sorted(active_weights.keys())
    }
    ring_template = [t for t in sorted(active_weights.keys()) for _ in range(active_weights[t])]
    cursors = {t: 0 for t in active_weights}
    n_cycles = max(
        math.ceil(len(by_task[t]) / float(active_weights[t]))
        for t in active_weights
    )
    pool = []
    for _ in range(max(1, n_cycles)):
        ring = list(ring_template)
        rng.shuffle(ring)
        for t in ring:
            bucket = by_task[t]
            pool.append(bucket[cursors[t] % len(bucket)])
            cursors[t] += 1
    return pool


def build_intra_category_normal_index(train_rows):
    """Index intact real normal image paths inside `train_rows` by `(source, category)` (0 external data)."""
    by_cat = defaultdict(list)
    seen_per_cat = defaultdict(set)
    for rec in train_rows:
        if not isinstance(rec, dict) or bool(rec.get("defective")):
            continue
        if bool(rec.get("synthetic")) or bool(rec.get("is_latent_logical")) or str(rec.get("anomaly_regime") or "").lower() == "logical":
            continue
        im_p = str(rec.get("image") or "").strip()
        if not im_p or not Path(im_p).is_file():
            continue
        key = (
            str(rec.get("source") or "").strip().lower(),
            str(rec.get("category") or "").strip().lower(),
        )
        if im_p not in seen_per_cat[key]:
            seen_per_cat[key].add(im_p)
            by_cat[key].append(im_p)
    return dict(by_cat)


def maybe_jitter_intra_category_ref(record, norm_by_cat, rng, prob=0.0):
    """Swap `record['ref']` with another intact normal image from the SAME `(source, category)` in `train_rows`.

    Strictly uses the existing 5,180 training images (0 external images, 0 self-pairing, 0 cross-category mismatch)
    to break static `(query, fixed_ref)` memorization and align Layer-0 comparison with `random_templates[0]`.
    """
    p_jit = float(prob)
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
    out = dict(record)
    out["ref"] = rng.choice(alt_pool)
    return out


def materialize_rl_prompt_episode(
    rec_cur,
    m_idx,
    is_think_slot,
    paired_norm_rows,
    ep_rng,
    null_verify_prob=0.0,
    latent_logical_prob=0.0,
    tag_prefix="s0",
    norm_by_cat=None,
    intra_cat_ref_prob=0.0,
):
    """Materialize one RL prompt while strictly preserving Normal:Defective parity and task membership.

    - Optionally re-pairs `rec_cur['ref']` with another intact normal image from the exact same `(source, category)`
      within the 5,180 training set (`intra_cat_ref_prob`, zero external images).
    - Intact Normal `Anomaly Detection` slots upgrade with probability `null_verify_prob` into 4-way
      Null-Hypothesis Decoy Verification episodes (`defective == False`, task stays `Anomaly Detection`).
    - Defective `AD / DL / DC / DD` slots upgrade with probability `latent_logical_prob` into matching-task
      seam-free post-ViT compositional episodes (`defective == True`, task stays identical).
    """
    rec_work = maybe_jitter_intra_category_ref(rec_cur, norm_by_cat, ep_rng, prob=intra_cat_ref_prob)
    mcq_cur = rec_work["mcqs"][m_idx]
    task = mcq_cur["task"]
    is_def = bool(rec_work.get("defective"))

    if (
        float(null_verify_prob) > 0.0
        and paired_norm_rows
        and (not is_def)
        and task == "Anomaly Detection"
        and (ep_rng.random() < float(null_verify_prob))
    ):
        norm_src = rec_work if (rec_work.get("ref") is not None) else ep_rng.choice(paired_norm_rows)
        rec_null = build_null_verification_episode(norm_src, ep_rng, episode_tag=f"nc_{tag_prefix}")
        return (rec_null, 0, bool(is_think_slot))

    p_lat = float(latent_logical_prob)
    if (
        p_lat > 0.0
        and paired_norm_rows
        and is_def
        and task in ("Anomaly Detection", "Defect Classification", "Defect Localization", "Defect Description")
    ):
        if ep_rng.random() < p_lat:
            norm_src = ep_rng.choice(paired_norm_rows)
            rec_ep = plan_seam_free_latent_episode(norm_src, ep_rng, episode_tag=f"rl_{tag_prefix}")
            match_idxs = [k for k, m in enumerate(rec_ep["mcqs"]) if m["task"] == task]
            m_ep = match_idxs[0] if match_idxs else ep_rng.randrange(len(rec_ep["mcqs"]))
            return (rec_ep, m_ep, bool(is_think_slot))

    return (rec_work, int(m_idx), bool(is_think_slot))


@torch.no_grad()
def _blend_lora_pair_qr_svd(b_orig, a_orig, b_live, a_live, alpha):
    """SVD-exact rank-r refactorization of `(1 - alpha) * (B_0 @ A_0) + alpha * (B_k @ A_k)` in O(d * r^2) via thin QR."""
    a_val = max(0.0, min(1.0, float(alpha)))
    if a_val >= 1.0 - 1e-9 or b_orig is None or a_orig is None:
        return b_live.detach().clone(), a_live.detach().clone()
    if a_val <= 1e-9:
        return b_orig.detach().to(device=b_live.device, dtype=b_live.dtype).clone(), a_orig.detach().to(device=a_live.device, dtype=a_live.dtype).clone()

    rank = int(a_live.shape[0])
    w0 = math.sqrt(max(0.0, 1.0 - a_val))
    w1 = math.sqrt(max(0.0, a_val))
    dev = b_live.device
    dt_b, dt_a = b_live.dtype, a_live.dtype
    m_b = torch.cat([w0 * b_orig.detach().cpu().float(), w1 * b_live.detach().cpu().float()], dim=1)
    m_a_t = torch.cat([w0 * a_orig.detach().cpu().float(), w1 * a_live.detach().cpu().float()], dim=0).t().contiguous()
    q_b, r_b = torch.linalg.qr(m_b, mode="reduced")
    q_a, r_a = torch.linalg.qr(m_a_t, mode="reduced")
    core = r_b @ r_a.t()
    u_c, s_vals, vh_c = torch.linalg.svd(core, full_matrices=False)
    r_eff = min(rank, int(s_vals.numel()))
    sqrt_s = s_vals[:r_eff].clamp_min(0.0).sqrt()
    u_full = q_b @ u_c[:, :r_eff]
    vh_full = vh_c[:r_eff, :] @ q_a.t()

    b_new = torch.zeros_like(b_live, device="cpu", dtype=torch.float32)
    a_new = torch.zeros_like(a_live, device="cpu", dtype=torch.float32)
    b_new[:, :r_eff] = u_full * sqrt_s.unsqueeze(0)
    a_new[:r_eff, :] = sqrt_s.unsqueeze(1) * vh_full
    return b_new.to(device=dev, dtype=dt_b).contiguous(), a_new.to(device=dev, dtype=dt_a).contiguous()


@torch.no_grad()
def chain_reference_policy(
    flowreg_live,
    flowreg_ref,
    base_model_live=None,
    ref_lora_tensors=None,
    optimizer=None,
    momentum_keep=0.25,
    chain_alpha=1.0,
    flowreg_origin_sd=None,
    origin_lora_tensors=None,
):
    """Update statistical-manifold reference policy Pi_ref^(k+1) <- (1 - alpha) * Pi_0 + alpha * Pi_theta^(k)."""
    alpha = max(0.0, min(1.0, float(chain_alpha)))
    live_sd = flowreg_live.state_dict()
    if alpha >= 1.0 - 1e-9 or not flowreg_origin_sd:
        flowreg_ref.load_state_dict(live_sd)
    else:
        blended_sd = {}
        for k_name, t_live in live_sd.items():
            t_orig = flowreg_origin_sd.get(k_name)
            if torch.is_floating_point(t_live) and t_orig is not None:
                acc = (1.0 - alpha) * t_orig.detach().to(device=t_live.device, dtype=torch.float32) + alpha * t_live.detach().float()
                blended_sd[k_name] = acc.to(dtype=t_live.dtype)
            else:
                blended_sd[k_name] = t_live.detach().clone()
        flowreg_ref.load_state_dict(blended_sd)

    flowreg_ref.eval()
    for p in flowreg_ref.parameters():
        p.requires_grad_(False)

    flow_max_diff = 0.0
    for (_, p_l), (_, p_r) in zip(flowreg_live.state_dict().items(), flowreg_ref.state_dict().items()):
        if torch.is_floating_point(p_l):
            flow_max_diff = max(flow_max_diff, float((p_l.detach().float() - p_r.detach().float()).abs().max().item()))

    lora_max_diff = 0.0
    if base_model_live is not None and ref_lora_tensors:
        live_map = dict(base_model_live.named_parameters())
        if alpha >= 1.0 - 1e-9 or not origin_lora_tensors:
            for name, ref_t in ref_lora_tensors.items():
                p_live = live_map.get(name)
                if p_live is not None:
                    ref_t.copy_(p_live.detach())
                    lora_max_diff = max(lora_max_diff, float((p_live.detach().float() - ref_t.float()).abs().max().item()))
        else:
            handled_lora = set()
            for name, ref_t in ref_lora_tensors.items():
                if name in handled_lora:
                    continue
                if ".lora_A." in name:
                    b_name = name.replace(".lora_A.", ".lora_B.")
                    if (
                        b_name in ref_lora_tensors
                        and name in live_map
                        and b_name in live_map
                        and name in origin_lora_tensors
                        and b_name in origin_lora_tensors
                    ):
                        b_new, a_new = _blend_lora_pair_qr_svd(
                            origin_lora_tensors[b_name],
                            origin_lora_tensors[name],
                            live_map[b_name],
                            live_map[name],
                            alpha,
                        )
                        ref_lora_tensors[b_name].copy_(b_new)
                        ref_lora_tensors[name].copy_(a_new)
                        dw_live = live_map[b_name].detach().float() @ live_map[name].detach().float()
                        dw_ref = ref_lora_tensors[b_name].float() @ ref_lora_tensors[name].float()
                        lora_max_diff = max(lora_max_diff, float((dw_live - dw_ref).abs().max().item()))
                        handled_lora.add(name)
                        handled_lora.add(b_name)
                        continue
                p_live = live_map.get(name)
                p_orig = origin_lora_tensors.get(name)
                if p_live is not None:
                    if p_orig is not None and torch.is_floating_point(p_live):
                        bl_l = (
                            (1.0 - alpha) * p_orig.detach().to(device=ref_t.device, dtype=torch.float32)
                            + alpha * p_live.detach().to(device=ref_t.device, dtype=torch.float32)
                        )
                        ref_t.copy_(bl_l.to(dtype=ref_t.dtype))
                    else:
                        ref_t.copy_(p_live.detach())
                    lora_max_diff = max(lora_max_diff, float((p_live.detach().float() - ref_t.float()).abs().max().item()))
                handled_lora.add(name)

    if optimizer is not None:
        keep = float(momentum_keep)
        for st in optimizer.state.values():
            if isinstance(st, dict) and torch.is_tensor(st.get("exp_avg")):
                st["exp_avg"].mul_(keep)

    return {"flow_max_diff": flow_max_diff, "lora_max_diff": lora_max_diff, "chain_alpha": alpha}


@torch.no_grad()
def merge_checkpoints_euclidean(ckpt_dirs, out_dir, weights=None):
    """Steel-manned Euclidean Task-Soup Merger: averages FlowReg weights + SVD-exact functional LoRA Delta-W."""
    dirs = [Path(d).resolve() for d in ckpt_dirs]
    if len(dirs) < 2:
        raise ValueError("merge_checkpoints_euclidean requires at least 2 checkpoints")
    if weights is None:
        w_norm = [1.0 / float(len(dirs))] * len(dirs)
    else:
        if len(weights) != len(dirs):
            raise ValueError("weights length must match ckpt_dirs")
        w_sum = float(sum(weights))
        if w_sum <= 0.0:
            raise ValueError("sum(weights) must be > 0")
        w_norm = [float(w) / w_sum for w in weights]

    mods = [FlowRegModule.from_pretrained(d, map_location="cpu") for d in dirs]
    ref_cfg = mods[0].config
    for m in mods[1:]:
        for k_chk in ("hidden_size", "num_registers", "layer_idx", "shared_defect_evidence",
                      "patch_contribution", "paired_scatter", "patch_delta"):
            if m.config.get(k_chk) != ref_cfg.get(k_chk):
                raise ValueError(f"Incompatible FlowReg config key {k_chk}: {m.config.get(k_chk)} vs {ref_cfg.get(k_chk)}")

    merged_mod = copy.deepcopy(mods[0])
    merged_sd = merged_mod.state_dict()
    all_sds = [m.state_dict() for m in mods]
    for key, t0 in merged_sd.items():
        if torch.is_floating_point(t0):
            acc = torch.zeros_like(t0, dtype=torch.float32)
            for w_k, sd_k in zip(w_norm, all_sds):
                acc.add_(sd_k[key].float(), alpha=w_k)
            merged_sd[key] = acc.to(dtype=t0.dtype)
        else:
            merged_sd[key] = t0.clone()
    merged_mod.load_state_dict(merged_sd)

    out_p = Path(out_dir).resolve()
    out_p.mkdir(parents=True, exist_ok=True)
    merged_mod.save_pretrained(out_p)

    lora_dirs = [d / "lora_adapter" for d in dirs]
    lora_merged_count = 0
    if all(ld.is_dir() for ld in lora_dirs):
        def _load_lora_sd(ld):
            st_p = ld / "adapter_model.safetensors"
            if st_p.is_file():
                from safetensors.torch import load_file
                return load_file(str(st_p)), True
            bin_p = ld / "adapter_model.bin"
            if bin_p.is_file():
                return torch.load(bin_p, map_location="cpu", weights_only=True), False
            raise FileNotFoundError(f"No adapter_model.safetensors or adapter_model.bin in {ld}")

        loaded_loras = [_load_lora_sd(ld) for ld in lora_dirs]
        lora_sds = [x[0] for x in loaded_loras]
        use_safetensors = loaded_loras[0][1]
        keys0 = list(lora_sds[0].keys())
        out_lora_sd = {}
        handled = set()

        for k_name in keys0:
            if k_name in handled:
                continue
            if ".lora_A." in k_name:
                b_name = k_name.replace(".lora_A.", ".lora_B.")
                if b_name in lora_sds[0]:
                    a0 = lora_sds[0][k_name]
                    b0 = lora_sds[0][b_name]
                    rank = int(a0.shape[0])
                    delta_avg = torch.zeros((b0.shape[0], a0.shape[1]), dtype=torch.float32)
                    for w_k, lsd_k in zip(w_norm, lora_sds):
                        delta_avg.add_(lsd_k[b_name].float() @ lsd_k[k_name].float(), alpha=w_k)
                    u, s_vals, vh = torch.linalg.svd(delta_avg, full_matrices=False)
                    r_eff = min(rank, int(s_vals.numel()))
                    sqrt_s = s_vals[:r_eff].clamp_min(0.0).sqrt()
                    b_new = torch.zeros_like(b0, dtype=torch.float32)
                    a_new = torch.zeros_like(a0, dtype=torch.float32)
                    b_new[:, :r_eff] = u[:, :r_eff] * sqrt_s.unsqueeze(0)
                    a_new[:r_eff, :] = sqrt_s.unsqueeze(1) * vh[:r_eff, :]
                    out_lora_sd[b_name] = b_new.to(dtype=b0.dtype).contiguous()
                    out_lora_sd[k_name] = a_new.to(dtype=a0.dtype).contiguous()
                    handled.add(k_name)
                    handled.add(b_name)
                    lora_merged_count += 1
                    continue
            t_base = lora_sds[0][k_name]
            if torch.is_floating_point(t_base):
                acc_l = torch.zeros_like(t_base, dtype=torch.float32)
                for w_k, lsd_k in zip(w_norm, lora_sds):
                    acc_l.add_(lsd_k[k_name].float(), alpha=w_k)
                out_lora_sd[k_name] = acc_l.to(dtype=t_base.dtype).contiguous()
            else:
                out_lora_sd[k_name] = t_base.clone()
            handled.add(k_name)

        out_ld = out_p / "lora_adapter"
        out_ld.mkdir(parents=True, exist_ok=True)
        for meta_fn in ("adapter_config.json", "README.md"):
            src_m = lora_dirs[0] / meta_fn
            if src_m.is_file():
                shutil.copy2(src_m, out_ld / meta_fn)
        if use_safetensors:
            from safetensors.torch import save_file
            save_file(out_lora_sd, str(out_ld / "adapter_model.safetensors"))
        else:
            torch.save(out_lora_sd, out_ld / "adapter_model.bin")

    return {"out_dir": str(out_p), "num_ckpts": len(dirs), "lora_pairs_merged": lora_merged_count}


def _load_grpo_policy(directory, device, *, shared_defect_evidence, patch_contribution=False,
                      paired_scatter=False, patch_delta=False, initial=False):
    """Only Stage 1 inputs may opt in. Resumed policies and anchors must match."""
    policy = FlowRegModule.from_pretrained(
        directory, map_location=device, enable_shared_defect_evidence=initial and shared_defect_evidence
    )
    if policy.config.get("shared_defect_evidence", False) != shared_defect_evidence:
        raise ValueError(f"Shared Defect Evidence mismatch in {directory}. Use a fresh --out directory.")
    if policy.config.get("patch_contribution", False) != patch_contribution:
        raise ValueError(f"Patch contribution mismatch in {directory}. Use a fresh --out directory.")
    if policy.config.get("paired_scatter", False) != paired_scatter:
        raise ValueError(f"Paired scatter mismatch in {directory}. Use a fresh --out directory.")
    if policy.config.get("patch_delta", False) != patch_delta:
        raise ValueError(f"Patch delta mismatch in {directory}. Use a fresh --out directory.")
    return policy.to(device)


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

    train_rows_sft = [json.loads(line) for line in train_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    val_rows = [json.loads(line) for line in val_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    unseen_rows = load_unseen_rl_rows(
        args.extra_unseen_jsonl, train_rows_sft, max_unseen=args.max_unseen_images, seed=args.seed, exclude_rows=val_rows
    )
    if unseen_rows:
        # Retain 100% of all 5,180 clean 30B-verified v3 7-task images + 2,600 unseen GT-mask AD/DL images (zero truncation!)
        train_rows = list(train_rows_sft) + unseen_rows
    else:
        train_rows = list(train_rows_sft)
    val_subset = select_eval_subset(val_rows, args.val_max_images)
    think_val_subset = (
        select_eval_subset(val_rows, args.val_think_images)
        if (args.val_think_images > 0 and args.think_prompts_per_step > 0)
        else []
    )

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise ValueError("Requires one CUDA GPU with bfloat16 support")

    args.out.mkdir(parents=True, exist_ok=True)
    run_file = args.out / "run.json"
    prev = json.loads(run_file.read_text(encoding="utf-8")) if run_file.is_file() else None
    shared = args.shared_defect_evidence
    operators = dict(shared_defect_evidence=shared, patch_contribution=args.patch_contribution,
                     paired_scatter=args.paired_scatter, patch_delta=args.patch_delta)
    if prev is not None:
        for key, value in operators.items():
            if prev.get("args", {}).get(key, False) != value:
                raise ValueError(f"{key} changed. Use a fresh --out directory: {args.out}")
    final_dir = args.out / "final"
    if (final_dir / "flowreg_weights.pt").is_file():
        final_cfg = json.loads((final_dir / "flowreg_config.json").read_text(encoding="utf-8"))
        for key, value in operators.items():
            if final_cfg.get(key, False) != value:
                raise ValueError(f"{key} mismatch in {final_dir}. Use a fresh --out directory.")
        print(f"Already complete: {final_dir}", flush=True)
        return

    code_dir = Path(__file__).resolve().parent
    prov_args = {
        k: (str(v) if isinstance(v, Path) else v)
        for k, v in vars(args).items()
        if not k.startswith("_") and k not in ("log_every", "workers", "token_micro_batch")
    }
    settings = dict(
        stage="CF-FlowGRPO",
        args=prov_args,
        init_weights_sha256=file_hash(args.init_ckpt / "flowreg_weights.pt"),
        train_sha256=counts["manifest_sha256"]["train"],
        val_sha256=counts["manifest_sha256"]["val"],
        versions=[str(torch.__version__), transformers.__version__],
        code={name: file_hash(code_dir / name) for name in ("flowreg_model.py", "flowreg_grpo.py", "flowreg_train.py")},
    )
    if args.patch_delta:
        for name in ("flowreg_contrast.py", "flowreg_action.py"):
            settings["code"][name] = file_hash(code_dir / name)
    checkpoints = sorted(p for p in args.out.glob("checkpoint-*") if (p / "trainer.pt").is_file())
    if prev is not None:
        if prev != settings:
            if not checkpoints:
                write_json(run_file, settings)
            else:
                raise ValueError(f"Settings changed; choose a fresh --out directory: {args.out}")
    else:
        write_json(run_file, settings)

    set_seed(args.seed)
    processor = AutoProcessor.from_pretrained(args.base, local_files_only=True)
    if args.max_pixels > 0:
        img_proc = getattr(processor, "image_processor", None)
        if img_proc is not None:
            if hasattr(img_proc, "max_pixels"):
                img_proc.max_pixels = int(args.max_pixels)
            if hasattr(img_proc, "size") and isinstance(img_proc.size, dict) and "longest_edge" in img_proc.size:
                img_proc.size = dict(img_proc.size, longest_edge=int(args.max_pixels))

    base_model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.base, dtype=torch.bfloat16, attn_implementation="sdpa",
        device_map={"": 0}, local_files_only=True,
    ).eval()
    for p in base_model.parameters():
        p.requires_grad_(False)

    last_ckpt = checkpoints[-1] if checkpoints else None
    active_load_dir = last_ckpt if last_ckpt is not None else args.init_ckpt
    init_lora_dir = args.init_ckpt / "lora_adapter"
    active_lora_dir = active_load_dir / "lora_adapter"
    train_lora = float(args.lora_lr) > 0.0
    if active_lora_dir.is_dir():
        from peft import PeftModel
        base_model = PeftModel.from_pretrained(base_model, active_lora_dir, is_trainable=train_lora)
        if not train_lora:
            for p in base_model.parameters():
                p.requires_grad_(False)
        else:
            for p in base_model.parameters():
                if p.requires_grad and p.is_floating_point() and p.dtype != torch.float32:
                    p.data = p.data.float()

    # Snapshot Stage-1 reference LoRA weights (`~52 MB` FP32 on GPU) for exact Pi_ref token KL & zero bf16 ULP underflow
    ref_lora_tensors = {}
    if train_lora and init_lora_dir.is_dir():
        if active_load_dir == args.init_ckpt:
            ref_lora_tensors = {
                n: p.detach().float().clone() for n, p in base_model.named_parameters() if p.requires_grad
            }
        else:
            from peft import PeftModel
            ref_tmp = Qwen3VLForConditionalGeneration.from_pretrained(
                args.base, dtype=torch.bfloat16, attn_implementation="sdpa",
                device_map="cpu", local_files_only=True,
            ).eval()
            ref_tmp = PeftModel.from_pretrained(ref_tmp, init_lora_dir, is_trainable=False)
            dev0 = next(base_model.parameters()).device
            live_names = {n for n, p in base_model.named_parameters() if p.requires_grad}
            ref_lora_tensors = {
                n: p.detach().float().to(dev0).clone()
                for n, p in ref_tmp.named_parameters()
                if n in live_names
            }
            del ref_tmp
            gc.collect()

    device = next(base_model.parameters()).device
    # Both policies start with the same operator, including Step 0 and KL replay.
    flowreg = _load_grpo_policy(active_load_dir, device, initial=last_ckpt is None, **operators)
    flowreg_ref = _load_grpo_policy(args.init_ckpt, device, initial=True, **operators).eval()
    for p in flowreg_ref.parameters():
        p.requires_grad_(False)

    # Immutable CPU snapshot of Stage-1 origin Pi_SFT for Dual-Anchor Geodesic Barycenter Chaining (0 MB GPU overhead)
    need_dual_anchor = bool(getattr(args, "cascade_rl", False) and float(getattr(args, "cascade_chain_alpha", 1.0)) < 1.0 - 1e-9)
    flowreg_origin_sd = (
        {k: v.detach().cpu().clone() for k, v in flowreg_ref.state_dict().items()}
        if need_dual_anchor
        else None
    )
    origin_lora_tensors = (
        {k: v.detach().cpu().clone() for k, v in ref_lora_tensors.items()}
        if (need_dual_anchor and ref_lora_tensors)
        else None
    )

    # Anchor Stage-1 register_embeds R_0 so Layer-0..4 context and Null-Equilibrium origin stay stationary!
    flowreg.register_embeds.requires_grad_(False)

    branch_steps = parse_branch_steps(args.branch_steps, flowreg.config["ode_steps"])
    if not branch_steps:
        raise ValueError("Require at least one valid SDE branching step in --branch-steps")

    wrapper = FlowRegWrapper(base_model, flowreg, tokenizer=processor.tokenizer)
    flow_params = [p for p in flowreg.parameters() if p.requires_grad]
    lora_params = [p for p in base_model.parameters() if p.requires_grad]
    trainable = flow_params + lora_params
    param_groups = [{"params": flow_params, "lr": args.flow_lr, "base_lr": args.flow_lr}]
    if lora_params:
        param_groups.append({"params": lora_params, "lr": args.lora_lr, "base_lr": args.lora_lr})
    optimizer = torch.optim.AdamW(param_groups, weight_decay=args.weight_decay)

    letter_ids = option_token_ids(processor.tokenizer, letters=("A", "B", "C", "D", "E"))
    space_letter_ids = resolve_space_option_letter_ids(processor.tokenizer, letters=("A", "B", "C", "D", "E"))
    pad_token_id = processor.tokenizer.pad_token_id
    if pad_token_id is None:
        pad_token_id = processor.tokenizer.eos_token_id
    eos_token_id = processor.tokenizer.eos_token_id
    allow_prefix_cache = verify_train_prefix_bit_exact(processor, train_rows[:8], letter_ids)
    option_stats = build_corpus_option_stats(train_rows) if args.prior_tau > 0.0 else None

    start_step = 0
    prompt_cursor = 0
    best_val = -1.0
    if last_ckpt is not None:
        st = torch.load(last_ckpt / "trainer.pt", map_location="cpu", weights_only=True)
        optimizer.load_state_dict(st["optimizer"])
        start_step = int(st["step"])
        prompt_cursor = int(st.get("image_cursor", 0))
        best_val = float(st.get("best_val", -1.0))
        torch.set_rng_state(st["cpu_rng"])
        if st.get("cuda_rng") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state(st["cuda_rng"])
        random.setstate(st["python_rng"])
        print(f"[Resume] Resuming CF-FlowGRPO from step {start_step}/{args.steps}", flush=True)

    metrics_dir = args.out / "metrics"
    metrics_dir.mkdir(exist_ok=True)
    prompt_pool = build_stratified_prompt_pool(train_rows, seed=args.seed)

    cascade_stages = None
    if getattr(args, "cascade_rl", False):
        cascade_stages = build_cascade_schedule(
            args.steps,
            base_eta=args.sde_eta,
            replay_ratio=args.cascade_replay,
            order=args.cascade_order,
            only_stage=args.cascade_only_stage,
        )
        for st_info in cascade_stages:
            st_idx = int(st_info["stage_idx"])
            st_info["target_pool"] = build_weighted_task_pool(
                train_rows, st_info["target_weights"], seed=args.seed + 101 * st_idx
            )
            st_info["anchor_pool"] = (
                build_weighted_task_pool(train_rows, st_info["anchor_weights"], seed=args.seed + 503 * st_idx)
                if st_info["anchor_weights"]
                else []
            )
            st_info["target_cursor"] = 0
            st_info["anchor_cursor"] = 0
            st_info["extra_cursor"] = 0

    def _stage_for_step(step_num):
        if not cascade_stages:
            return None
        for st_info in cascade_stages:
            if int(st_info["start_step"]) <= int(step_num) <= int(st_info["end_step"]):
                return st_info
        return cascade_stages[-1]

    def _draw_cascade_step_slots(st_info, n_dir_slots, n_th_slots):
        tot_slots = int(n_dir_slots) + int(n_th_slots)
        t_pool = st_info["target_pool"]
        a_pool = st_info["anchor_pool"]
        rep_r = float(st_info["replay_ratio"])
        if a_pool and rep_r > 0.0 and tot_slots >= 2:
            n_rep = max(1, min(tot_slots - 1, int(round(tot_slots * rep_r))))
            n_rep_th = min(int(n_th_slots), int(round(n_rep * (float(n_th_slots) / float(tot_slots)))))
            n_rep_dir = min(int(n_dir_slots), n_rep - n_rep_th)
            while (n_rep_dir + n_rep_th) < n_rep and n_rep_th < int(n_th_slots):
                n_rep_th += 1
        else:
            n_rep_dir = 0
            n_rep_th = 0

        picked = []
        for _ in range(int(n_dir_slots) - n_rep_dir):
            pair = t_pool[st_info["target_cursor"] % len(t_pool)]
            st_info["target_cursor"] += 1
            picked.append((pair[0], pair[1], False, False))
        for _ in range(n_rep_dir):
            pair = a_pool[st_info["anchor_cursor"] % len(a_pool)]
            st_info["anchor_cursor"] += 1
            picked.append((pair[0], pair[1], False, True))
        for _ in range(int(n_th_slots) - n_rep_th):
            pair = t_pool[st_info["target_cursor"] % len(t_pool)]
            st_info["target_cursor"] += 1
            picked.append((pair[0], pair[1], True, False))
        for _ in range(n_rep_th):
            pair = a_pool[st_info["anchor_cursor"] % len(a_pool)]
            st_info["anchor_cursor"] += 1
            picked.append((pair[0], pair[1], True, True))
        return picked

    # On resume inside Cascade Stage >= 2, fast-forward deterministic stage cursors & restore chained Pi_ref!
    if cascade_stages and start_step > 0:
        for s_prev in range(1, min(start_step, args.steps) + 1):
            st_prev = _stage_for_step(s_prev)
            _draw_cascade_step_slots(st_prev, args.direct_prompts_per_step, args.think_prompts_per_step)
        if start_step < args.steps:
            nxt_stage = _stage_for_step(start_step + 1)
            if int(nxt_stage["stage_idx"]) > 0:
                anch_dir = args.out / f"stage_{int(nxt_stage['stage_idx'])}_anchor"
                if (anch_dir / "flowreg_weights.pt").is_file():
                    flowreg_ref = _load_grpo_policy(anch_dir, device, **operators).eval()
                    for p in flowreg_ref.parameters():
                        p.requires_grad_(False)
                    if train_lora and (anch_dir / "lora_adapter").is_dir():
                        from peft import PeftModel
                        ref_tmp = Qwen3VLForConditionalGeneration.from_pretrained(
                            args.base, dtype=torch.bfloat16, attn_implementation="sdpa",
                            device_map="cpu", local_files_only=True,
                        ).eval()
                        ref_tmp = PeftModel.from_pretrained(ref_tmp, anch_dir / "lora_adapter", is_trainable=False)
                        live_names = {n for n, p in base_model.named_parameters() if p.requires_grad}
                        ref_lora_tensors = {
                            n: p.detach().float().to(device).clone()
                            for n, p in ref_tmp.named_parameters()
                            if n in live_names
                        }
                        del ref_tmp
                        gc.collect()
                    print(f"[Resume] Restored chained Cascade reference Pi_ref from {anch_dir.name}", flush=True)

    frozen_lora_src = init_lora_dir if ((not train_lora) and init_lora_dir.is_dir()) else None
    live_base_for_save = base_model if train_lora else None
    prov_file = args.out / "checkpoint_provenance.json"
    if prov_file.is_file():
        ckpt_prov = json.loads(prov_file.read_text(encoding="utf-8"))
        ckpt_prov.setdefault("tags", {})
    else:
        ckpt_prov = {
            "init_ckpt": str(args.init_ckpt),
            "init_weights_sha256": settings["init_weights_sha256"],
            "tags": {},
        }

    def _atomic_save_named(tag_name, step_num=None, direct_val=None, think_val=None, joint_val=None):
        dst_dir = args.out / tag_name
        save_grpo_checkpoint(
            dst_dir,
            flowreg,
            base_model=live_base_for_save,
            frozen_lora_src_dir=frozen_lora_src,
        )
        if step_num is not None:
            ckpt_prov["tags"][str(tag_name)] = {
                "step": int(step_num),
                "direct_val": round(float(direct_val), 4) if direct_val is not None else None,
                "think_val": round(float(think_val), 4) if think_val is not None else None,
                "joint_val": round(float(joint_val), 4) if joint_val is not None else None,
                "flowreg_weights_sha256": file_hash(dst_dir / "flowreg_weights.pt"),
            }
            write_json(prov_file, ckpt_prov)

    title_banner = (
        f"Cascaded-FlowGRPO ({args.cascade_order})"
        if cascade_stages
        else (
            "Cascaded-FlowGRPO [Controlled Mixed i.i.d. Ablation]"
            if getattr(args, "mixed_rl", False)
            else "Coupled Bilevel Flow-GRPO (CF-FlowGRPO)"
        )
    )
    print("=" * 112, flush=True)
    print(f"  {title_banner} | GPU={torch.cuda.get_device_name(0)}", flush=True)
    print(
        f"  Init   : {args.init_ckpt} (L={flowreg.config['layer_idx']}, K={flowreg.config['num_registers']}, "
        f"S={flowreg.config['ode_steps']}/{flowreg.config['solver']}, trust_r={flowreg.config.get('max_transport_ratio', 0.0)})",
        flush=True,
    )
    if shared:
        print("  Shared Defect Evidence enabled on live and reference policies (first zoomed visual block)", flush=True)
    if args.paired_scatter:
        print("  Paired scatter enabled on live and reference policies (8 Spatial/Morphology pairs)", flush=True)
    if args.patch_delta:
        print("  Patch delta active on ODE, rollout, pathwise replay and reference policies", flush=True)
    pw_tag = "Pathwise+AllOptRB" if getattr(args, "pathwise_flow", False) else "ZeroOrder-SDE"
    print(
        f"  Policy : mode={pw_tag} | branch_steps={branch_steps} (eta={args.sde_eta}, decay={args.sde_decay}) | "
        f"Direct={args.direct_prompts_per_step}xG{args.group_size_direct} + "
        f"Think={args.think_prompts_per_step}xG{args.group_size_think} (max_tok={args.max_new_tokens}, ans_w={args.think_ans_weight:.2f})",
        flush=True,
    )
    if cascade_stages:
        casc_desc = " -> ".join(
            f"{s['label']}[{s['start_step']}..{s['end_step']}, eta={s['sde_eta']:.3f}, rep={int(round(100*s['replay_ratio']))}%]"
            for s in cascade_stages
        )
        print(f"  Cascade: {casc_desc} | dual_anchor_alpha={args.cascade_chain_alpha:.2f}", flush=True)
    print(
        f"  Reward : Null-Calibrated Box-Counterfactual (box_w={args.lambda_box}, ap_w={args.lambda_aperture}, fp_pen={args.fp_penalty}, "
        f"quiet_w={args.lambda_quiet}, ref_jit={args.intra_cat_ref_prob:.2f}, null_p={args.null_verify_prob:.2f}, alpha_cf={args.alpha_cf}) | "
        f"KL(flow={args.beta_flow}, tok={args.beta_tok}) | train_imgs={len(train_rows):,} (unseen={len(unseen_rows):,}) | lat_log={args.latent_logical_prob:.2f}",
        flush=True,
    )
    print(
        f"  Params : flow={sum(p.numel() for p in flow_params):,} (lr={args.flow_lr:.1e}) + "
        f"LoRA={sum(p.numel() for p in lora_params):,} (lr={args.lora_lr:.1e}) | R_0=anchored",
        flush=True,
    )
    print(f"  Budget : {args.steps} steps (ppo_epochs={args.ppo_epochs}, eval_every={args.eval_every}) -> {args.out}", flush=True)
    print("=" * 112, flush=True)

    # Step-0 Baseline Validation Snapshot (Stage-0 Pre-RL Reference)
    val0_path = metrics_dir / "val-0000000.json"
    if val0_path.is_file():
        base_val_sc = json.loads(val0_path.read_text(encoding="utf-8"))
        print(format_val_block(0, args.steps, base_val_sc, None, base_val_sc["Macro Avg"], True, 0.0, label="PRE-RL DIRECT VAL (cached)"), flush=True)
    else:
        t0 = time.monotonic()
        base_val_sc = evaluate_validation(
            wrapper, processor, val_subset, letter_ids, device,
            desc="Val-Direct @ 0", workers=args.workers, allow_prefix_cache=allow_prefix_cache,
        )
        v0_sec = time.monotonic() - t0
        write_json(val0_path, dict(step=0, **base_val_sc))
        print(format_val_block(0, args.steps, base_val_sc, None, base_val_sc["Macro Avg"], True, v0_sec, label="PRE-RL DIRECT VAL"), flush=True)

    prior_dir_rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(metrics_dir.glob("val-[0-9]*.json"))]
    prior_dir_by_step = {int(r.get("step", 0)): float(r.get("Macro Avg", -1.0)) for r in prior_dir_rows}
    best_direct_val = max([float(base_val_sc["Macro Avg"]), *prior_dir_by_step.values()])
    rl_dir_scores = [v for s_k, v in prior_dir_by_step.items() if s_k >= 1]
    best_rl_direct_val = max(rl_dir_scores) if rl_dir_scores else -1.0
    if not (args.out / "best_direct" / "flowreg_weights.pt").is_file():
        _atomic_save_named("best_direct", step_num=0, direct_val=base_val_sc["Macro Avg"], joint_val=base_val_sc["Macro Avg"])

    base_think_sc = None
    best_think_val = -1.0
    best_rl_think_val = -1.0
    prior_th_by_step = {}
    if think_val_subset:
        tval0_path = metrics_dir / "val-think-0000000.json"
        if tval0_path.is_file():
            base_think_sc = json.loads(tval0_path.read_text(encoding="utf-8"))
            print(format_val_block(0, args.steps, base_think_sc, None, base_think_sc["Macro Avg"], True, 0.0, label="PRE-RL THINK VAL (cached)"), flush=True)
        else:
            t0 = time.monotonic()
            base_think_sc = evaluate_thinking_validation(
                wrapper, processor, think_val_subset, device,
                max_new_tokens=max(128, int(args.max_new_tokens)),
                desc="Val-Think @ 0", workers=args.workers, allow_prefix_cache=allow_prefix_cache,
            )
            tv0_sec = time.monotonic() - t0
            write_json(tval0_path, dict(step=0, **base_think_sc))
            print(format_val_block(0, args.steps, base_think_sc, None, base_think_sc["Macro Avg"], True, tv0_sec, label="PRE-RL THINK VAL"), flush=True)
        prior_th_rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(metrics_dir.glob("val-think-[0-9]*.json"))]
        prior_th_by_step = {int(r.get("step", 0)): float(r.get("Macro Avg", -1.0)) for r in prior_th_rows}
        best_think_val = max([float(base_think_sc["Macro Avg"]), *prior_th_by_step.values()])
        rl_th_scores = [v for s_k, v in prior_th_by_step.items() if s_k >= 1]
        best_rl_think_val = max(rl_th_scores) if rl_th_scores else -1.0
        if not (args.out / "best_think" / "flowreg_weights.pt").is_file():
            _atomic_save_named(
                "best_think",
                step_num=0,
                direct_val=base_val_sc["Macro Avg"],
                think_val=base_think_sc["Macro Avg"],
                joint_val=0.5 * (float(base_val_sc["Macro Avg"]) + float(base_think_sc["Macro Avg"])),
            )

    if think_val_subset:
        rl_joint_scores = [
            0.5 * (prior_dir_by_step[s_k] + prior_th_by_step[s_k])
            for s_k in prior_dir_by_step
            if s_k >= 1 and s_k in prior_th_by_step
        ]
    else:
        rl_joint_scores = list(rl_dir_scores)
    best_rl_val = max(rl_joint_scores) if rl_joint_scores else -1.0

    if best_val < 0.0:
        best_val = 0.5 * (best_direct_val + best_think_val) if think_val_subset else best_direct_val
        if not (args.out / "best" / "flowreg_weights.pt").is_file():
            _atomic_save_named(
                "best",
                step_num=0,
                direct_val=base_val_sc["Macro Avg"],
                think_val=(base_think_sc["Macro Avg"] if base_think_sc is not None else None),
                joint_val=best_val,
            )

    t_run_start = time.monotonic()
    steps_this_session = 0
    win_acc = defaultdict(list)
    pbar = _make_pbar(args.steps, initial=start_step, desc="CF-FlowGRPO", unit="step")

    from concurrent.futures import ThreadPoolExecutor
    import threading

    tls_prep = threading.local()

    def _prep_prompt_job(job_tuple):
        if len(job_tuple) == 4:
            rec_j, m_idx_j, need_think, is_anchor_j = job_tuple
        else:
            rec_j, m_idx_j, need_think = job_tuple
            is_anchor_j = False
        proc_l = getattr(tls_prep, "proc", None)
        if proc_l is None:
            proc_l = copy.deepcopy(processor)
            tls_prep.proc = proc_l
        mcq_j = rec_j["mcqs"][m_idx_j]
        sub_rec_j = dict(rec_j, mcqs=[mcq_j])
        if need_think:
            # Decode PIL & run ViT ONCE for both Direct and Think variants of the same image!
            two_rec = dict(rec_j, mcqs=[mcq_j, mcq_j])
            two_items = preprocess_record_mcqs(
                proc_l, two_rec, letter_ids=letter_ids,
                use_think_flags=[False, True], allow_prefix_cache=allow_prefix_cache, for_generation=True,
            )
            d_inp = two_items[0]["inputs"]
            t_inp = two_items[1]["inputs"]
        else:
            d_inp = preprocess_record_mcqs(
                proc_l, sub_rec_j, letter_ids=letter_ids,
                use_think_flags=[False], allow_prefix_cache=False, for_generation=False,
            )[0]["inputs"]
            t_inp = None
        prior_off_j = (
            compute_mcq_prior_offsets(
                mcq_j, option_stats, letter_ids, alpha=args.prior_alpha, tau=args.prior_tau
            )
            if option_stats is not None
            else None
        )
        return {
            "mcq": mcq_j,
            "record": rec_j,
            "is_think": bool(need_think),
            "is_anchor": bool(is_anchor_j),
            "dir_inputs": d_inp,
            "think_inputs": t_inp,
            "prior_offsets": prior_off_j,
        }

    pool_exec = ThreadPoolExecutor(max_workers=max(1, int(args.workers))) if int(args.workers) > 1 else None
    def _prep_many(jobs_list):
        if not jobs_list:
            return []
        if pool_exec is not None and len(jobs_list) > 1:
            return list(pool_exec.map(_prep_prompt_job, jobs_list))
        return [_prep_prompt_job(jb) for jb in jobs_list]

    paired_norm_rows = [r for r in train_rows if (not r.get("defective")) and r.get("ref") is not None]
    norm_by_cat = build_intra_category_normal_index(train_rows_sft)
    try:
        for step in range(start_step + 1, args.steps + 1):
            t_step = time.monotonic()
            cur_stage = _stage_for_step(step)
            active_sde_eta = float(cur_stage["sde_eta"]) if cur_stage is not None else float(args.sde_eta)
            active_sub_mult = cur_stage.get("subspace_eta_mult") if cur_stage is not None else None
            n_dir = int(args.direct_prompts_per_step)
            n_th = int(args.think_prompts_per_step)
            target_total = n_dir + n_th
            jobs = []
            ep_rng = random.Random(args.seed * 10007 + step)

            if cur_stage is not None:
                raw_slots = _draw_cascade_step_slots(cur_stage, n_dir, n_th)
            else:
                raw_slots = []
                for i in range(target_total):
                    r_idx, m_idx = prompt_pool[prompt_cursor % len(prompt_pool)]
                    prompt_cursor += 1
                    raw_slots.append((r_idx, m_idx, i >= n_dir, False))

            for i, (r_idx, m_idx, is_think_slot, is_anchor_slot) in enumerate(raw_slots):
                ep_rec, ep_m_idx, ep_is_think = materialize_rl_prompt_episode(
                    train_rows[r_idx],
                    m_idx,
                    is_think_slot,
                    paired_norm_rows,
                    ep_rng,
                    null_verify_prob=args.null_verify_prob,
                    latent_logical_prob=args.latent_logical_prob,
                    tag_prefix=f"s{step}_{i}",
                    norm_by_cat=norm_by_cat,
                    intra_cat_ref_prob=args.intra_cat_ref_prob,
                )
                jobs.append((ep_rec, ep_m_idx, ep_is_think, bool(is_anchor_slot)))

            prepped = _prep_many(jobs)
            dir_prepped = [p for p in prepped if not p["is_think"]]
            th_prepped = [p for p in prepped if p["is_think"]]

            rollouts = []
            if dir_prepped:
                dir_ros = rollout_direct_groups_batched(
                    wrapper,
                    dir_prepped,
                    letter_ids,
                    group_size=args.group_size_direct,
                    pad_token_id=pad_token_id,
                    device=device,
                    sde_eta=active_sde_eta,
                    sde_decay=args.sde_decay,
                    branch_steps=branch_steps,
                    alpha_cf=args.alpha_cf,
                    tau_margin=args.tau_margin,
                    action_temp=args.action_temp,
                    fp_penalty=args.fp_penalty,
                    lambda_quiet=args.lambda_quiet,
                    subspace_eta_mult=active_sub_mult,
                    lambda_aperture=args.lambda_aperture,
                )
                for ro in dir_ros:
                    rollouts.append(ro)
                    win_acc[ro["task"]].append(ro["correct_mean"])

            if th_prepped:
                th_ros = rollout_think_groups_batched(
                    wrapper,
                    processor,
                    th_prepped,
                    letter_ids,
                    group_size=args.group_size_think,
                    pad_token_id=pad_token_id,
                    eos_token_id=eos_token_id,
                    device=device,
                    max_new_tokens=args.max_new_tokens,
                    think_temp=args.think_temp,
                    sde_eta=active_sde_eta,
                    sde_decay=args.sde_decay,
                    branch_steps=branch_steps,
                    alpha_cf=args.alpha_cf,
                    tau_margin=args.tau_margin,
                    format_bonus_weight=args.format_bonus,
                    lambda_box=args.lambda_box,
                    fp_penalty=args.fp_penalty,
                    lambda_quiet=args.lambda_quiet,
                    space_letter_ids=space_letter_ids,
                    think_ans_weight=args.think_ans_weight,
                    subspace_eta_mult=active_sub_mult,
                    lambda_aperture=args.lambda_aperture,
                )
                for ro in th_ros:
                    rollouts.append(ro)
                    win_acc[ro["task"]].append(ro["correct_mean"])

            # DAPO Dynamic Boundary Fill: draw strictly from the active Cascade stage pool & preserve `<think>` parity!
            use_pw_loop = bool(getattr(args, "pathwise_flow", False))
            def _is_ro_active(ro_item):
                return not (ro_item["is_flat"] if (train_lora or use_pw_loop) else ro_item.get("is_flat_flow", ro_item["is_flat"]))

            n_active_now = sum(1 for r in rollouts if _is_ro_active(r))
            n_active_th = sum(1 for r in rollouts if r["kind"] == "think" and _is_ro_active(r))
            min_want = max(2, target_total // 2)
            min_want_th = (max(1, n_th // 2) if n_th > 0 else 0)
            extra_budget = max(0, int(getattr(args, "max_extra_groups", 0)))
            need_th_more = max(0, min_want_th - n_active_th)
            need_tot_more = max(need_th_more, min_want - n_active_now)
            if need_tot_more > 0 and extra_budget > 0:
                need_more = min(extra_budget, need_tot_more)
                need_th_capped = min(need_more, need_th_more)
                extra_jobs = []
                for ex_i in range(need_more):
                    if cur_stage is not None:
                        t_pool = cur_stage["target_pool"]
                        r_idx, m_idx = t_pool[cur_stage["extra_cursor"] % len(t_pool)]
                        cur_stage["extra_cursor"] += 1
                    else:
                        r_idx, m_idx = prompt_pool[prompt_cursor % len(prompt_pool)]
                        prompt_cursor += 1
                    want_think_ex = (ex_i < need_th_capped)
                    ep_rec_ex, ep_m_ex, ep_th_ex = materialize_rl_prompt_episode(
                        train_rows[r_idx],
                        m_idx,
                        want_think_ex,
                        paired_norm_rows,
                        ep_rng,
                        null_verify_prob=args.null_verify_prob,
                        latent_logical_prob=args.latent_logical_prob,
                        tag_prefix=f"ex{step}_{ex_i}",
                        norm_by_cat=norm_by_cat,
                        intra_cat_ref_prob=args.intra_cat_ref_prob,
                    )
                    extra_jobs.append((ep_rec_ex, ep_m_ex, ep_th_ex, False))
                ex_prepped = _prep_many(extra_jobs)
                ex_dir_prepped = [p for p in ex_prepped if not p["is_think"]]
                ex_th_prepped = [p for p in ex_prepped if p["is_think"]]
                if ex_dir_prepped:
                    ex_ros = rollout_direct_groups_batched(
                        wrapper,
                        ex_dir_prepped,
                        letter_ids,
                        group_size=args.group_size_direct,
                        pad_token_id=pad_token_id,
                        device=device,
                        sde_eta=active_sde_eta,
                        sde_decay=args.sde_decay,
                        branch_steps=branch_steps,
                        alpha_cf=args.alpha_cf,
                        tau_margin=args.tau_margin,
                        action_temp=args.action_temp,
                        fp_penalty=args.fp_penalty,
                        lambda_quiet=args.lambda_quiet,
                        subspace_eta_mult=active_sub_mult,
                        lambda_aperture=args.lambda_aperture,
                    )
                    for ro_ex in ex_ros:
                        rollouts.append(ro_ex)
                        win_acc[ro_ex["task"]].append(ro_ex["correct_mean"])
                if ex_th_prepped:
                    ex_th_ros = rollout_think_groups_batched(
                        wrapper,
                        processor,
                        ex_th_prepped,
                        letter_ids,
                        group_size=args.group_size_think,
                        pad_token_id=pad_token_id,
                        eos_token_id=eos_token_id,
                        device=device,
                        max_new_tokens=args.max_new_tokens,
                        think_temp=args.think_temp,
                        sde_eta=active_sde_eta,
                        sde_decay=args.sde_decay,
                        branch_steps=branch_steps,
                        alpha_cf=args.alpha_cf,
                        tau_margin=args.tau_margin,
                        format_bonus_weight=args.format_bonus,
                        lambda_box=args.lambda_box,
                        fp_penalty=args.fp_penalty,
                        lambda_quiet=args.lambda_quiet,
                        space_letter_ids=space_letter_ids,
                        think_ans_weight=args.think_ans_weight,
                        subspace_eta_mult=active_sub_mult,
                        lambda_aperture=args.lambda_aperture,
                    )
                    for ro_ex_th in ex_th_ros:
                        rollouts.append(ro_ex_th)
                        win_acc[ro_ex_th["task"]].append(ro_ex_th["correct_mean"])

            mult = cascade_lr_multiplier(step, cur_stage, args.steps, args.warmup_steps)
            for group in optimizer.param_groups:
                group["lr"] = group["base_lr"] * mult

            upd = update_bilevel_policy(
                wrapper=wrapper,
                flowreg_ref=flowreg_ref,
                ref_lora_tensors=ref_lora_tensors,
                rollouts=rollouts,
                optimizer=optimizer,
                trainable_params=trainable,
                pad_token_id=pad_token_id,
                args=args,
                device=device,
            )
            steps_this_session += 1
            step_sec = time.monotonic() - t_step

            all_rews = [rw for ro in rollouts for rw in ro["rewards"]]
            cf_gains = [ro["cf_gain_mean"] for ro in rollouts]
            ap_means = [ro.get("aperture_mean", 0.0) for ro in rollouts]
            ap_rate = sum(ap_means) / max(1, len(ap_means))
            tnorms = [ro["transport_norm"] for ro in rollouts]
            th_rolls = [ro for ro in rollouts if ro["kind"] == "think"]
            fmt_rate = (sum(ro["fmt_mean"] for ro in th_rolls) / len(th_rolls)) if th_rolls else 1.0
            box_rate = (sum(ro.get("box_mean", 0.0) for ro in th_rolls) / len(th_rolls)) if th_rolls else 0.0
            gen_toks = sum(ro.get("gen_tokens", 0) for ro in th_rolls)

            log_row = dict(
                step=step,
                cascade_stage=(cur_stage["name"] if cur_stage is not None else "joint"),
                sde_eta=active_sde_eta,
                flow_lr=optimizer.param_groups[0]["lr"],
                reward_mean=sum(all_rews) / max(1, len(all_rews)),
                cf_gain=sum(cf_gains) / max(1, len(cf_gains)),
                box_score=box_rate,
                aperture_bonus=ap_rate,
                fmt_rate=fmt_rate,
                active_groups=int(upd.get("active_groups", 0)),
                total_groups=len(rollouts),
                loss_flow=upd["loss_flow"],
                loss_tok=upd["loss_tok"],
                flow_kl=upd["flow_kl"],
                tok_kl=upd["tok_kl"],
                transport_norm=sum(tnorms) / max(1, len(tnorms)),
                grad_norm=upd["grad_norm"],
                gen_tokens=gen_toks,
                seconds=round(step_sec, 2),
            )
            write_json(metrics_dir / f"step-{step:07d}.json", log_row)

            if pbar is not None:
                pbar.update(1)
                pbar.set_postfix(
                    rew=f"{log_row['reward_mean']:.3f}",
                    cf=f"{log_row['cf_gain']:+.2f}",
                    act=f"{log_row['active_groups']}/{log_row['total_groups']}",
                    fkl=f"{log_row['flow_kl']:.3f}",
                    best=f"{best_val:.1f}%",
                    refresh=False,
                )

            if step == 1 or step % args.log_every == 0 or step == args.steps:
                elapsed = time.monotonic() - t_run_start
                eta = (elapsed / max(1, steps_this_session)) * max(0, args.steps - step)
                short_map = (
                    ("AD", "Anomaly Detection"), ("DL", "Defect Localization"),
                    ("DC", "Defect Classification"), ("DD", "Defect Description"),
                    ("DA", "Defect Analysis"), ("OA", "Object Analysis"), ("OC", "Object Classification"),
                )
                acc_str = " ".join(
                    f"{sh}:{100.0 * sum(win_acc[full]) / len(win_acc[full]):3.0f}%"
                    for sh, full in short_map if win_acc.get(full)
                )
                st_tag = f"[{cur_stage['label'].split(':')[0]} eta={active_sde_eta:.3f}] " if cur_stage is not None else ""
                ap_tag = f", ap={ap_rate:.2f}" if float(getattr(args, "lambda_aperture", 0.0)) > 0.0 else ""
                msg = (
                    f"[GRPO {step:3d}/{args.steps}] {st_tag}rew={log_row['reward_mean']:.3f} "
                    f"(cf={log_row['cf_gain']:+.2f}, box={box_rate:.2f}{ap_tag}, fmt={100.0 * fmt_rate:3.0f}%, "
                    f"act={log_row['active_groups']}/{log_row['total_groups']}) | "
                    f"fkl={log_row['flow_kl']:.4f} tkl={log_row['tok_kl']:.4f} | "
                    f"rl {acc_str} | norm={log_row['transport_norm']:.3f} | "
                    f"grad={log_row['grad_norm']:.2f} | {step_sec:.1f}s/st | ETA {format_duration(eta)}"
                )
                if pbar is not None:
                    pbar.write(msg)
                else:
                    print(msg, flush=True)
                win_acc.clear()

            is_stage_boundary = (cur_stage is not None and step == int(cur_stage["end_step"]))
            near_stage_boundary = False
            if cascade_stages and not is_stage_boundary:
                b_guard = max(3, int(args.eval_every) // 4)
                near_stage_boundary = any(
                    abs(int(step) - int(s_b["end_step"])) <= b_guard for s_b in cascade_stages
                )
            periodic_due = (step % args.eval_every == 0) and (not near_stage_boundary)
            if periodic_due or step == args.steps or is_stage_boundary:
                tv = time.monotonic()
                val_sc = evaluate_validation(
                    wrapper, processor, val_subset, letter_ids, device,
                    desc=f"Val-Direct @ {step}", workers=args.workers, allow_prefix_cache=allow_prefix_cache,
                )
                v_sec = time.monotonic() - tv
                write_json(metrics_dir / f"val-{step:07d}.json", dict(step=step, **val_sc))
                cur_dir_val = float(val_sc["Macro Avg"])
                is_new_dir = cur_dir_val > best_direct_val
                if is_new_dir:
                    best_direct_val = cur_dir_val
                is_new_rl_dir = cur_dir_val > best_rl_direct_val
                if is_new_rl_dir:
                    best_rl_direct_val = cur_dir_val
                dir_lbl = f"DIRECT VAL [{cur_stage['label']}]" if is_stage_boundary else "DIRECT VAL"
                blk = format_val_block(step, args.steps, val_sc, base_val_sc, max(best_direct_val, best_rl_direct_val), (is_new_dir or is_new_rl_dir), v_sec, label=dir_lbl)
                if pbar is not None:
                    pbar.write(blk)
                else:
                    print(blk, flush=True)

                cur_th_val = None
                if think_val_subset:
                    tt = time.monotonic()
                    tval_sc = evaluate_thinking_validation(
                        wrapper, processor, think_val_subset, device,
                        max_new_tokens=max(128, int(args.max_new_tokens)),
                        desc=f"Val-Think @ {step}", workers=args.workers, allow_prefix_cache=allow_prefix_cache,
                    )
                    tv_sec = time.monotonic() - tt
                    write_json(metrics_dir / f"val-think-{step:07d}.json", dict(step=step, **tval_sc))
                    cur_th_val = float(tval_sc["Macro Avg"])
                    is_new_th = cur_th_val > best_think_val
                    if is_new_th:
                        best_think_val = cur_th_val
                    is_new_rl_th = cur_th_val > best_rl_think_val
                    if is_new_rl_th:
                        best_rl_think_val = cur_th_val
                    th_lbl = f"THINKING VAL [{cur_stage['label']}]" if is_stage_boundary else "THINKING VAL"
                    tblk = format_val_block(step, args.steps, tval_sc, base_think_sc, max(best_think_val, best_rl_think_val), (is_new_th or is_new_rl_th), tv_sec, label=th_lbl)
                    if pbar is not None:
                        pbar.write(tblk)
                    else:
                        print(tblk, flush=True)
                    joint_now = 0.5 * (cur_dir_val + cur_th_val)
                else:
                    is_new_th = False
                    is_new_rl_th = False
                    joint_now = cur_dir_val

                if is_new_dir:
                    _atomic_save_named("best_direct", step_num=step, direct_val=cur_dir_val, think_val=cur_th_val, joint_val=joint_now)
                if is_new_rl_dir:
                    _atomic_save_named("best_rl_direct", step_num=step, direct_val=cur_dir_val, think_val=cur_th_val, joint_val=joint_now)
                if is_new_th:
                    _atomic_save_named("best_think", step_num=step, direct_val=cur_dir_val, think_val=cur_th_val, joint_val=joint_now)
                if is_new_rl_th:
                    _atomic_save_named("best_rl_think", step_num=step, direct_val=cur_dir_val, think_val=cur_th_val, joint_val=joint_now)

                is_new_joint = joint_now > best_val
                if is_new_joint:
                    best_val = joint_now
                    _atomic_save_named("best", step_num=step, direct_val=cur_dir_val, think_val=cur_th_val, joint_val=joint_now)
                is_new_rl_joint = joint_now > best_rl_val
                if is_new_rl_joint:
                    best_rl_val = joint_now
                    _atomic_save_named("best_rl", step_num=step, direct_val=cur_dir_val, think_val=cur_th_val, joint_val=joint_now)
                if is_stage_boundary and cur_stage is not None:
                    _atomic_save_named(
                        f"stage_{int(cur_stage['stage_idx']) + 1}_end",
                        step_num=step,
                        direct_val=cur_dir_val,
                        think_val=cur_th_val,
                        joint_val=joint_now,
                    )

                if is_stage_boundary and step < args.steps:
                    next_st = _stage_for_step(step + 1)
                    anchor_tag = f"stage_{int(next_st['stage_idx'])}_anchor"
                    ch_stats = chain_reference_policy(
                        flowreg,
                        flowreg_ref,
                        base_model_live=base_model,
                        ref_lora_tensors=ref_lora_tensors,
                        optimizer=optimizer,
                        momentum_keep=0.25,
                        chain_alpha=args.cascade_chain_alpha,
                        flowreg_origin_sd=flowreg_origin_sd,
                        origin_lora_tensors=origin_lora_tensors,
                    )
                    # Persist the exact Dual-Anchor blended Pi_ref^(k+1) BEFORE trainer.pt so resume is 100% bit-identical!
                    with use_reference_lora_weights(base_model, ref_lora_tensors):
                        save_grpo_checkpoint(
                            args.out / anchor_tag,
                            flowreg_ref,
                            base_model=live_base_for_save,
                            frozen_lora_src_dir=frozen_lora_src,
                        )
                    ch_msg = (
                        f"  [Cascade Handoff @ Step {step}] Saved {anchor_tag} & Chained Pi_ref <- "
                        f"{1.0 - ch_stats['chain_alpha']:.2f}*Pi_SFT + {ch_stats['chain_alpha']:.2f}*Pi_theta "
                        f"(flow_diff={ch_stats['flow_max_diff']:.2e}, lora_diff={ch_stats['lora_max_diff']:.2e}) "
                        f"-> Next: {next_st['label']} (eta={next_st['sde_eta']:.3f}, replay={int(round(100*next_st['replay_ratio']))}%)"
                    )
                    if pbar is not None:
                        pbar.write(ch_msg)
                    else:
                        print(ch_msg, flush=True)

                ckpt_dir = args.out / f"checkpoint-{step:07d}"
                if not ckpt_dir.exists():
                    save_grpo_checkpoint(
                        ckpt_dir,
                        flowreg,
                        optimizer,
                        step,
                        0,
                        prompt_cursor,
                        best_val,
                        base_model=live_base_for_save,
                        frozen_lora_src_dir=frozen_lora_src,
                    )
    finally:
        if pool_exec is not None:
            pool_exec.shutdown(wait=False)
        if pbar is not None:
            pbar.close()

    _atomic_save_named("final", step_num=args.steps)
    tot_sec = time.monotonic() - t_run_start
    print("=" * 112, flush=True)
    print(
        f"  Cascaded-FlowGRPO DONE ({format_duration(tot_sec)}) | Best RL Joint={best_rl_val:.2f}% "
        f"(RL Direct={best_rl_direct_val:.2f}%, RL Think={best_rl_think_val:.2f}%) | "
        f"Overall Joint={best_val:.2f}%",
        flush=True,
    )
    print(f"  Best RL (step>=1) : {args.out / 'best_rl'}", flush=True)
    print(f"  Best RL Direct    : {args.out / 'best_rl_direct'}", flush=True)
    if think_val_subset:
        print(f"  Best RL Think     : {args.out / 'best_rl_think'}", flush=True)
    print(f"  Provenance JSON   : {prov_file}", flush=True)
    print(f"  Final ckpt        : {final_dir}", flush=True)
    print("=" * 112, flush=True)


def main():
    args = options()
    if getattr(args, "merge_ckpts", None):
        res = merge_checkpoints_euclidean(args.merge_ckpts, args.out)
        print(
            f"[Euclidean Task-Soup Merged] {res['num_ckpts']} checkpoints "
            f"({res['lora_pairs_merged']} LoRA matrix pairs SVD-refactored) -> {res['out_dir']}",
            flush=True,
        )
        return
    args.out.mkdir(parents=True, exist_ok=True)
    try:
        import fcntl
    except ImportError:
        run(args)
        return
    with (args.out / "train.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


if __name__ == "__main__":
    main()
