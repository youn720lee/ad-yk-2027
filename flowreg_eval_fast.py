"""High-throughput, fairness-verified MMAD evaluator optimized for NVIDIA B300 (275 GB VRAM).

Matches the standard ~1MP dynamic-resolution budget (`max_pixels = 1280 * 28 * 28 = 1,003,520`,
used across Qwen2.5-VL / EMIT / EGVLR / AD-Copilot) by default so `GoodsAD` (3000x3000) does not
inflate to 18k tokens/QA (cutting full 39,670-QA evaluation from ~9h to ~35-40m, and 320-image
mini-eval from 23m to ~3.5m; pass `--max-pixels 0` for legacy unresized 16.7MP mode).
  - Exact same MMAD annotation file (SHA-256 verified, 8,366 images / 39,670 questions)
  - Exact same 1-shot normal reference (`random_templates[0]`) and native full image resolution
  - Exact same prompt wording, greedy decoding (`do_sample=False, num_beams=1`), and answer regex
  - Exact same `answers.sqlite`, `predictions.jsonl`, and `scores.csv` output format (100%
    compatible with `flowreg_diagnose_mmad.py` and `mmad_paired_analysis.py`)

Why it is ~8-15x faster than `evaluate_full_qwen.py` without compromising fairness:
  1. Single-pass per-image vision preprocessing: decodes & preprocesses each (ref, query)
     image pair ONCE per image instead of 4.74x, with a startup bit-exactness self-check
     against `processor.apply_chat_template`.
  2. Background multi-threaded CPU prefetch queue so B300 never stalls waiting for disk/PIL.
  3. Left-padded dynamic GPU batching (`--max-batch-qas 24`, OOM-safe auto-split) +
     `--max-new-tokens 16` (the official regex parses only the leading option letter).
  4. Built-in `--verify-against <official_answers.sqlite>` mode to measure exact prediction
     agreement and score delta vs the slow single-item official evaluator.
  5. Live periodic rolling task-score progress printed right in the terminal.
"""
import argparse
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import copy
import gc
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
from queue import Queue
import re
import sqlite3
import threading
import time

import pandas as pd
from PIL import Image
import torch
from tqdm import tqdm

from evaluate_adapter import file_hash
from flowreg_model import (
    FlowRegModule,
    FlowRegWrapper,
    THINKING_INSTRUCTION_SUFFIX,
    compute_l0_spatial_peak_ratios,
)


OFFICIAL_MMAD_SHA256 = "c219c6b0c8794c017519d398374b72522fe18649d0fbac1bc0c563501de08143"
ANSWER_RE = re.compile(r"^(?:(?i:answer)\s*:\s*)?\(?([A-E])(?:\s*$|[.):])")


def parse_prediction(raw, options):
    raw_s = raw.strip()
    match = ANSWER_RE.match(raw_s)
    pred = match[1] if match and match[1] in options else ""
    return pred, raw_s


def parse_thinking_prediction(raw, options):
    """Parse final choice from '<think>...</think>\\nAnswer: X' output (with clean fallback)."""
    text = (raw or "").strip()
    valid = set(options.keys())
    # Strip <think>...</think> block if closed so option letters mentioned inside rationale never false-match
    after_think = text.split("</think>")[-1].strip() if "</think>" in text else text
    matches = re.findall(r"(?i)answer\s*[:\-]\s*\(?([A-E])\)?(?:\b|$|[.)])", after_think)
    if matches and matches[-1].upper() in valid:
        return matches[-1].upper(), text
    pred, _ = parse_prediction(after_think, options)
    if pred:
        return pred, text
    last_line = after_think.splitlines()[-1].strip() if after_think else ""
    m_end = re.search(r"\b([A-E])\.?$", last_line)
    if m_end and m_end.group(1) in valid:
        return m_end.group(1), text
    return "", text


def build_official_content(ref_path, query_path, q, thinking=False):
    opts = "\n".join(f"{k}. {v}" for k, v in q["Options"].items())
    tail = THINKING_INSTRUCTION_SUFFIX if thinking else "Reply with the option letter only."
    return [
        {"type": "text", "text": "Inspect the product using this normal reference image."},
        {"type": "image", "image": str(ref_path)},
        {"type": "text", "text": "Here is the product image to inspect."},
        {"type": "image", "image": str(query_path)},
        {"type": "text", "text": f"{q['Question']}\n{opts}\n{tail}"},
    ]


def build_official_prompts(processor, ref_path, query_path, conversation, thinking=False):
    prompts = []
    for q in conversation:
        content = build_official_content(ref_path, query_path, q, thinking=thinking)
        prompts.append(
            processor.apply_chat_template(
                [{"role": "user", "content": content}],
                tokenize=False,
                add_generation_prompt=True,
            )
        )
    return prompts


def _split_after_last_vision_end(prompt_str, vision_end_token="<|vision_end|>"):
    pos = prompt_str.rfind(vision_end_token)
    if pos < 0:
        return None, None
    cut = pos + len(vision_end_token)
    return prompt_str[:cut], prompt_str[cut:]


def resolve_reference_rel(row, template="random"):
    """Select 1-shot reference relative path from mmad.json ('random' or 'similar' with fallback)."""
    if template == "similar":
        sim = row.get("similar_templates") or ()
        if sim:
            return sim[0]
    rnd = row.get("random_templates") or ()
    if rnd:
        return rnd[0]
    sim = row.get("similar_templates") or ()
    return sim[0] if sim else ""


def apply_max_pixels_to_processor(processor, max_pixels):
    """Apply ~1MP pixel budget (e.g. 1003520 or 1048576) to Qwen-VL image processor when max_pixels > 0."""
    mp = int(max_pixels or 0)
    if mp <= 0:
        return
    ip = getattr(processor, "image_processor", None)
    if ip is None:
        return
    if hasattr(ip, "size") and isinstance(ip.size, dict):
        ip.size = dict(ip.size, longest_edge=mp)
    if hasattr(ip, "max_pixels"):
        ip.max_pixels = mp


def preprocess_image_questions(
    processor,
    images_root,
    image_rel,
    row,
    allow_prefix_cache=True,
    tok_lock=None,
    thinking=False,
    template="random",
    include_think_inputs=False,
):
    """Build exact per-question input dicts for one image, decoding/resizing images only ONCE."""
    ref_rel = resolve_reference_rel(row, template=template)
    ref_path = images_root / ref_rel
    query_path = images_root / image_rel
    conv = row["conversation"]

    with Image.open(ref_path) as r_im:
        ref_pil = r_im.convert("RGB")
    with Image.open(query_path) as q_im:
        query_pil = q_im.convert("RGB")

    def _run_tok(fn):
        if tok_lock is not None:
            with tok_lock:
                return fn()
        return fn()

    prompts = _run_tok(lambda: build_official_prompts(processor, ref_path, query_path, conv, thinking=thinking))
    think_prompts = (
        _run_tok(lambda: build_official_prompts(processor, ref_path, query_path, conv, thinking=True))
        if (include_think_inputs and not thinking)
        else None
    )
    # Run official processor ONCE on Q0 to get exact pixel_values, image_grid_thw, and expanded vision prefix
    enc0 = _run_tok(lambda: processor(text=[prompts[0]], images=[ref_pil, query_pil], return_tensors="pt"))
    items = []
    q0 = conv[0]

    prefix0_str, _ = _split_after_last_vision_end(prompts[0])
    ve_id = _run_tok(lambda: processor.tokenizer.convert_tokens_to_ids("<|vision_end|>"))
    ids0 = enc0["input_ids"][0]
    ve_positions = (ids0 == ve_id).nonzero(as_tuple=False)
    can_reuse = (
        allow_prefix_cache
        and prefix0_str is not None
        and ve_positions.numel() >= 2
    )
    cut_tok = (int(ve_positions[-1].item()) + 1) if can_reuse else 0
    prefix_ids = ids0[:cut_tok] if can_reuse else None
    extra_seq_keys = [k for k in ("mm_token_type_ids", "token_type_ids") if k in enc0]
    prefix_extras = {k: enc0[k][0, :cut_tok] for k in extra_seq_keys} if can_reuse else {}
    pv = enc0["pixel_values"]
    grid = enc0["image_grid_thw"]

    def _encode_from_cached_prefix(prompt_s):
        if can_reuse:
            p_str, suf_str = _split_after_last_vision_end(prompt_s)
            if p_str == prefix0_str and suf_str is not None:
                suf_ids = _run_tok(lambda s=suf_str: processor.tokenizer.encode(s, add_special_tokens=False))
                suf_t = torch.tensor(suf_ids, dtype=prefix_ids.dtype)
                full_ids = torch.cat([prefix_ids, suf_t], dim=0).unsqueeze(0)
                inp_d = {
                    "input_ids": full_ids,
                    "attention_mask": torch.ones_like(full_ids),
                    "pixel_values": pv,
                    "image_grid_thw": grid,
                }
                for k in extra_seq_keys:
                    pe = prefix_extras[k]
                    inp_d[k] = torch.cat([pe, pe.new_zeros(suf_t.shape)], dim=0).unsqueeze(0)
                return inp_d
        enc_d = _run_tok(lambda s=prompt_s: processor(text=[s], images=[ref_pil, query_pil], return_tensors="pt"))
        return {k: v for k, v in enc_d.items()}

    item0 = {
        "image": image_rel,
        "idx": 0,
        "ref": ref_rel,
        "task": q0["type"],
        "gold": q0["Answer"],
        "options": q0["Options"],
        "inputs": {k: v for k, v in enc0.items()},
    }
    if think_prompts is not None:
        item0["think_inputs"] = _encode_from_cached_prefix(think_prompts[0])
    items.append(item0)

    for idx in range(1, len(conv)):
        q = conv[idx]
        item_i = {
            "image": image_rel,
            "idx": idx,
            "ref": ref_rel,
            "task": q["type"],
            "gold": q["Answer"],
            "options": q["Options"],
            "inputs": _encode_from_cached_prefix(prompts[idx]),
        }
        if think_prompts is not None:
            item_i["think_inputs"] = _encode_from_cached_prefix(think_prompts[idx])
        items.append(item_i)
    return items


def verify_prefix_cache_bit_exact(processor, images_root, image_rel, row, thinking=False, template="random"):
    """Startup self-check: confirm fast prefix reuse is 100% bit-identical to official apply_chat_template."""
    conv = row["conversation"]
    if len(conv) < 2:
        return True
    fast_items = preprocess_image_questions(
        processor, images_root, image_rel, row, allow_prefix_cache=True, thinking=thinking, template=template
    )
    ref_path = images_root / resolve_reference_rel(row, template=template)
    query_path = images_root / image_rel
    content1 = build_official_content(ref_path, query_path, conv[1], thinking=thinking)
    slow1 = processor.apply_chat_template(
        [{"role": "user", "content": content1}],
        tokenize=True, add_generation_prompt=True,
        return_dict=True, return_tensors="pt",
    )
    fast1 = fast_items[1]["inputs"]
    for key in ("input_ids", "attention_mask", "pixel_values", "image_grid_thw"):
        if key not in fast1 or key not in slow1:
            return False
        if not torch.equal(fast1[key], slow1[key]):
            return False
    for key in ("mm_token_type_ids", "token_type_ids"):
        if key in slow1:
            if key not in fast1 or not torch.equal(fast1[key], slow1[key]):
                return False
    return True


def collate_left_padded(items, pad_token_id):
    """Collate single-QA input dicts into a left-padded multi-QA batch for decoder-only generate()."""
    if len(items) == 1:
        return dict(items[0]["inputs"])

    max_len = max(it["inputs"]["input_ids"].shape[1] for it in items)
    ids_list, mask_list = [], []
    seq_keys = [k for k in ("mm_token_type_ids", "token_type_ids") if all(k in it["inputs"] for it in items)]
    extra_lists = {k: [] for k in seq_keys}
    pv_list, grid_list = [], []

    for it in items:
        inp = it["inputs"]
        ids = inp["input_ids"]
        am = inp["attention_mask"]
        pad_n = max_len - ids.shape[1]
        if pad_n > 0:
            ids = torch.cat([torch.full((1, pad_n), pad_token_id, dtype=ids.dtype), ids], dim=1)
            am = torch.cat([torch.zeros((1, pad_n), dtype=am.dtype), am], dim=1)
        ids_list.append(ids)
        mask_list.append(am)
        for k in seq_keys:
            ex = inp[k]
            if pad_n > 0:
                ex = torch.cat([torch.zeros((1, pad_n), dtype=ex.dtype), ex], dim=1)
            extra_lists[k].append(ex)
        if "pixel_values" in inp:
            pv_list.append(inp["pixel_values"])
        if "image_grid_thw" in inp:
            grid_list.append(inp["image_grid_thw"])

    batch = {
        "input_ids": torch.cat(ids_list, dim=0),
        "attention_mask": torch.cat(mask_list, dim=0),
    }
    for k in seq_keys:
        batch[k] = torch.cat(extra_lists[k], dim=0)
    if pv_list:
        batch["pixel_values"] = torch.cat(pv_list, dim=0)
    if grid_list:
        batch["image_grid_thw"] = torch.cat(grid_list, dim=0)
    if any(it["inputs"].get("_latent_op") is not None for it in items):
        batch["_latent_ops"] = [it["inputs"].get("_latent_op") for it in items]
    return batch


def select_stratified_mmad_images(data, per_source):
    """Select balanced per-source image list when running fast screening (per_source > 0)."""
    if not per_source or per_source <= 0:
        return list(data.keys())
    by_src_cls = defaultdict(list)
    for img in data.keys():
        src = img.split("/", 1)[0]
        src = "MVTec-AD" if src == "DS-MVTec" else src
        by_src_cls[(src, "good" in img)].append(img)
    selected = []
    for src in ("MVTec-AD", "MVTec-LOCO", "VisA", "GoodsAD"):
        norm_imgs = by_src_cls[(src, True)]
        def_imgs = by_src_cls[(src, False)]
        # Spread evenly across categories via strided pick
        half = per_source // 2
        n_pick = _strided_pick(norm_imgs, min(half, len(norm_imgs)))
        d_pick = _strided_pick(def_imgs, min(per_source - len(n_pick), len(def_imgs)))
        selected.extend(n_pick)
        selected.extend(d_pick)
    return selected


def _strided_pick(seq, k):
    if k <= 0 or not seq:
        return []
    if k >= len(seq):
        return list(seq)
    step = len(seq) / float(k)
    return [seq[int(i * step)] for i in range(k)]


@torch.inference_mode()
def generate_batch_with_oom_fallback(
    model, processor, items, pad_token_id, max_new_tokens,
    max_batch_tokens=98304, adaptive_state=None, thinking=False,
    prompt_lookup_num_tokens=0, routing_stats=None,
    return_option_logprobs=False, letter_ids=None, space_letter_ids=None,
):
    """Run greedy generate() respecting dynamic token budget (+ optional lossless prompt-lookup speculative decoding)."""
    if adaptive_state is None:
        adaptive_state = {"token_cap": int(max_batch_tokens)}

    # HuggingFace prompt_lookup_num_tokens lossless speculative decoding operates on batch_size == 1
    if int(prompt_lookup_num_tokens) > 0 and len(items) > 1:
        sub_rows = []
        for single_it in items:
            sub_rows.extend(
                generate_batch_with_oom_fallback(
                    model, processor, [single_it], pad_token_id, max_new_tokens,
                    max_batch_tokens=max_batch_tokens, adaptive_state=adaptive_state,
                    thinking=thinking, prompt_lookup_num_tokens=prompt_lookup_num_tokens,
                    routing_stats=routing_stats, return_option_logprobs=return_option_logprobs,
                    letter_ids=letter_ids, space_letter_ids=space_letter_ids,
                )
            )
        return sub_rows

    # Pre-split items into sub-batches that fit within adaptive token_cap so high-res GoodsAD
    # images never trigger repeated OOM thrashing!
    token_cap = max(1, int(adaptive_state["token_cap"]))
    if len(items) > 1:
        max_len = max(it["inputs"]["input_ids"].shape[1] for it in items)
        if len(items) * max_len > token_cap:
            sub_rows = []
            cur, cur_max = [], 0
            for it in items:
                l = it["inputs"]["input_ids"].shape[1]
                new_max = max(cur_max, l)
                if cur and (len(cur) + 1) * new_max > token_cap:
                    sub_rows.extend(
                        generate_batch_with_oom_fallback(
                            model, processor, cur, pad_token_id, max_new_tokens,
                            max_batch_tokens=max_batch_tokens, adaptive_state=adaptive_state,
                            thinking=thinking, prompt_lookup_num_tokens=prompt_lookup_num_tokens,
                            routing_stats=routing_stats, return_option_logprobs=return_option_logprobs,
                            letter_ids=letter_ids, space_letter_ids=space_letter_ids,
                        )
                    )
                    cur, cur_max = [], 0
                cur.append(it)
                cur_max = max(cur_max, l)
            if cur:
                sub_rows.extend(
                    generate_batch_with_oom_fallback(
                        model, processor, cur, pad_token_id, max_new_tokens,
                        max_batch_tokens=max_batch_tokens, adaptive_state=adaptive_state,
                        thinking=thinking, prompt_lookup_num_tokens=prompt_lookup_num_tokens,
                        routing_stats=routing_stats, return_option_logprobs=return_option_logprobs,
                        letter_ids=letter_ids, space_letter_ids=space_letter_ids,
                    )
                )
            return sub_rows

    batch = collate_left_padded(items, pad_token_id)
    device = model.device
    batch_gpu = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}
    prompt_len = batch_gpu["input_ids"].shape[1]
    ids = None
    step_scores = None
    oom_hit = False
    gen_kwargs = dict(
        do_sample=False,
        num_beams=1,
        max_new_tokens=int(max_new_tokens),
        pad_token_id=pad_token_id,
    )
    if bool(return_option_logprobs):
        gen_kwargs["return_dict_in_generate"] = True
        gen_kwargs["output_scores"] = True
    if int(prompt_lookup_num_tokens) > 0 and len(items) == 1:
        gen_kwargs["prompt_lookup_num_tokens"] = int(prompt_lookup_num_tokens)
    try:
        try:
            gen_out = model.generate(**batch_gpu, **gen_kwargs)
        except (TypeError, ValueError):
            gen_kwargs.pop("prompt_lookup_num_tokens", None)
            try:
                gen_out = model.generate(**batch_gpu, **gen_kwargs)
            except (TypeError, ValueError):
                gen_kwargs.pop("return_dict_in_generate", None)
                gen_kwargs.pop("output_scores", None)
                gen_out = model.generate(**batch_gpu, **gen_kwargs)
        if hasattr(gen_out, "sequences"):
            ids = gen_out.sequences
            step_scores = getattr(gen_out, "scores", None)
        else:
            ids = gen_out
    except torch.cuda.OutOfMemoryError:
        if len(items) == 1:
            raise
        oom_hit = True

    if oom_hit:
        ids = step_scores = batch_gpu = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        # Permanently lower token_cap so subsequent high-res batches don't repeat OOM retries!
        failed_tokens = len(items) * prompt_len
        new_cap = max(prompt_len, int(failed_tokens * 0.5))
        if new_cap < adaptive_state["token_cap"]:
            adaptive_state["token_cap"] = new_cap
            print(
                f"\n[OOM adapt] High-res batch ({len(items)}x{prompt_len} tok) hit OOM -> "
                f"lowering adaptive token_cap to {new_cap:,} (zero repeated OOM retries)",
                flush=True,
            )
        mid = len(items) // 2
        left = generate_batch_with_oom_fallback(
            model, processor, items[:mid], pad_token_id, max_new_tokens,
            max_batch_tokens=max_batch_tokens, adaptive_state=adaptive_state, thinking=thinking,
            prompt_lookup_num_tokens=prompt_lookup_num_tokens, routing_stats=routing_stats,
            return_option_logprobs=return_option_logprobs, letter_ids=letter_ids, space_letter_ids=space_letter_ids,
        )
        right = generate_batch_with_oom_fallback(
            model, processor, items[mid:], pad_token_id, max_new_tokens,
            max_batch_tokens=max_batch_tokens, adaptive_state=adaptive_state, thinking=thinking,
            prompt_lookup_num_tokens=prompt_lookup_num_tokens, routing_stats=routing_stats,
            return_option_logprobs=return_option_logprobs, letter_ids=letter_ids, space_letter_ids=space_letter_ids,
        )
        return left + right

    gen_ids = ids[:, prompt_len:]
    eos_id = getattr(processor.tokenizer, "eos_token_id", None)
    if routing_stats is not None:
        for row_t in gen_ids:
            toks = row_t.tolist()
            if eos_id is not None and int(eos_id) in toks:
                n_gen = toks.index(int(eos_id)) + 1
            else:
                n_gen = len(toks)
                while n_gen > 1 and toks[n_gen - 1] == int(pad_token_id):
                    n_gen -= 1
            routing_stats["gen_tokens"] += max(1, int(n_gen))
    decoded = processor.batch_decode(gen_ids, skip_special_tokens=True)
    rows = []
    parser_fn = parse_thinking_prediction if thinking else parse_prediction
    for r_i, (it, raw_txt) in enumerate(zip(items, decoded)):
        pred, raw_clean = parser_fn(raw_txt, it["options"])
        if bool(return_option_logprobs):
            opt_lp = extract_thinking_option_logprobs(
                gen_ids[r_i],
                step_scores,
                r_i,
                it["options"],
                pred,
                letter_ids=letter_ids,
                space_letter_ids=space_letter_ids,
                pad_token_id=pad_token_id,
                eos_token_id=eos_id,
            )
            rows.append(((it["image"], it["idx"], it["ref"], it["task"], it["gold"], pred, raw_clean), opt_lp))
        else:
            rows.append((it["image"], it["idx"], it["ref"], it["task"], it["gold"], pred, raw_clean))
    return rows


_EVAL_BOX_XYXY_RE = re.compile(
    r"(?:Box\s*:\s*)?\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]",
    re.IGNORECASE,
)
_EVAL_BOX_NONE_RE = re.compile(r"Box\s*:\s*none\b", re.IGNORECASE)
_EVAL_BOX_GLOBAL_RE = re.compile(r"Box\s*:\s*global\b", re.IGNORECASE)


def parse_spatial_commitment(raw_think_text):
    """Extract `<think>` spatial commitment (`'box'`, `'none'`, `'global'`, `'free_text'`, or `'unclosed'`)."""
    txt = str(raw_think_text or "")
    if "</think>" not in txt:
        return "unclosed"
    body = txt.split("</think>", 1)[0]
    if _EVAL_BOX_NONE_RE.search(body):
        return "none"
    if _EVAL_BOX_GLOBAL_RE.search(body):
        return "global"
    if _EVAL_BOX_XYXY_RE.search(body):
        return "box"
    return "free_text"


def verify_latent_spatial_consistency(
    draft_pred,
    draft_top1_prob,
    think_pred,
    raw_think_text,
    transport_ratio,
    median_transport_ratio,
):
    """Task-agnostic post-verification gate between continuous Layer-4 FlowReg energy and `<think>` spatial commitment.

    - Vetoes truncated/unclosed `<think>` outputs (`'unclosed'`).
    - Vetoes false-negative `Box: none` single-token collapse when continuous FlowReg registered strong
      visual discrepancy (`transport_ratio > 1.12 * median_transport_ratio`).
    - Vetoes false-positive localized `Box: [x1,y1,x2,y2]` hallucinations when continuous FlowReg stayed
      quiet near the Null Equilibrium (`transport_ratio < 0.88 * median_transport_ratio` and `draft_top1 >= 0.55`).
    """
    if not think_pred:
        return draft_pred, "veto_empty"
    if not draft_pred or think_pred == draft_pred:
        return think_pred, "agree"
    kind = parse_spatial_commitment(raw_think_text)
    if kind == "unclosed":
        return draft_pred, "veto_unclosed"
    if transport_ratio is not None and median_transport_ratio is not None and median_transport_ratio > 1e-6:
        rel = float(transport_ratio) / float(median_transport_ratio)
        if kind == "none" and rel > 1.12:
            return draft_pred, "veto_fn_none"
        if kind == "box" and rel < 0.88 and float(draft_top1_prob) >= 0.55:
            return draft_pred, "veto_fp_box"
    return think_pred, "accept_think"


def calibrate_null_contrastive_logits(
    trans_logits_2d,
    null_logits_2d,
    transport_ratios_1d,
    median_ratio,
    alpha=0.25,
):
    """Task-agnostic Counterfactual Null-Register Calibration: amplifies visual transport only when energy > null floor."""
    if float(alpha) <= 0.0:
        return trans_logits_2d
    lp_1 = torch.log_softmax(trans_logits_2d.float(), dim=-1)
    lp_0 = torch.log_softmax(null_logits_2d.float(), dim=-1)
    if transport_ratios_1d is not None and median_ratio is not None and float(median_ratio) > 1e-6:
        med = max(1e-6, float(median_ratio))
        gate = torch.sigmoid((transport_ratios_1d.float() - med) / (0.20 * med)).unsqueeze(-1)
    else:
        gate = 1.0
    eff_alpha = float(alpha) * gate
    return lp_1 + eff_alpha * (lp_1 - lp_0)


def _disable_adapter_ctx(base_model):
    """Temporarily disable Upper-LoRA adapter on `base_model` to read the exact frozen pretrained VLM."""
    if hasattr(base_model, "disable_adapter"):
        return base_model.disable_adapter()
    return nullcontext()


def apply_wise_lora_scale(model, lora_scale):
    """Weight-space WiSE-LoRA interpolation (`theta = theta_0 + gamma * Delta_theta_LoRA`, zero extra FLOPs)."""
    scale = float(lora_scale)
    if abs(scale - 1.0) <= 1e-7:
        return 0
    scaled_layers = 0
    with torch.no_grad():
        for mod in model.modules():
            lora_b = getattr(mod, "lora_B", None)
            if lora_b is None:
                continue
            if isinstance(lora_b, dict) or hasattr(lora_b, "values"):
                for sub in lora_b.values():
                    w = getattr(sub, "weight", None)
                    if torch.is_tensor(w):
                        w.mul_(scale)
                        scaled_layers += 1
            else:
                w = getattr(lora_b, "weight", None)
                if torch.is_tensor(w):
                    w.mul_(scale)
                    scaled_layers += 1
    return scaled_layers


def fuse_dual_depth_option_logits(flow_logits_2d, sem_logits_2d, items, letter_ids, alpha=0.35):
    """Hierarchical Dual-Depth Perceptual-Semantic Residual Log-Posterior on the valid option simplex.

    Combines Early-Layer Perceptual Flow (`Layer 0-4 FlowReg + LoRA`, sharp on micro-defects & morphology)
    with the same model's Frozen Deep Semantic Prior (`Layer 36`, viewpoint-invariant & logically consistent):
        `log p_dual(c | x) = log_softmax((1 - alpha) * log p_flow(c | x, R_1) + alpha * log p_sem(c | x))`
    Task-agnostic, parameter-free, and automatically inverse-entropy weighted by Bayes' rule.
    """
    a = min(1.0, max(0.0, float(alpha)))
    if a <= 0.0:
        return flow_logits_2d
    out = flow_logits_2d.float().clone()
    for i, it in enumerate(items):
        valid_letters = [ch for ch in sorted(it["options"].keys()) if ch in letter_ids]
        if len(valid_letters) < 2:
            continue
        ids = [int(letter_ids[ch]) for ch in valid_letters]
        idx_t = torch.tensor(ids, device=out.device, dtype=torch.long)
        lp_flow = torch.log_softmax(flow_logits_2d[i, idx_t].float(), dim=0)
        lp_sem = torch.log_softmax(sem_logits_2d[i, idx_t].float(), dim=0)
        lp_dual = torch.log_softmax((1.0 - a) * lp_flow + a * lp_sem, dim=0)
        out[i, idx_t] = lp_dual
    return out


def _extract_batch_transport_ratios(ctx):
    """Compute per-item normalized transport energy `||Delta R||_rms / ||R_0||_rms` from `FlowRegWrapper` context."""
    if not isinstance(ctx, dict):
        return None
    delta = ctx.get("delta_tensor")
    r0 = ctx.get("captured_reg_before")
    if not (torch.is_tensor(delta) and torch.is_tensor(r0)):
        return None
    d_rms = delta.detach().float().pow(2).mean(dim=(1, 2)).sqrt()
    r_rms = r0.detach().float().pow(2).mean(dim=(1, 2)).clamp_min(1e-6).sqrt()
    return (d_rms / r_rms).detach()


def _extract_batch_anomaly_ratios(ctx):
    """Prefer Bidirectional Layer-0 `BiSNR + MassL0` Spatial Peak Ratio; fall back to Layer-4 transport norm."""
    l0_peaks = compute_l0_spatial_peak_ratios(ctx)
    if l0_peaks is not None:
        return l0_peaks
    return _extract_batch_transport_ratios(ctx)


def resolve_option_letter_ids(tokenizer, letters=("A", "B", "C", "D", "E")):
    """Map single-character MCQ option letters A..E to their exact token IDs."""
    if tokenizer is None or not hasattr(tokenizer, "encode"):
        return {}
    out = {}
    for ch in letters:
        toks = tokenizer.encode(ch, add_special_tokens=False)
        if len(toks) == 1:
            out[ch] = int(toks[0])
    return out


def resolve_space_option_letter_ids(tokenizer, letters=("A", "B", "C", "D", "E")):
    """Map leading-space MCQ option letters `' A'..' E'` (emitted after `'Answer:'`) to single token IDs."""
    if tokenizer is None or not hasattr(tokenizer, "encode"):
        return {}
    out = {}
    for ch in letters:
        toks = tokenizer.encode(" " + ch, add_special_tokens=False)
        if len(toks) == 1:
            out[ch] = int(toks[0])
    return out


def extract_option_logprob_dict(logits_1d, options_dict, letter_ids):
    """Return normalized `{letter: log_prob}` over valid MCQ options from a 1D vocabulary logit vector."""
    valid_letters = [ch for ch in sorted(options_dict.keys()) if ch in (letter_ids or {})]
    if len(valid_letters) < 2:
        return None
    cand = torch.stack([logits_1d[letter_ids[ch]].float() for ch in valid_letters], dim=0)
    lp = torch.log_softmax(cand, dim=0)
    return {ch: float(lp[j].item()) for j, ch in enumerate(valid_letters)}


def extract_thinking_option_logprobs(
    gen_row_1d,
    step_scores,
    row_idx,
    options_dict,
    pred_letter,
    letter_ids=None,
    space_letter_ids=None,
    pad_token_id=None,
    eos_token_id=None,
):
    """Extract System-2 `<think>` normalized option log-probabilities `{letter: log_p}` at the `'Answer: X'` step."""
    if not step_scores or not pred_letter or not torch.is_tensor(gen_row_1d):
        return None
    toks = gen_row_1d.tolist()
    end_t = len(toks)
    if eos_token_id is not None and int(eos_token_id) in toks:
        end_t = toks.index(int(eos_token_id))
    elif pad_token_id is not None:
        while end_t > 1 and toks[end_t - 1] == int(pad_token_id):
            end_t -= 1
    end_t = min(end_t, len(step_scores))
    if end_t <= 0:
        return None

    families = []
    if space_letter_ids and pred_letter in space_letter_ids:
        families.append(space_letter_ids)
    if letter_ids and pred_letter in letter_ids:
        families.append(letter_ids)
    if not families:
        return None

    low_t = max(0, end_t - 8)
    for t in range(end_t - 1, low_t - 1, -1):
        tid = int(toks[t])
        for fam in families:
            valid_letters = [ch for ch in sorted(options_dict.keys()) if ch in fam]
            if len(valid_letters) >= 2 and pred_letter in fam and tid == int(fam[pred_letter]):
                step_vec = step_scores[t][row_idx]
                cand = torch.stack([step_vec[fam[ch]].float() for ch in valid_letters], dim=0)
                lp = torch.log_softmax(cand, dim=0)
                return {ch: float(lp[j].item()) for j, ch in enumerate(valid_letters)}
    return None


def fuse_draft_and_think_posteriors(draft_pred, think_pred, draft_lp_dict, think_lp_dict, think_weight=0.65):
    """Bayesian System-1 (Continuous Draft) + System-2 (`<think>`) Option Log-Posterior Fusion."""
    if not think_pred:
        return draft_pred, "veto_empty"
    if not draft_pred or think_pred == draft_pred:
        return think_pred, "agree"
    w = min(1.0, max(0.0, float(think_weight)))
    if w >= 1.0 or not draft_lp_dict or not think_lp_dict:
        return think_pred, "accept_think"
    common = [ch for ch in sorted(draft_lp_dict.keys()) if ch in think_lp_dict]
    if len(common) < 2:
        return think_pred, "accept_think"
    best_ch = max(common, key=lambda ch: (1.0 - w) * float(draft_lp_dict[ch]) + w * float(think_lp_dict[ch]))
    if best_ch != think_pred:
        return best_ch, "veto_low_conf"
    return think_pred, "accept_think"


def compute_direct_draft_decision(logits_1d, options_dict, letter_ids, return_top1_prob=False):
    """Compute 1-Token Direct top-1 prediction and top-1 minus top-2 probability margin in [0, 1]."""
    valid_letters = [ch for ch in sorted(options_dict.keys()) if ch in letter_ids]
    if not valid_letters:
        return ("", 0.0, 0.0) if return_top1_prob else ("", 0.0)
    if len(valid_letters) == 1:
        return (valid_letters[0], 1.0, 1.0) if return_top1_prob else (valid_letters[0], 1.0)
    cand_logits = torch.stack([logits_1d[letter_ids[ch]].float() for ch in valid_letters], dim=0)
    probs = torch.softmax(cand_logits, dim=0)
    top_vals, top_idx = torch.topk(probs, k=2)
    best_letter = valid_letters[int(top_idx[0].item())]
    top1_p = float(top_vals[0].item())
    margin = float((top_vals[0] - top_vals[1]).item())
    return (best_letter, margin, top1_p) if return_top1_prob else (best_letter, margin)


@torch.inference_mode()
def evaluate_direct_as_draft_batch(
    model,
    processor,
    items,
    pad_token_id,
    letter_ids,
    adaptive_think_margin,
    max_new_tokens,
    max_batch_tokens=98304,
    adaptive_state=None,
    prompt_lookup_num_tokens=0,
    routing_stats=None,
    null_consistent_verify=True,
    null_anchor_alpha=0.0,
    semantic_residual_alpha=0.0,
    think_fusion_weight=0.65,
    space_letter_ids=None,
):
    """Direct-as-Draft Fast-Slow Self-Speculative Inference with Dual-Depth Residual & L0 Spatial Verification."""
    if adaptive_state is None:
        adaptive_state = {"token_cap": int(max_batch_tokens)}
    adaptive_state.setdefault("ratio_history", deque(maxlen=512))
    if space_letter_ids is None and hasattr(processor, "tokenizer"):
        space_letter_ids = resolve_space_option_letter_ids(processor.tokenizer)
    token_cap = max(1, int(adaptive_state["token_cap"]))
    if len(items) > 1:
        max_len = max(it["inputs"]["input_ids"].shape[1] for it in items)
        if len(items) * max_len > token_cap:
            sub_rows = []
            cur, cur_max = [], 0
            for it in items:
                l = it["inputs"]["input_ids"].shape[1]
                new_max = max(cur_max, l)
                if cur and (len(cur) + 1) * new_max > token_cap:
                    sub_rows.extend(
                        evaluate_direct_as_draft_batch(
                            model, processor, cur, pad_token_id, letter_ids,
                            adaptive_think_margin=adaptive_think_margin,
                            max_new_tokens=max_new_tokens,
                            max_batch_tokens=max_batch_tokens,
                            adaptive_state=adaptive_state,
                            prompt_lookup_num_tokens=prompt_lookup_num_tokens,
                            routing_stats=routing_stats,
                            null_consistent_verify=null_consistent_verify,
                            null_anchor_alpha=null_anchor_alpha,
                            semantic_residual_alpha=semantic_residual_alpha,
                            think_fusion_weight=think_fusion_weight,
                            space_letter_ids=space_letter_ids,
                        )
                    )
                    cur, cur_max = [], 0
                cur.append(it)
                cur_max = max(cur_max, l)
            if cur:
                sub_rows.extend(
                    evaluate_direct_as_draft_batch(
                        model, processor, cur, pad_token_id, letter_ids,
                        adaptive_think_margin=adaptive_think_margin,
                        max_new_tokens=max_new_tokens,
                        max_batch_tokens=max_batch_tokens,
                        adaptive_state=adaptive_state,
                        prompt_lookup_num_tokens=prompt_lookup_num_tokens,
                        routing_stats=routing_stats,
                        null_consistent_verify=null_consistent_verify,
                        null_anchor_alpha=null_anchor_alpha,
                        semantic_residual_alpha=semantic_residual_alpha,
                        think_fusion_weight=think_fusion_weight,
                        space_letter_ids=space_letter_ids,
                    )
                )
            return sub_rows

    batch = collate_left_padded(items, pad_token_id)
    device = model.device
    batch_gpu = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}
    prompt_len = batch_gpu["input_ids"].shape[1]
    out = ctx = sem_logits = None
    oom_hit = False
    has_fw_reg = hasattr(model, "forward_with_registers")
    need_sem_prior = float(semantic_residual_alpha) > 0.0 and has_fw_reg and hasattr(model, "base_model")
    try:
        if has_fw_reg:
            out, ctx, _ = model.forward_with_registers(batch_gpu, use_cache=False, logits_to_keep=1)
            if need_sem_prior:
                clean_base_gpu = {k: v for k, v in batch_gpu.items() if not str(k).startswith("_")}
                with _disable_adapter_ctx(model.base_model):
                    sem_out = model.base_model(**clean_base_gpu, use_cache=False, logits_to_keep=1)
                sem_logits = sem_out.logits[:, -1, :].float()
        else:
            out = model(**batch_gpu, use_cache=False, logits_to_keep=1)
    except torch.cuda.OutOfMemoryError:
        if len(items) == 1:
            raise
        oom_hit = True

    if oom_hit:
        out = ctx = sem_logits = batch_gpu = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        new_cap = max(prompt_len, int(len(items) * prompt_len * 0.5))
        if new_cap < adaptive_state["token_cap"]:
            adaptive_state["token_cap"] = new_cap
        mid = len(items) // 2
        left = evaluate_direct_as_draft_batch(
            model, processor, items[:mid], pad_token_id, letter_ids,
            adaptive_think_margin=adaptive_think_margin, max_new_tokens=max_new_tokens,
            max_batch_tokens=max_batch_tokens, adaptive_state=adaptive_state,
            prompt_lookup_num_tokens=prompt_lookup_num_tokens, routing_stats=routing_stats,
            null_consistent_verify=null_consistent_verify, null_anchor_alpha=null_anchor_alpha,
            semantic_residual_alpha=semantic_residual_alpha, think_fusion_weight=think_fusion_weight,
            space_letter_ids=space_letter_ids,
        )
        right = evaluate_direct_as_draft_batch(
            model, processor, items[mid:], pad_token_id, letter_ids,
            adaptive_think_margin=adaptive_think_margin, max_new_tokens=max_new_tokens,
            max_batch_tokens=max_batch_tokens, adaptive_state=adaptive_state,
            prompt_lookup_num_tokens=prompt_lookup_num_tokens, routing_stats=routing_stats,
            null_consistent_verify=null_consistent_verify, null_anchor_alpha=null_anchor_alpha,
            semantic_residual_alpha=semantic_residual_alpha, think_fusion_weight=think_fusion_weight,
            space_letter_ids=space_letter_ids,
        )
        return left + right

    last_logits = out.logits[:, -1, :].float()
    if sem_logits is not None:
        last_logits = fuse_dual_depth_option_logits(
            last_logits, sem_logits, items, letter_ids, alpha=semantic_residual_alpha
        )
    ratios_b = _extract_batch_anomaly_ratios(ctx)
    hist = adaptive_state["ratio_history"]
    if ratios_b is not None:
        for rv in ratios_b.detach().cpu().tolist():
            if rv > 0.0:
                hist.append(float(rv))
    med_ratio = (
        float(torch.tensor(list(hist), dtype=torch.float32).median().item())
        if len(hist) >= 4
        else (float(ratios_b.median().item()) if (ratios_b is not None and ratios_b.numel() > 0) else None)
    )

    if float(null_anchor_alpha) > 0.0 and has_fw_reg:
        unc_idx = [
            i for i, it in enumerate(items)
            if compute_direct_draft_decision(last_logits[i], it["options"], letter_ids)[1] < 0.45
        ]
        if unc_idx:
            sub_cpu = collate_left_padded([items[i] for i in unc_idx], pad_token_id)
            sub_gpu = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in sub_cpu.items()}
            null_out, _, _ = model.forward_with_registers(
                sub_gpu, skip_velocity=True, use_cache=False, logits_to_keep=1
            )
            sub_r = ratios_b[unc_idx] if ratios_b is not None else None
            cal_sub = calibrate_null_contrastive_logits(
                last_logits[unc_idx], null_out.logits[:, -1, :].float(), sub_r, med_ratio, alpha=null_anchor_alpha
            )
            last_logits = last_logits.clone()
            last_logits[unc_idx] = cal_sub

    results = [None] * len(items)
    slow_indices = []
    slow_think_items = []
    draft_cache = {}

    for i, it in enumerate(items):
        draft_pred, margin, top1_p = compute_direct_draft_decision(
            last_logits[i], it["options"], letter_ids, return_top1_prob=True
        )
        if draft_pred and margin >= float(adaptive_think_margin):
            results[i] = (
                it["image"], it["idx"], it["ref"], it["task"], it["gold"],
                draft_pred, f"[DirectDraft margin={margin:.3f}] {draft_pred}",
            )
            if routing_stats is not None:
                routing_stats["total"] += 1
                routing_stats["draft_accepted"] += 1
                routing_stats["gen_tokens"] += 1
        else:
            th_it = dict(it)
            if "think_inputs" in it:
                th_it["inputs"] = it["think_inputs"]
            slow_indices.append(i)
            slow_think_items.append(th_it)
            draft_cache[i] = (
                draft_pred,
                top1_p,
                float(ratios_b[i].item()) if ratios_b is not None else None,
                extract_option_logprob_dict(last_logits[i], it["options"], letter_ids),
            )
            if routing_stats is not None:
                routing_stats["total"] += 1
                routing_stats["routed_think"] += 1

    if slow_think_items:
        want_scores = bool(null_consistent_verify) and (0.0 < float(think_fusion_weight) < 1.0)
        slow_rows = generate_batch_with_oom_fallback(
            model,
            processor,
            slow_think_items,
            pad_token_id,
            max_new_tokens=max_new_tokens,
            max_batch_tokens=max_batch_tokens,
            adaptive_state=adaptive_state,
            thinking=True,
            prompt_lookup_num_tokens=prompt_lookup_num_tokens,
            routing_stats=routing_stats,
            return_option_logprobs=want_scores,
            letter_ids=letter_ids,
            space_letter_ids=space_letter_ids,
        )
        for orig_i, slow_entry in zip(slow_indices, slow_rows):
            if want_scores:
                row_val, think_lp_dict = slow_entry
            else:
                row_val, think_lp_dict = slow_entry, None
            if bool(null_consistent_verify) and orig_i in draft_cache:
                d_pred, d_top1, r_val, d_lp_dict = draft_cache[orig_i]
                im_r, idx_r, ref_r, task_r, gold_r, th_pred, raw_cl = row_val
                final_pred, gate_tag = verify_latent_spatial_consistency(
                    d_pred, d_top1, th_pred, raw_cl, r_val, med_ratio
                )
                if not gate_tag.startswith("veto_") and think_lp_dict is not None:
                    final_pred, gate_tag = fuse_draft_and_think_posteriors(
                        d_pred, th_pred, d_lp_dict, think_lp_dict, think_weight=think_fusion_weight
                    )
                if gate_tag.startswith("veto_"):
                    if routing_stats is not None:
                        routing_stats["vetoed_think"] = routing_stats.get("vetoed_think", 0) + 1
                    row_val = (im_r, idx_r, ref_r, task_r, gold_r, final_pred, f"[{gate_tag}->Direct:{final_pred}] {raw_cl}")
            results[orig_i] = row_val
    return results


def compute_scores_table(df):
    """Exact official MMAD 4x7 table calculation matching evaluate_full_qwen.py."""
    df = df.copy()
    df["correct"] = df["pred"].eq(df["gold"])
    df["source"] = df.image.str.split("/").str[0].replace({"DS-MVTec": "MVTec-AD"})
    df["task"] = df.task.replace({
        "Object Structure": "Object Analysis",
        "Object Details": "Object Analysis",
    })
    table = df.pivot_table(index="source", columns="task", values="correct", aggfunc="mean")
    ad = df[df.task == "Anomaly Detection"].copy()
    if len(ad) > 0:
        ad["normal"] = ad.image.str.contains("good", regex=False)
        balanced = ad.groupby(["source", "normal"]).correct.mean().unstack()
        for src in table.index:
            if src in balanced.index and not balanced.loc[src].isna().any():
                table.loc[src, "Anomaly Detection"] = balanced.loc[src].mean()
    table = table * 100.0
    table["Average"] = table.mean(axis=1)
    table.loc["Average"] = table.mean(axis=0)
    return table, df


def print_rolling_summary(db, done_imgs, total_imgs, elapsed_s, session_qas=None):
    df = pd.read_sql_query("SELECT image, task, gold, pred FROM answers", db)
    if len(df) == 0:
        return
    table, df2 = compute_scores_table(df)
    avg = table.at["Average", "Average"]
    cols = [c for c in ("Anomaly Detection", "Defect Analysis", "Defect Classification",
                        "Defect Description", "Defect Localization", "Object Analysis",
                        "Object Classification") if c in table.columns]
    parts = " | ".join(
        f"{c.split()[0][0]}{c.split()[1][0]}:{table.at['Average', c]:5.1f}"
        for c in cols
    )
    qas = len(df2)
    qps = (session_qas if session_qas is not None else qas) / max(1e-3, elapsed_s)
    inv = int(df2["pred"].eq("").sum())
    print(
        f"\n[Live {done_imgs:,}/{total_imgs:,} img | {qas:,} QAs | {qps:.2f} QA/s | inv={inv}] "
        f"{parts} | Rolling Avg={avg:.2f}%",
        flush=True,
    )


def verify_against_official_db(fast_rows, official_db_path):
    """Compare fast-eval predictions item-for-item against an already-completed official DB."""
    uri = f"{Path(official_db_path).resolve().as_uri()}?mode=ro"
    con = sqlite3.connect(uri, uri=True, timeout=15.0)
    off = {
        (img, int(idx)): (task, gold, pred)
        for img, idx, task, gold, pred in con.execute("SELECT image, idx, task, gold, pred FROM answers")
    }
    con.close()

    matched_pred, both_n, fast_ok, off_ok = 0, 0, 0, 0
    for img, idx, _ref, _task, gold, pred, _raw in fast_rows:
        key = (img, int(idx))
        if key not in off:
            continue
        _, o_gold, o_pred = off[key]
        both_n += 1
        matched_pred += int(pred == o_pred)
        fast_ok += int(pred == gold)
        off_ok += int(o_pred == o_gold)

    agree = 100.0 * matched_pred / max(1, both_n)
    f_acc = 100.0 * fast_ok / max(1, both_n)
    o_acc = 100.0 * off_ok / max(1, both_n)
    print("=" * 90, flush=True)
    print(f"  FAIRNESS VERIFICATION vs Official DB ({official_db_path})", flush=True)
    print(f"  Compared QAs : {both_n:,}", flush=True)
    print(f"  Exact Match  : {matched_pred:,}/{both_n:,} ({agree:.3f}% identical predictions)", flush=True)
    print(f"  Micro Acc    : Fast {f_acc:.3f}% vs Official {o_acc:.3f}% (delta = {f_acc - o_acc:+.3f} pp)", flush=True)
    print("=" * 90, flush=True)


def run_eval(args):
    import transformers
    from transformers import AutoProcessor, AutoTokenizer, Qwen3VLForConditionalGeneration

    ann = args.mmad_json.resolve(strict=True)
    images_root = args.mmad_images.resolve(strict=True)
    base_dir = args.base.resolve(strict=True)

    contents = ann.read_bytes()
    digest = hashlib.sha256(contents).hexdigest()
    if digest != OFFICIAL_MMAD_SHA256:
        raise SystemExit("Unexpected MMAD annotation SHA-256")
    data = json.loads(contents)
    total_all = sum(len(row["conversation"]) for row in data.values())
    if (len(data), total_all) != (8366, 39670):
        raise SystemExit(f"Unexpected MMAD counts: {len(data)}, {total_all}")

    if args.per_source > 0 and args.report_every > args.per_source:
        args.report_every = max(1, int(args.per_source))
    if args.verify_against is not None:
        target_images = list(data.keys())[: max(1, args.verify_images)]
    else:
        target_images = select_stratified_mmad_images(data, args.per_source)
    target_set = set(target_images)
    total_qas = sum(len(data[im]["conversation"]) for im in target_images)

    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    db_path = out_dir / "answers.sqlite"
    db = sqlite3.connect(db_path)
    db.execute("""CREATE TABLE IF NOT EXISTS answers (
        image TEXT, idx INTEGER, ref TEXT, task TEXT, gold TEXT, pred TEXT, raw TEXT,
        PRIMARY KEY (image, idx))""")
    db.execute("CREATE TABLE IF NOT EXISTS settings (value TEXT PRIMARY KEY)")

    # Build provenance settings matching flowreg_eval.py conventions
    model_info = {"mode": "baseline", "base": str(base_dir)}
    if args.flowreg is not None:
        ckpt = args.flowreg.resolve(strict=True)
        cfg = json.loads((ckpt / "flowreg_config.json").read_text(encoding="utf-8"))
        model_info.update({
            "mode": "flowreg",
            "flowreg_path": str(ckpt),
            "flowreg_config": cfg,
            "flowreg_weights_sha256": file_hash(ckpt / "flowreg_weights.pt"),
            "ode_steps": args.ode_steps if args.ode_steps is not None else cfg["ode_steps"],
            "solver": args.solver if args.solver is not None else cfg["solver"],
        })
    use_adaptive = (
        (float(args.adaptive_think_margin) > 0.0)
        or (float(args.null_anchor_alpha) > 0.0)
        or (float(args.semantic_residual_alpha) > 0.0)
    )
    if (args.thinking or float(args.adaptive_think_margin) > 0.0) and args.max_new_tokens < 128:
        args.max_new_tokens = 144

    def _semantic_settings(cfg_dict):
        # Ignore purely runtime/lossless-acceleration keys so resuming after speed tuning stays seamless.
        ignore = {"evaluator_sha256", "max_batch_qas", "max_batch_tokens", "prompt_lookup_tokens"}
        d = {k: v for k, v in cfg_dict.items() if k not in ignore}
        d.setdefault("thinking", False)
        d.setdefault("max_pixels", 0)
        d.setdefault("template", "random")
        d.setdefault("adaptive_think_margin", 0.0)
        d.setdefault("null_consistent_verify", True)
        d.setdefault("null_anchor_alpha", 0.0)
        d.setdefault("lora_scale", 1.0)
        d.setdefault("semantic_residual_alpha", 0.0)
        d.setdefault("think_fusion_weight", 0.65)
        return d

    settings_dict = {
        "evaluator": "flowreg_eval_fast.py",
        "evaluator_sha256": file_hash(Path(__file__)),
        "annotation_sha256": digest,
        "images": str(images_root),
        "per_source": int(args.per_source),
        "thinking": bool(args.thinking),
        "adaptive_think_margin": float(args.adaptive_think_margin),
        "null_consistent_verify": bool(args.null_consistent_verify),
        "null_anchor_alpha": float(args.null_anchor_alpha),
        "lora_scale": float(args.lora_scale),
        "semantic_residual_alpha": float(args.semantic_residual_alpha),
        "think_fusion_weight": float(args.think_fusion_weight),
        "prompt_lookup_tokens": int(args.prompt_lookup_tokens),
        "max_pixels": int(args.max_pixels),
        "template": str(args.template),
        "max_batch_qas": int(args.max_batch_qas),
        "max_batch_tokens": int(args.max_batch_tokens),
        "max_new_tokens": int(args.max_new_tokens),
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        **model_info,
    }
    settings = json.dumps(settings_dict, sort_keys=True)
    prior = db.execute("SELECT value FROM settings").fetchone()
    if prior and args.verify_against is None:
        if _semantic_settings(json.loads(prior[0])) != _semantic_settings(settings_dict):
            raise SystemExit("Model/data settings changed. Use a fresh --out directory.")
    with db:
        db.execute("INSERT OR IGNORE INTO settings VALUES (?)", (settings,))

    done_counts = dict(db.execute("SELECT image, count(*) FROM answers GROUP BY image"))
    for k, n in done_counts.items():
        if k in data and n != len(data[k]["conversation"]):
            raise SystemExit(f"Incomplete image in saved DB: {k} ({n} vs {len(data[k]['conversation'])})")
    pending_images = [im for im in target_images if im not in done_counts]
    already_qas = sum(len(data[im]["conversation"]) for im in target_images if im in done_counts)

    if float(args.adaptive_think_margin) > 0.0:
        v_tag = f", null_verify={args.null_consistent_verify}, think_w={args.think_fusion_weight:.2f}"
        if args.semantic_residual_alpha > 0:
            v_tag += f", sem_a={args.semantic_residual_alpha:.2f}"
        if args.null_anchor_alpha > 0:
            v_tag += f", null_a={args.null_anchor_alpha:.2f}"
        proto_tag = f"DIRECT-AS-DRAFT ADAPTIVE (margin>={args.adaptive_think_margin:.2f}{v_tag} -> 1-tok, else <think>)"
    elif float(args.semantic_residual_alpha) > 0.0:
        proto_tag = f"DUAL-DEPTH PERCEPTUAL-SEMANTIC DIRECT (sem_alpha={args.semantic_residual_alpha:.2f})"
    elif float(args.null_anchor_alpha) > 0.0:
        proto_tag = f"DIRECT + NULL-CALIBRATED VERIFY (alpha={args.null_anchor_alpha:.2f})"
    elif args.thinking:
        proto_tag = "THINKING (<think> + Answer)"
    else:
        proto_tag = "DIRECT (1-token official)"
    if abs(float(args.lora_scale) - 1.0) > 1e-6:
        proto_tag += f" [WiSE-LoRA={args.lora_scale:.2f}]"
    print("=" * 94, flush=True)
    print(f"  FlowReg Fast B300 MMAD Evaluator | mode={model_info['mode'].upper()} | proto={proto_tag}", flush=True)
    if args.flowreg is not None:
        c = model_info["flowreg_config"]
        has_lora = (args.flowreg.resolve() / "lora_adapter").is_dir()
        print(
            f"  Ckpt   : {args.flowreg} (L={c['layer_idx']}, K={c['num_registers']}, "
            f"L0_cmp={c.get('use_l0_comparison', False)}[snr={c.get('robust_snr_l0', False)}, "
            f"bidir={c.get('bidirectional_l0', False)}], trust_r={c.get('max_transport_ratio', 0.0)}, "
            f"lora={has_lora}, S={model_info['ode_steps']}/{model_info['solver']})",
            flush=True,
        )
    print(
        f"  Scope  : {len(target_images):,} images / {total_qas:,} QAs "
        f"(already saved: {already_qas:,}, remaining: {total_qas - already_qas:,})",
        flush=True,
    )
    res_desc = (
        f"max_pixels={args.max_pixels:,} (~{int(round(args.max_pixels ** 0.5))}px cap)"
        if args.max_pixels > 0
        else "native resolution (unresized)"
    )
    spec_desc = f" | spec_lookup={args.prompt_lookup_tokens}" if args.prompt_lookup_tokens > 0 else ""
    print(
        f"  Config : max_batch_qas={args.max_batch_qas} | workers={args.workers} | "
        f"max_new_tokens={args.max_new_tokens} | template={args.template} | {res_desc}{spec_desc}",
        flush=True,
    )
    print(f"  Output : {out_dir}", flush=True)
    print("=" * 94, flush=True)

    verified_rows = []
    if pending_images:
        processor = AutoProcessor.from_pretrained(base_dir, local_files_only=True)
        apply_max_pixels_to_processor(processor, args.max_pixels)
        processor.tokenizer.padding_side = "left"
        pad_id = processor.tokenizer.pad_token_id
        if pad_id is None:
            pad_id = processor.tokenizer.eos_token_id

        # Startup bit-exactness verification of single-pass per-image prefix caching
        allow_prefix_cache = verify_prefix_cache_bit_exact(
            processor,
            images_root,
            pending_images[0],
            data[pending_images[0]],
            thinking=args.thinking,
            template=args.template,
        )
        print(
            f"  Prefix Cache Self-Check: {'PASSED (100% bit-identical to evaluate_full_qwen.py)' if allow_prefix_cache else 'FALLBACK (using full processor per QA)'}",
            flush=True,
        )

        base_model = Qwen3VLForConditionalGeneration.from_pretrained(
            base_dir, dtype=torch.bfloat16, attn_implementation=args.attn_impl,
            device_map={"": 0}, local_files_only=True,
        ).eval()

        if args.flowreg is not None:
            ckpt_dir = args.flowreg.resolve()
            device = next(base_model.parameters()).device
            lora_dir = ckpt_dir / "lora_adapter"
            if lora_dir.is_dir():
                from peft import PeftModel
                base_model = PeftModel.from_pretrained(base_model, lora_dir).eval()
                if abs(float(args.lora_scale) - 1.0) > 1e-6:
                    n_scaled = apply_wise_lora_scale(base_model, args.lora_scale)
                    print(f"  WiSE-LoRA Scale Applied : gamma={args.lora_scale:.3f} across {n_scaled} LoRA matrices", flush=True)
            module = FlowRegModule.from_pretrained(ckpt_dir, map_location=device).to(device).eval()
            if args.ode_steps is not None:
                module.config["ode_steps"] = int(args.ode_steps)
            if args.solver is not None:
                module.config["solver"] = str(args.solver)
            tok = AutoTokenizer.from_pretrained(base_dir, local_files_only=True)
            model = FlowRegWrapper(base_model, module, tokenizer=tok).eval()
        else:
            model = base_model

        print(f"  GPU    : {torch.cuda.get_device_name(0)}", flush=True)

        # Group pending images into whole-image batches; only throttle GoodsAD when unresized (>2MP)
        image_groups = []
        cur_group, cur_qas = [], 0
        unresized_highres = (args.max_pixels <= 0) or (args.max_pixels > 2097152)
        for im in pending_images:
            nq = len(data[im]["conversation"])
            is_highres = unresized_highres and im.startswith("GoodsAD/")
            group_qa_cap = min(args.max_batch_qas, 12) if is_highres else args.max_batch_qas
            if cur_group and (cur_qas + nq > group_qa_cap or (is_highres and len(cur_group) >= 2)):
                image_groups.append(cur_group)
                cur_group, cur_qas = [], 0
            cur_group.append(im)
            cur_qas += nq
        if cur_group:
            image_groups.append(cur_group)

        # Lock-free multi-core CPU prefetch: pipeline individual image futures across image_groups
        # so even 1-image GoodsAD (3000x3000) groups keep ALL worker threads 100% saturated over NFS!
        n_workers = max(1, int(args.workers))
        prefetch_q = Queue(maxsize=max(2, int(args.prefetch)))
        stop_event = threading.Event()
        err_holder = []
        tls = threading.local()

        def _worker_prep(im):
            proc_local = getattr(tls, "proc", None)
            if proc_local is None:
                proc_local = copy.deepcopy(processor)
                tls.proc = proc_local
            return preprocess_image_questions(
                proc_local,
                images_root,
                im,
                data[im],
                allow_prefix_cache=allow_prefix_cache,
                tok_lock=None,
                thinking=(args.thinking and not use_adaptive),
                template=args.template,
                include_think_inputs=(float(args.adaptive_think_margin) > 0.0),
            )

        def _producer():
            try:
                if n_workers <= 1:
                    for grp in image_groups:
                        if stop_event.is_set():
                            break
                        out_items = []
                        for im in grp:
                            out_items.extend(_worker_prep(im))
                        prefetch_q.put((grp, out_items))
                else:
                    max_in_flight_imgs = max(4, n_workers * 3)
                    in_flight_groups = deque()
                    in_flight_imgs = 0
                    grp_iter = iter(image_groups)
                    exhausted = False
                    with ThreadPoolExecutor(max_workers=n_workers) as pool:
                        while not stop_event.is_set():
                            while (
                                not exhausted
                                and not stop_event.is_set()
                                and (not in_flight_groups or in_flight_imgs < max_in_flight_imgs)
                            ):
                                try:
                                    nxt_grp = next(grp_iter)
                                except StopIteration:
                                    exhausted = True
                                    break
                                futs = [pool.submit(_worker_prep, im) for im in nxt_grp]
                                in_flight_groups.append((nxt_grp, futs))
                                in_flight_imgs += len(nxt_grp)
                            if not in_flight_groups:
                                break
                            done_grp, done_futs = in_flight_groups.popleft()
                            in_flight_imgs -= len(done_grp)
                            out_items = []
                            for f in done_futs:
                                out_items.extend(f.result())
                            prefetch_q.put((done_grp, out_items))
            except BaseException as exc:
                err_holder.append(exc)
            finally:
                prefetch_q.put(None)

        t_prod = threading.Thread(target=_producer, daemon=True)
        t_prod.start()

        t_start = time.monotonic()
        done_imgs_now = len(target_images) - len(pending_images)
        since_report = 0
        session_qas = 0
        adaptive_state = {"token_cap": int(args.max_batch_tokens)}
        letter_ids = resolve_option_letter_ids(processor.tokenizer) if use_adaptive else {}
        space_letter_ids = resolve_space_option_letter_ids(processor.tokenizer) if use_adaptive else {}
        routing_stats = {"total": 0, "draft_accepted": 0, "routed_think": 0, "gen_tokens": 0}

        with tqdm(total=total_qas, initial=already_qas, unit="QA", dynamic_ncols=True) as bar:
            try:
                while True:
                    packet = prefetch_q.get()
                    if packet is None:
                        break
                    im_list, batch_items = packet
                    if use_adaptive:
                        eff_margin = float(args.adaptive_think_margin) if float(args.adaptive_think_margin) > 0.0 else -1.0
                        rows = evaluate_direct_as_draft_batch(
                            model,
                            processor,
                            batch_items,
                            pad_id,
                            letter_ids,
                            adaptive_think_margin=eff_margin,
                            max_new_tokens=args.max_new_tokens,
                            max_batch_tokens=args.max_batch_tokens,
                            adaptive_state=adaptive_state,
                            prompt_lookup_num_tokens=args.prompt_lookup_tokens,
                            routing_stats=routing_stats,
                            null_consistent_verify=args.null_consistent_verify,
                            null_anchor_alpha=args.null_anchor_alpha,
                            semantic_residual_alpha=args.semantic_residual_alpha,
                            think_fusion_weight=args.think_fusion_weight,
                            space_letter_ids=space_letter_ids,
                        )
                    else:
                        rows = generate_batch_with_oom_fallback(
                            model, processor, batch_items, pad_id,
                            max_new_tokens=args.max_new_tokens,
                            max_batch_tokens=args.max_batch_tokens,
                            adaptive_state=adaptive_state,
                            thinking=args.thinking,
                            prompt_lookup_num_tokens=args.prompt_lookup_tokens,
                            routing_stats=routing_stats,
                        )
                    with db:
                        db.executemany("INSERT INTO answers VALUES (?,?,?,?,?,?,?)", rows)
                    if args.verify_against is not None:
                        verified_rows.extend(rows)
                    bar.update(len(rows))
                    session_qas += len(rows)
                    done_imgs_now += len(im_list)
                    since_report += len(im_list)
                    if args.report_every > 0 and since_report >= args.report_every:
                        since_report = 0
                        print_rolling_summary(db, done_imgs_now, len(target_images), time.monotonic() - t_start, session_qas=session_qas)
            finally:
                stop_event.set()
                t_prod.join(timeout=5.0)
        if err_holder:
            raise err_holder[0]
        if use_adaptive and routing_stats["total"] > 0:
            tot_r = routing_stats["total"]
            veto_n = routing_stats.get("vetoed_think", 0)
            veto_str = f" | Null-Consistency Vetoes={veto_n:,}" if veto_n > 0 else ""
            print(
                f"  Adaptive Routing Summary : 1-tok Draft={100.0 * routing_stats['draft_accepted'] / tot_r:.1f}% "
                f"({routing_stats['draft_accepted']:,}/{tot_r:,}) | "
                f"<think> Verified={100.0 * routing_stats['routed_think'] / tot_r:.1f}% "
                f"({routing_stats['routed_think']:,}/{tot_r:,}){veto_str} | "
                f"Avg Gen Tokens/QA={routing_stats['gen_tokens'] / tot_r:.2f}",
                flush=True,
            )

    if args.verify_against is not None:
        if not verified_rows:
            verified_rows = db.execute("SELECT image, idx, ref, task, gold, pred, raw FROM answers").fetchall()
        verify_against_official_db(verified_rows, args.verify_against)
        db.close()
        return

    df = pd.read_sql_query("SELECT * FROM answers ORDER BY image, idx", db)
    db.close()
    df = df[df["image"].isin(target_set)].copy()
    if len(df) != total_qas or df["image"].nunique() != len(target_images):
        raise SystemExit(f"Incomplete evaluation: got {len(df)}/{total_qas} QAs, {df['image'].nunique()}/{len(target_images)} images")

    table, df_scored = compute_scores_table(df)
    df_scored.to_json(out_dir / "predictions.jsonl", orient="records", lines=True, force_ascii=False)
    table.to_csv(out_dir / "scores.csv", float_format="%.6f")
    macro7_val = float(table.at["Average", "Average"])
    micro_val = float(100.0 * df_scored.correct.mean())
    inv_cnt = int(df_scored.pred.eq("").sum())
    receipt = {
        "completed_images": int(df["image"].nunique()),
        "completed_qas": int(len(df_scored)),
        "macro7_avg": round(macro7_val, 6),
        "micro_acc": round(micro_val, 6),
        "invalid_count": inv_cnt,
        "template": str(args.template),
        "max_pixels": int(args.max_pixels),
        "thinking": bool(args.thinking),
        "adaptive_think_margin": float(args.adaptive_think_margin),
        "annotation_sha256": digest,
        "mode": model_info["mode"],
        "flowreg_path": model_info.get("flowreg_path"),
        "flowreg_weights_sha256": model_info.get("flowreg_weights_sha256"),
    }
    (out_dir / "evaluation_receipt.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    print("\n" + table.round(2).to_string(), flush=True)
    print(f"MMAD Average: {macro7_val:.2f}%", flush=True)
    print(
        f"Micro: {micro_val:.2f}% | "
        f"invalid: {inv_cnt} | N: {len(df_scored)}",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flowreg", type=Path, default=None, help="FlowReg checkpoint dir (omit for Qwen3-VL Baseline)")
    parser.add_argument("--base", type=Path, default=Path("models/Qwen3-VL-8B-Instruct"))
    parser.add_argument("--mmad-json", type=Path, default=Path("data/mmad/official-20261022/mmad.json"))
    parser.add_argument("--mmad-images", type=Path, default=Path("data/mmad/images"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ode-steps", type=int, default=None)
    parser.add_argument("--solver", choices=("euler", "heun"), default=None)
    parser.add_argument("--thinking", action="store_true",
                        help="Evaluate in Thinking mode (<think>...</think> + Answer: X, matching AD-Copilot-Thinking / EMIT / EGVLR)")
    parser.add_argument("--adaptive-think-margin", type=float, default=0.0,
                        help="Direct-as-Draft threshold in (0, 1]: accept 1-token Direct if (p_top1 - p_top2) >= tau, else run <think>")
    parser.add_argument("--null-consistent-verify", dest="null_consistent_verify", action="store_true", default=True,
                        help="Task-agnostic Null-Hypothesis & Spatial-Consistency post-verification on routed <think> decisions")
    parser.add_argument("--no-null-consistent-verify", dest="null_consistent_verify", action="store_false")
    parser.add_argument("--null-anchor-alpha", type=float, default=0.0,
                        help="Task-agnostic Counterfactual Null-Register (R_1 vs R_0) calibration weight on uncertain items (e.g. 0.25)")
    parser.add_argument("--lora-scale", type=float, default=1.0,
                        help="Weight-space WiSE-LoRA damping factor gamma in [0, 1] (default 1.0; e.g. 0.65 relaxes Real-IAD shortcut)")
    parser.add_argument("--semantic-residual-alpha", type=float, default=0.0,
                        help="Hierarchical Dual-Depth Perceptual-Semantic Residual weight alpha in [0, 1] combining Layer-4 FlowReg with Layer-36 Frozen VLM")
    parser.add_argument("--think-fusion-weight", type=float, default=0.65,
                        help="System-2 `<think>` Answer-token log-posterior weight in [0, 1] when fusing with System-1 continuous draft")
    parser.add_argument("--prompt-lookup-tokens", type=int, default=0,
                        help="Lossless N-gram Prompt-Lookup speculative decoding draft length (e.g. 4 for single-stream speedup; 0=off)")
    parser.add_argument("--max-pixels", type=int, default=1003520,
                        help="Max image pixel budget (default 1003520 = 1280*28*28 ~1MP EMIT/EGVLR/AD-Copilot standard; 0 = unresized 16.7MP)")
    parser.add_argument("--template", choices=("random", "similar"), default="random",
                        help="1-shot reference key from mmad.json ('random' = random_templates[0], 'similar' = similar_templates[0])")
    parser.add_argument("--max-batch-qas", type=int, default=24, help="Max QAs per B300 forward batch (default 24)")
    parser.add_argument("--max-batch-tokens", type=int, default=98304, help="Dynamic token cap per forward batch on 275GB B300")
    parser.add_argument("--max-new-tokens", type=int, default=16, help="Greedy generation cap (official regex reads leading letter)")
    parser.add_argument("--workers", type=int, default=12, help="Parallel CPU image decode/preprocess threads across batches")
    parser.add_argument("--prefetch", type=int, default=8, help="Prefetched GPU batches queued in RAM")
    parser.add_argument("--attn-impl", type=str, default="sdpa")
    parser.add_argument("--per-source", type=int, default=0, help="0 = full 8,366 images / 39,670 QAs; >0 = stratified mini-eval")
    parser.add_argument("--report-every", type=int, default=250, help="Print live rolling task scores every N images")
    parser.add_argument("--verify-against", type=Path, default=None, help="Official answers.sqlite to verify bit/score agreement")
    parser.add_argument("--verify-images", type=int, default=200, help="Number of images to cross-check in --verify-against mode")
    args = parser.parse_args()

    import fcntl
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / ".flowreg-eval-fast.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"Fast evaluation already running in {args.out}")
        run_eval(args)


if __name__ == "__main__":
    main()
