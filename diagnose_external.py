"""Use the existing patch-delta Step 100 for an external validation diagnosis.

From the B300 project root:
    .venv/bin/python -u -B scripts/ad-yk-2027/diagnose_external.py

Both decoders use the same held-out prompts and weights. The four stochastic
completions per prompt are new samples with C3 noise, not archived training
rollouts. Only aggregate results are saved, outside the checkpoint directory.
"""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import time

import torch


EXPERIMENT = Path("runs/flowreg-v3/patch-delta")
GRPO_SHA256 = "35fff01df770b8214e912a406fe803bea25c957e6817630bcc2bf9b1b83015d9"
TRAINER_FILES = ("flowreg_grpo.py", "flowreg_train.py", "flowreg_model.py",
                 "flowreg_action.py", "flowreg_contrast.py")
IMAGES, QUESTIONS, GROUP_SIZE = 120, 515, 4
STEP, BATCH_SIZE = 100, 2
STRICT_ANSWER = re.compile(
    r"\s*<think>(?P<body>.+?)</think>\s*Answer\s*:\s*(?P<answer>[A-E])\s*", re.S
)


@dataclass(frozen=True)
class Slot:
    index: int   # Zero-based offset within the unpadded completion.
    length: int  # Includes EOS when present.
    valid_ids: tuple
    letters: tuple
    selected: str


def option_map(tok):
    def one(s):
        ids = tok.encode(s, add_special_tokens=False)
        return int(ids[0]) if len(ids) == 1 else None
    return {c: (one(c), one(" " + c)) for c in "ABCDE"}


def unique_slot(ids, letters, decode, parsed_letter, clean_format, existing_index):
    """Only score a terminal token when every option preserves the exact prefix and suffix."""
    if not clean_format or len(ids) < 2 or existing_index is None:
        return None
    i = int(existing_index)
    if not 0 <= i < len(ids):
        return None
    ids = list(map(int, ids))
    content = decode(ids)
    match = STRICT_ANSWER.fullmatch(content)
    if not match or match["answer"] != parsed_letter or re.search(r"</?think>", match["body"], re.I):
        return None
    before, after = decode(ids[:i]), decode(ids[i + 1:])
    if after.strip() or not content.endswith(after):
        return None
    keys = tuple(sorted(letters))
    if not 2 <= len(keys) <= 5 or parsed_letter not in keys or any(k not in tuple("ABCDE") for k in keys):
        return None
    candidates = []
    for family in (0, 1):  # Bare letter or leading-space letter.
        if any(len(letters[k]) != 2 or letters[k][family] is None for k in keys):
            continue
        options = tuple(int(letters[k][family]) for k in keys)
        if options[keys.index(parsed_letter)] != ids[i] or min(options) < 0 or len(set(options)) != len(keys):
            continue
        if any(decode([j]) != " " * family + k for k, j in zip(keys, options)):
            continue
        if before + decode([ids[i]]) + after != content:
            continue
        left, right = match.span("answer")
        if all(decode(ids[:i] + [j] + ids[i + 1:]) == content[:left] + k + content[right:]
               for k, j in zip(keys, options)):
            candidates.append(options)
    if len(candidates) != 1:
        return None
    return Slot(i, len(ids), candidates[0], keys, parsed_letter)


def batch_inputs(g, inputs, device, pad):
    cpu = g.collate_left_padded([{"inputs": x} for x in inputs], pad)
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in cpu.items()}


@torch.no_grad()
def replay_scores(g, wrapper, grp, eligible, device, pad, gold, stats=None):
    """First-replay slope when raising the gold logit at each eligible decision.

    Replay the sampled registers and prefix. The old surrogate uses a full-vocab
    probability. The candidate uses an option-conditional probability, and its
    slope here is per unit change in reward. Neither is a parameter gradient.
    """
    if not eligible:
        return []
    inputs = [g.append_completion_to_prompt(grp["think_inp_cpu"], grp["completions_cpu"][j])
              for j, *_ in eligible]
    batch = batch_inputs(g, inputs, device, pad)
    actions = g.cat_actions([grp["r1_group"][j:j + 1] for j, *_ in eligible]).to(device)
    keep = max(slot.length for _, slot, *_ in eligible) + 1
    out, _, _ = wrapper.forward_with_registers(
        batch, override_registers=actions, use_cache=False, logits_to_keep=keep
    )
    values = []
    for i, (_, slot, w, adv, ok) in enumerate(eligible):
        gold_pos = slot.letters.index(gold)
        # The position preceding the letter predicts it, even with left padding.
        logits = out.logits[i, slot.index - slot.length - 1].float()
        p = logits.softmax(-1)[slot.valid_ids[gold_pos]].item()
        if not 0.0 <= p <= 1.0:
            raise ValueError("Nonfinite replay probability.")
        if stats is not None:
            valid_prob = logits[list(slot.valid_ids)].softmax(-1)[gold_pos].item()
            if not 0.0 <= valid_prob <= 1.0:
                raise ValueError("Nonfinite option probability.")
            label = "correct" if ok else "wrong"
            stats["valid_gold_sum_" + label] += valid_prob
            stats["local_slope_sum_" + label] += w * valid_prob * (1.0 - valid_prob)
            stats["replayed_" + label] += 1
        values.append(w * adv * (int(ok) - p))
    return values


def net_effect(stats, values, complete):
    if not values:
        return
    total = sum(values)
    stats["analyzed_groups"] += 1
    stats["scored_terms"] += len(values)
    stats["gold_direction_sum"] += total
    stats["gold_direction_abs"] += sum(abs(v) for v in values)
    if complete:
        stats["complete_groups"] += 1
        sign = "neutral" if abs(total) <= 1e-6 else ("positive" if total > 0 else "negative")
        stats["net_gold_" + sign + "_groups"] += 1


def attach(stats, grp, mcq, g, tok, letter, space, map_ids, replay=None):
    """Keep all samples in coverage counts, including invalid answers and flat groups."""
    advs = grp["advantages"].detach().cpu().tolist()
    completions = grp["completions_cpu"]
    if not len(advs) == len(completions) == len(grp["token_weights_cpu"]) == GROUP_SIZE:
        raise RuntimeError("Incomplete Thinking rollout group.")
    stats["groups"] += 1
    stats["flat_groups"] += int(grp["is_flat"])
    valid = []
    active_total = correct = 0
    wrong_positive = False

    def decode(ids):
        return tok.decode(ids, skip_special_tokens=True)

    for j, (comp, adv) in enumerate(zip(completions, advs)):
        if not math.isfinite(adv):
            raise ValueError("Nonfinite group advantage.")
        ids = comp.tolist()
        text = decode(ids)
        pred, _ = g.parse_thinking_prediction(text, mcq["options"])
        ok = pred == mcq["answer"]
        correct += int(ok)
        stats["sampled"] += 1
        stats["correct" if ok else "wrong"] += 1
        stats["invalid"] += int(not pred)
        i = g.find_think_decision_token_index(comp, pred, letter, space, tok.eos_token_id)
        slot = unique_slot(ids, {k: map_ids[k] for k in mcq["options"]}, decode, pred,
                           g.check_clean_thinking_format(text), i)
        active = not grp["is_flat"] and abs(adv) > 1e-7
        active_total += int(active)
        if slot is None:
            stats["fallback"] += 1
            stats["fallback_wrong"] += int(not ok)
            continue
        stats["clear_answer"] += 1
        if not active:
            continue
        stats["active_answer"] += 1
        stats["active_correct" if ok else "active_wrong"] += 1
        weights = grp["token_weights_cpu"][j].float()
        w = float((weights / weights.sum().clamp_min(1e-8))[slot.index])
        valid.append((j, slot, w, adv, ok))
        if adv > 0:
            stats["positive_weight"] += w * adv
            if not ok:
                wrong_positive = True
                stats["wrong_positive"] += 1
                stats["wrong_positive_weight"] += w * adv
        elif ok:
            stats["correct_negative"] += 1

    if not math.isclose(correct / GROUP_SIZE, float(grp["correct_mean"]), abs_tol=1e-6):
        raise ValueError("Stored reward and decoded answers disagree.")
    if replay is not None and valid:
        values = replay(grp, valid, mcq["answer"])
        if len(values) != len(valid):
            raise RuntimeError("Missing replay positions.")
        net_effect(stats, values, len(values) == active_total)
    if correct == 0:
        stats["all_wrong_groups"] += 1
        stats["all_wrong_some_positive"] += int(wrong_positive)
    if correct == GROUP_SIZE:
        stats["all_correct_groups"] += 1


def summary(c):
    def rate(a, b):
        return round(c[a] / c[b], 6) if c[b] else None

    keys = (
        "analyzed_groups scored_terms complete_groups net_gold_negative_groups net_gold_positive_groups "
        "net_gold_neutral_groups groups flat_groups all_wrong_groups all_wrong_some_positive all_correct_groups "
        "sampled correct wrong invalid fallback fallback_wrong clear_answer active_answer active_correct active_wrong "
        "correct_negative wrong_positive"
    ).split()
    return {
        **{k: c[k] for k in keys},
        "gold_direction_sum": round(c["gold_direction_sum"], 6),
        "gold_direction_abs": round(c["gold_direction_abs"], 6),
        "signed_gold_fraction": rate("gold_direction_sum", "gold_direction_abs"),
        "clear_rate": rate("clear_answer", "sampled"),
        "option_p_gold_mean_on_wrong": rate("valid_gold_sum_wrong", "replayed_wrong"),
        "option_p_gold_mean_on_correct": rate("valid_gold_sum_correct", "replayed_correct"),
        "candidate_gold_slope_per_reward_gap_on_wrong": rate("local_slope_sum_wrong", "replayed_wrong"),
        "candidate_gold_slope_per_reward_gap_on_correct": rate("local_slope_sum_correct", "replayed_correct"),
        "positive_given_active_wrong": rate("wrong_positive", "active_wrong"),
        "negative_given_active_correct": rate("correct_negative", "active_correct"),
        "share_of_positive_answer_coefficients": rate("wrong_positive_weight", "positive_weight"),
    }


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def input_checks(root, source):
    """Fail before loading the base model if the run, checkpoint or validation set changed."""
    data = root / "runs/flowreg-v3/data"
    run = root / EXPERIMENT / "C"
    checkpoint = run / "best_direct"
    meta = read(run / "run.json")
    sel = read(run / "checkpoint_provenance.json")["tags"]["best_direct"]
    if int(sel["step"]) != STEP:
        raise RuntimeError(f"Expected C/best_direct Step {STEP}, found Step {sel['step']}.")
    if digest(checkpoint / "flowreg_weights.pt") != sel["flowreg_weights_sha256"]:
        raise RuntimeError("Step 100 Flow weights differ from checkpoint_provenance.json.")
    if not (digest(data / "val.jsonl") == meta["val_sha256"] == read(data / "counts.json")["manifest_sha256"]["val"]):
        raise RuntimeError("External validation manifest differs from the original run.")
    for name in TRAINER_FILES:
        if digest(source / name) != meta["code"][name]:
            raise RuntimeError(f"Training source no longer matches run.json: {name}")
    grpo_source = (source / "flowreg_grpo.py").read_text(encoding="utf-8-sig")
    if hashlib.sha256(grpo_source.encode()).hexdigest() != GRPO_SHA256:
        raise RuntimeError("Expected flowreg_grpo.py from ad-yk-2027 3d7daf6.")
    cfg = meta["args"]
    expected = dict(cascade_rl=True, patch_delta=True, steps=180, group_size_think=GROUP_SIZE,
                    max_new_tokens=80, cascade_order="coarse_to_fine", val_think_images=IMAGES, prior_tau=0)
    for k, v in expected.items():
        if cfg.get(k) != v:
            raise RuntimeError(f"Unexpected Stage 2 setting {k}: {cfg.get(k)!r}, expected {v!r}.")
    base = root / cfg["base"]
    if not base.is_dir():
        raise FileNotFoundError(f"Local base model missing: {base}")
    adapter = checkpoint / "lora_adapter"
    weights = sorted(p for p in adapter.glob("adapter_model*") if p.suffix in (".bin", ".safetensors"))
    if not weights or not (adapter / "adapter_config.json").is_file():
        raise FileNotFoundError(f"Missing LoRA configuration or weights: {adapter}")
    # The old trainer logged the Flow hash only. Record current adapter hashes for comparison.
    receipt = dict(
        stage2_step=STEP, checkpoint=str(EXPERIMENT / "C/best_direct"),
        val_sha256=meta["val_sha256"], flow_sha256=sel["flowreg_weights_sha256"],
        adapter_file_sha256={p.name: digest(p) for p in weights + [adapter / "adapter_config.json"]},
        trainer_sha256=meta["code"], probe_sha256=digest(Path(__file__)), seed=cfg["seed"],
    )
    with (data / "val.jsonl").open(encoding="utf-8-sig") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return base, adapter, checkpoint, cfg, receipt, rows


def validation_items(g, rows, cfg):
    subset = g.select_eval_subset(rows, cfg["val_think_images"])
    items = [(rec, mcq) for rec in subset for mcq in rec["mcqs"]]
    if len(subset) != IMAGES or len(items) != QUESTIONS:
        raise RuntimeError(f"Expected {IMAGES} images and {QUESTIONS} questions, got {len(subset)} and {len(items)}.")
    if {mcq["task"] for _, mcq in items} != set(g.TASKS):
        raise RuntimeError("Unexpected task coverage in external validation.")
    return items


def load_model(g, base, adapter, checkpoint, cfg):
    from peft import PeftModel
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration, set_seed

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("A BF16-capable CUDA GPU is required.")
    set_seed(cfg["seed"])
    proc = AutoProcessor.from_pretrained(base, local_files_only=True)
    if cfg["max_pixels"] > 0:
        im = proc.image_processor
        if hasattr(im, "max_pixels"):
            im.max_pixels = int(cfg["max_pixels"])
        if isinstance(getattr(im, "size", None), dict) and "longest_edge" in im.size:
            im.size = dict(im.size, longest_edge=int(cfg["max_pixels"]))
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        base, dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": 0}, local_files_only=True
    )
    model = PeftModel.from_pretrained(model, adapter, is_trainable=False, local_files_only=True)
    device = next(model.parameters()).device
    flow = g._load_grpo_policy(
        checkpoint, device, shared_defect_evidence=False, patch_contribution=True,
        paired_scatter=True, patch_delta=True, initial=False
    )
    wrapper = g.FlowRegWrapper(model, flow, tokenizer=proc.tokenizer).eval().requires_grad_(False)
    return proc, wrapper, device


def rollout_settings(g, cfg, tok, device, ode_steps):
    letters = tuple("ABCDE")
    bare = g.option_token_ids(tok, letters=letters)
    space = g.resolve_space_option_letter_ids(tok, letters=letters)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    c3 = g.CASCADE_SCALE_SPECS[2]
    keys = ("max_new_tokens", "think_temp", "sde_decay", "alpha_cf", "tau_margin",
            "lambda_box", "fp_penalty", "lambda_quiet", "think_ans_weight", "lambda_aperture")
    params = {k: cfg[k] for k in keys}
    params.update(
        group_size=cfg["group_size_think"], pad_token_id=pad, eos_token_id=tok.eos_token_id,
        device=device, branch_steps=g.parse_branch_steps(cfg["branch_steps"], ode_steps),
        sde_eta=round(cfg["sde_eta"] * c3["eta_mult"], 6), subspace_eta_mult=c3["subspace_eta_mult"],
        format_bonus_weight=cfg["format_bonus"], space_letter_ids=space,
    )
    if params["sde_eta"] != 0.07:
        raise RuntimeError("Unexpected C3 noise level.")
    return bare, params


def prepare_group(g, proc, entries, bare):
    group = []
    for rec, mcq in entries:
        pre = g.preprocess_record_mcqs(
            proc, dict(rec, mcqs=[mcq, mcq]), letter_ids=bare, use_think_flags=[False, True],
            allow_prefix_cache=False, for_generation=True,
        )
        group.append(dict(
            mcq=mcq, record=rec, is_think=True, is_anchor=False,
            dir_inputs=pre[0]["inputs"], think_inputs=pre[1]["inputs"], prior_offsets=None,
        ))
    return group


def paired_predictions(g, proc, wrapper, group, bare, params):
    from flowreg_oracle_check import predict_option_letter

    device, pad = params["device"], params["pad_token_id"]
    direct_in = batch_inputs(g, [p["dir_inputs"] for p in group], device, pad)
    out, _, _ = wrapper.forward_with_registers(direct_in, use_cache=False, logits_to_keep=1)
    guesses = [predict_option_letter(out.logits[j, -1], p["mcq"]["options"], bare)
               for j, p in enumerate(group)]
    del out, direct_in
    think_in = batch_inputs(g, [p["think_inputs"] for p in group], device, pad)
    n = think_in["input_ids"].shape[1]
    ids = wrapper.generate(**think_in, do_sample=False, num_beams=1, pad_token_id=pad,
                           max_new_tokens=max(128, params["max_new_tokens"]))
    texts = proc.batch_decode(ids[:, n:], skip_special_tokens=True)
    if len(texts) != len(group):
        raise RuntimeError("Missing greedy Thinking responses.")
    return guesses, texts


@torch.no_grad()
def diagnose(g, proc, wrapper, items, cfg, receipt, device):
    from flowreg_oracle_check import summarize_scores

    start = time.monotonic()
    tok = proc.tokenizer
    bare, params = rollout_settings(g, cfg, tok, device, wrapper.flowreg.config["ode_steps"])
    space, pad = params["space_letter_ids"], params["pad_token_id"]
    token_map = option_map(tok)
    receipt = dict(
        receipt, images=IMAGES, questions=len(items), group_size=GROUP_SIZE, batch_size=BATCH_SIZE,
        c3_eta=params["sde_eta"], rollout_max_tokens=params["max_new_tokens"],
        greedy_thinking_max_tokens=max(128, params["max_new_tokens"]),
        rollouts=len(items) * GROUP_SIZE, torch_version=str(torch.__version__),
    )
    transitions = defaultdict(Counter)
    signs = defaultdict(Counter)
    direct, thinking = [], []
    for offset in range(0, len(items), BATCH_SIZE):
        entries = items[offset:offset + BATCH_SIZE]
        group = prepare_group(g, proc, entries, bare)
        guesses, texts = paired_predictions(g, proc, wrapper, group, bare, params)
        rolls = g.rollout_think_groups_batched(wrapper, proc, group, bare, **params)
        if len(rolls) != len(entries):
            raise RuntimeError("Missing validation rollouts.")
        for (rec, mcq), dr, text, roll in zip(entries, guesses, texts, rolls):
            task, gold = mcq["task"], mcq["answer"]
            if task != roll["task"]:
                raise RuntimeError("Unexpected rollout order.")
            th, _ = g.parse_thinking_prediction(text, mcq["options"])
            a, b = dr == gold, th == gold
            direct.append((task, rec["defective"], a))
            thinking.append((task, rec["defective"], b))
            key = "both" if a and b else "direct_only" if a else "think_only" if b else "neither"
            transitions[task][key] += 1
            attach(
                signs[task], roll, mcq, g, tok, bare, space, token_map,
                lambda grp, rows, answer: replay_scores(g, wrapper, grp, rows, device, pad, answer, signs[task]),
            )
        del rolls, group
        done = len(direct)
        if offset == 0 or done % 50 == 0 or done == len(items):
            elapsed = time.monotonic() - start
            print(f"Completed {done}/{len(items)} questions | {done * GROUP_SIZE} samples | "
                  f"{elapsed:.0f}s elapsed | ETA {elapsed * (len(items) - done) / done:.0f}s", flush=True)

    if len(direct) != len(items) or sum(c["sampled"] for c in signs.values()) != receipt["rollouts"]:
        raise RuntimeError("Incomplete validation. No report saved.")
    return dict(
        scope="External validation only. Fresh C3-noise samples at Step 100, not archived training.",
        receipt=receipt, Direct=summarize_scores(direct), Thinking=summarize_scores(thinking),
        transitions={t: {k: s[k] for k in ("both", "direct_only", "think_only", "neither")}
                     for t, s in transitions.items()},
        stochastic={task: summary(c) for task, c in signs.items()},
    )


def save_report(root, report):
    # Serialize first. Exclusive creation keeps old results intact even on a timestamp collision.
    data = json.dumps(report, allow_nan=False, indent=2) + "\n"
    directory = root / EXPERIMENT / "diagnostics"
    directory.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    path = directory / f"step100-{stamp}.json"
    with path.open("x", encoding="utf-8") as f:
        f.write(data)
    return path


def print_summary(report):
    print("\nExternal validation | C/best_direct Step 100")
    print("Task                     Direct   Thinking   D-only  T-only  Both wrong  Wrong+ / active wrong  Net- / complete")
    for task, s in report["stochastic"].items():
        change = report["transitions"][task]
        pos = f"{s['wrong_positive']}/{s['active_wrong']}"
        neg = f"{s['net_gold_negative_groups']}/{s['complete_groups']}"
        print(f"{task:23} {report['Direct'][task]:7.2f}%  {report['Thinking'][task]:7.2f}%  "
              f"{change['direct_only']:6}  {change['think_only']:6}  {change['neither']:10}  {pos:21}  {neg}")
    print(f"Macro7                  {report['Direct']['Macro Avg']:7.2f}%  {report['Thinking']['Macro Avg']:7.2f}%")
    print("Wrong+ counts positive advantages on active, unambiguous wrong answers.")
    print("Net- counts complete groups with negative summed gold-logit slope, not model-weight updates.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true", help="Verify files and subset without loading the model.")
    args = parser.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    root = Path.cwd()
    if not (root / EXPERIMENT / "C/run.json").is_file():
        raise SystemExit(f"Run from the B300 project root. Expected {root / EXPERIMENT / 'C/run.json'}")
    import flowreg_grpo as g

    base, adapter, checkpoint, cfg, receipt, raw = input_checks(root, Path(__file__).resolve().parent)
    items = validation_items(g, raw, cfg)
    print(f"Verified C/best_direct Step {STEP} | {IMAGES} external images | {len(items)} questions", flush=True)
    if args.check_only:
        return
    print(f"Loading local base + LoRA + Flow | {len(items) * GROUP_SIZE} new C3-noise samples", flush=True)
    proc, wrapper, device = load_model(g, base, adapter, checkpoint, cfg)
    report = diagnose(g, proc, wrapper, items, cfg, receipt, device)
    path = save_report(root, report)
    print_summary(report)
    print(f"Saved diagnostic JSON: {path}", flush=True)


if __name__ == "__main__":
    main()
