"""Train FlowReg v2 (Anti-Collapse Null-Equilibrium Factorized Register Flow) on frozen Qwen3-VL.

Only the compact FlowRegModule (K register embeddings + Gated RegisterVelocityNet, ~1.25% of
8.88B params) is trained; the entire Qwen3-VL-8B backbone stays 100% frozen.

Key v2 anti-collapse mechanisms (all individually ablatable via CLI flags):
  1. Question-Conditioned Gated Flow (--use-gate --condition-on-question):
     dx/dt = g_theta(H_V^role, q) * v_theta(x_t, t | H_V^role, q)
  2. Self-Distillation KL + Null-Equilibrium Preservation (--lambda-kl, --lambda-gate, --lambda-null):
     anchors object-analysis queries (OA/OC) and normal regions on the frozen backbone identity
     manifold with zero external labels.
  3. 4-Slot Factorized Registers + Anti-Collapse Regularization (--num-slots 4, --lambda-ortho, --lambda-disp):
     decorrelates Status / Spatial / Geometry / Photometry subspaces and prevents cross-class
     collapse onto a single dominant attractor (e.g., Discoloration).

Example (run directly from the project root):
    python -u scripts/ad-yk-2027/flowreg_train.py flow --layer-idx 4 --data-dir runs/flowreg-v2/data
"""
import argparse
from collections import Counter, defaultdict
from contextlib import nullcontext
import json
import math
from pathlib import Path
import random
import shutil
import sys
import tempfile
import time

import torch
import torch.nn.functional as F

from evaluate_adapter import file_hash
from flowreg_model import (
    FlowRegModule,
    FlowRegWrapper,
    RegisterDispersionBank,
    SOLVERS,
    SOURCES,
    build_student_chat,
    build_teacher_inputs,
    compute_effective_rank,
    compute_slot_orthogonality_loss,
    concise_summary,
    default_placeholder_token_id,
    get_text_hidden_size,
)
from flowreg_oracle_check import (
    TASKS,
    encode_student,
    option_token_ids,
    predict_option_letter,
    select_eval_subset,
    summarize_scores,
)


TASK_LOSS_WEIGHTS = {
    "Anomaly Detection": 1.0,
    "Defect Localization": 1.0,
    "Defect Classification": 1.90,
    "Defect Description": 1.35,
    "Defect Analysis": 1.25,
    "Object Analysis": 0.85,
    "Object Classification": 0.70,
}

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


from flowreg_v3_probe import parse_cot_prediction


def build_thinking_rationale(record, task):
    """Select concise grounded <think> evidence matched to defect vs intact-object task."""
    if task in ("Object Analysis", "Object Classification"):
        if (not record.get("defective")) and record.get("rich_evidence"):
            return str(record["rich_evidence"]).strip()
        prod = str(record.get("category") or "product").replace("_", " ")
        return f"Focusing on the intact overall attributes and structure of the {prod} rather than any localized anomaly."
    ev = str(record.get("rich_evidence") or "").strip()
    return ev if ev else concise_summary(record)


def encode_student_thinking(processor, record, mcq, device):
    """Build teacher-forced <think>evidence</think>\\nAnswer: X + EOS inputs with exact answer index."""
    chat = build_student_chat(
        record["image"], record.get("ref"), mcq["question"], mcq["options"], thinking=True
    )
    raw_prompt = processor.apply_chat_template(
        chat, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
    )
    prompt_inputs = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in raw_prompt.items()}

    rationale = build_thinking_rationale(record, mcq["task"])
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


def compute_decoupled_thinking_loss(tail_logits_2d, target_1d, ans_idx, lambda_ev=0.35):
    """Compute decoupled Option-Answer CE (full weight) + Rationale/EOS CE (lambda_ev).

    Args:
        tail_logits_2d: [T + 1, V] logits from ``logits_to_keep = len(target_1d) + 1``.
        target_1d: [T] target token IDs ``[ev_0, ..., ev_{E-1}, ans_tok, eos_tok]``.
        ans_idx: index ``E`` of ``ans_tok`` inside ``target_1d``.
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
    return ans_loss, ev_loss, pred_logits[ans_idx].detach()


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
    lines.append("=" * 112)
    return "\n".join(lines)


def options():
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
    parser.add_argument("--noise-sigma", type=float, default=0.05)
    parser.add_argument("--teacher-mode", choices=("visual_semantic", "visual_only"), default="visual_semantic")

    # FlowReg v3 architecture switches (L0 cross-image comparison + task-agnostic visual flow)
    parser.add_argument("--use-l0-comparison", dest="use_l0_comparison", action="store_true", default=True)
    parser.add_argument("--no-l0-comparison", dest="use_l0_comparison", action="store_false")
    parser.add_argument("--condition-on-question", dest="condition_on_question", action="store_true", default=False)
    parser.add_argument("--no-condition-on-question", dest="condition_on_question", action="store_false")
    parser.add_argument("--use-gate", dest="use_gate", action="store_true", default=False)
    parser.add_argument("--no-gate", dest="use_gate", action="store_false")
    parser.add_argument("--null-normal-flow", dest="null_normal_flow", action="store_true", default=False)
    parser.add_argument("--no-null-normal-flow", dest="null_normal_flow", action="store_false")
    parser.add_argument("--v1-compat", action="store_true", help="Reproduce v1 exactly")
    parser.add_argument("--v2-compat", action="store_true", help="Reproduce v2 settings exactly")

    # Co-Adapted Upper-Decoder LoRA (default r=16 on layers >= 5; ViT & Layers 0..4 stay 100% frozen!)
    parser.add_argument("--lora-r", type=int, default=16,
                        help="Upper-decoder LoRA rank on layers >= lora-start-layer (0 = 100%% frozen ablation)")
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-start-layer", type=int, default=5)
    parser.add_argument("--lora-lr", type=float, default=3e-5)

    # Dual-Mode Latent-to-Explicit Evidence Flow (<think> + Direct in one unified checkpoint)
    parser.add_argument("--think-prob", type=float, default=0.60,
                        help="Probability of training each MCQ in <think>rich_evidence</think> mode (0.0 = Direct only)")
    parser.add_argument("--lambda-ev", type=float, default=0.35,
                        help="Weight on <think> rationale CE relative to full 1.0 option-letter CE")
    parser.add_argument("--val-think-images", type=int, default=72,
                        help="Stratified val images for live autoregressive Thinking evaluation")

    # Loss weights (v3: 1:1 AD balance + DC/DD/DA focus + format-matched MCQ OA/OC Self-KL)
    parser.add_argument("--lambda-align", type=float, default=1.0)
    parser.add_argument("--lambda-kl", type=float, default=0.35,
                        help="Format-matched Self-Distillation KL on A/B/C/D OA/OC MCQs")
    parser.add_argument("--lambda-gate", type=float, default=0.0)
    parser.add_argument("--lambda-null", type=float, default=0.0)
    parser.add_argument("--lambda-ortho", type=float, default=0.0)
    parser.add_argument("--lambda-disp", type=float, default=0.0)
    parser.add_argument("--disp-margin", type=float, default=0.25)
    parser.add_argument("--preserve-prob", type=float, default=0.0,
                        help="Legacy v2 open-ended KL pass (0.0 for v3 since OA/OC are real MCQs)")

    # Optimization & schedule
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=0, help="0 = full epochs")
    parser.add_argument("--grad-accum", type=int, default=12, help="Images per optimizer step")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-pixels", type=int, default=1048576)
    parser.add_argument("--log-every", type=int, default=5, help="Print readable summary every N steps")
    parser.add_argument("--eval-every", type=int, default=150, help="Optimizer steps between val evals")
    parser.add_argument("--val-max-images", type=int, default=300)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()

    if args.v1_compat:
        args.use_l0_comparison = False
        args.condition_on_question = False
        args.use_gate = False
        args.num_slots = 1
        args.null_normal_flow = False
        args.lora_r = 0
        args.think_prob = 0.0
        args.lambda_kl = 0.0
        args.lambda_gate = 0.0
        args.lambda_null = 0.0
        args.lambda_ortho = 0.0
        args.lambda_disp = 0.0
        args.preserve_prob = 0.0
    elif args.v2_compat:
        args.use_l0_comparison = False
        args.condition_on_question = True
        args.use_gate = True
        args.num_slots = 4
        args.null_normal_flow = True
        args.lora_r = 0
        args.think_prob = 0.0
        args.lambda_kl = 0.5
        args.lambda_gate = 0.15
        args.lambda_null = 0.15
        args.lambda_ortho = 0.25
        args.lambda_disp = 0.25
        args.preserve_prob = 0.5

    if args.out is None:
        tag = f"{args.mode}-L{args.layer_idx}-K{args.num_registers}"
        if args.use_l0_comparison:
            tag += "-L0C"
        if args.use_gate and args.num_slots > 1:
            tag += f"-S{args.num_slots}G"
        if args.lora_r > 0:
            tag += f"-LoRA{args.lora_r}"
        args.out = args.data_dir.parent / tag
    if args.mode == "static":
        args.lambda_align = 0.0
    if args.grad_accum < 1 or args.epochs < 1 or args.lr <= 0 or args.num_registers < 1 or args.log_every < 1:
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


@torch.inference_mode()
def evaluate_validation(wrapper, processor, val_subset, letter_ids, device, desc="Val", num_obj_probes=32):
    wrapper.flowreg.eval()
    wrapper.base_model.eval()
    num_slots = int(wrapper.flowreg.config.get("num_slots", 1))
    records = []
    norms = {False: [], True: []}
    logical_ad, logical_dc = [], []
    gate_defs, eranks, slot_coss = [], [], []
    obj_kls, gate_objs = [], []
    has_obj_mcqs = any(
        mcq["task"] in ("Object Analysis", "Object Classification")
        for rec in val_subset for mcq in rec["mcqs"]
    )

    pbar = _make_pbar(len(val_subset), desc=desc, unit="img", leave=False)
    for record in val_subset:
        is_logical = record.get("anomaly_regime") == "logical"
        for mcq in record["mcqs"]:
            s_inputs = encode_student(processor, record, mcq, device)
            out, ctx, _ = wrapper.forward_with_registers(s_inputs, use_cache=False, logits_to_keep=1)
            flow_logits = out.logits[0, -1].float()
            pred = predict_option_letter(flow_logits, mcq["options"], letter_ids)
            ok = (pred == mcq["answer"])
            records.append((mcq["task"], bool(record["defective"]), ok))
            if is_logical:
                if mcq["task"] == "Anomaly Detection":
                    logical_ad.append(int(ok))
                elif mcq["task"] == "Defect Classification":
                    logical_dc.append(int(ok))
            if mcq["task"] == "Anomaly Detection":
                norms[bool(record["defective"])].append(ctx["transport_norm"])
                if record["defective"]:
                    gate_defs.append(ctx.get("gate_mean", 1.0))
                    delta = ctx.get("delta_tensor")
                    if delta is not None:
                        eranks.append(compute_effective_rank(delta))
                        _, scos = compute_slot_orthogonality_loss(delta, num_slots=num_slots)
                        slot_coss.append(scos)
            elif mcq["task"] in ("Object Analysis", "Object Classification") and len(obj_kls) < num_obj_probes:
                with _base_no_adapter_ctx(wrapper.base_model):
                    base_logits = wrapper.base_model(**s_inputs, use_cache=False, logits_to_keep=1).logits[0, -1].float()
                kl = F.kl_div(
                    F.log_softmax(flow_logits.unsqueeze(0), dim=-1),
                    F.softmax(base_logits.unsqueeze(0), dim=-1),
                    reduction="batchmean",
                ).item()
                obj_kls.append(float(kl))
                gate_objs.append(float(ctx.get("gate_mean", 1.0)))
        if pbar is not None:
            pbar.update(1)
    if pbar is not None:
        pbar.close()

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
    return sc


@torch.inference_mode()
def evaluate_thinking_validation(wrapper, processor, val_subset, device, max_new_tokens=144, desc="Val-Think"):
    """Autoregressive <think>...</think>\\nAnswer: X evaluation on stratified 7-task Val subset."""
    wrapper.flowreg.eval()
    wrapper.base_model.eval()
    pad_id = processor.tokenizer.pad_token_id
    if pad_id is None:
        pad_id = processor.tokenizer.eos_token_id

    records = []
    pbar = _make_pbar(len(val_subset), desc=desc, unit="img", leave=False)
    for record in val_subset:
        for mcq in record["mcqs"]:
            chat = build_student_chat(
                record["image"], record.get("ref"), mcq["question"], mcq["options"], thinking=True
            )
            raw_inp = processor.apply_chat_template(
                chat, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
            )
            inp = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in raw_inp.items()}
            ids = wrapper.generate(
                **inp,
                do_sample=False,
                num_beams=1,
                max_new_tokens=int(max_new_tokens),
                pad_token_id=pad_id,
            )
            raw_txt = processor.decode(ids[0, inp["input_ids"].shape[1] :], skip_special_tokens=True).strip()
            pred, _ = parse_cot_prediction(raw_txt, mcq["options"])
            ok = (pred == mcq["answer"])
            records.append((mcq["task"], bool(record["defective"]), ok))
        if pbar is not None:
            pbar.update(1)
    if pbar is not None:
        pbar.close()
    return summarize_scores(records)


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
    """Run one image (Adaptive Full-Evidence Teacher + Dual-Mode 7-Task MCQs + MCQ OA/OC Self-KL)."""
    num_slots = int(wrapper.flowreg.config.get("num_slots", 1))
    is_defective = bool(record["defective"])

    # 1. Privileged Teacher extraction (ViT + Layers 0..4 are 100% frozen -> stationary target manifold!)
    teacher_target = None
    need_teacher = (
        args.mode in ("mse", "flow")
        and args.lambda_align > 0.0
        and (is_defective or not args.null_normal_flow)
    )
    if need_teacher:
        t_inputs = build_teacher_inputs(
            processor,
            record,
            wrapper.flowreg.config["num_registers"],
            placeholder_id,
            teacher_mode=args.teacher_mode,
            num_slots=num_slots,
            device=device,
        )
        with _base_no_adapter_ctx(wrapper.base_model):
            teacher_target = wrapper.extract_teacher_target(t_inputs)

    mcqs = record["mcqs"]
    qa_loss_sum = 0.0
    qa_weight_sum = 0.0
    align_loss_val = 0.0
    anti_loss_val = 0.0
    kl_loss_sum = 0.0
    kl_count = 0
    t_norm = 0.0
    erank_val = 0.0
    slot_cos_val = 0.0
    gate_def_val = None
    gate_obj_val = None
    correct_counts = Counter()
    total_counts = Counter()
    has_obj_mcq = False

    qa_scale = 4.0 * float(args.grad_accum)

    # 2. Dual-Mode Student MCQ passes (Direct 1-token + Decoupled <think> Evidence-to-Answer)
    for idx, mcq in enumerate(mcqs):
        task = mcq["task"]
        pass_teacher = teacher_target if (idx == 0 and teacher_target is not None) else None
        is_obj_task = task in ("Object Analysis", "Object Classification")
        use_think_here = (args.think_prob > 0.0) and (rng.random() < args.think_prob)

        w_task = float(TASK_LOSS_WEIGHTS.get(task, 1.0))
        if task == "Anomaly Detection" and not is_defective:
            w_task = w_task * float(ad_norm_weight)

        if use_think_here:
            t_full_inp, target_1d, ans_idx = encode_student_thinking(processor, record, mcq, device)
            t_keep = int(target_1d.shape[0]) + 1
            out, ctx, _ = wrapper.forward_with_registers(
                t_full_inp, teacher_target=pass_teacher, use_cache=False, logits_to_keep=t_keep
            )
            ans_loss, ev_loss, ans_logits_det = compute_decoupled_thinking_loss(
                out.logits[0], target_1d, ans_idx, lambda_ev=args.lambda_ev
            )
            qa_loss = ans_loss + args.lambda_ev * ev_loss
            term = (w_task / qa_scale) * qa_loss
            qa_loss_sum += float(ans_loss.detach().item()) * w_task
            qa_weight_sum += w_task
            pred = predict_option_letter(ans_logits_det, mcq["options"], space_letter_ids)
        else:
            s_inputs = encode_student(processor, record, mcq, device)
            gold_id = torch.tensor([letter_ids[mcq["answer"]]], dtype=torch.long, device=device)
            out, ctx, _ = wrapper.forward_with_registers(
                s_inputs, teacher_target=pass_teacher, use_cache=False, logits_to_keep=1
            )
            logits_last = out.logits[0, -1].float()
            qa_loss = F.cross_entropy(logits_last.unsqueeze(0), gold_id)
            term = (w_task / qa_scale) * qa_loss
            qa_loss_sum += float(qa_loss.detach().item()) * w_task
            qa_weight_sum += w_task
            pred = predict_option_letter(logits_last.detach(), mcq["options"], letter_ids)

        # Format-matched A/B/C/D Self-Distillation KL on OA/OC MCQs (anchors intact object manifold!)
        if is_obj_task:
            has_obj_mcq = True
            gate_obj_val = float(ctx.get("gate_mean", 1.0))
            if args.lambda_kl > 0.0:
                if use_think_here:
                    # Run clean Direct 1-token Self-KL anchor on this exact OA/OC MCQ
                    d_inp = encode_student(processor, record, mcq, device)
                    with torch.no_grad(), _base_no_adapter_ctx(wrapper.base_model):
                        base_logits = wrapper.base_model(**d_inp, use_cache=False, logits_to_keep=1).logits[0, -1].float()
                        base_probs = F.softmax(base_logits.unsqueeze(0), dim=-1)
                    d_out, _, _ = wrapper.forward_with_registers(d_inp, use_cache=False, logits_to_keep=1)
                    d_logits = d_out.logits[0, -1].float()
                    kl = F.kl_div(F.log_softmax(d_logits.unsqueeze(0), dim=-1), base_probs, reduction="batchmean")
                else:
                    with torch.no_grad(), _base_no_adapter_ctx(wrapper.base_model):
                        base_logits = wrapper.base_model(**s_inputs, use_cache=False, logits_to_keep=1).logits[0, -1].float()
                        base_probs = F.softmax(base_logits.unsqueeze(0), dim=-1)
                    kl = F.kl_div(F.log_softmax(logits_last.unsqueeze(0), dim=-1), base_probs, reduction="batchmean")
                term = term + (args.lambda_kl / qa_scale) * kl
                kl_loss_sum += float(kl.detach().item())
                kl_count += 1
            if args.lambda_gate > 0.0 and ctx.get("gate_tensor") is not None:
                term = term + (args.lambda_gate / qa_scale) * ctx["gate_tensor"].pow(2).mean()

        if idx == 0:
            t_norm = ctx.get("transport_norm", 0.0)
            delta = ctx.get("delta_tensor")
            if pass_teacher is not None and "align_loss" in ctx:
                align_loss = ctx["align_loss"]
                align_loss_val = float(align_loss.detach().item())
                term = term + (args.lambda_align / float(args.grad_accum)) * align_loss

            if is_defective and delta is not None:
                gate_def_val = float(ctx.get("gate_mean", 1.0))
                erank_val = compute_effective_rank(delta)
                anti_term = delta.new_zeros(())
                if args.lambda_ortho > 0.0 and num_slots > 1:
                    ortho_l, scos = compute_slot_orthogonality_loss(delta, num_slots=num_slots)
                    slot_cos_val = scos
                    anti_term = anti_term + args.lambda_ortho * ortho_l
                if args.lambda_disp > 0.0 and dispersion_bank is not None:
                    cls_key = f"{record.get('anomaly_regime', 'phys')}:{record.get('defect_type') or 'unknown'}"
                    disp_l = dispersion_bank.loss_and_update(delta, cls_key)
                    anti_term = anti_term + args.lambda_disp * disp_l
                if anti_term.requires_grad:
                    anti_loss_val = float(anti_term.detach().item())
                    term = term + anti_term / float(args.grad_accum)
            elif (not is_defective) and args.null_normal_flow and delta is not None and args.lambda_null > 0.0:
                null_norm_loss = delta.pow(2).mean()
                anti_loss_val += float((args.lambda_null * null_norm_loss).detach().item())
                term = term + (args.lambda_null / float(args.grad_accum)) * null_norm_loss

        term.backward()
        pred = predict_option_letter(logits_last.detach(), mcq["options"], letter_ids)
        total_counts[task] += 1
        correct_counts[task] += int(pred == mcq["answer"])

    # 3. Legacy v2 open-ended object-preservation pass (ONLY when --v2-compat / --preserve-prob > 0 and no OA MCQs)
    do_preserve = (
        (not has_obj_mcq)
        and args.preserve_prob > 0.0
        and (args.lambda_kl > 0.0 or args.lambda_gate > 0.0 or args.lambda_null > 0.0)
        and rng.random() < args.preserve_prob
    )
    if do_preserve:
        prompt = rng.choice(OBJECT_PRESERVATION_PROMPTS)
        o_inputs = encode_object_probe(processor, record, prompt, device)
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
        gate_obj_val = float(o_ctx.get("gate_mean", 1.0))

    mean_qa = qa_loss_sum / max(1e-6, qa_weight_sum)
    mean_kl = kl_loss_sum / max(1, kl_count)
    total_val = mean_qa + args.lambda_align * align_loss_val + args.lambda_kl * mean_kl + anti_loss_val
    return dict(
        loss=total_val,
        qa_loss=mean_qa,
        align_loss=align_loss_val,
        kl_loss=mean_kl,
        anti_loss=anti_loss_val,
        transport_norm=t_norm,
        erank=erank_val,
        slot_cos=slot_cos_val,
        gate_def=gate_def_val,
        gate_obj=gate_obj_val,
        correct=dict(correct_counts),
        total=dict(total_counts),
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
    think_val_subset = select_eval_subset(val_rows, args.val_think_images) if args.think_prob > 0.0 else []

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise ValueError("Requires one CUDA GPU with bfloat16 support")

    args.out.mkdir(parents=True, exist_ok=True)
    code_dir = Path(__file__).resolve().parent
    provenance_args = {
        k: (str(v) if isinstance(v, Path) else v)
        for k, v in vars(args).items()
        if k != "log_every"
    }
    settings = dict(
        args=provenance_args,
        train_sha256=counts["manifest_sha256"]["train"],
        val_sha256=counts["manifest_sha256"]["val"],
        versions=[str(torch.__version__), transformers.__version__],
        code={name: file_hash(code_dir / name) for name in ("flowreg_model.py", "flowreg_train.py", "flowreg_data.py")},
    )
    run_file = args.out / "run.json"
    if run_file.is_file():
        if json.loads(run_file.read_text(encoding="utf-8")) != settings:
            raise ValueError(f"Settings or data changed; choose a fresh --out directory: {args.out}")
    else:
        write_json(run_file, settings)

    final_dir = args.out / "final"
    if (final_dir / "flowreg_weights.pt").is_file():
        print(f"Already complete: {final_dir}", flush=True)
        return

    set_seed(args.seed)
    processor = AutoProcessor.from_pretrained(args.base, local_files_only=True)
    if args.max_pixels > 0:
        processor.image_processor.size = dict(processor.image_processor.size, longest_edge=args.max_pixels)
    checkpoints = sorted(p for p in args.out.glob("checkpoint-*") if (p / "trainer.pt").is_file())
    last_ckpt = checkpoints[-1] if checkpoints else None

    base_model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.base, dtype=torch.bfloat16, attn_implementation="sdpa",
        device_map={"": 0}, local_files_only=True,
    ).eval()
    for p in base_model.parameters():
        p.requires_grad_(False)

    # Optional upper-layer LoRA escalation (layers >= lora_start_layer, leaving ViT & Layers 0..4 100% frozen!)
    if args.lora_r > 0:
        from peft import LoraConfig, PeftModel, get_peft_model
        from flowreg_model import _decoder_layers
        n_layers = len(_decoder_layers(base_model))
        target_layers = list(range(int(args.lora_start_layer), n_layers))
        if last_ckpt is not None and (last_ckpt / "lora_adapter").is_dir():
            base_model = PeftModel.from_pretrained(base_model, last_ckpt / "lora_adapter", is_trainable=True)
        else:
            lora_cfg = LoraConfig(
                r=int(args.lora_r),
                lora_alpha=int(args.lora_alpha),
                lora_dropout=0.05,
                bias="none",
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                layers_to_transform=target_layers,
                layers_pattern="layers",
            )
            base_model = get_peft_model(base_model, lora_cfg)

    device = next(base_model.parameters()).device
    hidden_size = get_text_hidden_size(base_model)
    placeholder_id = default_placeholder_token_id(processor.tokenizer)
    letter_ids = option_token_ids(processor.tokenizer)
    space_letter_ids = {
        ch: processor.tokenizer.encode(f"Answer: {ch}", add_special_tokens=False)[-1]
        for ch in ("A", "B", "C", "D")
    }

    with torch.no_grad():
        tok_t = torch.tensor([placeholder_id], dtype=torch.long, device=device)
        base_emb = base_model.get_input_embeddings()(tok_t)[0].detach().float()
        init_reg = base_emb.unsqueeze(0).repeat(args.num_registers, 1)
        init_reg = init_reg + 0.005 * torch.randn_like(init_reg)

    if last_ckpt is not None:
        flowreg = FlowRegModule.from_pretrained(last_ckpt, map_location=device).to(device)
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

    steps_per_epoch = math.ceil(len(train_rows) / args.grad_accum)
    total_steps = args.max_steps if args.max_steps > 0 else steps_per_epoch * args.epochs
    warmup_steps = int(round(total_steps * args.warmup_ratio))
    dispersion_bank = RegisterDispersionBank(max_size=48, margin=args.disp_margin) if args.lambda_disp > 0.0 else None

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

    n_norm = sum(not r["defective"] for r in train_rows)
    n_def_total = sum(bool(r["defective"]) for r in train_rows)
    n_phys = sum(r["defective"] and r.get("anomaly_regime", "physical") != "logical" for r in train_rows)
    n_logi = sum(r.get("anomaly_regime") == "logical" for r in train_rows)
    # Exact 1:1 AD gradient balance between normal & defective images (eliminates v2 Normal-bias bug!)
    ad_norm_weight = (float(n_def_total) / float(max(1, n_norm))) if n_norm > 0 else 1.0
    backbone_desc = (
        f"backbone 100% frozen"
        if n_lora == 0
        else f"flow={n_flow:,} + upper-LoRA(r={args.lora_r}, L>={args.lora_start_layer})={n_lora:,}"
    )
    print("=" * 112, flush=True)
    print(f"  FlowReg v3 Training | mode={args.mode.upper()} | GPU={torch.cuda.get_device_name(0)}", flush=True)
    print(
        f"  Arch   : Layer={args.layer_idx} | K={args.num_registers} (adaptive full-evidence) | "
        f"L0_CrossAttn={args.use_l0_comparison} | think_prob={args.think_prob:.2f} (ev_w={args.lambda_ev}) | "
        f"ODE={args.ode_steps} ({args.solver}, {args.flow_source})",
        flush=True,
    )
    print(
        f"  Losses : align={args.lambda_align} | kl_oa={args.lambda_kl} | ad_norm_w={ad_norm_weight:.2f} (exact 1:1 AD) | "
        f"DC/DD/DA_w=1.90/1.35/1.25",
        flush=True,
    )
    print(
        f"  Params : {n_params:,} trainable ({100.0 * n_params / n_total:.2f}% of {n_total / 1e9:.2f}B; {backbone_desc})",
        flush=True,
    )
    print(
        f"  Data   : train={len(train_rows):,} img (norm={n_norm:,}, phys={n_phys:,}, logical={n_logi:,}; "
        f"{sum(len(r['mcqs']) for r in train_rows):,} MCQs) | val={len(val_subset):,} img "
        f"({sum(len(r['mcqs']) for r in val_subset):,} MCQs)",
        flush=True,
    )
    print(
        f"  Budget : {args.epochs} epochs = {total_steps} steps (grad_accum={args.grad_accum} img/step, "
        f"lr={args.lr:.1e}, eval_every={args.eval_every}, log_every={args.log_every})",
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
        if hasattr(base_model, "peft_config"):
            base_model.save_pretrained(tmp_d / "lora_adapter")
        if target_d.exists():
            shutil.rmtree(target_d)
        tmp_d.rename(target_d)

    if step == 0:
        t_v0 = time.monotonic()
        val0 = evaluate_validation(wrapper, processor, val_subset, letter_ids, device, desc="Val-Direct @ 0")
        write_json(val0_path, dict(step=0, **val0))
        base_val_sc = val0
        best_direct_val = val0["Macro Avg"]
        print(format_val_block(0, total_steps, val0, None, best_direct_val, True, time.monotonic() - t_v0, label="DIRECT VAL"), flush=True)
        if think_val_subset:
            t_vt0 = time.monotonic()
            tval0 = evaluate_thinking_validation(wrapper, processor, think_val_subset, device, desc="Val-Think @ 0")
            write_json(val0_think_path, dict(step=0, **tval0))
            base_think_sc = tval0
            best_think_val = tval0["Macro Avg"]
            print(format_val_block(0, total_steps, tval0, None, best_think_val, True, time.monotonic() - t_vt0, label="THINKING VAL"), flush=True)
            best_val = best_think_val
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
    t_run_start = time.monotonic()
    steps_done_this_session = 0
    t_step = time.monotonic()
    pbar = _make_pbar(total_steps, initial=step, desc=f"Train[{args.mode}]", unit="step", leave=True)

    try:
        for epoch in range(start_epoch, args.epochs):
            order = list(range(len(train_rows)))
            random.Random(args.seed + epoch).shuffle(order)
            cursor_begin = start_cursor if epoch == start_epoch else 0

            for cursor in range(cursor_begin, len(order)):
                if step >= total_steps:
                    break
                flowreg.train()
                if args.lora_r > 0:
                    base_model.train()
                record = train_rows[order[cursor]]
                st = backward_image_losses(
                    wrapper, processor, record, letter_ids, space_letter_ids, placeholder_id,
                    args, dispersion_bank, probe_rng, device,
                    ad_norm_weight=ad_norm_weight,
                )
                accum_count += 1
                for k in ("loss", "qa_loss", "align_loss", "kl_loss", "anti_loss", "transport_norm"):
                    accum_stats[k] += st[k]
                if st["erank"] > 0.0:
                    accum_stats["erank"] += st["erank"]
                    accum_counts["erank"] += 1
                if st["slot_cos"] > 0.0:
                    accum_stats["slot_cos"] += st["slot_cos"]
                    accum_counts["slot_cos"] += 1
                if st["gate_def"] is not None:
                    accum_stats["gate_def"] += st["gate_def"]
                    accum_counts["gate_def"] += 1
                if st["gate_obj"] is not None:
                    accum_stats["gate_obj"] += st["gate_obj"]
                    accum_counts["gate_obj"] += 1
                win_correct.update(st["correct"])
                win_total.update(st["total"])

                is_last_in_epoch = (cursor + 1 == len(order))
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
                        anti_loss=accum_stats["anti_loss"] / accum_count,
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
                            wrapper, processor, val_subset, letter_ids, device, desc=f"Val-Direct @ {step}"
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
                                wrapper, processor, think_val_subset, device, desc=f"Val-Think @ {step}"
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
                            primary_now = tval_sc["Macro Avg"]
                        else:
                            primary_now = val_sc["Macro Avg"]

                        if primary_now > best_val:
                            best_val = primary_now
                            _atomic_save_named("best")

                        next_epoch = epoch + 1 if is_last_in_epoch else epoch
                        next_cursor = 0 if is_last_in_epoch else (cursor + 1)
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
    with (args.out / "train.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


if __name__ == "__main__":
    main()
