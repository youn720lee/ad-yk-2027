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
    parts = []
    for short, full in (("AD", "Anomaly Detection"), ("DL", "Defect Localization"),
                        ("DC", "Defect Classification"), ("DD", "Defect Description")):
        val = task_acc.get(full)
        parts.append(f"{short}:{val:4.0f}%" if val is not None else f"{short}: -- ")
    acc_str = " ".join(parts)
    anti_str = (
        f"kl={log_row['kl_loss']:.3f}, anti={log_row['anti_loss']:.3f} | "
        f"erank={log_row['erank']:.1f} cos={log_row['slot_cos']:.2f} "
        f"g={log_row['gate_def']:.2f}/{log_row['gate_obj']:.2f}"
    )
    return (
        f"[Step {step:4d}/{total_steps} ({pct:5.1f}%) | Ep {epoch + 1}/{total_epochs}] "
        f"loss={log_row['loss']:.3f} (qa={log_row['qa_loss']:.3f}, {align_tag}, {anti_str}) | "
        f"train {acc_str} | norm={log_row['transport_norm']:.3f} | grad={log_row['grad_norm']:.2f} | "
        f"lr={log_row['lr']:.1e} | {log_row['seconds']:.1f}s/st | elapsed {format_duration(elapsed_s)} | ETA {format_duration(eta_s)}"
    )


def format_val_block(step, total_steps, val_sc, base_sc, best_val, is_new_best, eval_seconds):
    def _delta(key):
        if base_sc is None or key not in base_sc:
            return ""
        return f"({val_sc[key] - base_sc[key]:+5.2f})"

    n_norm = val_sc.get("transport_norm_normal", 0.0)
    d_norm = val_sc.get("transport_norm_defective", 0.0)
    ratio = d_norm / max(1e-6, n_norm) if n_norm > 0 else 0.0
    star = "  <<< NEW BEST!" if is_new_best else ""
    log_ad = val_sc.get("AD_logical", float("nan"))
    log_dc = val_sc.get("DC_logical", float("nan"))
    lines = [
        "=" * 102,
        f"  VALIDATION @ Step {step}/{total_steps} ({eval_seconds:.1f}s){star}",
        "-" * 102,
        f"  Task    |    AD          |    DL          |    DC          |    DD          |   Macro",
        (
            f"  Score   | {val_sc['Anomaly Detection']:5.2f}% {_delta('Anomaly Detection'):>7s} "
            f"| {val_sc['Defect Localization']:5.2f}% {_delta('Defect Localization'):>7s} "
            f"| {val_sc['Defect Classification']:5.2f}% {_delta('Defect Classification'):>7s} "
            f"| {val_sc['Defect Description']:5.2f}% {_delta('Defect Description'):>7s} "
            f"| {val_sc['Macro Avg']:5.2f}% {_delta('Macro Avg'):>7s}"
        ),
        (
            f"  Detail  | AD(norm={val_sc.get('AD_normal', float('nan')):.1f}%, "
            f"def={val_sc.get('AD_defective', float('nan')):.1f}%, "
            f"logical={log_ad:.1f}%) | DC(logical={log_dc:.1f}%) | Best Macro={best_val:.2f}%"
        ),
        (
            f"  Geom    | Norm(norm={n_norm:.4f}, def={d_norm:.4f}, {ratio:.2f}x) | "
            f"Gate(def={val_sc.get('gate_def', 1.0):.2f}, obj={val_sc.get('gate_obj', 1.0):.2f}) | "
            f"ObjKL={val_sc.get('obj_kl', 0.0):.4f} | erank={val_sc.get('erank', 0.0):.1f} | "
            f"slot_cos={val_sc.get('slot_cos', 0.0):.3f}"
        ),
        "=" * 102,
    ]
    return "\n".join(lines)


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("static", "mse", "flow"))
    parser.add_argument("--base", type=Path, default=Path("models/Qwen3-VL-8B-Instruct"))
    parser.add_argument("--data-dir", type=Path, default=Path("runs/flowreg-v2/data"))
    parser.add_argument("--out", type=Path, default=None,
                        help="Output dir (default: <data-dir>/../<mode>-L<layer>-K<K>)")
    parser.add_argument("--layer-idx", type=int, default=4)
    parser.add_argument("--num-registers", type=int, default=24)
    parser.add_argument("--num-slots", type=int, default=4, help="4 = Status/Spatial/Geometry/Photometry factorized slots")
    parser.add_argument("--flow-dim", type=int, default=1024)
    parser.add_argument("--num-blocks", type=int, default=4)
    parser.add_argument("--num-heads", type=int, default=8)
    parser.add_argument("--ode-steps", type=int, default=4)
    parser.add_argument("--solver", choices=SOLVERS, default="euler")
    parser.add_argument("--flow-source", choices=SOURCES, default="bridge")
    parser.add_argument("--noise-sigma", type=float, default=0.05)
    parser.add_argument("--teacher-mode", choices=("visual_semantic", "visual_only"), default="visual_semantic")

    # v2 Anti-Collapse & Null-Equilibrium switches (enabled by default; disable cleanly for ablations)
    parser.add_argument("--condition-on-question", dest="condition_on_question", action="store_true", default=True)
    parser.add_argument("--no-condition-on-question", dest="condition_on_question", action="store_false")
    parser.add_argument("--use-gate", dest="use_gate", action="store_true", default=True)
    parser.add_argument("--no-gate", dest="use_gate", action="store_false")
    parser.add_argument("--null-normal-flow", dest="null_normal_flow", action="store_true", default=True,
                        help="Keep normal images near zero-transport null equilibrium instead of synthetic text target")
    parser.add_argument("--no-null-normal-flow", dest="null_normal_flow", action="store_false")
    parser.add_argument("--v1-compat", action="store_true",
                        help="Reproduce v1 exactly (no gate, no question cond, 1 slot, no KL/ortho/disp/null)")

    # Loss weights
    parser.add_argument("--lambda-align", type=float, default=1.0)
    parser.add_argument("--lambda-kl", type=float, default=0.5, help="Self-distillation KL on zero-label object probes")
    parser.add_argument("--lambda-gate", type=float, default=0.15, help="Close gate g -> 0 on object preservation probes")
    parser.add_argument("--lambda-null", type=float, default=0.15, help="Null-equilibrium ||Delta R||^2 on object/normal")
    parser.add_argument("--lambda-ortho", type=float, default=0.25, help="Inter-slot orthogonality penalty")
    parser.add_argument("--lambda-disp", type=float, default=0.25, help="Class-aware cross-sample EMA dispersion penalty")
    parser.add_argument("--disp-margin", type=float, default=0.25)
    parser.add_argument("--preserve-prob", type=float, default=0.5, help="Fraction of images getting an object-preservation KL pass")

    # Optimization & schedule
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=0, help="0 = full epochs")
    parser.add_argument("--grad-accum", type=int, default=12, help="Images per optimizer step")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-pixels", type=int, default=1048576)
    parser.add_argument("--log-every", type=int, default=5, help="Print readable summary every N steps")
    parser.add_argument("--eval-every", type=int, default=200, help="Optimizer steps between val evals")
    parser.add_argument("--val-max-images", type=int, default=240)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()

    if args.v1_compat:
        args.condition_on_question = False
        args.use_gate = False
        args.num_slots = 1
        args.null_normal_flow = False
        args.lambda_kl = 0.0
        args.lambda_gate = 0.0
        args.lambda_null = 0.0
        args.lambda_ortho = 0.0
        args.lambda_disp = 0.0
        args.preserve_prob = 0.0

    if args.out is None:
        tag = f"{args.mode}-L{args.layer_idx}-K{args.num_registers}"
        if args.use_gate and args.num_slots > 1:
            tag += f"-S{args.num_slots}G"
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


def save_checkpoint(path, flowreg: FlowRegModule, optimizer=None, step=0, epoch=0, image_cursor=0, best_val=-1.0):
    tmp = Path(tempfile.mkdtemp(prefix=".writing-", dir=path.parent))
    flowreg.save_pretrained(tmp)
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


@torch.inference_mode()
def evaluate_validation(wrapper, processor, val_subset, letter_ids, device, desc="Val", num_obj_probes=32):
    wrapper.flowreg.eval()
    num_slots = int(wrapper.flowreg.config.get("num_slots", 1))
    records = []
    norms = {False: [], True: []}
    logical_ad, logical_dc = [], []
    gate_defs, eranks, slot_coss = [], [], []

    pbar = _make_pbar(len(val_subset), desc=desc, unit="img", leave=False)
    for record in val_subset:
        is_logical = record.get("anomaly_regime") == "logical"
        for mcq in record["mcqs"]:
            s_inputs = encode_student(processor, record, mcq, device)
            out, ctx, _ = wrapper.forward_with_registers(s_inputs, use_cache=False, logits_to_keep=1)
            pred = predict_option_letter(out.logits[0, -1], mcq["options"], letter_ids)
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
        if pbar is not None:
            pbar.update(1)
    if pbar is not None:
        pbar.close()

    # Measure zero-forgetting preservation on general object probes (KL vs frozen base_model + gate_obj)
    obj_kls, gate_objs = [], []
    probe_imgs = val_subset[:min(num_obj_probes, len(val_subset))]
    for idx_p, record in enumerate(probe_imgs):
        prompt = OBJECT_PRESERVATION_PROMPTS[idx_p % len(OBJECT_PRESERVATION_PROMPTS)]
        o_inputs = encode_object_probe(processor, record, prompt, device)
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


def backward_image_losses(
    wrapper,
    processor,
    record,
    letter_ids,
    placeholder_id,
    args,
    dispersion_bank,
    rng,
    device,
):
    """Run one image (Teacher + MCQs + Anti-Collapse + optional Self-KL Object Preservation)."""
    num_slots = int(wrapper.flowreg.config.get("num_slots", 1))
    is_defective = bool(record["defective"])

    # 1. Privileged Teacher extraction (skip for normal images when null_normal_flow=True!)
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
        teacher_target = wrapper.extract_teacher_target(t_inputs)

    mcqs = record["mcqs"]
    n_mcqs = len(mcqs)
    qa_loss_sum = 0.0
    align_loss_val = 0.0
    anti_loss_val = 0.0
    kl_loss_val = 0.0
    t_norm = 0.0
    erank_val = 0.0
    slot_cos_val = 0.0
    gate_def_val = None
    gate_obj_val = None
    correct_counts = Counter()
    total_counts = Counter()

    # 2. Student MCQ passes (1:1 image-level QA balance regardless of MCQ count)
    for idx, mcq in enumerate(mcqs):
        s_inputs = encode_student(processor, record, mcq, device)
        gold_id = torch.tensor([letter_ids[mcq["answer"]]], dtype=torch.long, device=device)
        pass_teacher = teacher_target if (idx == 0 and teacher_target is not None) else None
        out, ctx, _ = wrapper.forward_with_registers(
            s_inputs, teacher_target=pass_teacher, use_cache=False, logits_to_keep=1
        )
        logits_last = out.logits[0, -1].float()
        qa_loss = F.cross_entropy(logits_last.unsqueeze(0), gold_id)
        term = qa_loss / float(n_mcqs * args.grad_accum)
        qa_loss_sum += float(qa_loss.detach().item())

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
                # Null-equilibrium low-energy anchor for normal images (prevents 0.50 over-transport)
                null_norm_loss = delta.pow(2).mean()
                anti_loss_val += float((args.lambda_null * null_norm_loss).detach().item())
                term = term + (args.lambda_null / float(args.grad_accum)) * null_norm_loss

        term.backward()
        pred = predict_option_letter(logits_last.detach(), mcq["options"], letter_ids)
        task = mcq["task"]
        total_counts[task] += 1
        correct_counts[task] += int(pred == mcq["answer"])

    # 3. Zero-Label Object-Preservation Self-Distillation KL + Gate Closure (prevents OA forgetting!)
    do_preserve = (
        args.preserve_prob > 0.0
        and (args.lambda_kl > 0.0 or args.lambda_gate > 0.0 or args.lambda_null > 0.0)
        and rng.random() < args.preserve_prob
    )
    if do_preserve:
        prompt = rng.choice(OBJECT_PRESERVATION_PROMPTS)
        o_inputs = encode_object_probe(processor, record, prompt, device)
        with torch.no_grad():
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
        kl_loss_val = float(kl.detach().item())
        gate_obj_val = float(o_ctx.get("gate_mean", 1.0))

    mean_qa = qa_loss_sum / max(1, n_mcqs)
    total_val = mean_qa + args.lambda_align * align_loss_val + args.lambda_kl * kl_loss_val + anti_loss_val
    return dict(
        loss=total_val,
        qa_loss=mean_qa,
        align_loss=align_loss_val,
        kl_loss=kl_loss_val,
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
    base_model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.base, dtype=torch.bfloat16, attn_implementation="sdpa",
        device_map={"": 0}, local_files_only=True,
    ).eval()
    for p in base_model.parameters():
        p.requires_grad_(False)

    device = next(base_model.parameters()).device
    hidden_size = get_text_hidden_size(base_model)
    placeholder_id = default_placeholder_token_id(processor.tokenizer)
    letter_ids = option_token_ids(processor.tokenizer)

    with torch.no_grad():
        tok_t = torch.tensor([placeholder_id], dtype=torch.long, device=device)
        base_emb = base_model.get_input_embeddings()(tok_t)[0].detach().float()
        init_reg = base_emb.unsqueeze(0).repeat(args.num_registers, 1)
        init_reg = init_reg + 0.005 * torch.randn_like(init_reg)

    checkpoints = sorted(p for p in args.out.glob("checkpoint-*") if (p / "trainer.pt").is_file())
    last_ckpt = checkpoints[-1] if checkpoints else None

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
            placeholder_token_id=placeholder_id,
            init_register_embeds=init_reg,
        ).to(device)

    wrapper = FlowRegWrapper(base_model, flowreg, tokenizer=processor.tokenizer)
    trainable = [p for p in flowreg.parameters() if p.requires_grad]
    n_params = sum(p.numel() for p in trainable)
    n_total = sum(p.numel() for p in base_model.parameters()) + n_params
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)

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
    n_phys = sum(r["defective"] and r.get("anomaly_regime", "physical") != "logical" for r in train_rows)
    n_logi = sum(r.get("anomaly_regime") == "logical" for r in train_rows)
    print("=" * 102, flush=True)
    print(f"  FlowReg v2 Training | mode={args.mode.upper()} | GPU={torch.cuda.get_device_name(0)}", flush=True)
    print(
        f"  Arch   : Layer={args.layer_idx} | K={args.num_registers} (slots={args.num_slots}) | "
        f"gate={args.use_gate} | q_cond={args.condition_on_question} | ODE={args.ode_steps} ({args.solver}, {args.flow_source})",
        flush=True,
    )
    print(
        f"  Losses : align={args.lambda_align} | kl={args.lambda_kl} | gate={args.lambda_gate} | "
        f"null={args.lambda_null} (normal_null={args.null_normal_flow}) | ortho={args.lambda_ortho} | disp={args.lambda_disp}",
        flush=True,
    )
    print(
        f"  Params : {n_params:,} trainable ({100.0 * n_params / n_total:.2f}% of {n_total / 1e9:.2f}B; backbone 100% frozen)",
        flush=True,
    )
    print(
        f"  Data   : train={len(train_rows):,} img (norm={n_norm:,}, phys={n_phys:,}, logical={n_logi:,}; "
        f"{sum(len(r['mcqs']) for r in train_rows):,} MCQs) | val={len(val_subset):,} img",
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
    print("=" * 102, flush=True)

    metrics_dir = args.out / "metrics"
    metrics_dir.mkdir(exist_ok=True)
    val0_path = metrics_dir / "val-0000000.json"
    base_val_sc = json.loads(val0_path.read_text(encoding="utf-8")) if val0_path.is_file() else None

    if step == 0:
        t_v0 = time.monotonic()
        val0 = evaluate_validation(wrapper, processor, val_subset, letter_ids, device, desc="Val @ step 0")
        write_json(val0_path, dict(step=0, **val0))
        base_val_sc = val0
        best_val = val0["Macro Avg"]
        print(format_val_block(0, total_steps, val0, None, best_val, True, time.monotonic() - t_v0), flush=True)
        best_dir = args.out / "best"
        if not best_dir.exists():
            save_checkpoint(best_dir, flowreg)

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
                record = train_rows[order[cursor]]
                st = backward_image_losses(
                    wrapper, processor, record, letter_ids, placeholder_id,
                    args, dispersion_bank, probe_rng, device,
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
                    cur_lr = args.lr * lr_multiplier(step, total_steps, warmup_steps)
                    for group in optimizer.param_groups:
                        group["lr"] = cur_lr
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
                            wrapper, processor, val_subset, letter_ids, device, desc=f"Val @ step {step}"
                        )
                        val_sec = time.monotonic() - t_val
                        write_json(metrics_dir / f"val-{step:07d}.json", dict(step=step, **val_sc))
                        is_new_best = val_sc["Macro Avg"] > best_val
                        if is_new_best:
                            best_val = val_sc["Macro Avg"]
                            best_dir = args.out / "best"
                            tmp_best = Path(tempfile.mkdtemp(prefix=".best-", dir=args.out))
                            flowreg.save_pretrained(tmp_best)
                            if best_dir.exists():
                                shutil.rmtree(best_dir)
                            tmp_best.rename(best_dir)
                        _print(
                            format_val_block(step, total_steps, val_sc, base_val_sc, best_val, is_new_best, val_sec),
                            pbar=pbar,
                        )
                        next_epoch = epoch + 1 if is_last_in_epoch else epoch
                        next_cursor = 0 if is_last_in_epoch else (cursor + 1)
                        ckpt_path = args.out / f"checkpoint-{step:07d}"
                        if not ckpt_path.exists():
                            save_checkpoint(ckpt_path, flowreg, optimizer, step, next_epoch, next_cursor, best_val)
                        t_step = time.monotonic()
            if step >= total_steps:
                break
    finally:
        if pbar is not None:
            pbar.close()

    save_checkpoint(final_dir, flowreg)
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
