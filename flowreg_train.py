"""Train FlowReg controlled arms (static, mse, flow) on frozen Qwen3-VL-8B-Instruct.

Only the compact FlowRegModule (K register embeddings + RegisterVelocityNet, ~30M params)
is trained; the entire Qwen3-VL-8B backbone stays 100% frozen to prevent catastrophic
forgetting of pretrained visual-language alignment.

Example (run directly from the project root):
    python scripts/ad-yk-2027/flowreg_train.py flow --layer-idx 4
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
    SOLVERS,
    SOURCES,
    build_teacher_inputs,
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
    return (
        f"[Step {step:4d}/{total_steps} ({pct:5.1f}%) | Ep {epoch + 1}/{total_epochs}] "
        f"loss={log_row['loss']:.3f} (qa={log_row['qa_loss']:.3f}, {align_tag}) | "
        f"train {acc_str} | norm={log_row['transport_norm']:.3f} | "
        f"grad={log_row['grad_norm']:.2f} | lr={log_row['lr']:.1e} | "
        f"{log_row['seconds']:.1f}s/st | elapsed {format_duration(elapsed_s)} | ETA {format_duration(eta_s)}"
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
    lines = [
        "=" * 94,
        f"  VALIDATION @ Step {step}/{total_steps} ({eval_seconds:.1f}s){star}",
        "-" * 94,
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
            f"def={val_sc.get('AD_defective', float('nan')):.1f}%) | "
            f"Flow norm: normal={n_norm:.4f}, defect={d_norm:.4f} ({ratio:.2f}x) | "
            f"Best Macro={best_val:.2f}%"
        ),
        "=" * 94,
    ]
    return "\n".join(lines)


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("static", "mse", "flow"))
    parser.add_argument("--base", type=Path, default=Path("models/Qwen3-VL-8B-Instruct"))
    parser.add_argument("--data-dir", type=Path, default=Path("runs/flowreg-v1/data"))
    parser.add_argument("--out", type=Path, default=None,
                        help="Output dir (default: <data-dir>/../<mode>-L<layer>-K<K>)")
    parser.add_argument("--layer-idx", type=int, default=4)
    parser.add_argument("--num-registers", type=int, default=24)
    parser.add_argument("--flow-dim", type=int, default=1024)
    parser.add_argument("--num-blocks", type=int, default=4)
    parser.add_argument("--num-heads", type=int, default=8)
    parser.add_argument("--ode-steps", type=int, default=4)
    parser.add_argument("--solver", choices=SOLVERS, default="euler")
    parser.add_argument("--flow-source", choices=SOURCES, default="bridge")
    parser.add_argument("--noise-sigma", type=float, default=0.05)
    parser.add_argument("--teacher-mode", choices=("visual_semantic", "visual_only"), default="visual_semantic")
    parser.add_argument("--condition-on-question", action="store_true")
    parser.add_argument("--lambda-align", type=float, default=1.0)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=0, help="0 = full epochs")
    parser.add_argument("--grad-accum", type=int, default=8, help="Images per optimizer step")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-pixels", type=int, default=1048576)
    parser.add_argument("--log-every", type=int, default=5, help="Print readable summary every N steps")
    parser.add_argument("--eval-every", type=int, default=200, help="Optimizer steps between val evals")
    parser.add_argument("--val-max-images", type=int, default=200)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    if args.out is None:
        args.out = args.data_dir.parent / f"{args.mode}-L{args.layer_idx}-K{args.num_registers}"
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
def evaluate_validation(wrapper, processor, val_subset, letter_ids, device, desc="Val"):
    wrapper.flowreg.eval()
    records = []
    norms = {False: [], True: []}
    pbar = _make_pbar(len(val_subset), desc=desc, unit="img", leave=False)
    for record in val_subset:
        for mcq in record["mcqs"]:
            s_inputs = encode_student(processor, record, mcq, device)
            out, ctx, _ = wrapper.forward_with_registers(s_inputs, use_cache=False, logits_to_keep=1)
            pred = predict_option_letter(out.logits[0, -1], mcq["options"], letter_ids)
            records.append((mcq["task"], bool(record["defective"]), pred == mcq["answer"]))
            if mcq["task"] == "Anomaly Detection":
                norms[bool(record["defective"])].append(ctx["transport_norm"])
        if pbar is not None:
            pbar.update(1)
    if pbar is not None:
        pbar.close()
    sc = summarize_scores(records)
    n_mean = sum(norms[False]) / max(1, len(norms[False]))
    d_mean = sum(norms[True]) / max(1, len(norms[True]))
    sc["transport_norm_normal"] = n_mean
    sc["transport_norm_defective"] = d_mean
    return sc


def backward_image_losses(
    wrapper, processor, record, letter_ids, placeholder_id,
    teacher_mode, mode, lambda_align, grad_accum, device,
):
    """Run one image (its Privileged Teacher + all its MCQs) with immediate per-MCQ backward."""
    teacher_target = None
    if mode in ("mse", "flow") and lambda_align > 0.0:
        t_inputs = build_teacher_inputs(
            processor, record, wrapper.flowreg.config["num_registers"], placeholder_id,
            teacher_mode=teacher_mode, device=device,
        )
        teacher_target = wrapper.extract_teacher_target(t_inputs)

    mcqs = record["mcqs"]
    n_mcqs = len(mcqs)
    qa_loss_sum = 0.0
    align_loss_val = 0.0
    correct_counts = Counter()
    total_counts = Counter()
    t_norm = 0.0

    for idx, mcq in enumerate(mcqs):
        s_inputs = encode_student(processor, record, mcq, device)
        gold_id = torch.tensor([letter_ids[mcq["answer"]]], dtype=torch.long, device=device)
        # Compute alignment loss ONCE per image (first MCQ) so normal and defective images
        # contribute equally to Flow Matching / MSE alignment.
        pass_teacher = teacher_target if (idx == 0 and teacher_target is not None) else None
        out, ctx, _ = wrapper.forward_with_registers(
            s_inputs, teacher_target=pass_teacher, use_cache=False, logits_to_keep=1
        )
        logits_last = out.logits[0, -1].float()
        qa_loss = F.cross_entropy(logits_last.unsqueeze(0), gold_id)
        term = qa_loss / float(n_mcqs * grad_accum)
        qa_loss_sum += float(qa_loss.detach().item())
        if pass_teacher is not None and "align_loss" in ctx:
            align_loss = ctx["align_loss"]
            align_loss_val = float(align_loss.detach().item())
            term = term + (lambda_align / float(grad_accum)) * align_loss
        term.backward()
        if idx == 0:
            t_norm = ctx.get("transport_norm", 0.0)
        pred = predict_option_letter(logits_last.detach(), mcq["options"], letter_ids)
        task = mcq["task"]
        total_counts[task] += 1
        correct_counts[task] += int(pred == mcq["answer"])

    mean_qa = qa_loss_sum / max(1, n_mcqs)
    total_val = mean_qa + lambda_align * align_loss_val
    return dict(
        loss=total_val,
        qa_loss=mean_qa,
        align_loss=align_loss_val,
        transport_norm=t_norm,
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
    # Exclude pure display flags like log_every from provenance compatibility check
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

    print("=" * 94, flush=True)
    print(f"  FlowReg Training | mode={args.mode.upper()} | GPU={torch.cuda.get_device_name(0)}", flush=True)
    print(
        f"  Arch   : Layer={args.layer_idx} | K={args.num_registers} | flow_dim={args.flow_dim} | "
        f"blocks={args.num_blocks} | ODE={args.ode_steps} ({args.solver}, {args.flow_source}) | "
        f"lambda={args.lambda_align}",
        flush=True,
    )
    print(
        f"  Params : {n_params:,} trainable ({100.0 * n_params / n_total:.2f}% of {n_total / 1e9:.2f}B; backbone 100% frozen)",
        flush=True,
    )
    print(
        f"  Data   : train={len(train_rows):,} img ({sum(len(r['mcqs']) for r in train_rows):,} MCQs) | "
        f"val={len(val_subset):,} img ({sum(len(r['mcqs']) for r in val_subset):,} MCQs)",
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
    print("=" * 94, flush=True)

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
    win_correct = Counter()
    win_total = Counter()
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
                    args.teacher_mode, args.mode, args.lambda_align, args.grad_accum, device,
                )
                accum_count += 1
                accum_stats["loss"] += st["loss"]
                accum_stats["qa_loss"] += st["qa_loss"]
                accum_stats["align_loss"] += st["align_loss"]
                accum_stats["transport_norm"] += st["transport_norm"]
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
                        transport_norm=accum_stats["transport_norm"] / accum_count,
                        grad_norm=grad_norm,
                        seconds=round(step_sec, 2),
                    )
                    write_json(metrics_dir / f"step-{step:07d}.json", log_row)

                    if pbar is not None:
                        pbar.update(1)
                        pbar.set_postfix(
                            loss=f"{log_row['loss']:.3f}",
                            qa=f"{log_row['qa_loss']:.3f}",
                            al=f"{log_row['align_loss']:.3f}",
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
                        # Exclude validation time from next step's timing
                        t_step = time.monotonic()
            if step >= total_steps:
                break
    finally:
        if pbar is not None:
            pbar.close()

    save_checkpoint(final_dir, flowreg)
    total_elapsed = time.monotonic() - t_run_start
    print("=" * 94, flush=True)
    print(f"  DONE ({format_duration(total_elapsed)}) | Best Val Macro Avg: {best_val:.2f}%", flush=True)
    print(f"  Best  ckpt : {args.out / 'best'}", flush=True)
    print(f"  Final ckpt : {final_dir}", flush=True)
    print("=" * 94, flush=True)


def main():
    args = options()
    import fcntl
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "train.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


if __name__ == "__main__":
    main()
