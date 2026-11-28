"""Train paired-image Qwen3-VL LoRA ablations on one CUDA device."""
import argparse
import fcntl
import hashlib
import json
import math
import random
import re
import tempfile
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F
import peft
import transformers
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoProcessor, GenerationConfig, Qwen3VLForConditionalGeneration, set_seed

from task import example, grade, messages


def options():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["sft", "plain", "evidence"])
    p.add_argument("--data", type=Path, required=True, help="Training JSONL")
    p.add_argument("--image-root", type=Path, default=Path("data/tianchi-round2"),
                   help="Tianchi source directory used by prepare.py")
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--sft", type=Path, help="Frozen initial SFT adapter on disk (RL only)")
    p.add_argument("--judge", choices=["vlm", "gt"], default="vlm")
    p.add_argument("--judge-model", type=Path)
    p.add_argument("--steps", type=int, help="Prompt batches; default: 1 epoch SFT, 128 batches RL")
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--prompts-per-step", type=int, default=2)
    p.add_argument("--group-size", type=int, default=8)
    p.add_argument("--rollout-chunk", type=int, default=2)
    p.add_argument("--max-new-tokens", type=int, default=160)
    p.add_argument("--max-pixels", type=int, default=1024 * 1024, help="Per-image training pixel ceiling")
    p.add_argument("--lr", type=float, help="Defaults: 5e-5 SFT, 1e-6 RL")
    p.add_argument("--ppo-epochs", type=int, default=2)
    p.add_argument("--save-every", type=int, default=16)
    a = p.parse_args()
    if (a.mode != "sft") != (a.sft is not None):
        p.error("--sft is required only for RL")
    if a.steps is not None and a.steps < 1:
        p.error("--steps must be positive")
    if min(a.prompts_per_step, a.rollout_chunk, a.ppo_epochs, a.max_new_tokens, a.save_every) < 1 or a.group_size < 2:
        p.error("Use positive sizes and group-size >= 2")
    if a.max_pixels < 4096 or (a.lr is not None and a.lr <= 0):
        p.error("Invalid pixel budget or learning rate")
    for name in ("base", "data", "out", "sft", "judge_model", "image_root"):
        if getattr(a, name) is not None:
            setattr(a, name, getattr(a, name).resolve())
    if a.sft is not None and (a.out == a.sft or a.out in a.sft.parents or a.sft in a.out.parents):
        p.error("Use an independent output directory for each RL branch")
    return a


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def create_actor(a, adapter):
    base = Qwen3VLForConditionalGeneration.from_pretrained(
        a.base, dtype=torch.bfloat16, device_map={"": 0},
        attn_implementation="sdpa", local_files_only=True,
    )
    if adapter is not None:
        return PeftModel.from_pretrained(base, str(adapter), is_trainable=True)
    names = [n for n, _ in base.named_modules() if re.search(
        r"(?:^|\.)language_model\.layers\.\d+\.self_attn\.(?:q|k|v|o)_proj$", n
    )]
    if not names:
        raise RuntimeError("Qwen3-VL language attention projections not found")
    return get_peft_model(base, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.0, target_modules=names,
        task_type="CAUSAL_LM", bias="none",
    ))


def encode(processor, row, question, opts, direct):
    chat = messages(row, question, opts, direct=True) if direct else messages(row, question, opts)
    return processor.apply_chat_template(
        chat, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
    ).to("cuda:0")


def logprobs(model, prompt, completion):
    y = torch.tensor(completion, device=prompt["input_ids"].device, dtype=torch.long).unsqueeze(0)
    n = y.shape[1]
    batch = dict(prompt)
    batch["input_ids"] = torch.cat((prompt["input_ids"], y), dim=1)
    batch["attention_mask"] = torch.cat((prompt["attention_mask"], torch.ones_like(y)), dim=1)
    for key in ("mm_token_type_ids", "token_type_ids"):
        if key in batch:
            batch[key] = torch.cat((batch[key], batch[key].new_zeros(y.shape)), dim=1)
    batch.pop("position_ids", None)  # recompute multimodal rotary positions for the full sequence
    out = model(**batch, use_cache=False, logits_to_keep=n+1)
    return -F.cross_entropy(out.logits[0, :-1].float(), y[0], reduction="none")


def optimize(opt, params):
    grad = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
    if grad.item() > 0:
        opt.step()
    opt.zero_grad(set_to_none=True)
    return grad.item()


def sft_step(a, model, processor, examples, opt, params):
    items = []
    for offset, row, epoch in examples:
        question, opts, gold, target = example(row, epoch)
        direct = offset % 3 == 2
        x = encode(processor, row, question, opts, direct)
        ids = processor.tokenizer(gold if direct else target, add_special_tokens=False)["input_ids"]
        ids = ids + [processor.tokenizer.eos_token_id]
        items.append((x, ids))
    denom = sum(len(ids) for _, ids in items)
    loss_sum = 0.0
    for x, ids in items:
        loss = -logprobs(model, x, ids).sum() / denom
        loss.backward()
        loss_sum += loss.detach().item()
    grad = optimize(opt, params)
    return dict(loss=loss_sum, optimizer_updates=int(grad > 0), grad_norm=grad)


@torch.no_grad()
def generate(model, x, config, group_size, chunk):
    start = x["input_ids"].shape[1]
    eos = config.eos_token_id
    stops = {eos} if isinstance(eos, int) else set(eos or [])
    answers = []
    while len(answers) < group_size:
        count = min(chunk, group_size-len(answers))
        out = model.generate(**x, generation_config=config, use_model_defaults=False, num_return_sequences=count)
        for ids in out[:, start:].tolist():
            end = next((i + 1 for i, t in enumerate(ids) if t in stops), len(ids))
            if not end:
                raise ValueError("Empty rollout")
            answers.append(ids[:end])
    return answers


def rl_step(a, model, processor, examples, opt, params, gen_cfg, judge):
    updates, token_count, gate_zero, flat_groups = 0, 0, 0, 0
    scores, train_samples, diag, clipped, clipped_n = [], [], Counter(), 0, 0
    for _, row, epoch in examples:
        question, opts, gold, _ = example(row, epoch)
        x = encode(processor, row, question, opts, False)
        completions = generate(model, x, gen_cfg, a.group_size, a.rollout_chunk)
        graded = [grade(processor.tokenizer, ids, row, gold, opts,
                        judge=judge, verify=a.mode == "evidence") for ids in completions]
        rewards = torch.tensor([r for r, _, _ in graded], dtype=torch.float64)
        if not torch.isfinite(rewards).all():
            raise ValueError("Nonfinite rollout reward")
        scores.extend(rewards.tolist())
        deviations = rewards - rewards.mean()
        sigma = rewards.std(unbiased=False).item()
        flat_groups += int(sigma == 0.0)
        for ids, (_, gates, meta), adv in zip(completions, graded, (deviations / (sigma+1e-6)).tolist()):
            if len(ids) != len(gates):
                raise ValueError("Evidence gate count does not equal completion length")
            diag.update({k: v for k, v in meta.items() if isinstance(v, (bool, int, float))})
            token_count += len(ids)
            if adv == 0:
                continue
            weights = torch.full((len(ids),), adv, device="cuda:0")
            if a.mode == "evidence":
                g = torch.as_tensor(gates, device="cuda:0")
                inactive = ((g == 1) & (adv < 0)) | ((g == -1) & (adv > 0))
                gate_zero += int(inactive.sum().item())
                weights[inactive] = 0
            if weights.any():
                train_samples.append((x, ids, weights))

    # At pass 0 the actor is exactly its sampling policy: save detached old log p.
    # Each pass uses a fixed denominator including gate-zero and flat-group tokens.
    old_logps = []
    grad = 0.0
    for pass_id in range(a.ppo_epochs if train_samples else 0):
        for i, (x, ids, advantage) in enumerate(train_samples):
            lp = logprobs(model, x, ids)
            if pass_id == 0:
                old_logps.append(lp.detach())
            r = (lp - old_logps[i]).exp()
            surrogate = torch.minimum(r * advantage, r.clamp(.80, 1.28) * advantage)
            (-surrogate.sum() / token_count).backward()
            if pass_id:
                clipped += int(((r.detach() < .80) | (r.detach() > 1.28)).sum().item())
                clipped_n += r.numel()
        grad = optimize(opt, params)
        updates += int(grad > 0)
    return dict(reward_mean=sum(scores)/len(scores), rollouts=len(scores),
                flat_groups=flat_groups, groups=len(examples), generated_tokens=token_count,
                sign_masked_tokens=gate_zero, optimizer_updates=updates, grad_norm=grad,
                clip_fraction_after_first_pass=clipped/max(1, clipped_n), grade_sums=dict(diag))


def checkpoint(path, model, opt=None, step=None, updates=None, masked=None):
    tmp = Path(tempfile.mkdtemp(prefix=".writing-", dir=path.parent))
    model.save_pretrained(tmp)
    if opt is not None:
        torch.save(dict(optimizer=opt.state_dict(), step=step, updates=updates, masked=masked,
                        cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(),
                        python_rng=random.getstate()), tmp / "trainer.pt")
    tmp.rename(path)


def read_training_rows(path, root):
    rows, seen = [], set()
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            required = {"image", "ref", "group", "split", "boxes", "complete"}
            if (not isinstance(row, dict) or not required.issubset(row)
                    or row["split"] != "train" or row["complete"] is not True):
                raise ValueError(f"{path}:{line_no}: expected complete, prepared Tianchi training row")
            if not isinstance(row["group"], str) or not row["group"]:
                raise ValueError(f"{path}:{line_no}: missing fabric group")
            for name in ("image", "ref"):
                location = Path(row[name])
                if not (location.is_absolute() and location.resolve().is_relative_to(root) and location.is_file()):
                    raise ValueError(f"{path}:{line_no}: {name} is not a file within Tianchi root {root}")
            image, ref = Path(row["image"]).resolve(), Path(row["ref"]).resolve()
            if image in seen or image == ref or ref != (image.parent / row["group"]).resolve():
                raise ValueError(f"{path}:{line_no}: duplicated image or mismatched normal reference")
            seen.add(image)
            if not isinstance(row["boxes"], list) or any(
                not isinstance(b, list) or len(b) != 4 or not all(type(v) is int for v in b)
                or not (0 <= b[0] < b[2] <= 1000 and 0 <= b[1] < b[3] <= 1000)
                for b in row["boxes"]
            ):
                raise ValueError(f"{path}:{line_no}: expected complete normalized xyxy boxes")
            rows.append(row)
    if not rows:
        raise ValueError(f"No training rows in {path}")
    return rows


def run(a):
    rows = read_training_rows(a.data, a.image_root)
    default_sft = a.mode == "sft" and a.steps is None
    steps = a.steps or (math.ceil(len(rows)/a.prompts_per_step) if a.mode == "sft" else 128)
    settings = dict(args=vars(a), data_sha256=digest(a.data), runner_sha256=digest(Path(__file__)),
                    task_sha256=digest(Path(__file__).with_name("task.py")), steps=steps,
                    torch=str(torch.__version__), transformers=transformers.__version__, peft=peft.__version__)
    if a.sft:
        settings["sft_config_sha256"] = digest(a.sft / "adapter_config.json")
        weights = a.sft / "adapter_model.safetensors"
        if not weights.exists():
            weights = a.sft / "adapter_model.bin"
        settings["sft_weights_sha256"] = digest(weights)
    settings = json.loads(json.dumps(settings, default=str))
    config_file = a.out / "run.json"
    if config_file.exists() and json.loads(config_file.read_text(encoding="utf-8")) != settings:
        raise SystemExit("Settings changed; use a fresh --out directory")
    write_json(config_file, settings)
    final = a.out / "final"
    if (final / "adapter_config.json").is_file():
        print("Already complete:", final, flush=True)
        return
    progress_dir = a.out / "metrics"
    progress_dir.mkdir(exist_ok=True)
    checkpoints = sorted(p for p in a.out.glob("checkpoint-*") if (p/"trainer.pt").is_file())
    last = checkpoints[-1] if checkpoints else None
    set_seed(a.seed)
    processor = AutoProcessor.from_pretrained(a.base, local_files_only=True, max_pixels=a.max_pixels)
    processor.image_processor.size = dict(processor.image_processor.size, longest_edge=a.max_pixels)
    model = create_actor(a, last or a.sft)
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise RuntimeError("No trainable LoRA parameters")
    opt = torch.optim.AdamW(params, lr=a.lr or (5e-5 if a.mode=="sft" else 1e-6), weight_decay=.01 if a.mode=="sft" else 0)
    model.train(a.mode=="sft")  # RL needs deterministic policy probabilities, including old log p
    judge = None
    if a.mode == "evidence" and a.judge == "vlm":
        from task import FrozenJudge
        judge = FrozenJudge(a.judge_model or a.base)
    gen_cfg = GenerationConfig(do_sample=True, temperature=1.0, top_p=1.0, top_k=0,
                               repetition_penalty=1.0, num_beams=1, max_new_tokens=a.max_new_tokens,
                               eos_token_id=model.generation_config.eos_token_id,
                               pad_token_id=processor.tokenizer.pad_token_id, use_cache=True)
    set_seed(a.seed)
    start, updates, masked = 0, 0, 0
    if last:
        state = torch.load(last/"trainer.pt", map_location="cpu", weights_only=True)
        opt.load_state_dict(state["optimizer"])
        start, updates, masked = state["step"], state["updates"], state["masked"]
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        random.setstate(state["python_rng"])
    n = len(rows)
    order, previous_epoch = [], -1
    for step in range(start+1, steps+1):
        start_index = (step-1)*a.prompts_per_step
        end_index = min(step*a.prompts_per_step, n) if default_sft else step*a.prompts_per_step
        examples = []
        for offset in range(start_index, end_index):
            epoch, index = divmod(offset, n)
            if epoch != previous_epoch:
                order = list(range(n))
                random.Random(a.seed + epoch).shuffle(order)
                previous_epoch = epoch
            examples.append((offset, rows[order[index]], epoch))
        if a.mode == "sft":
            metrics = sft_step(a, model, processor, examples, opt, params)
        else:
            metrics = rl_step(a, model, processor, examples, opt, params, gen_cfg, judge)
        updates += metrics["optimizer_updates"]
        masked += metrics.get("sign_masked_tokens", 0)
        metrics.update(step=step, steps=steps, total_updates=updates, total_masked_tokens=masked)
        write_json(progress_dir/f"{step:07d}.json", metrics)
        print(json.dumps(metrics, ensure_ascii=False), flush=True)
        if step % a.save_every == 0 or step == steps:
            checkpoint(a.out/f"checkpoint-{step:07d}", model, opt, step, updates, masked)
    if not updates:
        raise SystemExit("No optimizer updates. Inspect reward variance/format metrics before reporting.")
    if a.mode == "evidence" and not masked:
        print("No evidence tokens were sign-masked; this run does not test a gating effect.", flush=True)
    checkpoint(final, model)
    print("Final adapter:", final, flush=True)


if __name__ == "__main__":
    args = options()
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "train.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)
