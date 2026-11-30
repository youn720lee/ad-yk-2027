"""Continue the completed multi-domain SFT adapter with one of three GRPO objectives."""
import argparse
from collections import Counter
from functools import lru_cache, partial
import json
import math
from pathlib import Path
import random
import re

from multidomain_rewards import BOX_REWARD_WEIGHT, MODES, credit_weights, grade_completion
from task import example, messages


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=MODES)
    for name in ("base", "data", "image-root", "sft", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--prompts-per-step", type=int, default=2)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--rollout-chunk", type=int, default=2)
    parser.add_argument("--ppo-epochs", type=int, default=2)
    parser.add_argument("--save-every", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--max-pixels", type=int, default=1024 * 1024)
    parser.add_argument("--lr", type=float, default=1e-6)
    args = parser.parse_args()
    if min(args.steps, args.prompts_per_step, args.rollout_chunk, args.ppo_epochs, args.save_every,
           args.max_new_tokens) < 1 or args.group_size < 2 or args.max_pixels < 4096:
        parser.error("Use positive sizes, --group-size >= 2 and --max-pixels >= 4096")
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("Use a finite positive learning rate")
    for key in ("base", "data", "image_root", "sft", "out"):
        setattr(args, key, getattr(args, key).resolve())
    if args.out == args.sft or args.out in args.sft.parents or args.sft in args.out.parents:
        parser.error("Use a separate output directory for each GRPO experiment")
    return args


def prompt_batch(processor, row, question, choices):
    chat = messages(row, question, choices)
    if row["ref"] is None:
        chat[0]["content"] = chat[0]["content"][2:]
    return processor.apply_chat_template(
        chat, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
    ).to("cuda:0")


def verify_box(actor, processor, image_path, config, box):
    import torch
    from PIL import Image, ImageDraw

    with Image.open(image_path) as image:
        image = image.convert("RGB")
    w, h = image.size
    x1, y1 = min(w-1, box[0]*w//1000), min(h-1, box[1]*h//1000)
    x2 = max(x1, math.ceil(box[2]*w/1000) - 1)
    y2 = max(y1, math.ceil(box[3]*h/1000) - 1)
    ImageDraw.Draw(image).rectangle((x1, y1, x2, y2), outline="red", width=1)
    padx, pady = max(64, (x2-x1+1)//2), max(64, (y2-y1+1)//2)
    crop = image.crop((max(0, x1-padx), max(0, y1-pady), min(w, x2+padx+1), min(h, y2+pady+1)))
    scale = min(2.0, 768/max(crop.size))
    crop = crop.resize((max(1, round(crop.width*scale)), max(1, round(crop.height*scale))),
                       Image.Resampling.BICUBIC)
    msg = [{"role": "user", "content": [
        {"type": "image"},
        {"type": "text", "text": "Inspect the product inside the red rectangle. "
         "Does it show a visible manufacturing defect? Ignore the red line itself. Reply Yes or No."}
    ]}]
    prompt = processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
    inp = processor(text=[prompt], images=[crop], return_tensors="pt").to("cuda:0")
    # Only LoRA parameters can train. Disabling that adapter recovers the original frozen Qwen.
    with torch.inference_mode(), actor.disable_adapter():
        output = actor.generate(**inp, generation_config=config, use_model_defaults=False)
    ids = output[0, inp["input_ids"].shape[1]:]
    result = processor.decode(ids, skip_special_tokens=True).strip()
    match = re.match(r"^(yes|no)\b", result, re.I)
    return match[1].lower() == "yes" if match else None


def group_step(args, actor, processor, prompts, optimizer, params, sampling_cfg, verifier_cfg):
    import torch
    from train_policy import generate, logprobs, optimize

    scores, samples = [], []
    stats, source_prompts = Counter(), Counter()
    tokens = masked = flat = 0
    for row, epoch in prompts:
        source_prompts[row["source"]] += 1
        question, choices, gold, _ = example(row, epoch)
        x = prompt_batch(processor, row, question, choices)
        answers = generate(actor, x, sampling_cfg, args.group_size, args.rollout_chunk)
        # Duplicated boxes in a group share one deterministic verifier call; cache expires each prompt.
        judge = lru_cache(maxsize=None)(partial(verify_box, actor, processor, row["image"], verifier_cfg))
        grades = [grade_completion(args.mode, processor.tokenizer, ids, gold, choices, judge) for ids in answers]
        rewards = torch.tensor([grade[0] for grade in grades], dtype=torch.float64)
        scores.extend(rewards.tolist())
        std = rewards.std(unbiased=False).item()
        flat += int(std < 1e-12)
        advantages = (rewards - rewards.mean()) / (std + 1e-6) if std >= 1e-12 else torch.zeros_like(rewards)
        if args.mode == "response-level-box-grpo":
            task_scores = torch.tensor([0.9 * counts["correct"] + 0.1 * counts["format"]
                                        for _, _, counts in grades], dtype=torch.float64)
            task_std = task_scores.std(unbiased=False)
            task_advantages = (task_scores - task_scores.mean()) / (task_std + 1e-6)
            stats["groups_changed_by_box_reward"] += int(not torch.allclose(
                advantages, task_advantages, atol=1e-5, rtol=1e-5))
        for ids, (_, gates, counts), advantage in zip(answers, grades, advantages.tolist()):
            stats.update(counts)
            tokens += len(ids)
            if advantage == 0:
                continue
            weights = credit_weights(advantage, gates)
            masked += weights.count(0.0)
            if any(weights):
                samples.append((x, ids, torch.tensor(weights, device=x["input_ids"].device)))
        stats["verifier_calls"] += judge.cache_info().misses

    # Save the old actor log probabilities before the first optimizer update.
    previous, grad_norm, updates = [], 0.0, 0
    for epoch in range(args.ppo_epochs if samples else 0):
        for i, (x, ids, weights) in enumerate(samples):
            logp = logprobs(actor, x, ids)
            if epoch == 0:
                previous.append(logp.detach())
            ratio = (logp - previous[i]).exp()
            objective = torch.minimum(ratio * weights, ratio.clamp(0.80, 1.28) * weights)
            (-objective.sum() / tokens).backward()
        grad_norm = optimize(optimizer, params)
        updates += int(grad_norm > 0)
    return dict(rollouts=len(scores), generated_tokens=tokens, reward_mean=sum(scores)/len(scores),
                sign_masked_tokens=masked, flat_groups=flat, grad_norm=grad_norm,
                optimizer_updates=updates, grade_sums=dict(stats), prompts_by_source=dict(source_prompts))


def run(args):
    import peft
    import torch
    import transformers
    from transformers import AutoProcessor, GenerationConfig, set_seed

    from multidomain_grpo_data import read_training_rows
    from train_policy import checkpoint, create_actor, digest, write_json

    rows = read_training_rows(args.data, args.image_root, args.sft)
    adapter_weights = args.sft / "adapter_model.safetensors"
    if not adapter_weights.is_file():
        adapter_weights = args.sft / "adapter_model.bin"
    code_dir = Path(__file__).resolve().parent
    settings = dict(
        args={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        data_sha256=digest(args.data), sft_config_sha256=digest(args.sft / "adapter_config.json"),
        sft_weights_sha256=digest(adapter_weights), box_reward_weight=BOX_REWARD_WEIGHT,
        versions=[str(torch.__version__), transformers.__version__, peft.__version__],
        code={name: digest(code_dir / name) for name in (
            "multidomain_grpo.py", "multidomain_rewards.py", "multidomain_grpo_data.py", "task.py", "train_policy.py")},
    )
    run_file = args.out / "run.json"
    if run_file.exists():
        if json.loads(run_file.read_text(encoding="utf-8")) != settings:
            raise SystemExit(f"Conflicting training settings; use a new output directory: {args.out}")
    else:
        if set(p.name for p in args.out.iterdir()) - {"train.lock"}:
            raise SystemExit(f"Output directory contains files without run provenance: {args.out}")
        write_json(run_file, settings)
    final = args.out / "final"
    if (final / "adapter_config.json").is_file() and (final / "adapter_model.safetensors").is_file():
        print(f"Already complete: {final}", flush=True)
        return
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise SystemExit("A CUDA GPU with bfloat16 support is required")
    last = max((p for p in args.out.glob("checkpoint-*") if (p / "trainer.pt").is_file()), default=None)
    print(f"{args.mode} | {torch.cuda.get_device_name(0)} | {len(rows)} training rows | "
          f"{args.steps} steps | starting adapter: {last or args.sft}", flush=True)
    set_seed(args.seed)
    processor = AutoProcessor.from_pretrained(args.base, local_files_only=True, max_pixels=args.max_pixels)
    processor.image_processor.size = dict(processor.image_processor.size, longest_edge=args.max_pixels)
    actor = create_actor(args, last or args.sft).eval()
    params = []
    for name, parameter in actor.named_parameters():
        if parameter.requires_grad:
            if ".lora_" not in name:
                raise ValueError(f"Unexpected trainable base parameter: {name}")
            params.append(parameter)
    if not params:
        raise ValueError("The SFT adapter has no trainable LoRA parameters")
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0)
    config = dict(eos_token_id=actor.generation_config.eos_token_id,
                  pad_token_id=processor.tokenizer.pad_token_id, num_beams=1, use_cache=True)
    sampling = GenerationConfig(**config, do_sample=True, temperature=1.0, top_k=0, top_p=1.0,
                                max_new_tokens=args.max_new_tokens)
    verifying = GenerationConfig(**config, do_sample=False, max_new_tokens=8)
    set_seed(args.seed)
    start = updates = masked = 0
    if last:
        state = torch.load(last / "trainer.pt", map_location="cpu", weights_only=True)
        optimizer.load_state_dict(state["optimizer"])
        start, updates, masked = state["step"], state["updates"], state["masked"]
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        random.setstate(state["python_rng"])
        print(f"Resuming after {start}/{args.steps} steps", flush=True)
    metrics_dir = args.out / "metrics"
    metrics_dir.mkdir(exist_ok=True)
    previous_epoch, order = -1, []
    for step in range(start + 1, args.steps + 1):
        batch = []
        for offset in range((step-1)*args.prompts_per_step, step*args.prompts_per_step):
            epoch, index = divmod(offset, len(rows))
            if previous_epoch != epoch:
                order = list(range(len(rows)))
                random.Random(args.seed + epoch).shuffle(order)
                previous_epoch = epoch
            batch.append((rows[order[index]], epoch))
        metrics = group_step(args, actor, processor, batch, optimizer, params, sampling, verifying)
        updates += metrics["optimizer_updates"]
        masked += metrics["sign_masked_tokens"]
        metrics.update(step=step, steps=args.steps, total_updates=updates, total_masked_tokens=masked)
        write_json(metrics_dir / f"{step:07d}.json", metrics)
        print(json.dumps(metrics), flush=True)
        if step % args.save_every == 0 or step == args.steps:
            checkpoint(args.out / f"checkpoint-{step:07d}", actor, optimizer, step, updates, masked)
    if not updates:
        raise SystemExit("No optimizer updates. Check group reward variance in metrics/.")
    # Include metrics from completed checkpoints when resuming an interrupted run.
    grade_counts = Counter()
    for step in range(1, args.steps + 1):
        record = json.loads((metrics_dir / f"{step:07d}.json").read_text(encoding="utf-8"))
        grade_counts.update(record["grade_sums"])
    diagnostics = dict(optimizer_updates=updates, sign_masked_tokens=masked,
                       verifier_calls=grade_counts["verifier_calls"], supported_boxes=grade_counts["supported"],
                       unsupported_boxes=grade_counts["unsupported"], unjudged_boxes=grade_counts["unjudged"],
                       groups_changed_by_box_reward=grade_counts["groups_changed_by_box_reward"])
    write_json(args.out / "diagnostics.json", diagnostics)
    print("Diagnostic totals:", json.dumps(diagnostics), flush=True)
    if args.mode == "response-level-box-grpo" and not grade_counts["groups_changed_by_box_reward"]:
        print("Box reward did not change group-relative advantages within tolerance; "
              "this run did not exercise a response-level box-reward effect.", flush=True)
    if args.mode == "evidence-aware-grpo" and not masked:
        print("No coordinate tokens were sign-masked; inspect verifier and format counts.", flush=True)
    checkpoint(final, actor)
    print(f"Final adapter: {final}", flush=True)


if __name__ == "__main__":
    args = options()
    import fcntl

    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "train.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)
