"""Train the annotation-only ablation and box CycleGRPO on the existing paired cohort."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import random
import time

from cycle_box_targets import attach_targets
from cycle_optimization import update_samples
from evaluate_adapter import file_hash
from morphology_grpo import advantages, changed_signal, image_prompt, read_pairs
from morphology_rewards import response_instruction, score_morphology


ANNOTATION = "morphology-annotation-grpo"
BOX = "cyclegrpo-box"


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=[ANNOTATION, BOX])
    for key in ("base", "sft", "data", "image-root", "morphology-data", "out"):
        parser.add_argument("--" + key, type=lambda p: Path(p).resolve(), required=True)
    for key, default in (("steps", 128), ("prompts-per-step", 2), ("group-size", 8),
                         ("rollout-chunk", 2), ("ppo-epochs", 2), ("save-every", 16),
                         ("max-new-tokens", 160), ("max-pixels", 1048576), ("grounding-rollouts", 2)):
        parser.add_argument("--" + key, type=int, default=default)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument("--check-data", action="store_true")
    args = parser.parse_args()
    if (min(args.steps, args.prompts_per_step, args.rollout_chunk, args.ppo_epochs, args.save_every,
            args.max_new_tokens) < 1 or args.group_size < 2 or args.grounding_rollouts < 2
            or args.max_pixels < 4096 or not math.isfinite(args.lr) or args.lr <= 0):
        parser.error("Use positive sizes, G and K >= 2, at least 4096 pixels and a finite positive LR")
    for protected in (args.sft, args.base, args.morphology_data.parent):
        if args.out == protected or protected in args.out.parents or args.out in protected.parents:
            parser.error(f"Use an independent output directory outside {protected}")
    return args


def annotation_step(args, actor, processor, rows, optimizer, params, sampling, verifying=None):
    from train_policy import generate

    stats, samples, tokens = Counter(), [], 0
    for row in rows:
        prompt = image_prompt(processor, [row["image"]], response_instruction(row["type_options"]))
        answers = generate(actor, prompt, sampling, args.group_size, args.rollout_chunk)
        scores, correctness = [], []
        for ids in answers:
            text = processor.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            grade = score_morphology(text, row)
            # Identical weight and eligibility rule to the visual arm. Only the frozen
            # second-stage visual judgement is omitted.
            scores.append((grade["correctness"] + grade["cycle"]) / 2)
            correctness.append(grade["correctness"])
            stats["valid_schema"] += grade["schema"]
            stats["type_graded"] += grade["type_graded"]
            stats["type_correct"] += grade["type_correct"]
            stats["attribute_accuracy_sum"] += grade["attribute_accuracy"]
            stats["attribute_distinctive"] += grade["cycle"]
            tokens += len(ids)
        weights = advantages(scores)
        samples.extend((prompt, ids, weight) for ids, weight in zip(answers, weights) if weight)
        stats["flat_groups"] += int(not any(weights))
        stats["groups_changed_by_annotations"] += int(changed_signal(weights, advantages(correctness)))
        stats["reward_sum"] += sum(scores)
        stats["correctness_sum"] += sum(correctness)
        stats["groups"] += 1
        stats["rollouts"] += len(answers)
    norm, stats["optimizer_updates"] = update_samples(args, actor, optimizer, params, samples, tokens)
    stats["verifier_calls"] = 0
    return dict(grade_sums=dict(stats), grad_norm=norm, generated_tokens=tokens,
                reward_mean=stats["reward_sum"] / stats["rollouts"])


def manifest(args, box_hash, versions):
    weights = args.sft / "adapter_model.safetensors"
    if not weights.exists():
        weights = args.sft / "adapter_model.bin"
    files = ("cycle_comparison.py", "cycle_box_grpo.py", "cycle_optimization.py", "cycle_box_targets.py",
             "morphology_grpo.py", "morphology_data.py", "morphology_rewards.py", "train_policy.py",
             "multidomain_grpo_data.py", "md_realiad.py", "md_vision.py")
    return dict(args={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                data_sha256=file_hash(args.data), morphology_data_sha256=file_hash(args.morphology_data),
                box_manifest_sha256=box_hash, sft_config_sha256=file_hash(args.sft / "adapter_config.json"),
                sft_weights_sha256=file_hash(weights), versions=versions,
                code={f: file_hash(Path(__file__).with_name(f)) for f in files})


def run(args, rows, box_hash):
    import torch
    import peft
    import transformers
    from transformers import AutoProcessor, GenerationConfig, set_seed
    from train_policy import checkpoint, create_actor, write_json
    from cycle_box_grpo import group_step

    versions = [str(torch.__version__), transformers.__version__, peft.__version__]
    settings = manifest(args, box_hash, versions)
    record = args.out / "run.json"
    if record.is_file():
        if json.loads(record.read_text(encoding="utf-8")) != settings:
            raise ValueError(f"Incompatible configuration, inputs or code: {args.out}")
    else:
        if any(p.name != "train.lock" for p in args.out.iterdir()):
            raise ValueError(f"Output without training provenance: {args.out}")
        write_json(record, settings)
    final = args.out / "final"
    if (final / "adapter_config.json").is_file() and (final / "adapter_model.safetensors").is_file():
        print("Already complete:", final, flush=True)
        return
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise ValueError("Select one visible CUDA GPU supporting bfloat16")
    last = max((p for p in args.out.glob("checkpoint-*") if (p / "trainer.pt").is_file()), default=None)
    set_seed(args.seed)
    actor = create_actor(args, last or args.sft).eval()
    processor = AutoProcessor.from_pretrained(args.base, local_files_only=True, max_pixels=args.max_pixels)
    processor.image_processor.size = dict(processor.image_processor.size, longest_edge=args.max_pixels)
    named = [(n, p) for n, p in actor.named_parameters() if p.requires_grad]
    if not named or any(".lora_" not in n for n, _ in named):
        raise ValueError("Expected only trainable LoRA weights")
    params = [p for _, p in named]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0)
    sampling = GenerationConfig(eos_token_id=actor.generation_config.eos_token_id,
                                pad_token_id=processor.tokenizer.pad_token_id, num_beams=1, use_cache=True,
                                do_sample=True, temperature=1.0, top_p=1.0, top_k=0,
                                max_new_tokens=args.max_new_tokens)
    start, updates = 0, 0
    set_seed(args.seed)
    if last:
        state = torch.load(last / "trainer.pt", map_location="cpu", weights_only=True)
        optimizer.load_state_dict(state["optimizer"])
        start, updates = state["step"], state["updates"]
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        random.setstate(state["python_rng"])
    print(f"{args.mode} | {torch.cuda.get_device_name(0)} | {len(rows)} targets | {start}/{args.steps}", flush=True)
    metrics = args.out / "metrics"
    metrics.mkdir(exist_ok=True)
    previous_epoch, order = -1, []
    train_step = group_step if args.mode == BOX else annotation_step
    for step in range(start+1, args.steps+1):
        batch = []
        for offset in range((step-1)*args.prompts_per_step, step*args.prompts_per_step):
            epoch, index = divmod(offset, len(rows))
            if epoch != previous_epoch:
                order = list(range(len(rows)))
                random.Random(args.seed + epoch).shuffle(order)
                previous_epoch = epoch
            batch.append(rows[order[index]])
        started = time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        result = train_step(args, actor, processor, batch, optimizer, params, sampling, None)
        updates += result["grade_sums"].get("optimizer_updates", 0)
        result.update(step=step, total_updates=updates, seconds=time.monotonic()-started,
                      peak_cuda_bytes=torch.cuda.max_memory_allocated())
        write_json(metrics / f"{step:07d}.json", result)
        print(json.dumps(result), flush=True)
        if step % args.save_every == 0 or step == args.steps:
            checkpoint(args.out / f"checkpoint-{step:07d}", actor, optimizer, step, updates, 0)
    totals = Counter()
    tokens = seconds = peak = 0
    for step in range(1, args.steps+1):
        result = json.loads((metrics / f"{step:07d}.json").read_text(encoding="utf-8"))
        totals.update(result["grade_sums"])
        tokens += result["generated_tokens"]
        seconds += result["seconds"]
        peak = max(peak, result["peak_cuda_bytes"])
    write_json(args.out / "diagnostics.json", dict(totals, generated_tokens=tokens,
                                                    training_step_seconds=seconds, peak_cuda_bytes=peak))
    if not updates:
        raise ValueError(f"No optimizer updates; inspect {args.out / 'diagnostics.json'} for flat rewards")
    checkpoint(final, actor)
    print("Final adapter:", final, flush=True)


if __name__ == "__main__":
    args = options()
    rows = read_pairs(args)
    box_hash = attach_targets(rows, args.image_root) if args.mode == BOX else None
    print("Verified target examples:", dict(Counter(r["source"] for r in rows)), flush=True)
    if not args.check_data:
        import fcntl
        args.out.mkdir(parents=True, exist_ok=True)
        with (args.out / "train.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run(args, rows, box_hash)
