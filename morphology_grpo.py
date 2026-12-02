"""Train two matched morphology-description GRPO arms from one multi-domain SFT adapter."""
import argparse
from collections import Counter
from functools import lru_cache
import json
import math
from pathlib import Path
import random
import re

from evaluate_adapter import file_hash
from md_realiad import PART_VIEW
from multidomain_grpo_data import read_training_rows
from morphology_rewards import reference_completion, response_instruction, score_morphology


CONTROL = "morphology-correctness-grpo"
CYCLE = "morphology-cycle-grpo"


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=[CONTROL, CYCLE])
    for name in ("base", "sft", "data", "image-root", "morphology-data", "out"):
        parser.add_argument("--" + name, type=lambda p: Path(p).resolve(), required=True)
    for name, default in (("steps", 128), ("prompts-per-step", 2), ("group-size", 8),
                          ("rollout-chunk", 2), ("ppo-epochs", 2), ("save-every", 16),
                          ("max-new-tokens", 160), ("max-pixels", 1048576)):
        parser.add_argument("--" + name, type=int, default=default)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument("--check-data", action="store_true")
    args = parser.parse_args()
    if (min(args.steps, args.prompts_per_step, args.rollout_chunk, args.ppo_epochs,
            args.save_every, args.max_new_tokens) < 1 or args.group_size < 2 or args.max_pixels < 4096
            or not math.isfinite(args.lr) or args.lr <= 0):
        parser.error("Invalid GRPO batch size, step count, pixel budget or learning rate")
    if args.out == args.sft or args.sft in args.out.parents or args.out in args.sft.parents:
        parser.error("Use a separate output directory for the new adapter")
    return args


def read_pairs(args):
    cohort = {Path(r["image"]).resolve(): r for r in read_training_rows(args.data, args.image_root, args.sft)}
    parent = args.morphology_data.parent
    receipt = json.loads((parent / "counts.json").read_text(encoding="utf-8"))
    if (file_hash(args.morphology_data) != receipt["train_sha256"]
            or file_hash(args.data) != receipt["sft_manifest_sha256"]):
        raise ValueError("Morphology pairs do not match the preparation record or SFT manifest")
    with args.morphology_data.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    if not rows or len(rows) != receipt["paired_examples"]:
        raise ValueError("No training pairs. Inspect morphology data/counts.json")
    hashes = {}
    for row in rows:
        candidates = row["candidates"]
        t = row["target_index"]
        if row["split"] != "train" or type(t) is not int or t not in (0, 1) or len(candidates) != 2:
            raise ValueError("Expected a two-candidate retrieval problem")
        if Path(row["image"]).resolve() != Path(candidates[t]["image"]).resolve():
            raise ValueError("Actor crop differs from retrieval target")
        members = []
        for item in candidates:
            path = Path(item["image"]).resolve()
            if not path.is_relative_to((parent / "patches").resolve()):
                raise ValueError(f"Patch outside prepared dataset: {path}")
            if path not in hashes:
                hashes[path] = file_hash(path)
            if hashes[path] != item["image_sha256"]:
                raise ValueError(f"Patch contents changed: {path}")
            raw = cohort.get(Path(item["original_image"]).resolve())
            if (raw is None or not raw["boxes"] or raw["source"] != row["source"]
                    or raw["category"] != row["category"] or raw["group"] != item["group"]):
                raise ValueError("Candidate is outside the audited SFT positive training cohort")
            if raw["source"] == "realiad":
                view = PART_VIEW.match(Path(raw["image"]).stem)
                if view is None or view[2] != row["view"]:
                    raise ValueError("Real-IAD candidates must have the same camera view")
            members.append(raw)
        left, right = members
        if (left["category"] != right["category"] or left["group"] == right["group"]
                or candidates[0]["attributes"] == candidates[1]["attributes"]):
            raise ValueError("Expected contrasting morphology on two different matched products")
        gold = score_morphology(reference_completion(row), row)
        if gold["correctness"] != 1 or gold["cycle"] != 1:
            raise ValueError(f"Reference description cannot distinguish this pair: {row['image']}")
    return rows


def image_prompt(processor, paths, text):
    # Keep filenames and dataset metadata out of the serialized conversation.
    from PIL import Image
    images = []
    for path in paths:
        with Image.open(path) as photo:
            images.append(photo.convert("RGB"))
    content = [{"type": "image"} for _ in images] + [{"type": "text", "text": text}]
    prompt = processor.apply_chat_template([{"role": "user", "content": content}],
                                           tokenize=False, add_generation_prompt=True)
    return processor(text=[prompt], images=images, return_tensors="pt").to("cuda:0")


def frozen_choice(actor, processor, verifying, paths, description):
    import torch
    text = ("Which of these two inspection patches better matches the description of the defect? "
            "A is the first image and B is the second. If both match equally or neither fits, "
            "reply X. Return only A, B or X.\nDescription: " + description)
    inputs = image_prompt(processor, paths, text)
    with torch.inference_mode(), actor.disable_adapter():
        output = actor.generate(**inputs, generation_config=verifying, use_model_defaults=False)
    tail = output[0, inputs["input_ids"].shape[1]:]
    answer = processor.decode(tail, skip_special_tokens=True).strip()
    match = re.fullmatch(r"([ABX])[.!]?", answer, re.I)
    return match[1].upper() if match else "X"


def retrieve_both_orders(candidates, target_index, description, choose):
    paths = [item["image"] for item in candidates]
    first = choose(paths, description)
    second = choose(paths[::-1], description)
    return first == "AB"[target_index] and second == "BA"[target_index]


def combine_scores(mode, grade, visual_match):
    if mode == CONTROL:
        return grade["correctness"]
    return (grade["correctness"] + float(grade["cycle"] > 0 and visual_match)) / 2


def advantages(rewards):
    mean = sum(rewards) / len(rewards)
    std = math.sqrt(sum((value - mean) ** 2 for value in rewards) / len(rewards))
    return [(r - mean) / (std + 1e-6) for r in rewards] if std else [0.0] * len(rewards)


def changed_signal(weights, reference):
    # Group-relative credit is unchanged if the two centered vectors differ only in scale.
    a = math.hypot(*weights)
    b = math.hypot(*reference)
    if not a or not b:
        return bool(a) != bool(b)
    return any(abs(x/a - y/b) > 1e-6 for x, y in zip(weights, reference))


def group_step(args, actor, processor, rows, optimizer, params, sampling, verifying):
    import torch
    from train_policy import generate, logprobs, optimize

    samples, stats = [], Counter()
    total_tokens = 0
    for row in rows:
        inputs = image_prompt(processor, [row["image"]], response_instruction(row["type_options"]))
        answers = generate(actor, inputs, sampling, args.group_size, args.rollout_chunk)

        @lru_cache(maxsize=None)
        def visual_match(description):
            def choose(paths, words):
                return frozen_choice(actor, processor, verifying, paths, words)
            return retrieve_both_orders(row["candidates"], row["target_index"], description, choose)

        rewards, correctness = [], []
        for ids in answers:
            text = processor.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            grade = score_morphology(text, row)
            eligible = grade["cycle"] > 0
            matched = args.mode == CYCLE and eligible and visual_match(grade["canonical_description"])
            rewards.append(combine_scores(args.mode, grade, matched))
            correctness.append(grade["correctness"])
            stats["valid_schema"] += int(grade["schema"])
            stats["correctness_sum"] += grade["correctness"]
            stats["type_graded"] += int(grade["type_graded"])
            stats["type_correct"] += int(grade["type_correct"])
            stats["attribute_accuracy_sum"] += grade["attribute_accuracy"]
            stats["attribute_distinctive"] += int(eligible)
            stats["visual_cycle_correct"] += int(matched)
            stats["rollouts"] += 1
            total_tokens += len(ids)
        weights = advantages(rewards)
        stats["reward_sum"] += sum(rewards)
        stats["groups"] += 1
        stats["flat_groups"] += int(not any(weights))
        stats["verifier_calls"] += 2 * visual_match.cache_info().misses
        if args.mode == CYCLE:
            stats["groups_changed_by_cycle"] += int(changed_signal(weights, advantages(correctness)))
        samples.extend((inputs, ids, weight) for ids, weight in zip(answers, weights) if weight)

    old = []
    grad = 0.0
    for epoch in range(args.ppo_epochs if samples else 0):
        for i, (inputs, ids, weight) in enumerate(samples):
            logp = logprobs(actor, inputs, ids)
            if epoch == 0:
                old.append(logp.detach())
            ratio = (logp - old[i]).exp()
            loss = -torch.minimum(ratio * weight, ratio.clamp(0.80, 1.28) * weight).sum() / total_tokens
            loss.backward()
        grad = optimize(optimizer, params)
        stats["optimizer_updates"] += int(grad > 0)
    return dict(grade_sums=dict(stats), grad_norm=grad, generated_tokens=total_tokens,
                reward_mean=stats["reward_sum"]/stats["rollouts"])


def run(args, rows):
    import peft
    import torch
    import transformers
    from transformers import AutoProcessor, GenerationConfig, set_seed
    from train_policy import checkpoint, create_actor, write_json

    weights = args.sft / "adapter_model.safetensors"
    if not weights.is_file():
        weights = args.sft / "adapter_model.bin"
    settings = dict(args={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                    data_sha256=file_hash(args.data), morphology_data_sha256=file_hash(args.morphology_data),
                    sft_config_sha256=file_hash(args.sft / "adapter_config.json"), sft_weights_sha256=file_hash(weights),
                    versions=[str(torch.__version__), transformers.__version__, peft.__version__],
                    code={name: file_hash(Path(__file__).with_name(name)) for name in (
                        "morphology_grpo.py", "morphology_rewards.py", "morphology_data.py",
                        "multidomain_grpo_data.py", "train_policy.py")})
    run_file = args.out / "run.json"
    if run_file.is_file():
        if json.loads(run_file.read_text(encoding="utf-8")) != settings:
            raise ValueError(f"Settings or data changed. Use a different output directory: {args.out}")
    else:
        if set(p.name for p in args.out.iterdir()) - {"train.lock"}:
            raise ValueError(f"Missing training provenance for existing files: {args.out}")
        write_json(run_file, settings)
    final = args.out / "final"
    if (final / "adapter_config.json").is_file() and (final / "adapter_model.safetensors").is_file():
        print(f"Already complete: {final}", flush=True)
        return
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise ValueError("Select one CUDA device with bfloat16 support")
    last = max((p for p in args.out.glob("checkpoint-*") if (p / "trainer.pt").is_file()), default=None)
    set_seed(args.seed)
    processor = AutoProcessor.from_pretrained(args.base, local_files_only=True, max_pixels=args.max_pixels)
    processor.image_processor.size = dict(processor.image_processor.size, longest_edge=args.max_pixels)
    actor = create_actor(args, last or args.sft).eval()
    params = [p for n, p in actor.named_parameters() if p.requires_grad and ".lora_" in n]
    if not params or len(params) != sum(int(p.requires_grad) for p in actor.parameters()):
        raise ValueError("Expected only trainable LoRA weights")
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0)
    config = dict(eos_token_id=actor.generation_config.eos_token_id, pad_token_id=processor.tokenizer.pad_token_id,
                  num_beams=1, use_cache=True)
    sampling = GenerationConfig(**config, do_sample=True, temperature=1.0, top_p=1.0,
                                top_k=0, max_new_tokens=args.max_new_tokens)
    verifying = GenerationConfig(**config, do_sample=False, max_new_tokens=6)
    start = updates = 0
    set_seed(args.seed)
    if last:
        state = torch.load(last / "trainer.pt", map_location="cpu", weights_only=True)
        optimizer.load_state_dict(state["optimizer"])
        start, updates = state["step"], state["updates"]
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        random.setstate(state["python_rng"])
    print(f"{args.mode} | {torch.cuda.get_device_name(0)} | {len(rows)} pairs | "
          f"starting at {start}/{args.steps}", flush=True)
    metrics_dir = args.out / "metrics"
    metrics_dir.mkdir(exist_ok=True)
    previous_epoch, order = -1, []
    for step in range(start+1, args.steps+1):
        batch = []
        for offset in range((step-1)*args.prompts_per_step, step*args.prompts_per_step):
            epoch, index = divmod(offset, len(rows))
            if epoch != previous_epoch:
                order = list(range(len(rows)))
                random.Random(args.seed + epoch).shuffle(order)
                previous_epoch = epoch
            batch.append(rows[order[index]])
        result = group_step(args, actor, processor, batch, optimizer, params, sampling, verifying)
        updates += result["grade_sums"].get("optimizer_updates", 0)
        result.update(step=step, total_updates=updates)
        write_json(metrics_dir / f"{step:07d}.json", result)
        print(json.dumps(result), flush=True)
        if step % args.save_every == 0 or step == args.steps:
            checkpoint(args.out / f"checkpoint-{step:07d}", actor, optimizer, step, updates, 0)
    totals = Counter()
    for step in range(1, args.steps+1):
        totals.update(json.loads((metrics_dir / f"{step:07d}.json").read_text(encoding="utf-8"))["grade_sums"])
    write_json(args.out / "diagnostics.json", dict(totals))
    if not updates:
        raise ValueError("No optimizer updates. Inspect valid_schema, flat_groups and correctness_sum.")
    if args.mode == CYCLE and not totals["groups_changed_by_cycle"]:
        print("No group received a different relative training signal from the visual cycle.", flush=True)
    checkpoint(final, actor)
    print(f"Final adapter: {final}", flush=True)


if __name__ == "__main__":
    args = options()
    pairs = read_pairs(args)
    print("Verified training pairs by source:", dict(Counter(row["source"] for row in pairs)), flush=True)
    if not args.check_data:
        import fcntl
        args.out.mkdir(parents=True, exist_ok=True)
        with (args.out / "train.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run(args, pairs)
