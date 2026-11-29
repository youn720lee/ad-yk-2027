"""One epoch of multi-domain evidence SFT from local Qwen3-VL-8B-Instruct, on one GPU."""
import argparse
import fcntl
import json
from pathlib import Path
import random

import peft
import torch
import transformers
from transformers import AutoProcessor, set_seed

from task import example, messages
from train_policy import checkpoint, create_actor, digest, logprobs, optimize, write_json


def read_queries(path, root):
    rows, seen = [], set()
    sources = {"vision", "realiad", "mpdd"}
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["source"] not in sources or row["split"] != "train" or row["complete"] is not True:
            raise ValueError(f"Expected a verified external training query: {row['image']}")
        for key in ("image", "ref"):
            if row[key] is None and key == "ref":
                continue
            p = Path(row[key]).resolve()
            if not p.is_relative_to(root / row["source"]) or not p.is_file():
                raise ValueError(f"Unexpected {key} path: {p}")
        if row["image"] in seen or row["image"] == row["ref"]:
            raise ValueError(f"Duplicate query or self-reference: {row['image']}")
        seen.add(row["image"])
        rows.append(row)
    if {r["source"] for r in rows} != sources:
        raise ValueError("The manifest must contain VISION, Real-IAD and MPDD")
    return rows


def sft_batch(model, processor, rows, start, optimizer, params):
    batch = []
    for offset, row in enumerate(rows, start):
        question, options, answer, evidence = example(row, epoch=0)
        direct = offset % 3 == 2
        chat = messages(row, question, options, direct=direct)
        if row["ref"] is None:
            # Remove the normal-reference instruction and its image together.
            chat[0]["content"] = chat[0]["content"][2:]
        x = processor.apply_chat_template(chat, tokenize=True, add_generation_prompt=True,
                                          return_dict=True, return_tensors="pt").to("cuda:0")
        tokens = processor.tokenizer(answer if direct else evidence, add_special_tokens=False)["input_ids"]
        batch.append((x, tokens + [processor.tokenizer.eos_token_id]))
    tokens = sum(len(ids) for _, ids in batch)
    total_loss = 0.0
    for x, ids in batch:
        loss = -logprobs(model, x, ids).sum() / tokens
        loss.backward()
        total_loss += loss.detach().item()
    return total_loss, optimize(optimizer, params)


def train(a):
    report = json.loads(a.data.with_name("counts.json").read_text(encoding="utf-8"))
    manifest_hash = digest(a.data)
    if report["manifest_sha256"]["train"] != manifest_hash:
        raise ValueError(f"Training manifest differs from the preparation audit: {a.data}")
    rows = read_queries(a.data, a.image_root)
    if len(rows) != report["sft_qa"]:
        raise ValueError("Prepared QA count differs from training rows")
    steps = (len(rows) + 1) // 2
    directory = Path(__file__).resolve().parent
    settings = dict(model=str(a.base), manifest_sha256=manifest_hash, examples=len(rows), steps=steps,
                    seed=17, epochs=1, lr=5e-5, prompts_per_update=2, max_pixels=1024**2,
                    versions=[str(torch.__version__), transformers.__version__, peft.__version__],
                    code={p: digest(directory / p) for p in ("multidomain_sft.py", "train_policy.py", "task.py")})
    config = a.out / "run.json"
    if config.exists() and json.loads(config.read_text()) != settings:
        raise SystemExit("Existing adapter settings differ. Choose a new output directory.")
    write_json(config, settings)
    final = a.out / "final"
    if (final / "adapter_config.json").is_file():
        print(f"Already complete: {final}")
        return
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise SystemExit("A CUDA device with bfloat16 support is required.")
    print(f"GPU: {torch.cuda.get_device_name(0)} | {len(rows)} training questions | {steps} updates", flush=True)
    last = max((p for p in a.out.glob("checkpoint-*") if (p / "trainer.pt").is_file()), default=None)
    set_seed(17)
    processor = AutoProcessor.from_pretrained(a.base, local_files_only=True, max_pixels=1024**2)
    processor.image_processor.size = dict(processor.image_processor.size, longest_edge=1024**2)
    model = create_actor(a, last).train()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=5e-5, weight_decay=.01)
    random.Random(17).shuffle(rows)
    start = updates = 0
    if last:
        state = torch.load(last / "trainer.pt", map_location="cpu", weights_only=True)
        optimizer.load_state_dict(state["optimizer"])
        start, updates = state["step"], state["updates"]
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        random.setstate(state["python_rng"])
        print(f"Resuming after {start}/{steps}", flush=True)
    for index in range(start, steps):
        offset = 2 * index
        loss, grad = sft_batch(model, processor, rows[offset:offset+2], offset, optimizer, params)
        updates += int(grad > 0)
        step = index + 1
        print(f"{step}/{steps} loss={loss:.5f} grad_norm={grad:.4f}", flush=True)
        if step % 100 == 0 or step == steps:
            checkpoint(a.out / f"checkpoint-{step:07d}", model, optimizer, step, updates, 0)
    if not updates:
        raise RuntimeError("No optimizer updates were made")
    checkpoint(final, model)
    print(f"Final adapter: {final}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("data", "image-root", "base", "out"):
        p.add_argument("--" + flag, type=Path, required=True)
    args = p.parse_args()
    args.image_root, args.base = args.image_root.resolve(), args.base.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "train.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        train(args)
