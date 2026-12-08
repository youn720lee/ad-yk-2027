"""Summarize training progress, MMAD evaluation counts and comparison tables (read-only)."""
import argparse
import csv
import json
import math
import os
import sqlite3
import time
from collections import Counter
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--root", type=Path,
                    default=Path(os.environ.get("AD_YK_PROJECT_ROOT") or Path(__file__).resolve().parent / ".." / ".."),
                    help="Project root containing runs/ (default: two levels above this file)")
parser.add_argument("--cap", default=os.environ.get("MD_PER_SOURCE", "1000"))
parser.add_argument("--steps", default=os.environ.get("MD_GRPO_STEPS", "128"))
parser.add_argument("--seed", default=os.environ.get("MD_GRPO_SEED", "17"))
parser.add_argument("--lr", default=os.environ.get("MD_GRPO_LR", "1e-6"),
                    help="Learning rate as written for the launcher; 1e-6 is the first comparison")
args = parser.parse_args()
os.chdir(args.root)
# Same folder names as cycle_comparison.sh: only runs away from 1e-6 carry the learning rate.
SUFFIX = "cap%s-steps%s-seed%s%s-v1" % (args.cap, args.steps, args.seed, "" if args.lr == "1e-6" else "-lr" + args.lr)
R = Path("runs")
BASE = R / "mmad-full-qwen3vl8b-1shot-v1"
SFT = R / ("multidomain-sft-cap%s-seed17-v1" % args.cap)
LEG = R / ("multidomain-grpo-" + SUFFIX)
MORPH = R / ("morphology-grpo-" + SUFFIX)
OUT = R / ("cycle-comparison-" + SUFFIX)
ARMS = [("morphology-correctness-grpo", MORPH), ("morphology-annotation-grpo", OUT),
        ("morphology-cycle-grpo", MORPH), ("cyclegrpo-box", OUT)]
STORED = {"F64": "<f8", "F32": "<f4", "F16": "<f2", "BF16": "<u2"}


def section(title):
    print("\n== " + title + " ==")


def quarters(values, n=4):
    k = len(values)
    if k < n:
        return [round(v, 4) for v in values]
    cuts = [round(i * k / n) for i in range(n + 1)]
    return [round(sum(values[a:b]) / (b - a), 4) for a, b in zip(cuts, cuts[1:])]


def ratio(row, top, bottom):
    sums = row.get("grade_sums", {})
    return sums.get(top, 0) / max(1, sums.get(bottom, 0))


def answers(db):
    # immutable=1: take no lock, so an evaluation that is still writing is never disturbed.
    try:
        con = sqlite3.connect(db.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
        try:
            return con.execute("SELECT COUNT(*) FROM answers").fetchone()[0]
        finally:
            con.close()
    except Exception as error:
        return "error: %s" % error


def read_adapter(folder):
    """LoRA tensors of a saved adapter as float64 arrays and the precision they are stored in."""
    import numpy as np
    with (folder / "adapter_model.safetensors").open("rb") as stream:
        header = json.loads(stream.read(int.from_bytes(stream.read(8), "little")))
        body = stream.read()
    tensors, stored = {}, Counter()
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        kind = np.dtype(STORED[meta["dtype"]])
        start, end = meta["data_offsets"]
        count = math.prod(meta["shape"])
        if not 0 <= start <= end <= len(body) or end - start != count * kind.itemsize:
            raise ValueError("%s: stored size does not match shape %s" % (name, meta["shape"]))
        values = np.frombuffer(body, dtype=kind, count=count, offset=start)
        if meta["dtype"] == "BF16":   # the upper half of a float32
            values = (values.astype(np.uint32) << 16).view(np.float32)
        tensors[name] = values.astype(np.float64).reshape(meta["shape"])
        stored[meta["dtype"]] += 1
    return tensors, "+".join(sorted(stored))


def distance(start, folder):
    """How far the adapter in folder is from the SFT adapter it started from: relative size of the
    change in percent, percent of values that differ, largest change and stored precision.
    A sentence instead if the two adapters cannot be compared."""
    import numpy as np
    current, stored = read_adapter(folder)
    if set(current) != set(start) or any(current[k].shape != start[k].shape for k in start):
        return "tensor names or shapes differ from the SFT adapter"
    change = [(current[k] - start[k]).ravel() for k in sorted(start)]
    base = math.sqrt(sum(float(np.dot(v.ravel(), v.ravel())) for v in start.values()))
    moved = math.sqrt(sum(float(np.dot(d, d)) for d in change))
    touched = sum(int(np.count_nonzero(d)) for d in change) / sum(d.size for d in change)
    return 100 * moved / base, 100 * touched, max(float(np.abs(d).max()) for d in change), stored


def movement(measured):
    if isinstance(measured, str):
        return measured
    return "relative change %.4f%%, %.1f%% of values differ, largest change %.2e, stored as %s" % measured


def by_stretch(arm, steps, length, describe, note=None):
    """Means over stretches of `length` steps. A pass through the training pairs is one such
    stretch, in which every pair is seen once. `describe` gives a stretch's name, the number of
    steps planned in it and its last step; `note` adds cells about the adapter saved at that step."""
    stretches = {}
    for step, row in steps:   # by step number, so a missing file cannot shift later steps into another stretch
        stretches.setdefault((step - 1) // length, []).append(row)
    table = []
    for index, part in sorted(stretches.items()):
        sums = Counter()
        for row in part:
            sums.update({k: v for k, v in row.get("grade_sums", {}).items() if isinstance(v, (int, float))})
        rollouts = max(1, sums["rollouts"])
        title, expected, last = describe(index)
        cells = ["%s: %d/%d steps" % (title, len(part), expected),
                 "reward %.4f" % (sum(row.get("reward_mean", 0.0) for row in part) / len(part))]
        if "correctness_sum" in sums:
            cells += ["correctness %.4f" % (sums["correctness_sum"] / rollouts),
                      "type %.4f" % (sums["type_correct"] / max(1, sums["type_graded"])),
                      "attributes %.4f" % (sums["attribute_accuracy_sum"] / rollouts),
                      "valid %.4f" % (sums["valid_schema"] / rollouts),
                      "eligible %.4f" % (sums["attribute_distinctive"] / rollouts)]
        if arm == "morphology-cycle-grpo":   # only this reward asks the frozen verifier
            cells.append("verified %.4f" % (sums["visual_cycle_correct"] / max(1, sums["attribute_distinctive"])))
        if "caption_reward_sum" in sums:
            cells.append("caption IoU %.4f" % (sums["caption_reward_sum"] / max(1, sums["caption_rollouts"])))
        flat = "flat_groups" if "flat_groups" in sums else "flat_caption_groups"
        cells.append("%s %d/%d" % (flat.replace("_", " "), sums[flat], sums["groups"]))
        # Groups in which the extra reward term gave the rollouts a different relative credit.
        cells += ["%s %d" % (key[len("groups_"):].replace("_", " "), sums[key])
                  for key in sorted(sums) if key.startswith("groups_changed_by_")]
        cells += ["updates %d" % sums["optimizer_updates"],
                  "tokens per response %.1f" % (sum(row.get("generated_tokens", 0) for row in part) / rollouts)]
        if note:
            cells += note(last)
        table.append(" | ".join(cells))
    return table


section("data counts")
pairs = 0
for path in (SFT / "data" / "counts.json", MORPH / "data" / "counts.json"):
    try:
        counts = json.loads(path.read_text(encoding="utf-8"))
        pairs = counts.get("paired_examples", pairs)
        print(path, json.dumps(counts, ensure_ascii=False))
    except Exception as error:
        print(path, "unavailable:", error)

try:
    sft_tensors, sft_stored = read_adapter(SFT / "sft" / "final")
    print("SFT adapter: %d tensors, %d values, stored as %s" % (
        len(sft_tensors), sum(v.size for v in sft_tensors.values()), sft_stored))
except Exception as error:
    sft_tensors = None
    print("SFT adapter unavailable:", error)

def report_arm(arm, root):
    d = root / arm
    files = sorted((d / "metrics").glob("*.json")) if (d / "metrics").is_dir() else []
    saved = sorted(p.name for p in d.glob("checkpoint-*"))
    print("[%s] dir=%s steps_logged=%d last_checkpoint=%s final=%s diagnostics=%s" % (
        arm, d.is_dir(), len(files), saved[-1] if saved else "-",
        (d / "final" / "adapter_model.safetensors").is_file(), (d / "diagnostics.json").is_file()))
    steps = []
    for path in files:
        try:
            steps.append((int(path.stem), json.loads(path.read_text(encoding="utf-8"))))
        except Exception as error:
            print("  unreadable", path.name, error)
    rows = [row for _, row in steps]
    settings, per_pass = {}, 0
    try:
        record = json.loads((d / "run.json").read_text(encoding="utf-8"))
        settings = record["args"]
        print("  settings: lr=%s steps=%s prompts_per_step=%s group_size=%s ppo_epochs=%s save_every=%s | versions %s" % (
            settings.get("lr"), settings.get("steps"), settings.get("prompts_per_step"), settings.get("group_size"),
            settings.get("ppo_epochs"), settings.get("save_every"), record.get("versions")))
    except Exception as error:
        if d.is_dir():
            print("  run.json unavailable:", error)
    if pairs:
        per_pass = math.ceil(pairs / max(1, int(settings.get("prompts_per_step", 2))))
    measured = {}

    def weights(name):   # each saved adapter is read once
        if name not in measured:
            try:
                measured[name] = distance(sft_tensors, d / name)
            except Exception as error:
                measured[name] = "unavailable: %s" % error
        return measured[name]

    def vs_sft(step):   # distance from the SFT adapter of the adapter saved at this step, if one was saved
        name = "checkpoint-%07d" % step
        if sft_tensors is None or name not in saved:
            return []
        found = weights(name)
        return ["weights vs SFT " + ("unavailable" if isinstance(found, str) else "%.2f%%" % found[0])]

    # Stretches between saved checkpoints, merged so that a long run prints at most 16 of them.
    between = planned = 0
    try:
        every, planned = int(settings["save_every"]), int(settings["steps"])
        if every > 0 and planned > 0:
            between = every * math.ceil(math.ceil(planned / every) / 16)
    except (KeyError, TypeError, ValueError):
        pass

    def last_step(index, length):   # training stops at the planned step, where the trainer also saves
        first, last = index * length + 1, (index + 1) * length
        return planned if first <= planned < last else last

    def whole_pass(index):   # a pass that training cuts short stays measured against a whole pass
        return "pass %d" % (index + 1), per_pass, last_step(index, per_pass)

    def between_checkpoints(index):
        first, last = index * between + 1, last_step(index, between)
        return "steps %d-%d" % (first, last), last - first + 1, last

    if rows:
        totals = Counter()
        for row in rows:
            totals.update({k: v for k, v in row.get("grade_sums", {}).items() if isinstance(v, (int, float))})
        print("  reward_mean by quarter :", quarters([row.get("reward_mean", 0.0) for row in rows]))
        if "correctness_sum" in totals:
            print("  correctness by quarter :", quarters([ratio(row, "correctness_sum", "rollouts") for row in rows]))
            print("  valid JSON by quarter  :", quarters([ratio(row, "valid_schema", "rollouts") for row in rows]))
        if "caption_reward_sum" in totals:
            print("  caption IoU by quarter :", quarters([ratio(row, "caption_reward_sum", "caption_rollouts") for row in rows]))
        print("  grad_norm by quarter   :", quarters([row.get("grad_norm", 0.0) for row in rows]))
        if per_pass:
            for line in by_stretch(arm, steps, per_pass, whole_pass, vs_sft):
                print("  " + line)
        if between and between != per_pass:
            for line in by_stretch(arm, steps, between, between_checkpoints, vs_sft):
                print("  " + line)
        if "seconds" in rows[-1]:
            print("  training hours         :", round(sum(row.get("seconds", 0.0) for row in rows) / 3600, 2))
        if len(files) > 1:
            first, last = files[0].stat().st_mtime, files[-1].stat().st_mtime
            pace = (last - first) / (len(files) - 1)
            left = max(0, int(settings.get("steps", args.steps)) - len(files))
            print("  pace from file times   : %.1f s per step over %.2f h; %d steps left, about %.1f h; last step written %.0f min ago" % (
                pace, (last - first) / 3600, left, left * pace / 3600, (time.time() - last) / 60))
        print("  totals:", json.dumps({k: round(v, 2) if isinstance(v, float) else v for k, v in sorted(totals.items())}))
    if sft_tensors is not None:
        # Pass boundaries and the newest state show whether training moves the weights at all.
        numbered = [(p, p.rsplit("-", 1)[1]) for p in saved]
        marks = [p for p, number in numbered if per_pass and number.isdigit() and int(number) % per_pass == 0]
        latest = "final" if (d / "final" / "adapter_model.safetensors").is_file() else (saved[-1] if saved else None)
        for name in dict.fromkeys(marks + ([latest] if latest else [])):
            print("  weights vs SFT at %-18s: %s" % (name, movement(weights(name))))


section("training per arm (%s steps expected, learning rate %s)" % (args.steps, args.lr))
for arm, root in ARMS:
    try:
        report_arm(arm, root)
    except Exception as error:   # one unreadable folder must not hide the rest of the report
        print("  [%s] report stopped: %s: %s" % (arm, type(error).__name__, error))

section("MMAD evaluations (39670 answers expected)")
evaluations = [("baseline", BASE), ("sft", SFT / "mmad" / "sft")]
evaluations += [(a, LEG / "mmad" / a) for a in ("grpo", "response-level-box-grpo", "evidence-aware-grpo")]
evaluations += [(a, root / "mmad" / a) for a, root in ARMS]
for name, d in evaluations:
    db = d / "answers.sqlite"
    print("  %-28s answers=%s scores.csv=%s receipt=%s" % (
        name, answers(db) if db.is_file() else "-", (d / "scores.csv").is_file(),
        (d / "evaluation_receipt.json").is_file()))

for path in (LEG / "comparison.csv", MORPH / "comparison.csv", OUT / "comparison.csv",
             OUT / "language-results" / "draft" / "comparison.csv",
             OUT / "language-results" / "reviewed" / "comparison.csv"):
    section(str(path))
    print(path.read_text(encoding="utf-8").strip() if path.is_file() else "(none)")

section("human review of description cases")
review = OUT / "language" / "review.tsv"
if review.is_file():
    with review.open(encoding="utf-8-sig", newline="") as stream:
        print(dict(Counter(row["status"].strip().lower() for row in csv.DictReader(stream, delimiter="\t"))))
else:
    print("(not prepared)")

section("baseline answers.sqlite layout")
try:
    con = sqlite3.connect((BASE / "answers.sqlite").resolve().as_uri() + "?mode=ro", uri=True)
    print("columns:", [(c[1], c[2], c[5]) for c in con.execute("PRAGMA table_info(answers)")])
    cursor = con.execute("SELECT * FROM answers LIMIT 1")
    names = [c[0] for c in cursor.description]
    print("sample :", {k: str(v)[:160] for k, v in zip(names, cursor.fetchone())})
    print("settings keys:", sorted(json.loads(con.execute("SELECT value FROM settings").fetchone()[0])))
    con.close()
except Exception as error:
    print("unavailable:", error)
