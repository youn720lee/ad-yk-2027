"""Summarize training progress, MMAD evaluation counts and comparison tables (read-only)."""
import argparse
import csv
import json
import os
import sqlite3
from collections import Counter
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--root", type=Path,
                    default=Path(os.environ.get("AD_YK_PROJECT_ROOT") or Path(__file__).resolve().parent / ".." / ".."),
                    help="Project root containing runs/ (default: two levels above this file)")
parser.add_argument("--cap", default=os.environ.get("MD_PER_SOURCE", "1000"))
parser.add_argument("--steps", default=os.environ.get("MD_GRPO_STEPS", "128"))
parser.add_argument("--seed", default=os.environ.get("MD_GRPO_SEED", "17"))
args = parser.parse_args()
os.chdir(args.root)
SUFFIX = "cap%s-steps%s-seed%s-v1" % (args.cap, args.steps, args.seed)
R = Path("runs")
BASE = R / "mmad-full-qwen3vl8b-1shot-v1"
SFT = R / ("multidomain-sft-cap%s-seed17-v1" % args.cap)
LEG = R / ("multidomain-grpo-" + SUFFIX)
MORPH = R / ("morphology-grpo-" + SUFFIX)
OUT = R / ("cycle-comparison-" + SUFFIX)
ARMS = [("morphology-correctness-grpo", MORPH), ("morphology-annotation-grpo", OUT),
        ("morphology-cycle-grpo", MORPH), ("cyclegrpo-box", OUT)]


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


section("data counts")
for path in (SFT / "data" / "counts.json", MORPH / "data" / "counts.json"):
    try:
        print(path, json.dumps(json.loads(path.read_text(encoding="utf-8")), ensure_ascii=False))
    except Exception as error:
        print(path, "unavailable:", error)

section("training per arm (%s steps expected)" % args.steps)
for arm, root in ARMS:
    d = root / arm
    files = sorted((d / "metrics").glob("*.json")) if (d / "metrics").is_dir() else []
    saved = sorted(p.name for p in d.glob("checkpoint-*"))
    print("[%s] dir=%s steps_logged=%d last_checkpoint=%s final=%s diagnostics=%s" % (
        arm, d.is_dir(), len(files), saved[-1] if saved else "-",
        (d / "final" / "adapter_model.safetensors").is_file(), (d / "diagnostics.json").is_file()))
    rows = []
    for path in files:
        try:
            rows.append(json.loads(path.read_text(encoding="utf-8")))
        except Exception as error:
            print("  unreadable", path.name, error)
    if not rows:
        continue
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
    if "seconds" in rows[-1]:
        print("  training hours         :", round(sum(row.get("seconds", 0.0) for row in rows) / 3600, 2))
    print("  totals:", json.dumps({k: round(v, 2) if isinstance(v, float) else v for k, v in sorted(totals.items())}))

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
