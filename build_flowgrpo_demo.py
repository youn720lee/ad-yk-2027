#!/usr/bin/env python3
"""Build an offline correct-case demo from a completed Exp C Direct evaluation.

Run from the B300 project root. Only the Python standard library is needed.
"""
import argparse
import base64
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
from contextlib import closing

ROOT = Path("runs/flowreg-v3/shared-evidence")
ANNOTATION = Path("data/mmad/official-20261022/mmad.json")
IMAGES = Path("data/mmad/images")
TEMPLATE = Path(__file__).with_name("flowgrpo_demo_template.html")
OUTPUT = Path("Cascaded-FlowGRPO_ExpC_Visual.html")
DIGEST = "c219c6b0c8794c017519d398374b72522fe18649d0fbac1bc0c563501de08143"
TASKS = {
    "AD": "Anomaly Detection", "DL": "Defect Localization",
    "DC": "Defect Classification", "DD": "Defect Description",
    "DA": "Defect Analysis", "OC": "Object Classification", "OA": "Object Analysis",
}
CODES = {v: k for k, v in TASKS.items()}
CODES.update({"Object Details": "OA", "Object Structure": "OA"})
# Prefer concise questions with Korean translations in the UI. No predicted answers here.
PREFERRED = {1: [50, 54, 0, 1, 2, 4, 5, 6], 4: [0, 1, 4, 5, 8], 2: [1, 3, 5], 3: [0, 1, 6]}
ANSWER = re.compile(r"^(?:(?i:answer)\s*:\s*)?\(?([A-E])(?:\s*$|[.):])")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def check_run(folder):
    require(re.fullmatch("[a-f0-9]{12}", folder.name), "invalid run ID")
    tag = read(folder / "C/checkpoint_provenance.json")["tags"]["best_direct"]
    require(type(tag["step"]) is int and tag["step"] > 0, "Step 0 is pre-GRPO or step is invalid")
    weights = tag["flowreg_weights_sha256"]
    require(re.fullmatch("[a-f0-9]{64}", weights), "invalid checkpoint digest")
    out = folder / "mmad/C-direct"
    receipt = read(out / "evaluation_receipt.json")
    expected = dict(mode="flowreg", template="random", thinking=False, max_pixels=1003520,
                    completed_images=8366, completed_qas=39670, annotation_sha256=DIGEST,
                    flowreg_weights_sha256=weights)
    for key, value in expected.items():
        require(receipt.get(key) == value, f"receipt or checkpoint mismatch ({key})")
    require(float(receipt.get("adaptive_think_margin", 0)) <= 0, "expected Direct decoding")
    checkpoint = str(receipt.get("flowreg_path", "")).rstrip("/")
    require(checkpoint.endswith(f"/{folder.name}/C/best_direct"), "unexpected checkpoint")
    run = folder / "C/run.json"
    if run.exists():
        args = read(run).get("args", {})
        require(not args.get("mixed_rl") and args.get("cascade_rl") is not False,
                "not Cascaded GRPO")
    require((out / "predictions.jsonl").is_file(), "missing predictions.jsonl")
    return out, tag


def select_run(run_id):
    if run_id:
        require(re.fullmatch("[a-f0-9]{12}", run_id), "expected a 12-character run ID")
        return check_run(ROOT / run_id)
    eligible = []
    for receipt in sorted(ROOT.glob("*/mmad/C-direct/evaluation_receipt.json")):
        folder = receipt.parents[2]
        try:
            eligible.append(check_run(folder))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            print("SKIP", folder.name, exc)
    require(eligible, f"No eligible Exp C Direct results in {ROOT}/*/mmad/C-direct/")
    ids = ", ".join(out.parents[1].name for out, _ in eligible)
    require(len(eligible) == 1, f"Select one run with --run ID. Eligible IDs: {ids}")
    return eligible[0]


def load_db(out, tag):
    path = out / "answers.sqlite"
    if not path.exists():
        return None
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        row = db.execute("SELECT value FROM settings").fetchone()
        require(row, "missing DB settings")
        cfg = json.loads(row[0])
        require(cfg.get("flowreg_weights_sha256") == tag["flowreg_weights_sha256"]
                and cfg.get("template") == "random" and cfg.get("annotation_sha256") == DIGEST,
                "DB settings mismatch")
        rows = db.execute("SELECT image,idx,ref,gold,pred,raw FROM answers WHERE image LIKE 'VisA/pcb%'")
        return {(k, i): (ref, gold, pred, raw) for k, i, ref, gold, pred, raw in rows}


def candidate(row, entry, db):
    key, idx = row["image"], row["idx"]
    q = entry["conversation"][idx]
    code = CODES[q["type"]]
    ref = (entry.get("random_templates") or entry.get("similar_templates"))[0]
    require(row["ref"] == ref and row["gold"] == q["Answer"] and CODES.get(row["task"]) == code,
            f"Question mismatch: {key} #{idx}")
    pred = row["pred"]
    match = ANSWER.match(str(row.get("raw", "")).strip())
    if (not match or match[1] != pred or pred != row["gold"] or pred not in q["Options"]
            or row.get("correct", True) is not True):
        return None
    if db is not None:
        require(db.get((key, idx)) == (ref, row["gold"], pred, row["raw"]), "JSONL / DB mismatch")
    # Use defective PCBs for AD and the Object Details subtype for OA.
    if (code == "OA" and q["type"] != "Object Details") or (code == "AD" and "/good/" in key):
        return None
    require(re.fullmatch(r"VisA/pcb[1-4]/test/(?:good|bad)/\d+\.JPG", key, re.I)
            and re.fullmatch(r"VisA/pcb[1-4]/train/good/\d+\.JPG", ref, re.I), "unexpected PCB path")
    if not (IMAGES / key).is_file() or not (IMAGES / ref).is_file():
        return None
    return dict(t=code, image=key, idx=idx, ref=ref, task=q["type"], q=q["Question"],
                en=q["Options"], pred=pred, gold=row["gold"], raw=row["raw"].strip())


def collect(out, annotation, db):
    pool, seen = defaultdict(list), set()
    with (out / "predictions.jsonl").open(encoding="utf-8") as records:
        for row in map(json.loads, filter(str.strip, records)):
            key, idx = row["image"], row["idx"]
            require(key in annotation and type(idx) is int and (key, idx) not in seen
                    and 0 <= idx < len(annotation[key]["conversation"]), "unknown or repeated question")
            seen.add((key, idx))
            if key.startswith("VisA/pcb"):
                example = candidate(row, annotation[key], db)
                if example:
                    pool[example["t"]].append(example)
    require(len(seen) == 39670 and len({key for key, _ in seen}) == 8366, "incomplete evaluation")
    return pool


def choose(pool):
    coverage = defaultdict(set)
    for code, rows in pool.items():
        for row in rows:
            coverage[row["image"], row["ref"]].add(code)

    def rank(a):
        key = a["image"]
        number = int(Path(key).stem)
        order = [11, 13] if "/good/" in key else PREFERRED[int(key.split("/")[1][-1])]
        # Rank image pairs identically across tasks. Never use another image's
        # localization to illustrate a classification or an appearance answer.
        return (-len(coverage[key, a["ref"]]), order.index(number) if number in order else 100,
                key, a["ref"], a["idx"])

    items = []
    for code in TASKS:
        chosen = set()
        for board in (1, 4):
            opts = [a for a in pool.get(code, []) if a["image"] not in chosen]
            if not opts:
                break
            example = min(opts, key=lambda a: (not a["image"].startswith(f"VisA/pcb{board}/"), rank(a)))
            chosen.add(example["image"])
            items.append(example)
        require(chosen, f"No validated PCB example for {code}. Check predictions.jsonl, images and raw answers.")
    return items


def render(items, run_id, tag):
    images = {}
    for a in items:
        for key in (a["ref"], a["image"]):
            if key in images:
                continue
            data = (IMAGES / key).read_bytes()
            require(data.startswith(b"\xff\xd8\xff"), f"Expected JPEG: {key}")
            images[key] = "data:image/jpeg;base64," + base64.b64encode(data).decode("ascii")
        print(a["t"], a["image"], a["idx"], "pred", a["pred"], "gold", a["gold"])
    meta = dict(run=run_id, step=tag["step"], weights=tag["flowreg_weights_sha256"],
                template="random", mode="C-direct", n=39670, annotation=DIGEST)
    payload = json.dumps(dict(meta=meta, q=items, images=images), ensure_ascii=False, separators=(",", ":"))
    template = TEMPLATE.read_text(encoding="utf-8")
    require(template.count("__DATA__") == 1, "invalid HTML template")
    return template.replace("__DATA__", payload.replace("<", r"\u003c"))


def save(dst, body, run_id, step):
    # Avoid overwriting a demo from another checkpoint. Re-running is idempotent.
    for path in (dst, dst.with_name(f"{dst.stem}_{run_id}_{step}{dst.suffix}")):
        if path.exists():
            if path.read_text(encoding="utf-8") == body:
                return path
            continue
        with path.open("x", encoding="utf-8", newline="\n") as f:
            f.write(body)
        return path
    raise ValueError("Existing outputs differ. Use --out with a new filename.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default=os.getenv("FLOW_RUN"), help="12-character Stage 1 run ID")
    parser.add_argument("--out", type=Path, default=OUTPUT, help="Standalone HTML path")
    args = parser.parse_args()
    out, tag = select_run(args.run)
    run_id = out.parents[1].name
    print("Exp C", run_id, "best_direct Step", tag["step"])
    ann = ANNOTATION.read_bytes()
    require(hashlib.sha256(ann).hexdigest() == DIGEST, "official MMAD annotation checksum mismatch")
    items = choose(collect(out, json.loads(ann), load_db(out, tag)))
    path = save(args.out, render(items, run_id, tag), run_id, tag["step"])
    print("HTML:", path.resolve(), len(items), "verified answers from all seven tasks")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, OSError, TypeError, IndexError, sqlite3.Error) as exc:
        raise SystemExit(f"Demo export stopped: {exc}") from exc
