#!/usr/bin/env python3
"""Build an offline correct-case demo from a completed Exp C Direct evaluation.

Run from the B300 project root. All anomaly examples must pass GT mask screening.
"""
import argparse
import base64
from collections import defaultdict
import hashlib
from itertools import zip_longest
import json
import os
from pathlib import Path
import re
import sqlite3
from contextlib import closing

ROOT = Path("runs/flowreg-v3/shared-evidence")
PATCH_ROOT = ROOT.parent / "patch-contribution"
ANNOTATION = Path("data/mmad/official-20261022/mmad.json")
IMAGES = Path("data/mmad/images")
TEMPLATE = Path(__file__).with_name("flowgrpo_demo_template.html")
OUTPUT = Path("Cascaded-FlowGRPO_ExpC_GT.html")
DIGEST = "c219c6b0c8794c017519d398374b72522fe18649d0fbac1bc0c563501de08143"
TASKS = {
    "AD": "Anomaly Detection", "DL": "Defect Localization",
    "DC": "Defect Classification", "DD": "Defect Description",
    "DA": "Defect Analysis", "OC": "Object Classification", "OA": "Object Analysis",
}
CODES = {v: k for k, v in TASKS.items()}
CODES.update({"Object Details": "OA", "Object Structure": "OA"})
# Different product families make it possible to see the change of task at a glance.
PRODUCTS = {
    "AD": ("pcb1", "macaroni2"), "DL": ("candle", "cashew"),
    "DC": ("pcb2", "pipe_fryum"), "DD": ("chewinggum", "fryum"),
    "DA": ("pcb4", "pcb1"), "OC": ("pcb3", "capsules"),
    "OA": ("capsules", "macaroni1"),
}
PREFERRED = {"candle": [94, 69, 67, 0, 1, 2], "chewinggum": [43, 49, 50, 0, 1, 2],
             "cashew": [36, 41, 89, 0, 1, 2], "pcb1": [50, 54, 0, 1, 2, 4, 5, 6], "pcb4": [0, 1, 4, 5, 8],
             "pcb2": [1, 3, 5], "pcb3": [0, 1, 6]}
ANSWER = re.compile(r"^(?:(?i:answer)\s*:\s*)?\(?([A-E])(?:\s*$|[.):])")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def check_run(folder):
    require(folder.name == PATCH_ROOT.name or re.fullmatch("[a-f0-9]{12}", folder.name), "invalid run ID")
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
        rows = db.execute("SELECT image,idx,ref,gold,pred,raw FROM answers WHERE image LIKE 'VisA/%'")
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
    # A stand-alone caption must be intelligible without the other choices.
    if code == "OA" and q["type"] != "Object Details":
        return None
    if re.search(r"all of the above|none of the above|both [a-e] and [a-e]", q["Options"][pred], re.I):
        return None
    require(re.fullmatch(r"VisA/[a-z0-9_]+/test/(?:good|bad)/\d+\.JPG", key, re.I)
            and re.fullmatch(r"VisA/[a-z0-9_]+/train/good/\d+\.JPG", ref, re.I), "unexpected VisA path")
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
            if key.startswith("VisA/"):
                example = candidate(row, annotation[key], db)
                if example:
                    pool[example["t"]].append(example)
    require(len(seen) == 39670 and len({key for key, _ in seen}) == 8366, "incomplete evaluation")
    return pool


def product(row):
    return row["image"].split("/")[1]


def choose(pool, verify=None, per_task=2):
    """Two passes. First seek distinct products, then distinct recorded photo pairs."""
    chosen = {code: [] for code in TASKS}
    used_photos, used_products = set(), set()
    for round_no in range(per_task):
        def rank(a):
            key, category = a["image"], product(a)
            number = int(Path(key).stem)
            order = [11, 13, 16] if "/good/" in key else PREFERRED.get(category, [0, 1, 2, 3, 4, 5])
            same_product = any(product(prev) == category for prev in chosen[a["t"]])
            wrong_side = a["t"] == "AD" and ("/good/" in key) != bool(round_no)
            return (same_product, wrong_side, category != PRODUCTS[a["t"]][round_no],
                    category in used_products, order.index(number) if number in order else 100,
                    len(a["q"]) + len(a["en"][a["pred"]]), key, a["idx"])

        candidates = {}
        for code in TASKS:
            options = [a for a in pool.get(code, [])
                       if a["image"] not in used_photos and a["ref"] not in used_photos]
            if verify is not None and code == "AD" and not round_no:
                options = [a for a in options if "/test/bad/" in a["image"]]
            ranked = sorted(options, key=rank)
            # Try different products before running through the entire same class.
            buckets = defaultdict(list)
            for row in ranked:
                buckets[product(row)].append(row)
            candidates[code] = [row for group in zip_longest(*buckets.values()) for row in group
                                if row is not None]
            if not round_no:
                require(options, f"No validated VisA example for {code}. Check the recorded answers and photos.")

        def assign(key_fn):
            # Each official image has one fixed Random reference. An augmenting
            # path lets a scarce task use an image a more flexible task could skip.
            owners = {}

            def place(code, seen):
                for a in candidates[code]:
                    key = key_fn(a)
                    if key in seen:
                        continue
                    seen.add(key)
                    if key not in owners or place(owners[key]["t"], seen):
                        owners[key] = a
                        return True
                return False

            for code in sorted(TASKS, key=lambda t: len(candidates[t])):
                place(code, set())
            return list(owners.values())

        while True:
            selection = assign(product)
            if len(selection) != len(TASKS):
                selection = assign(lambda r: r["ref"])
            if not round_no and len(selection) < len(TASKS):
                missing = sorted(set(TASKS) - {row["t"] for row in selection})
                raise ValueError(f"No distinct, GT-verified set for {missing}. No HTML written.")
            if verify is None:
                break
            failed = [a for a in selection if not verify(a)]
            if not failed:
                break
            for rejected in failed:
                candidates[rejected["t"]].remove(rejected)
        for a in selection:
            require(not used_photos.intersection((a["image"], a["ref"])), "Repeated input image")
            chosen[a["t"]].append(a)
            used_photos.update((a["image"], a["ref"]))
            used_products.add(product(a))
        if not round_no:
            require(all(chosen.values()), "No distinct, correct set for all seven tasks")
    return [a for group in chosen.values() for a in group]


def add_details(items, pool, verify=None):
    """Use a separate verified answer only for the exact same two input photos."""
    matching = {(a["image"], a["ref"], a["t"]): a
                for code in ("DL", "DC") for a in pool.get(code, [])}
    for a in items:
        if a["t"] not in ("AD", "DL", "DC", "DD", "DA") or "/test/bad/" not in a["image"]:
            continue
        for code in ("DL", "DC"):
            if code == a["t"]:
                continue
            row = matching.get((a["image"], a["ref"], code))
            if row is not None and (verify is None or verify(row)):
                a["detail"] = {k: row[k] for k in
                               ("image", "ref", "t", "idx", "q", "en", "gold", "pred", "raw")}
                break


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
    meta = dict(screen="visa-gt-v1", run=run_id, step=tag["step"], weights=tag["flowreg_weights_sha256"],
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
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--run", default=os.getenv("FLOW_RUN"), help="12-character Stage 1 run ID")
    source.add_argument("--patch-contribution", action="store_true", help=f"Use Exp C from {PATCH_ROOT}")
    parser.add_argument("--out", type=Path, help="Standalone HTML path")
    parser.add_argument("--heatmaps", action="store_true", help=argparse.SUPPRESS)  # compatibility
    parser.add_argument("--gt-root", type=Path, default=os.getenv("VISA_GT_ROOT"),
                        help="Optional VisA root (MMAD or original Data/Masks/Anomaly layout)")
    parser.add_argument("--per-task", type=int, choices=(1, 2), default=2, help="Max verified cases per task")
    parser.add_argument("--check-masks", action="store_true", help="Check local mask paths without GPU replay")
    args = parser.parse_args()
    out, tag = check_run(PATCH_ROOT) if args.patch_contribution else select_run(args.run)
    run_id = out.parents[1].name
    print("Exp C", run_id, "best_direct Step", tag["step"])
    ann = ANNOTATION.read_bytes()
    require(hashlib.sha256(ann).hexdigest() == DIGEST, "official MMAD annotation checksum mismatch")
    annotation = json.loads(ann)
    pool = collect(out, annotation, load_db(out, tag))
    from flowgrpo_demo_gt import eligible_pool, Screen
    eligible, masks = eligible_pool(pool, annotation, IMAGES, args.gt_root)
    if args.check_masks:
        print("Mask path check only. No model run or HTML export.")
        return
    from flowgrpo_demo_maps import make_replayer
    verify = Screen(make_replayer(out.parents[1], annotation, IMAGES), masks, IMAGES)
    try:
        items = choose(eligible, verify=verify, per_task=args.per_task)
        add_details(items, eligible, verify=verify)
    finally:
        print(f"Screening: {dict(verify.counts)} | exclusions: {dict(verify.reasons)}")
    for a in items:
        require(a.get("map"), "missing Heatmap")
        if "/test/bad/" in a["image"]:
            require(a.get("gt") and a.get("bbox"), "missing verified BBox")
            g = a["gt"]
            print(f"PASS {a['t']} {a['image']} BBox IoU {g['box_iou']:.3f} "
                  f"GT coverage {g['coverage']:.1%} peak in GT")
    print("GT-screened defects:", sum("gt" in a for a in items), "| Heatmaps:", len(items))
    default = OUTPUT.with_stem(OUTPUT.stem + "_patch-contribution") if args.patch_contribution else OUTPUT
    path = save(args.out or default, render(items, run_id, tag), run_id, tag["step"])
    print("HTML:", path.resolve(), len(items), "verified answers from all seven tasks")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, OSError, TypeError, IndexError, sqlite3.Error, RuntimeError, ImportError) as exc:
        raise SystemExit(f"Demo export stopped: {exc}") from exc
