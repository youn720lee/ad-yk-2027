"""Check description truth and paraphrase invariance on held-out industrial inspection crops."""
import argparse
from collections import Counter
import csv
import io
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import shutil
import sys
import tempfile

from evaluate_adapter import adapter_files, file_hash
from morphology_data import index_selected, select_region


TEXT_KEYS = ("original", "edit", "paraphrase", "paraphrase_edit")
# Both positive and negative descriptions have the same two linguistic styles.
WORDS = {
    "shape": {
        "compact": ("The defect has a compact shape.", "It spreads about equally along both axes."),
        "elongated": ("The defect has an elongated shape.", "It stretches much more along one axis than the other."),
    },
    "orientation": {
        "horizontal": ("The defect extends horizontally.", "Its long axis runs left to right."),
        "vertical": ("The defect extends vertically.", "Its long axis runs up and down."),
        "diagonal": ("The defect extends diagonally.", "Its long axis runs at a slant across the image."),
    },
}
CHOICES = ("A", "B", "C", "D")
CONDITIONS = (
    ("canonical_vs_edit", "original", "edit", "A"),
    ("paraphrase_vs_edit", "paraphrase", "paraphrase_edit", "A"),
    ("same_meaning_true", "original", "paraphrase", "C"),
    ("same_meaning_false", "edit", "paraphrase_edit", "D"),
)
PROMPT = ("Inspect the visible defect in this image. Which of the following two statements "
          "correctly describes it? Judge each statement against the image.\n"
          "1. {first}\n2. {second}\nA: only statement 1 is correct.\nB: only statement 2 is correct.\n"
          "C: both are correct.\nD: neither is correct.\nAnswer with one letter.")


def stable_hash(data):
    encoded = json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def drafts(facts, ident):
    # Orientation has the more specific observable target when the axis is reliable.
    attr = "orientation" if "orientation" in facts else "shape"
    truth = facts[attr]
    alternatives = [value for value in WORDS[attr] if value != truth]
    false = alternatives[int(ident, 16) % len(alternatives)]
    a, b = WORDS[attr][truth]
    c, d = WORDS[attr][false]
    return dict(attribute=attr, original=a, edit=c, paraphrase=b, paraphrase_edit=d)


def load_cohort(data_dir, root):
    root = root.resolve()
    counts = json.loads((data_dir / "counts.json").read_text(encoding="utf-8"))
    splits = {}
    for split in ("train", "val"):
        path = data_dir / (split + ".jsonl")
        if file_hash(path) != counts["manifest_sha256"][split]:
            raise ValueError(f"{path} differs from the audited SFT manifest")
        splits[split] = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        for row in splits[split]:
            if row["split"] != split or row["complete"] is not True:
                raise ValueError(f"Unexpected SFT {split} example")
            if row["source"] not in {"vision", "mpdd", "realiad"}:
                raise ValueError("Unexpected source for morphology evaluation")
            if not Path(row["image"]).resolve().is_relative_to(root / row["source"]):
                raise ValueError("Query image outside the audited dataset")
    for key in ("group", "image"):
        if {r[key] for r in splits["train"]} & {r[key] for r in splits["val"]}:
            raise ValueError(f"Train/validation {key} overlap")
    return [r for r in splits["val"] if r["boxes"]], counts["manifest_sha256"]


def prepare(data_dir, root, out, per_source):
    from PIL import Image
    from morphology_data import __file__ as morphology_code

    if per_source < 0:
        raise ValueError("Use --per-source 0 for all cases or a positive limit")
    root = root.resolve()
    rows, manifest = load_cohort(data_dir, root)
    settings = dict(manifest_sha256=manifest, image_root=str(root), per_source=per_source,
                    preparation_code=[file_hash(Path(__file__)), file_hash(Path(morphology_code))])
    if out.exists():
        old = json.loads((out / "prepare.json").read_text(encoding="utf-8"))
        if settings != old["settings"] or file_hash(out / "draft.jsonl") != old["draft_sha256"]:
            raise ValueError(f"Preparation settings or saved cases differ: {out}")
        if not (out / "review.tsv").is_file():
            raise ValueError(f"Missing review.tsv under {out}")
        print(f"Reusing draft and existing human review: {out}", flush=True)
        return
    indexed = index_selected(rows, root)
    def image_id(row):
        return stable_hash([row["source"], row["group"], Path(row["image"]).resolve().relative_to(root).as_posix()])
    used, coverage = Counter(), Counter()
    cases = []
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "cases"
        (stage / "patches").mkdir(parents=True)
        for row in sorted(rows, key=image_id):
            source = row["source"]
            if per_source and used[source] >= per_source:
                continue
            selected, why = select_region(row, indexed)
            if why:
                coverage[f"{source}/{why}"] += 1
                continue
            crop, facts, _ = selected
            ident = image_id(row)
            relative = f"patches/{ident}.png"
            with Image.open(row["image"]) as photo:
                photo.crop(crop).convert("RGB").save(stage / relative)
            cases.append(dict(id=ident, source=source, category=row["category"], group=row["group"],
                              image=relative, image_sha256=file_hash(stage / relative),
                              crop=crop, **drafts(facts, ident)))
            used[source] += 1
        if not cases:
            raise ValueError(f"No eligible held-out cases: {coverage}")
        with (stage / "draft.jsonl").open("w", encoding="utf-8", newline="\n") as f:
            for row in cases:
                print(json.dumps(row, ensure_ascii=False), file=f)
        with (stage / "review.tsv").open("w", encoding="utf-8", newline="") as f:
            fields = ("id", "image", "attribute", "status", *TEXT_KEYS)
            writer = csv.DictWriter(f, fields, delimiter="\t", lineterminator="\n")
            writer.writeheader()
            for row in cases:
                writer.writerow({key: "pending" if key == "status" else row[key] for key in fields})
        stats = dict(settings=settings, draft_sha256=file_hash(stage / "draft.jsonl"),
                     cases=len(cases), per_source=dict(used), validation_positive=len(rows),
                     skipped_among_examined=dict(coverage))
        (stage / "prepare.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
        stage.rename(out)
    print(f"{len(cases)} machine-drafted held-out cases at {out}. Review patch and four sentences "
          "before setting status to accept or reject in review.tsv.", flush=True)


def review_table(folder, draft):
    raw = (folder / "review.tsv").read_bytes()
    stream = io.StringIO(raw.decode("utf-8-sig"), newline="")
    reader = csv.DictReader(stream, delimiter="\t")
    columns = ["id", "image", "attribute", "status", *TEXT_KEYS]
    if not reader.fieldnames or set(reader.fieldnames) != set(columns):
        raise ValueError("Unexpected review.tsv header")
    records = list(reader)
    by_id = {r["id"]: r for r in records}
    if len(by_id) != len(records) or set(by_id) != {r["id"] for r in draft}:
        raise ValueError("Review TSV must contain each original case exactly once")
    for row in draft:
        rec = by_id[row["id"]]
        if (any(rec.get(k) is None for k in columns) or None in rec
                or any(row[k] != rec[k] for k in ("attribute", "image"))
                or rec["status"].strip().lower() not in ("accept", "reject", "pending")):
            raise ValueError(f"Invalid review fields: {row['id']}")
    return records, hashlib.sha256(raw).hexdigest()


def reviewed_texts(record):
    texts = {key: record[key].strip() for key in TEXT_KEYS}
    if any(not v for v in texts.values()) or len({v.casefold() for v in texts.values()}) != 4:
        raise ValueError(f"Accepted cases require four distinct nonempty statements: {record['id']}")
    return texts


def save_review(path, records, previous):
    # The interactive command owns review.lock. Also detect concurrent changes by
    # external TSV editors, which do not participate in that lock.
    if file_hash(path) != previous:
        raise ValueError("review.tsv changed in another editor; reopen review before saving")
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="", dir=path.parent, delete=False) as f:
        temp = Path(f.name)
        try:
            writer = csv.DictWriter(f, list(records[0]), delimiter="\t", lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)
        except BaseException:
            f.close()
            temp.unlink(missing_ok=True)
            raise
    try:
        if file_hash(path) != previous:
            raise ValueError("review.tsv changed in another editor; reopen review before saving")
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
    return file_hash(path)


def terminal_patch(image, zoom, center):
    from PIL import Image
    columns, lines = shutil.get_terminal_size(fallback=(80, 36))
    max_w, max_h = max(2, columns-2), max(2, (lines-13)*2)
    w, h = image.size
    cw, ch = max(1, w//zoom), max(1, h//zoom)
    x = max(0, min(w-cw, round(center[0]*w - cw/2)))
    y = max(0, min(h-ch, round(center[1]*h - ch/2)))
    scale = min(max_w / cw, max_h / ch)
    small = image.crop((x, y, x+cw, y+ch)).resize(
        (max(1, round(cw*scale)), max(1, round(ch*scale))), Image.Resampling.BICUBIC)
    pixels = small.load()
    for line in range(0, small.height, 2):
        cells = []
        for col in range(small.width):
            r, g, b = pixels[col, line]
            r2, g2, b2 = pixels[col, min(line+1, small.height-1)]
            cells.append(f"\x1b[38;2;{r};{g};{b}m\x1b[48;2;{r2};{g2};{b2}m▀")
        print("".join(cells) + "\x1b[0m")
    print(f"Full patch: {w}x{h} | displayed crop: ({x},{y})–({x+cw},{y+ch}) | zoom: {zoom}x")


def interactive_review(folder):
    import fcntl
    from PIL import Image
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        raise ValueError("Interactive review requires a terminal with stdin and stdout attached")
    rows, _, _ = selected_cases(folder, "draft")
    path = folder / "review.tsv"
    with (folder / "review.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("Another interactive review is running")
        table, fingerprint = review_table(folder, rows)
        records = {r["id"]: r for r in table}
        print("Inspect the image and all four statements. Original and paraphrase should both be true; "
              "the two edited statements should both be false after changing only the listed attribute. "
              "Use a true-color terminal; if the preview is unclear, open the displayed path in another "
              "terminal with chafa or skip the case. Close other TSV editors before saving.")
        for i, row in enumerate(rows, 1):
            rec = records[row["id"]]
            if rec["status"].strip().lower() != "pending":
                continue
            image_path = (folder / row["image"]).resolve()
            with Image.open(image_path) as original:
                image = original.convert("RGB")
            zoom, center = 1, [0.5, 0.5]
            while True:
                print(f"\n[{i}/{len(rows)}] {row['source']}  {row['attribute']}  {image_path}")
                terminal_patch(image, zoom, center)
                for key in TEXT_KEYS:
                    print(f"{key}: {rec[key]}")
                try:
                    action = input("[a]ccept [r]eject [s]kip [q]uit [e]dit [z]oom [h/j/k/l] pan: ").strip().lower()
                except EOFError:
                    return
                if action == "q":
                    return
                if action == "s":
                    break
                if action in ("a", "r"):
                    if action == "a":
                        try:
                            reviewed_texts(rec)
                        except ValueError as exc:
                            print(exc)
                            continue
                    rec["status"] = {"a": "accept", "r": "reject"}[action]
                    fingerprint = save_review(path, table, fingerprint)
                    break
                if action == "e":
                    print("Enter replacement text or press Enter to keep each statement.")
                    edits = {key: input(f"{key} [{rec[key]}]: ").strip() or rec[key] for key in TEXT_KEYS}
                    rec.update(edits)
                    fingerprint = save_review(path, table, fingerprint)
                elif action == "z":
                    zoom = {1: 2, 2: 4, 4: 1}[zoom]
                elif action in ("h", "j", "k", "l"):
                    axis = 0 if action in ("h", "l") else 1
                    step = (0.5 if action in ("j", "l") else -0.5) / zoom
                    center[axis] = min(1, max(0, center[axis] + step))
        print(f"Review status: {dict(Counter(r['status'] for r in table))}", flush=True)


def selected_cases(folder, labels):
    prepared = json.loads((folder / "prepare.json").read_text(encoding="utf-8"))
    if file_hash(folder / "draft.jsonl") != prepared["draft_sha256"]:
        raise ValueError("Held-out draft changed since preparation")
    rows = [json.loads(line) for line in (folder / "draft.jsonl").read_text(encoding="utf-8").splitlines()]
    if len({r["id"] for r in rows}) != len(rows) or len(rows) != prepared["cases"]:
        raise ValueError("Duplicate or missing held-out case")
    counts = Counter()
    if labels == "reviewed":
        reviewed, _ = review_table(folder, rows)
        by_id = {r["id"]: r for r in reviewed}
        kept = []
        for row in rows:
            review = by_id[row["id"]]
            status = review["status"].strip().lower()
            counts[status] += 1
            if status == "accept":
                kept.append(dict(row, **reviewed_texts(review)))
        rows = kept
        if not rows:
            raise ValueError("No accepted reviews. Use --labels draft for automatic pilot scoring.")
    for r in rows:
        patch = (folder / r["image"]).resolve()
        if not patch.is_relative_to((folder / "patches").resolve()) or file_hash(patch) != r["image_sha256"]:
            raise ValueError(f"Patch does not match held-out draft: {r['id']}")
    return rows, prepared["cases"], dict(counts)


def evaluate_case(row, choose):
    responses, scores = {}, {}
    reversed_label = {"A": "B", "B": "A", "C": "C", "D": "D"}
    for name, left, right, gold in CONDITIONS:
        first = choose(row, row[left], row[right])
        second = choose(row, row[right], row[left])
        responses[name] = [first, second]
        scores[name] = int(first == gold and second == reversed_label[gold])
    scores["all_four"] = int(all(scores.values()))
    return dict(answers=responses, scores=scores)


def choice_model(base, adapter):
    import torch
    from peft import PeftModel
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    from morphology_grpo import image_prompt

    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise ValueError("Select one GPU supporting bfloat16")
    processor = AutoProcessor.from_pretrained(base, local_files_only=True, max_pixels=1048576)
    processor.image_processor.size = dict(processor.image_processor.size, longest_edge=1048576)
    ids = [processor.tokenizer.encode(c, add_special_tokens=False) for c in CHOICES]
    if any(len(tokens) != 1 for tokens in ids) or len({tokens[0] for tokens in ids}) != len(CHOICES):
        raise ValueError("A/B/C/D must be distinct single tokens in the selected tokenizer")
    ids = [tokens[0] for tokens in ids]
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        base, dtype=torch.bfloat16, device_map={"": 0}, local_files_only=True, attn_implementation="sdpa"
    ).eval()
    if adapter is not None:
        model = PeftModel.from_pretrained(model, str(adapter), is_trainable=False).eval()

    @torch.inference_mode()
    def choose(image, first, second):
        inputs = image_prompt(processor, [image], PROMPT.format(first=first, second=second))
        logits = model(**inputs, use_cache=False, logits_to_keep=1).logits[0, -1, ids].float()
        if not torch.isfinite(logits).all():
            raise ValueError("Non-finite next-token logits")
        best = (logits == logits.max()).nonzero().flatten()
        return CHOICES[best.item()] if len(best) == 1 else "tie"
    return choose


def score(folder, labels, base, adapter, out, method):
    import fcntl
    from importlib.metadata import version
    rows, count, reviews = selected_cases(folder, labels)
    base = base.resolve()
    # Fingerprint the local base weights as well as the processor. Identical path alone
    # cannot establish identical evaluation weights on a resumed run.
    base_files = sorted({p for pattern in ("*.json", "*.safetensors", "*.bin", "*.txt", "*.jinja")
                         for p in base.glob(pattern) if p.is_file()})
    settings = dict(cases_sha256=stable_hash(rows), labels=labels, base=str(base), method=method,
                    base_files={p.name: file_hash(p) for p in base_files},
                    adapter=adapter_files(adapter) if adapter is not None else None,
                    versions={key: version(key) for key in ("torch", "transformers", "peft")},
                    protocol=file_hash(Path(__file__)), image_prompt_code=file_hash(Path(__file__).with_name("morphology_grpo.py")))
    out.mkdir(parents=True, exist_ok=True)
    with (out / "score.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        write_results(folder, rows, count, reviews, settings, out, lambda: choice_model(base, adapter))


def write_results(folder, rows, count, reviews, settings, out, load):
    from contextlib import closing
    with closing(sqlite3.connect(out / "answers.sqlite")) as db:
        db.execute("CREATE TABLE IF NOT EXISTS settings (id INTEGER PRIMARY KEY, value TEXT NOT NULL)")
        db.execute("CREATE TABLE IF NOT EXISTS answers (id TEXT PRIMARY KEY, result TEXT NOT NULL)")
        saved = db.execute("SELECT value FROM settings WHERE id=1").fetchone()
        if saved and json.loads(saved[0]) != settings:
            raise ValueError(f"Evaluation identity changed; use a new output directory: {out}")
        if not saved:
            db.execute("INSERT INTO settings VALUES(1, ?)", (json.dumps(settings),))
            db.commit()
        done = {key: json.loads(value) for key, value in db.execute("SELECT id,result FROM answers")}
        if not done.keys() <= {r["id"] for r in rows}:
            raise ValueError("Stored answers outside evaluated case set")
        choose = None
        for row in rows:
            if row["id"] not in done:
                if choose is None:
                    choose = load()
                result = evaluate_case(row, lambda r, first, second: choose(folder/r["image"], first, second))
                db.execute("INSERT INTO answers VALUES(?,?)", (row["id"], json.dumps(result)))
                db.commit()
                done[row["id"]] = result
                if len(done) % 10 == 0:
                    print(f"Completed {len(done)}/{len(rows)} language cases", flush=True)

    def metrics(subset):
        return {key: 100 * sum(done[r["id"]]["scores"][key] for r in subset) / len(subset)
                for key in (*[c[0] for c in CONDITIONS], "all_four")}
    summary = {key: settings[key] for key in ("method", "labels", "cases_sha256")}
    summary.update(cases_scored=len(rows), prepared_count=count, review_counts=reviews,
                   metric_unit="percent", scores=metrics(rows))
    for field in ("attribute", "source"):
        groups = {}
        for name in sorted({row[field] for row in rows}):
            subset = [row for row in rows if row[field] == name]
            groups[name] = dict(n=len(subset), scores=metrics(subset))
        summary["by_" + field] = groups
    stage = out / "summary.tmp"
    stage.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    stage.replace(out / "summary.json")
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    p = sub.add_parser("prepare", help="Create automatic drafts and an editable review.tsv from SFT validation images")
    for name in ("data-dir", "image-root", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--per-source", type=int, default=32)
    p = sub.add_parser("review", help="Inspect, edit and save decisions on crops in a true-color terminal")
    p.add_argument("--cases", type=Path, required=True)
    p = sub.add_parser("score", help="Fixed four-choice evaluation in both statement orders; resumable per case")
    for name in ("cases", "base", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--adapter", type=Path)
    p.add_argument("--labels", choices=("draft", "reviewed"), default="draft")
    p.add_argument("--method")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.data_dir, args.image_root, args.out, args.per_source)
    elif args.action == "review":
        interactive_review(args.cases)
    else:
        method = args.method or (str(args.adapter) if args.adapter else "Qwen3-VL-8B-Instruct (Baseline)")
        score(args.cases, args.labels, args.base, args.adapter, args.out, method)


if __name__ == "__main__":
    main()
