"""Build the supervised external-source cohort; MMAD is used only for a byte-overlap audit."""
import argparse
from collections import Counter, defaultdict, deque
from functools import lru_cache
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import tempfile

from PIL import Image

from task import example


SOURCES = ("vision", "realiad", "mpdd")
SEED = 17


def rank(key):
    return hashlib.sha256(f"{SEED}|{key}".encode()).digest()


@lru_cache(maxsize=None)
def file_digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.digest()


def split_of(source, group, official):
    if source == "vision":
        if official not in ("train", "val"):
            raise ValueError(f"Unexpected labeled VISION split: {official}")
        return official
    return "val" if int.from_bytes(rank(group)[:4], "big") % 10 == 0 else "train"


def select_queries(rows, limit):
    """Round-robin over normal/defect, then product category, without replacement."""
    by_label = defaultdict(lambda: defaultdict(list))
    for row in rows:
        by_label[row["label"]][row["category"]].append(row)
    queues = []
    for label in sorted(by_label):
        strata = by_label[label]
        queues.append(deque(deque(sorted(strata[c], key=lambda r: rank(r["id"]))) for c in sorted(strata)))
    result = []
    active = deque(queues)
    while active and len(result) < limit:
        strata = active.popleft()
        category = strata.popleft()
        result.append(category.popleft())
        if category:
            strata.append(category)
        if strata:
            active.append(strata)
    return result


def materialize(rows):
    pools = defaultdict(list)
    for row in rows:
        if not row["label"] and row.get("reference_ok", True):
            pools[(row["source"], row["category"], row.get("view"))].append(row)
    result = []
    for row in rows:
        path = row["image"]
        pool = pools[(row["source"], row["category"], row.get("view"))]
        reference = None
        if pool:
            start = int.from_bytes(rank(row["id"])[:4], "big") % len(pool)
            for i in range(len(pool)):
                other = pool[(start+i) % len(pool)]
                if other["group"] != row["group"] and file_digest(other["image"]) != file_digest(path):
                    reference = other["image"]
                    break
        with Image.open(path) as im:
            width, height = im.size
        boxes = []
        pixel_boxes = row["boxes"]
        if pixel_boxes is None:
            from md_realiad import image_boxes
            pixel_boxes = image_boxes(row["mask_path"], path)
        for x1, y1, x2, y2 in pixel_boxes:
            if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
                raise ValueError(f"Out-of-image box: {path}: {(x1,y1,x2,y2)} vs {(width,height)}")
            boxes.append([math.floor(1000*x1/width), math.floor(1000*y1/height),
                          math.ceil(1000*x2/width), math.ceil(1000*y2/height)])
        if bool(boxes) != row["label"]:
            raise ValueError(f"Label and boxes disagree: {path}")
        result.append(dict(source=row["source"], category=row["category"], group=row["group"],
                           image=str(path), ref=str(reference) if reference else None,
                           split=row["split"], boxes=boxes, complete=True))
    return result


def audit_overlap(splits, reference_root):
    known = {}
    for split, rows in splits.items():
        for row in rows:
            # Every reference is itself a selected normal query in the same split.
            key = file_digest(row["image"])
            if key in known and known[key][0] != split:
                raise ValueError(f"Identical image in train and validation: {known[key][1]} and {row['image']}")
            known[key] = split, row["image"]
    count = 0
    for p in reference_root.rglob("*"):
        if p.suffix.lower() not in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"} or not p.is_file():
            continue
        if file_digest(str(p)) in known:
            raise ValueError(f"External data overlaps MMAD image bytes: {p}")
        count += 1
    if count < 8366:
        raise ValueError(f"Expected MMAD image tree (at least 8366 files), found {count} in {reference_root}")
    return count


def balance_reference_exposure(rows):
    # VISION has annotated positives but no verified normal reference pool.
    # Keep the chance of seeing a second image equal across the two verdicts.
    by_label = {label: [r for r in rows if bool(r["boxes"]) == label] for label in (False, True)}
    if any(not group for group in by_label.values()):
        raise ValueError("Expected both normal and defective queries in this split")
    counts = {label: sum(r["ref"] is not None for r in group) for label, group in by_label.items()}
    limiting = min(by_label, key=lambda label: counts[label] / len(by_label[label]))
    for label, group in by_label.items():
        limit = len(group) * counts[limiting] // len(by_label[limiting])
        paired = sorted((r for r in group if r["ref"]), key=lambda r: rank(r["group"] + "/" + Path(r["image"]).name))
        for r in paired[limit:]:
            r["ref"] = None


def prepare(raw, output, reference_root, cap):
    if cap < 0:
        raise ValueError("per-source must be zero (all images) or a positive cap")
    pools = defaultdict(list)
    counts = Counter()
    for source in SOURCES:
        print(f"Reading {source} annotations ...", flush=True)
        source_root = (raw / source).resolve()
        seen_images, group_splits = set(), {}
        adapter = importlib.import_module("md_" + source)
        options = {"defer_masks": True} if source == "realiad" else {}
        for row in adapter.records(source_root, **options):
            path = Path(row["image"]).resolve()
            image_id = path.relative_to(source_root).as_posix()
            if path in seen_images or row["source"] != source or type(row["label"]) is not bool:
                raise ValueError(f"Unexpected or duplicated record: {path}")
            seen_images.add(path)
            if not row["group"] or not row["category"]:
                raise ValueError(f"Missing group or category: {path}")
            group = f"{source}/{row['category']}/{row['group']}"
            split = split_of(source, group, row["official_split"])
            if group_splits.setdefault(group, split) != split:
                raise ValueError(f"Group belongs to two splits: {group}")
            pools[source, split].append(dict(row, id=image_id, image=path, group=group, split=split))
            counts[f"{source}/{row['official_split']}/{'defect' if row['label'] else 'normal'}"] += 1
        if not pools[source, "train"] or not pools[source, "val"]:
            raise ValueError(f"Empty train/val split in {source}")
    balanced_cap = min(cap, *(len(pools[s, "train"]) for s in SOURCES)) if cap else None
    splits, report = {}, {"seed": SEED, "requested_cap": cap, "per_source_train": balanced_cap,
                          "official_eligible": dict(sorted(counts.items())), "splits": {}}
    for split in ("train", "val"):
        rows = []
        for source in SOURCES:
            pool = pools[source, split]
            limit = balanced_cap if split == "train" else (min(300, len(pool)) if cap else None)
            selected = select_queries(pool, limit if limit is not None else len(pool))
            rows += materialize(selected)
        balance_reference_exposure(rows)
        splits[split] = rows
        stats = {}
        for source in SOURCES:
            subset = [r for r in rows if r["source"] == source]
            questions = Counter(example(r)[0] for r in subset)
            positives = sum(bool(r["boxes"]) for r in subset)
            stats[source] = dict(eligible=len(pools[source, split]), queries=len(subset),
                                 categories=len({r["category"] for r in subset}), defect=positives,
                                 normal=len(subset)-positives, with_reference=sum(r["ref"] is not None for r in subset),
                                 paired_normal=sum(not r["boxes"] and r["ref"] is not None for r in subset),
                                 paired_defect=sum(bool(r["boxes"]) and r["ref"] is not None for r in subset),
                                 questions=dict(questions))
        report["splits"][split] = stats
    print("Auditing exact image bytes against the existing MMAD image tree ...", flush=True)
    report["mmad_files_checked"] = audit_overlap(splits, reference_root)
    report["sft_qa"] = len(splits["train"])
    report["sft_letter_only"] = report["sft_qa"] // 3
    report["sft_evidence_and_letter"] = report["sft_qa"] - report["sft_letter_only"]
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "data"
        stage.mkdir()
        for split, rows in splits.items():
            with (stage / (split + ".jsonl")).open("w", encoding="utf-8") as f:
                for row in rows:
                    print(json.dumps(row, ensure_ascii=False), file=f)
        report["manifest_sha256"] = {split: file_digest(stage / (split + ".jsonl")).hex() for split in splits}
        (stage / "counts.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        if output.exists():
            for file in stage.iterdir():
                if not (output / file.name).is_file() or file.read_bytes() != (output / file.name).read_bytes():
                    raise ValueError(f"Prepared data changed; use a new experiment directory: {output}")
        else:
            os.rename(stage, output)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    import fcntl

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("download", "prepare"))
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--source", choices=SOURCES)
    p.add_argument("--out", type=Path)
    p.add_argument("--mmad-images", type=Path, default=Path("data/mmad/images"))
    p.add_argument("--per-source", type=int, default=1000)
    a = p.parse_args()
    if a.action == "prepare":
        if not a.out or a.source:
            p.error("prepare needs --out and all three sources")
        a.out.parent.mkdir(parents=True, exist_ok=True)
        with (a.out.parent / "prepare.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            prepare(a.raw.resolve(), a.out.resolve(), a.mmad_images.resolve(), a.per_source)
    else:
        for s in ([a.source] if a.source else SOURCES):
            dest = (a.raw / s).resolve()
            dest.mkdir(parents=True, exist_ok=True)
            print(f"Downloading {s} to {dest}", flush=True)
            with (dest / ".source.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                importlib.import_module("md_" + s).download(dest)
