"""Export verified Tianchi train/val evidence from the previous industrial SFT run."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


REBUILD = """
import json, os, runpy, sys
from pathlib import Path
script, work = map(Path, sys.argv[1:])
os.environ["RUN"] = str(work)
sys.argv = [str(script), "tianchi"]
rows = runpy.run_path(str(script))["rows"]
(work / "all-boxes.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
"""


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read_old(manifest):
    by_image = {}
    with manifest.open(encoding="utf-8") as f:
        for index, line in enumerate(f, 1):
            row = json.loads(line)
            images = row["images"]
            check(len(images) == 1, f"{manifest}:{index}: expected one inspection image")
            path = Path(images[0])
            check(path.is_absolute(), f"{manifest}:{index}: expected an absolute path")
            path = path.resolve()
            check(path not in by_image, f"{manifest}: duplicate {path}")
            messages = row["messages"]
            check(messages[-1]["role"] == "assistant", f"{manifest}:{index}: missing assistant target")
            by_image[path] = json.loads(messages[-1]["content"])
    return by_image


def save_rows(dest, rows):
    data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    if dest.exists():
        check(dest.read_bytes() == data.encode("utf-8"), f"Different file already exists: {dest}. Pick a new output path.")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="\n", dir=dest.parent,
                                     delete=False) as f:
        tmp = Path(f.name)
        f.write(data)
    try:
        os.replace(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path.cwd())
    parser.add_argument("--discover", action="store_true", help="List previous industrial SFT train manifests")
    parser.add_argument("--train", type=Path, help="Previous run's train.jsonl; sibling val.jsonl and test.jsonl are audited")
    parser.add_argument("--out", type=Path, help="Verified train output JSONL")
    parser.add_argument("--val-out", type=Path, help="Optional verified validation output JSONL")
    args = parser.parse_args()
    project = args.project.resolve()
    if args.discover:
        for candidate in sorted((project / "runs").glob("*/data/train.jsonl")):
            if all((candidate.parent / s).is_file() for s in ("val.jsonl", "test.jsonl")):
                print(candidate)
        return
    if not args.train or not args.out:
        parser.error("--train and --out are required unless --discover is used")
    train = (project / args.train).resolve()
    check(train.name == "train.jsonl", "Pass the previously generated data/train.jsonl.")
    splits = ("train", "val", "test")
    old_files = {s: train.with_name(f"{s}.jsonl") for s in splits}
    for f in old_files.values():
        check(f.is_file(), f"Missing previous split: {f}")
    destinations = {"train": (project / args.out).resolve()}
    if args.val_out:
        destinations["val"] = (project / args.val_out).resolve()
    check(len(set(destinations.values())) == len(destinations), "Choose distinct output paths")
    check(not set(destinations.values()) & set(old_files.values()), "Choose new output paths outside the original split files")

    old_script = project / "scripts/industrial_sft/prepare.py"
    check(old_script.is_file(), f"Cannot locate the original preprocessor: {old_script}")
    corpus = (project / "data/tianchi-round2").resolve()
    check(corpus.is_dir(), f"Missing raw Tianchi source: {corpus}")
    with tempfile.TemporaryDirectory(prefix="tianchi-evidence-") as scratch:
        subprocess.run([sys.executable, "-c", REBUILD, str(old_script), scratch],
                       cwd=str(project), check=True)
        rebuilt = json.loads((Path(scratch) / "all-boxes.json").read_text(encoding="utf-8"))

    output = {}
    seen_groups = set()
    seen_images = set()
    for split, expected_groups in zip(splits, (19, 4, 4)):
        fresh = rebuilt[split]
        old = read_old(old_files[split])
        tianchi = {p: target for p, target in old.items() if p.is_relative_to(corpus)}
        image_paths = {Path(r["image"]).resolve() for r in fresh}
        check(len(image_paths) == len(fresh) and set(tianchi) == image_paths,
              f"{split}: previous and reconstructed Tianchi image sets differ")
        groups = {r["group"] for r in fresh}
        check(len(groups) == expected_groups and not groups & seen_groups, f"{split}: fabric-pattern split mismatch")
        check(not image_paths & seen_images, f"{split}: duplicate image across splits")
        seen_groups.update(groups)
        seen_images.update(image_paths)
        result = []
        positives = 0
        for row in fresh:
            image = Path(row["image"]).resolve()
            ref = (image.parent / row["group"]).resolve()
            check(row["ds"] == "tianchi" and image.is_relative_to(corpus) and ref.is_relative_to(corpus)
                  and ref != image and ref.is_file() and ref.name.startswith("template_"),
                  f"Unexpected dataset or reference for {image}")
            boxes = row["boxes"]
            check(row["target"] == tianchi[image], f"Original assistant target mismatch: {image}")
            check(isinstance(boxes, list) and row["target"]["answer"] == ("defect" if boxes else "normal"),
                  f"Verdict/box mismatch: {image}")
            for box in boxes:
                check(len(box) == 4 and all(type(v) is int for v in box)
                      and 0 <= box[0] < box[2] <= 1000 and 0 <= box[1] < box[3] <= 1000,
                      f"Expected normalized xyxy in [0,1000]: {image}: {box}")
            positives += bool(boxes)
            result.append(dict(image=str(image), ref=str(ref), group=row["group"], split=split,
                               boxes=boxes, complete=True))
        check(0 < positives < len(result), f"{split}: expected both normal and defective fabrics")
        print(f"{split}: {len(result)} images, {len(groups)} patterns, {positives} defect, "
              f"{len(result) - positives} normal; excluded {len(old)-len(tianchi)} other-source rows")
        output[split] = result
    check(len(seen_images) == 1742, "Unexpected Tianchi round2 train2 image count")
    for split, path in destinations.items():
        save_rows(path, output[split])
        print(f"{split} output: {path}")


if __name__ == "__main__":
    main()
