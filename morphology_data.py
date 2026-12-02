"""Build contrastive region-description pairs from the exact audited SFT training cohort."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from md_realiad import DEFECT_NAMES, PART_VIEW
from md_vision import ANNOTATIONS, relative_path
from multidomain_grpo_data import read_training_rows


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def type_name(value):
    text = " ".join(str(value or "").replace("_", " ").split())
    if text.casefold() in {"", "defect", "anomaly", "anomalous", "ng", "abnormal", "object", "defective", "other", "unknown"}:
        return None
    return text


def vision_mask(segmentation, width, height):
    if isinstance(segmentation, list) and segmentation:
        mask = Image.new("1", (width, height))
        draw = ImageDraw.Draw(mask)
        for polygon in segmentation:
            xy = np.asarray(polygon, dtype=float)
            if xy.ndim != 1 or xy.size < 6 or xy.size % 2 or not np.isfinite(xy).all():
                raise ValueError("Invalid VISION COCO polygon")
            points = xy.reshape(-1, 2)
            if len(segmentation) == 1 and len(set(map(tuple, points))) == 4:
                # Some detection exports encode the box itself as a four-corner polygon.
                # Those coordinates alone cannot establish an actual defect silhouette.
                if len(np.unique(points[:, 0])) == 2 and len(np.unique(points[:, 1])) == 2:
                    return None
            draw.polygon(list(map(tuple, points)), fill=1)
        return np.asarray(mask, dtype=bool)
    if isinstance(segmentation, dict) and segmentation.get("counts") is not None:
        if list(segmentation["size"]) != [height, width]:
            raise ValueError("VISION RLE mask and image size differ")
        counts = segmentation["counts"]
        if isinstance(counts, list):
            counts = np.asarray(counts, dtype=np.int64)
            if counts.ndim != 1 or np.any(counts < 0) or counts.sum() != width * height:
                raise ValueError("Invalid VISION RLE counts")
            return np.repeat(np.arange(len(counts)) % 2, counts).reshape((height, width), order="F").astype(bool)
        try:
            from pycocotools.mask import decode
        except ImportError as exc:
            raise RuntimeError("The selected COCO masks use compressed RLE. Install pycocotools in .venv.") from exc
        return decode(segmentation).astype(bool)
    return None


def index_selected(rows, root):
    """Read annotation indexes once; open mask pixels only for selected training images."""
    selected = {Path(r["image"]).resolve() for r in rows}
    info = {}
    vision_dirs = set()
    for row in rows:
        if row["source"] == "vision":
            p = Path(row["image"]).resolve()
            directory = next((d for d in p.parents if d.is_relative_to(root / "vision") and (d / ANNOTATIONS).is_file()), None)
            if directory is None:
                raise FileNotFoundError(f"Missing COCO annotation directory for {p}")
            vision_dirs.add(directory)
    for directory in sorted(vision_dirs):
        coco = json.loads((directory / ANNOTATIONS).read_text(encoding="utf-8-sig"))
        names = {c["id"]: type_name(c["name"]) for c in coco["categories"]}
        by_id = {}
        for item in coco["images"]:
            path = (directory / relative_path(item["file_name"])).resolve()
            if path in selected:
                by_id[item["id"]] = path
                info[path] = []
        for ann in coco["annotations"]:
            if ann["image_id"] in by_id:
                info[by_id[ann["image_id"]]].append((names[ann["category_id"]], ann))

    for category in sorted({r["category"] for r in rows if r["source"] == "realiad"}):
        directory = root / "realiad"
        data = json.loads((directory / "realiad_jsons" / (category + ".json")).read_text(encoding="utf-8-sig"))
        image_root = (directory / "realiad_1024").resolve()
        prefix = image_root / data["meta"]["prefix"]
        for split in ("train", "test"):
            for item in data[split]:
                path = (prefix / item["image_path"]).resolve()
                if path not in selected:
                    continue
                mask = (prefix / item["mask_path"]).resolve() if item["mask_path"] else None
                if mask is None or not mask.is_relative_to(image_root) or not mask.is_file():
                    raise ValueError(f"Missing original anomaly mask for {path}")
                code = next((part.upper() for part in path.relative_to(image_root).parts[:-1]
                             if part.upper() in DEFECT_NAMES), str(item["anomaly_class"]).upper())
                info[path] = (mask, type_name(DEFECT_NAMES.get(code, item["anomaly_class"])))
    for row in rows:
        if row["source"] == "mpdd":
            path = Path(row["image"]).resolve()
            defect = path.parent.name
            mask = path.parents[2] / "ground_truth" / defect / (path.stem + "_mask.png")
            info[path] = (mask, type_name(defect))
    return info


def read_mask(path):
    with Image.open(path) as image:
        array = np.asarray(image)
        if image.mode in {"RGBA", "LA"}:
            array = array[..., :-1]
        return (array != 0).any(axis=-1) if array.ndim == 3 else array != 0


def attributes(mask, scale):
    """Describe only high-confidence principal axes, in the photograph's pixel frame."""
    ys, xs = np.nonzero(mask)
    if len(xs) < 24 or len(xs) * scale[0] * scale[1] < 24:
        return {}
    coordinates = np.column_stack((xs * scale[0], ys * scale[1]))
    eigenvalues, axes = np.linalg.eigh(np.cov(coordinates, rowvar=False))
    ratio = math.sqrt(max(eigenvalues[1], 0) / max(eigenvalues[0], 1e-9))
    if ratio <= 1.4 and len(xs) / mask.size >= 0.5:
        return {"shape": "compact"}
    if ratio < 2.25:
        return {}
    x, y = axes[:, 1]
    angle = math.degrees(math.atan2(abs(y), abs(x)))
    result = {"shape": "elongated"}
    if angle <= 15:
        result["orientation"] = "horizontal"
    elif angle >= 75:
        result["orientation"] = "vertical"
    elif 30 <= angle <= 60:
        result["orientation"] = "diagonal"
    return result


def regions(mask, name, width, height):
    if mask.ndim != 2:
        raise ValueError("Expected two-dimensional binary mask")
    mh, mw = mask.shape
    if abs(width * mh - height * mw) > max(width, height, mw, mh):
        raise ValueError("Mask and photograph aspect ratios differ")
    sx, sy = width / mw, height / mh
    labels, _ = ndimage.label(mask, structure=np.ones((3, 3), dtype=bool))
    for index, (ys, xs) in enumerate(ndimage.find_objects(labels), start=1):
        foreground = labels[ys, xs] == index
        box = [math.floor(xs.start * sx), math.floor(ys.start * sy),
               math.ceil(xs.stop * sx), math.ceil(ys.stop * sy)]
        yield box, attributes(foreground, (sx, sy)), name, int(foreground.sum())


def padded_square(box, width, height):
    x1, y1, x2, y2 = box
    side = max(64, math.ceil(max(x2 - x1, y2 - y1) * 1.5))
    w, h = min(side, width), min(side, height)
    x = max(0, min((x1 + x2 - w) // 2, width - w))
    y = max(0, min((y1 + y2 - h) // 2, height - h))
    return x, y, x + w, y + h


def overlaps(box, other):
    return min(box[2], other[2]) > max(box[0], other[0]) and min(box[3], other[3]) > max(box[1], other[1])


def select_region(row, info):
    path = Path(row["image"]).resolve()
    with Image.open(path) as photo:
        width, height = photo.size
    found = []
    if row["source"] == "vision":
        for name, ann in info[path]:
            mask = vision_mask(ann.get("segmentation"), width, height)
            if mask is None:
                x, y, w, h = ann["bbox"]
                found.append(([x, y, x + w, y + h], {}, name, 0))
            else:
                found.extend(regions(mask, name, width, height))
        if not any(r[3] for r in found):
            return None, "no_instance_mask"
    else:
        mask, name = info[path]
        found.extend(regions(read_mask(mask), name, width, height))
    for i in sorted(range(len(found)), key=lambda i: (-found[i][3], found[i][0])):
        box, attrs, name, _ = found[i]
        if not attrs:
            continue
        crop = padded_square(box, width, height)
        if any(overlaps(crop, r[0]) for j, r in enumerate(found) if i != j):
            continue
        return (crop, attrs, name), None
    return None, "no_isolated_measurable_region"


def pair_candidates(patches, seed):
    pools = defaultdict(list)
    for patch in patches:
        pools[patch["source"], patch["category"], patch["view"]].append(patch)
    labels = defaultdict(set)
    for patch in patches:
        if patch["defect_type"] is not None:
            labels[patch["source"]].add(patch["defect_type"])
    def rank(*parts):
        return hashlib.sha256("|".join([str(seed), *parts]).encode()).digest()
    for target in patches:
        attrs = target["attributes"]
        others = [p for p in pools[target["source"], target["category"], target["view"]]
                  if p["group"] != target["group"] and p["pixel_hash"] != target["pixel_hash"]
                  and any(p["attributes"][k] != attrs[k] for k in attrs.keys() & p["attributes"].keys())]
        if not others:
            continue
        other = min(others, key=lambda p: (p["defect_type"] != target["defect_type"],
                                           rank(target["id"], p["id"])))
        idx = rank("slot", target["id"])[0] % 2
        choices = [other, target] if idx else [target, other]
        fields = ("image", "image_sha256", "original_image", "group", "attributes", "crop")
        options = sorted(labels[target["source"]]) if target["defect_type"] else []
        if len(options) < 2:
            options = []
        yield dict(id=target["id"], source=target["source"], category=target["category"],
                   group=target["group"], view=target["view"], image=target["image"],
                   original_image=target["original_image"], split="train",
                   native_defect_type=target["defect_type"], defect_type=target["defect_type"] if options else None,
                   type_options=options, candidates=[{k: p[k] for k in fields} for p in choices], target_index=idx,
                   same_native_type=bool(target["defect_type"]) and target["defect_type"] == other["defect_type"])


def prepare(data, image_root, sft, out, seed):
    data, image_root, out = (Path(p).resolve() for p in (data, image_root, out))
    training = read_training_rows(data, image_root, sft)
    rows = [r for r in training if r["boxes"]]
    info = index_selected(rows, image_root)
    out.parent.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "data"
        (stage / "patches").mkdir(parents=True)
        patches = []
        for row in rows:
            source, path = row["source"], Path(row["image"]).resolve()
            counts[f"{source}/positive_input"] += 1
            selected, reason = select_region(row, info)
            if reason:
                counts[f"{source}/{reason}"] += 1
                continue
            crop, attrs, native = selected
            key = hashlib.sha256((row["group"] + "|" + path.relative_to(image_root).as_posix()).encode()).hexdigest()
            name = key + ".png"
            with Image.open(path) as photo:
                patch = photo.crop(crop).convert("RGB")
                patch.save(stage / "patches" / name)
                pixel_hash = hashlib.sha256(str(patch.size).encode() + patch.tobytes()).hexdigest()
            view = PART_VIEW.match(path.stem)[2] if source == "realiad" else None
            patches.append(dict(id=key, source=source, category=row["category"], view=view,
                                group=row["group"], image=str(out / "patches" / name), original_image=str(path),
                                crop=crop, attributes=attrs, defect_type=native, pixel_hash=pixel_hash,
                                image_sha256=digest(stage / "patches" / name)))
            counts[f"{source}/measurable"] += 1
        pairs = list(pair_candidates(patches, seed))
        if not pairs:
            raise ValueError(f"No distinguishable training pairs in selected cohort: {dict(counts)}")
        used = set()
        with (stage / "train.jsonl").open("w", encoding="utf8", newline="\n") as handle:
            for row in pairs:
                print(json.dumps(row, ensure_ascii=False), file=handle)
                used.update(Path(c["image"]).name for c in row["candidates"])
                counts[row["source"] + "/paired"] += 1
                if row["same_native_type"]:
                    counts[row["source"] + "/same_type_paired"] += 1
        for patch in patches:
            name = Path(patch["image"]).name
            if name not in used:
                (stage / "patches" / name).unlink()
        report = dict(train_sha256=digest(stage / "train.jsonl"), sft_manifest_sha256=digest(data),
                      seed=seed, sft_train_images=len(training), sft_positive_images=len(rows),
                      paired_examples=len(pairs), unique_patches=len(used), counts=dict(sorted(counts.items())))
        (stage / "counts.json").write_text(json.dumps(report, indent=2), encoding="utf8")
        if out.exists():
            old_files = {p.relative_to(out) for p in out.rglob("*") if p.is_file()}
            new_files = {p.relative_to(stage) for p in stage.rglob("*") if p.is_file()}
            if old_files != new_files or any(digest(out / p) != digest(stage / p) for p in new_files):
                raise ValueError(f"Prepared region data differs; select a new output directory: {out}")
        else:
            os.rename(stage, out)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    import fcntl

    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("data", "image-root", "sft", "out"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with (args.out.parent / (args.out.name + ".prepare.lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        prepare(args.data, args.image_root, args.sft, args.out, args.seed)
