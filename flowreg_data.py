"""Prepare multi-task industrial inspection data for FlowReg without MMAD overlap.

Fixes two structural bottlenecks of the earlier SFT/morphology pipelines:
1. Preserves 100% of available normal references on Real-IAD and MPDD instead of dropping
   references to match positive-only VISION.
2. Extracts deterministic, physically grounded defect facts (type, 3x3 location, size,
   morphology, and photometric contrast/color vs surrounding surface) directly from
   original masks and pixels, producing both Privileged Self-Teacher summaries and
   4-task Student MCQs (AD, DL, DC, DD) in the exact evaluate_full_qwen.py prompt format.
"""
import argparse
from collections import Counter, defaultdict, deque
from functools import lru_cache
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import random
import tempfile

import numpy as np
from PIL import Image
from scipy import ndimage

from md_realiad import DEFECT_NAMES, PART_VIEW
from md_vision import ANNOTATIONS, relative_path
from morphology_data import read_mask, type_name, vision_mask


SOURCES = ("realiad", "mpdd", "vision")
REGIONS = (
    "top left", "top center", "top right",
    "middle left", "center", "middle right",
    "bottom left", "bottom center", "bottom right",
)
# Clean, human-readable industrial defect fallback pool for 4-choice DC distractors
# when a category/source has fewer than 4 distinct native defect types.
INDUSTRIAL_DEFECT_FALLBACK = (
    "scratch", "pit", "dent", "contamination", "deformation",
    "abrasion", "crack", "missing parts", "foreign objects", "discoloration",
)
CONTRAST_ALTERNATIVES = {
    "darker than the surrounding surface": "brighter than the surrounding surface",
    "brighter than the surrounding surface": "darker than the surrounding surface",
    "similar in brightness to the surrounding surface": "much darker than the surrounding surface",
}
COLOR_ALTERNATIVES = {
    "dark": "bright white",
    "bright white": "dark",
    "brownish": "bright white",
    "reddish": "pale gray",
    "yellowish": "dark",
    "grayish": "bright white",
    "discolored": "uniformly bright white",
}
SIZE_ALTERNATIVES = {
    "tiny": "large",
    "small": "large",
    "medium-sized": "tiny",
    "large": "tiny",
}
SHAPE_ALTERNATIVES = {
    "compact": "elongated linear",
    "elongated": "compact round",
    "irregular": "compact round",
}
ORIENTATION_ALTERNATIVES = {
    "horizontal": "vertical",
    "vertical": "horizontal",
    "diagonal": "horizontal",
}


def stable_rank(seed, *parts):
    return hashlib.sha256("|".join([str(seed), *(str(p) for p in parts)]).encode("utf-8")).digest()


@lru_cache(maxsize=None)
def file_digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.digest()


def split_of(source, group, official, seed):
    if source == "vision":
        if official not in ("train", "val"):
            raise ValueError(f"Unexpected labeled VISION split: {official}")
        return official
    return "val" if int.from_bytes(stable_rank(seed, group)[:4], "big") % 10 == 0 else "train"


def select_stratified(rows, limit, seed):
    """Round-robin across (label, category, defect_type) without replacement."""
    if limit is None or limit <= 0 or limit >= len(rows):
        return sorted(rows, key=lambda r: stable_rank(seed, r["id"]))
    by_label = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for row in rows:
        by_label[bool(row["label"])][row["category"]][str(row.get("defect_type") or "normal")].append(row)
    label_queues = deque()
    for label in sorted(by_label):
        cat_queues = deque()
        for cat in sorted(by_label[label]):
            type_queues = deque(
                deque(sorted(by_label[label][cat][dtype], key=lambda r: stable_rank(seed, r["id"])))
                for dtype in sorted(by_label[label][cat])
            )
            cat_queues.append(type_queues)
        label_queues.append(cat_queues)
    selected = []
    while label_queues and len(selected) < limit:
        cat_queues = label_queues.popleft()
        type_queues = cat_queues.popleft()
        items = type_queues.popleft()
        selected.append(items.popleft())
        if items:
            type_queues.append(items)
        if type_queues:
            cat_queues.append(type_queues)
        if cat_queues:
            label_queues.append(cat_queues)
    return selected


def zoom_crop_box(box, width, height, min_side=128, pad_factor=2.0):
    """Square crop centered on the defect box with local surrounding context."""
    x1, y1, x2, y2 = box
    side = max(min_side, math.ceil(max(x2 - x1, y2 - y1) * pad_factor))
    w, h = min(side, width), min(side, height)
    x = max(0, min((x1 + x2 - w) // 2, width - w))
    y = max(0, min((y1 + y2 - h) // 2, height - h))
    return [int(x), int(y), int(x + w), int(y + h)]


def region_cell(box, width, height):
    x1, y1, x2, y2 = box
    cx = (x1 + x2) / (2.0 * max(1, width))
    cy = (y1 + y2) / (2.0 * max(1, height))
    col = min(2, max(0, int(3.0 * cx)))
    row = min(2, max(0, int(3.0 * cy)))
    return REGIONS[3 * row + col]


def classify_morphology(mask, scale=(1.0, 1.0)):
    """Extract shape and principal-axis orientation from a connected foreground mask."""
    ys, xs = np.nonzero(mask)
    if len(xs) < 12:
        return "compact", None
    coords = np.column_stack((xs * scale[0], ys * scale[1]))
    if len(xs) < 3:
        return "compact", None
    cov = np.cov(coords, rowvar=False)
    eigenvalues, axes = np.linalg.eigh(cov)
    ratio = math.sqrt(max(float(eigenvalues[1]), 0.0) / max(float(eigenvalues[0]), 1e-9))
    fill = len(xs) / max(1, mask.size)
    if ratio >= 2.1:
        x, y = float(axes[0, 1]), float(axes[1, 1])
        angle = math.degrees(math.atan2(abs(y), abs(x)))
        if angle <= 20:
            orientation = "horizontal"
        elif angle >= 70:
            orientation = "vertical"
        else:
            orientation = "diagonal"
        return "elongated", orientation
    if ratio <= 1.5 and fill >= 0.45:
        return "compact", None
    return "irregular", None


def extract_photometric_cues(rgb_array, mask_bool):
    """Measure deterministic brightness contrast and color tone of defect pixels vs local ring."""
    h, w = rgb_array.shape[:2]
    mh, mw = mask_bool.shape
    if (mh, mw) != (h, w):
        resized = Image.fromarray(mask_bool.astype(np.uint8) * 255).resize((w, h), Image.Resampling.NEAREST)
        mask_bool = np.asarray(resized) > 0
    if not mask_bool.any():
        return "similar in brightness to the surrounding surface", "discolored"

    ys, xs = np.nonzero(mask_bool)
    y0, y1 = max(0, int(ys.min()) - 24), min(h, int(ys.max()) + 25)
    x0, x1 = max(0, int(xs.min()) - 24), min(w, int(xs.max()) + 25)
    patch_rgb = rgb_array[y0:y1, x0:x1].astype(np.float32)
    patch_mask = mask_bool[y0:y1, x0:x1]

    # Dilated ring around the defect gives immediate local surface baseline.
    dilated = ndimage.binary_dilation(patch_mask, iterations=12)
    ring = dilated & (~patch_mask)
    if ring.sum() < 16:
        ring = ~patch_mask

    fg = patch_rgb[patch_mask]
    fg_rgb = fg.mean(axis=0)
    fg_lum = float(0.299 * fg_rgb[0] + 0.587 * fg_rgb[1] + 0.114 * fg_rgb[2])

    if ring.any():
        bg = patch_rgb[ring]
        bg_rgb = bg.mean(axis=0)
        bg_lum = float(0.299 * bg_rgb[0] + 0.587 * bg_rgb[1] + 0.114 * bg_rgb[2])
        delta_lum = fg_lum - bg_lum
        color_shift = float(np.linalg.norm(fg_rgb - bg_rgb))
    else:
        delta_lum = 0.0
        color_shift = 0.0

    if delta_lum <= -15.0:
        contrast = "darker than the surrounding surface"
    elif delta_lum >= 15.0:
        contrast = "brighter than the surrounding surface"
    else:
        contrast = "similar in brightness to the surrounding surface"

    r, g, b = float(fg_rgb[0]), float(fg_rgb[1]), float(fg_rgb[2])
    max_c, min_c = max(r, g, b), min(r, g, b)
    sat = (max_c - min_c) / max(max_c, 1.0)

    if fg_lum < 65.0:
        tone = "dark"
    elif fg_lum > 195.0 and sat < 0.18:
        tone = "bright white"
    elif sat >= 0.22 and r > g > b and fg_lum < 165.0:
        tone = "brownish"
    elif sat >= 0.22 and r > max(g, b) + 20.0:
        tone = "reddish"
    elif sat >= 0.22 and r > b + 25.0 and g > b + 20.0:
        tone = "yellowish"
    elif sat < 0.15 and 65.0 <= fg_lum <= 195.0:
        tone = "grayish"
    elif color_shift >= 22.0:
        tone = "discolored"
    else:
        tone = "dark" if delta_lum < 0 else "discolored"

    return contrast, tone


def area_size_label(area_fraction):
    if area_fraction < 0.002:
        return "tiny"
    if area_fraction < 0.012:
        return "small"
    if area_fraction < 0.05:
        return "medium-sized"
    return "large"


def extract_defect_facts(image_path, mask_bool, defect_type):
    """Compute grounded spatial, morphological, and photometric facts for one image."""
    with Image.open(image_path) as photo:
        rgb = np.asarray(photo.convert("RGB"))
    height, width = rgb.shape[:2]

    if mask_bool is None or not mask_bool.any():
        return dict(
            defective=False,
            width=width,
            height=height,
            defect_count=0,
            defect_type=None,
            location=None,
            bbox_px=None,
            bbox_norm=None,
            zoom_crop=None,
            size_label=None,
            shape=None,
            orientation=None,
            contrast=None,
            tone=None,
            summary=(
                "Status: normal. No visible manufacturing defect. "
                "Surface color, texture, and structure match the normal reference image."
            ),
            description=None,
        )

    mh, mw = mask_bool.shape
    sx, sy = width / mw, height / mh
    labels, num_features = ndimage.label(mask_bool, structure=np.ones((3, 3), dtype=bool))
    components = []
    for idx, slices in enumerate(ndimage.find_objects(labels), start=1):
        if slices is None:
            continue
        ys_slice, xs_slice = slices
        fg = labels[ys_slice, xs_slice] == idx
        pixels = int(fg.sum())
        box_px = [
            max(0, math.floor(xs_slice.start * sx)),
            max(0, math.floor(ys_slice.start * sy)),
            min(width, math.ceil(xs_slice.stop * sx)),
            min(height, math.ceil(ys_slice.stop * sy)),
        ]
        if box_px[2] <= box_px[0]:
            box_px[2] = min(width, box_px[0] + 1)
        if box_px[3] <= box_px[1]:
            box_px[3] = min(height, box_px[1] + 1)
        components.append((pixels, box_px, fg, idx))

    components.sort(key=lambda item: (-item[0], item[1]))
    main_pixels, main_box, main_fg, main_idx = components[0]
    main_full_mask = labels == main_idx

    area_frac = (main_pixels * sx * sy) / max(1.0, float(width * height))
    size_label = area_size_label(area_frac)
    shape, orientation = classify_morphology(main_fg, scale=(sx, sy))
    contrast, tone = extract_photometric_cues(rgb, main_full_mask)
    loc = region_cell(main_box, width, height)
    zoom = zoom_crop_box(main_box, width, height)
    bbox_norm = [
        math.floor(1000 * main_box[0] / width),
        math.floor(1000 * main_box[1] / height),
        math.ceil(1000 * main_box[2] / width),
        math.ceil(1000 * main_box[3] / height),
    ]

    clean_type = type_name(defect_type)
    shape_text = f"{orientation} elongated" if (shape == "elongated" and orientation) else shape
    count_text = "single region" if len(components) == 1 else f"{len(components)} regions"
    type_text = clean_type or "surface defect"
    description = (
        f"a {size_label}, {tone}, {shape_text} {type_text} "
        f"({contrast}) in the {loc} area"
    )
    summary = (
        f"Status: defective. Defect type: {type_text}. Location: {loc}. "
        f"Size: {size_label} ({count_text}). Shape: {shape_text}. "
        f"Appearance: {tone}, {contrast}."
    )
    return dict(
        defective=True,
        width=width,
        height=height,
        defect_count=len(components),
        defect_type=clean_type,
        location=loc,
        bbox_px=main_box,
        bbox_norm=bbox_norm,
        zoom_crop=zoom,
        size_label=size_label,
        shape=shape,
        orientation=orientation,
        contrast=contrast,
        tone=tone,
        summary=summary,
        description=description,
    )


def _index_vision_masks(rows, raw_root):
    selected = {Path(r["image"]).resolve() for r in rows if r["source"] == "vision"}
    if not selected:
        return {}
    vision_dirs = set()
    for p in selected:
        d = next((par for par in p.parents if par.is_relative_to(raw_root / "vision") and (par / ANNOTATIONS).is_file()), None)
        if d is None:
            raise FileNotFoundError(f"Missing COCO annotation directory for {p}")
        vision_dirs.add(d)
    info = {}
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
    return info


def _vision_union_mask(annotations, width, height):
    union = np.zeros((height, width), dtype=bool)
    best_type, best_area = None, -1
    for name, ann in annotations:
        mask = vision_mask(ann.get("segmentation"), width, height)
        if mask is None:
            x, y, w, h = ann["bbox"]
            x1, y1 = max(0, int(math.floor(x))), max(0, int(math.floor(y)))
            x2, y2 = min(width, int(math.ceil(x + w))), min(height, int(math.ceil(y + h)))
            if x2 > x1 and y2 > y1:
                mask = np.zeros((height, width), dtype=bool)
                mask[y1:y2, x1:x2] = True
        if mask is not None and mask.any():
            area = int(mask.sum())
            union |= mask
            if name and area > best_area:
                best_area = area
                best_type = name
    return union, best_type


def build_mcqs(record, source_type_pool, category_type_pool, seed):
    """Build 4-task MMAD-aligned MCQs (AD, DL, DC, DD) for one inspection record."""
    rng = random.Random(int.from_bytes(stable_rank(seed, "mcq", record["id"])[:8], "big"))
    mcqs = []

    def make_mcq(task_name, question, truth, distractors):
        choices = [truth, *distractors]
        rng.shuffle(choices)
        letters = "ABCD"[:len(choices)]
        options = dict(zip(letters, choices))
        gold = next(k for k, v in options.items() if v == truth)
        return dict(task=task_name, question=question, options=options, answer=gold)

    # 1. Anomaly Detection (all images: both normal and defective)
    mcqs.append(make_mcq(
        "Anomaly Detection",
        "Is there any visible manufacturing defect in the inspection image?",
        "Yes." if record["defective"] else "No.",
        ["No." if record["defective"] else "Yes."],
    ))

    if not record["defective"]:
        return mcqs

    # 2. Defect Localization (3x3 spatial region)
    loc = record["location"]
    loc_distractors = rng.sample([r for r in REGIONS if r != loc], 3)
    mcqs.append(make_mcq(
        "Defect Localization",
        "Where is the main defect located in the product image?",
        f"In the {loc} area.",
        [f"In the {d} area." for d in loc_distractors],
    ))

    # 3. Defect Classification (category-first, then source-level plausible distractors)
    dtype = record["defect_type"]
    if dtype:
        cat_others = [t for t in sorted(category_type_pool) if t.casefold() != dtype.casefold()]
        src_others = [
            t for t in sorted(source_type_pool)
            if t.casefold() != dtype.casefold() and t.casefold() not in {x.casefold() for x in cat_others}
        ]
        fb_others = [
            t for t in INDUSTRIAL_DEFECT_FALLBACK
            if t.casefold() != dtype.casefold()
            and t.casefold() not in {x.casefold() for x in cat_others + src_others}
        ]
        rng.shuffle(cat_others)
        rng.shuffle(src_others)
        rng.shuffle(fb_others)
        pool = cat_others + src_others + fb_others
        if len(pool) >= 3:
            mcqs.append(make_mcq(
                "Defect Classification",
                "What type of defect is visible in the product image?",
                dtype,
                pool[:3],
            ))

    # 4. Defect Description (hard-negative multi-attribute visual description)
    size_l = record["size_label"]
    tone = record["tone"]
    shape = record["shape"]
    orient = record["orientation"]
    contrast = record["contrast"]
    type_text = dtype or "surface defect"
    shape_text = f"{orient} elongated" if (shape == "elongated" and orient) else shape
    true_desc = f"A {size_l}, {tone}, {shape_text} {type_text} that is {contrast} in the {loc} area."

    alt_tone = COLOR_ALTERNATIVES.get(tone, "bright white")
    alt_contrast = CONTRAST_ALTERNATIVES.get(contrast, "brighter than the surrounding surface")
    alt_size = SIZE_ALTERNATIVES.get(size_l, "large")
    alt_shape = (
        f"{ORIENTATION_ALTERNATIVES[orient]} elongated"
        if (shape == "elongated" and orient in ORIENTATION_ALTERNATIVES)
        else SHAPE_ALTERNATIVES.get(shape, "compact round")
    )
    alt_loc = rng.choice([r for r in REGIONS if r != loc])

    neg1 = f"A {size_l}, {alt_tone}, {shape_text} {type_text} that is {alt_contrast} in the {loc} area."
    neg2 = f"A {alt_size}, {tone}, {alt_shape} {type_text} that is {contrast} in the {loc} area."
    neg3 = f"A {alt_size}, {alt_tone}, {alt_shape} {type_text} that is {alt_contrast} in the {alt_loc} area."
    # Deduplicate safety check
    distractors = []
    for cand in (neg1, neg2, neg3):
        if cand != true_desc and cand not in distractors:
            distractors.append(cand)
    if len(distractors) == 3:
        mcqs.append(make_mcq(
            "Defect Description",
            "Which description best matches the appearance of the defect in the product image?",
            true_desc,
            distractors,
        ))
    return mcqs


def audit_mmad_overlap(splits, mmad_images_root):
    known = {}
    for split, rows in splits.items():
        for row in rows:
            key = file_digest(row["image"])
            if key in known and known[key][0] != split:
                raise ValueError(f"Image appears in both splits: {known[key][1]} vs {row['image']}")
            known[key] = (split, row["image"])
    checked = 0
    for path in mmad_images_root.rglob("*"):
        if path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"} or not path.is_file():
            continue
        if file_digest(str(path)) in known:
            raise ValueError(f"Training/val image overlaps MMAD bytes: {path}")
        checked += 1
    if checked < 8366:
        raise ValueError(f"Expected MMAD image tree (>= 8366 files), found {checked} in {mmad_images_root}")
    return checked


def assign_references(rows, all_split_normals, seed):
    """Attach a same-category (and same-view for Real-IAD), different-group normal ref to 100% of eligible queries."""
    pools = defaultdict(list)
    for norm in all_split_normals:
        pools[(norm["source"], norm["category"], norm.get("view"))].append(norm)
    for key in pools:
        pools[key].sort(key=lambda r: stable_rank(seed, "refpool", r["id"]))
    for row in rows:
        pool = pools.get((row["source"], row["category"], row.get("view")), [])
        ref = None
        if pool:
            start = int.from_bytes(stable_rank(seed, "refpick", row["id"])[:4], "big") % len(pool)
            for i in range(len(pool)):
                cand = pool[(start + i) % len(pool)]
                if cand["group"] != row["group"] and file_digest(cand["image"]) != file_digest(row["image"]):
                    ref = str(cand["image"])
                    break
        row["ref"] = ref


def prepare(raw_root, out_dir, mmad_images, caps, seed, skip_mmad_audit=False):
    raw_root = Path(raw_root).resolve()
    out_dir = Path(out_dir).resolve()
    pools = defaultdict(list)
    normal_pools = defaultdict(list)
    raw_counts = Counter()

    active_sources = [s for s in SOURCES if caps[s]["train"] != 0 or caps[s]["val"] != 0]
    for source in active_sources:
        print(f"Indexing {source} ...", flush=True)
        source_root = (raw_root / source).resolve()
        adapter = importlib.import_module("md_" + source)
        kwargs = {"defer_masks": True} if source == "realiad" else {}
        seen = set()
        group_splits = {}
        for row in adapter.records(source_root, **kwargs):
            path = Path(row["image"]).resolve()
            if path in seen:
                raise ValueError(f"Duplicate image in {source}: {path}")
            seen.add(path)
            image_id = path.relative_to(source_root).as_posix()
            group = f"{source}/{row['category']}/{row['group']}"
            split = split_of(source, group, row["official_split"], seed)
            if group_splits.setdefault(group, split) != split:
                raise ValueError(f"Group crosses train/val split: {group}")
            rec = dict(row, id=f"{source}:{image_id}", image=path, group=group, split=split)
            pools[(source, split)].append(rec)
            if not rec["label"] and rec.get("reference_ok", True):
                normal_pools[(source, split)].append(rec)
            raw_counts[f"{source}/{split}/{'defect' if rec['label'] else 'normal'}"] += 1

    # Collect defect-type vocabularies per source and per (source, category) from training split only
    source_types = defaultdict(set)
    category_types = defaultdict(set)
    for (source, split), items in pools.items():
        if split != "train":
            continue
        for item in items:
            t = type_name(item.get("defect_type"))
            if t:
                source_types[source].add(t)
                category_types[(source, item["category"])].add(t)

    splits_out = {}
    summary_stats = {}
    for split in ("train", "val"):
        selected = []
        for source in active_sources:
            limit = caps[source][split]
            if limit == 0:
                continue
            pool = pools[(source, split)]
            chosen = select_stratified(pool, None if limit < 0 else limit, seed)
            assign_references(chosen, normal_pools[(source, split)], seed)
            selected.extend(chosen)

        vision_info = _index_vision_masks(selected, raw_root)
        materialized = []
        stats = defaultdict(Counter)
        for item in selected:
            path = Path(item["image"]).resolve()
            if not item["label"]:
                mask_bool = None
                dtype = None
            elif item["source"] == "vision":
                with Image.open(path) as im:
                    w, h = im.size
                mask_bool, dtype = _vision_union_mask(vision_info[path], w, h)
                dtype = dtype or item.get("defect_type")
            elif item["source"] == "realiad":
                mask_bool = read_mask(item["mask_path"])
                dtype = item.get("defect_type")
            else:
                defect_dir = path.parent.name
                mask_path = path.parents[2] / "ground_truth" / defect_dir / (path.stem + "_mask.png")
                mask_bool = read_mask(mask_path)
                dtype = item.get("defect_type")

            facts = extract_defect_facts(path, mask_bool, dtype)
            record = dict(
                id=item["id"],
                source=item["source"],
                category=item["category"],
                group=item["group"],
                view=item.get("view"),
                split=split,
                image=str(path),
                ref=item["ref"],
                **facts,
            )
            record["mcqs"] = build_mcqs(
                record,
                source_types[item["source"]],
                category_types[(item["source"], item["category"])],
                seed,
            )
            materialized.append(record)
            st = stats[item["source"]]
            st["images"] += 1
            st["defective" if record["defective"] else "normal"] += 1
            st["with_ref"] += int(record["ref"] is not None)
            for mcq in record["mcqs"]:
                st["mcq/" + mcq["task"]] += 1

        splits_out[split] = materialized
        summary_stats[split] = {src: dict(sorted(cnt.items())) for src, cnt in sorted(stats.items())}

    # Strict train/val group isolation check
    train_groups = {r["group"] for r in splits_out["train"]}
    val_groups = {r["group"] for r in splits_out["val"]}
    if train_groups & val_groups:
        raise ValueError(f"Train/val group overlap detected: {len(train_groups & val_groups)}")

    mmad_checked = 0
    if not skip_mmad_audit:
        print("Auditing exact image bytes against MMAD ...", flush=True)
        mmad_checked = audit_mmad_overlap(splits_out, Path(mmad_images).resolve())

    out_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out_dir.parent) as tmp:
        stage = Path(tmp) / "data"
        stage.mkdir()
        manifest_sha = {}
        for split, rows in splits_out.items():
            path = stage / f"{split}.jsonl"
            with path.open("w", encoding="utf-8", newline="\n") as handle:
                for row in rows:
                    print(json.dumps(row, ensure_ascii=False), file=handle)
            manifest_sha[split] = file_digest(path).hex()
        report = dict(
            seed=seed,
            caps=caps,
            mmad_files_checked=mmad_checked,
            train_images=len(splits_out["train"]),
            val_images=len(splits_out["val"]),
            train_mcqs=sum(len(r["mcqs"]) for r in splits_out["train"]),
            val_mcqs=sum(len(r["mcqs"]) for r in splits_out["val"]),
            raw_counts=dict(sorted(raw_counts.items())),
            splits=summary_stats,
            manifest_sha256=manifest_sha,
        )
        (stage / "counts.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        if out_dir.exists():
            old_counts = json.loads((out_dir / "counts.json").read_text(encoding="utf-8"))
            if old_counts.get("manifest_sha256") != manifest_sha:
                raise ValueError(f"Prepared FlowReg data differs; use a new --out directory: {out_dir}")
        else:
            os.rename(stage, out_dir)
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True, help="data/multidomain directory")
    parser.add_argument("--out", type=Path, required=True, help="Output data directory")
    parser.add_argument("--mmad-images", type=Path, default=Path("data/mmad/images"))
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--realiad-train", type=int, default=4000, help="-1 for all, 0 to exclude")
    parser.add_argument("--realiad-val", type=int, default=600)
    parser.add_argument("--mpdd-train", type=int, default=1000)
    parser.add_argument("--mpdd-val", type=int, default=137)
    parser.add_argument("--vision-train", type=int, default=880)
    parser.add_argument("--vision-val", type=int, default=300)
    parser.add_argument("--skip-mmad-audit", action="store_true")
    args = parser.parse_args()
    caps = {
        "realiad": {"train": args.realiad_train, "val": args.realiad_val},
        "mpdd": {"train": args.mpdd_train, "val": args.mpdd_val},
        "vision": {"train": args.vision_train, "val": args.vision_val},
    }
    import fcntl
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with (args.out.parent / (args.out.name + ".prepare.lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        prepare(args.raw, args.out, args.mmad_images, caps, args.seed, skip_mmad_audit=args.skip_mmad_audit)


if __name__ == "__main__":
    main()
