"""Prepare multi-task industrial inspection data for FlowReg (v2) without MMAD overlap.

Key design principles backed by MMAD 39,670-question error forensics:
1. Preserves 100% of available normal references on Real-IAD and MPDD.
2. Photometric debiasing: prevents heuristic color/tone labels ("brownish", "yellowish",
   "discolored") from polluting geometric/structural defects (scratch, crack, dent,
   deformation, breakage, missing parts), eliminating the 337x Discoloration collapse.
3. 4-slot factorized privileged teacher facts (Status / Spatial / Geometry / Photometry)
   for orthogonal register subspace supervision.
4. Self-supervised synthetic logical/compositional anomalies (missing component, extra
   component, misalignment, color mismatch) synthesized strictly from Real-IAD/MPDD
   normal images (0% MMAD overlap) to bridge physical-surface training to logical tasks.
5. Diverse MMAD-style natural-language QA templates + explicit hard-negative distractors
   (e.g., Discoloration on non-color defects; Logical vs Physical anomaly contrasts).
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
from PIL import Image, ImageFilter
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
INDUSTRIAL_DEFECT_FALLBACK = (
    "scratch", "pit", "dent", "contamination", "deformation",
    "abrasion", "crack", "missing parts", "foreign objects", "discoloration",
)
PHOTOMETRIC_DEFECT_KEYWORDS = (
    "rust", "stain", "color", "discolor", "contamin", "paint",
    "burn", "burnt", "oil", "oxid", "fade", "tint", "spot", "bleach",
)
GEOMETRIC_DEFECT_KEYWORDS = (
    "scratch", "crack", "dent", "hole", "deform", "bent", "bend",
    "missing", "break", "chip", "tear", "cut", "warp", "mismatch",
    "misalign", "extra", "abrasion", "pit", "damage", "crush", "burr",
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

AD_QUESTIONS = (
    "Is there any visible manufacturing defect in the inspection image?",
    "Is there any defect in the object?",
    "Does the inspected product contain any anomaly compared with the normal reference?",
)
DL_QUESTIONS = (
    "Where is the main defect located in the product image?",
    "There is a defect in the object. Where is the defect located?",
    "Which region of the inspection image contains the primary anomaly?",
)
DC_QUESTIONS = (
    "What type of defect is visible in the product image?",
    "There is a defect in the object. What is the type of the defect?",
    "Which category best describes the anomaly visible in the inspection image?",
)
DD_QUESTIONS = (
    "Which description best matches the appearance of the defect in the product image?",
    "There is a defect in the object. What is the appearance of the defect?",
    "How can the visible anomaly in the inspection image best be described?",
)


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


def extract_photometric_details(rgb_array, mask_bool):
    """Measure deterministic brightness contrast, tone, color shift, and luminance delta."""
    h, w = rgb_array.shape[:2]
    mh, mw = mask_bool.shape
    if (mh, mw) != (h, w):
        resized = Image.fromarray(mask_bool.astype(np.uint8) * 255).resize((w, h), Image.Resampling.NEAREST)
        mask_bool = np.asarray(resized) > 0
    if not mask_bool.any():
        return "similar in brightness to the surrounding surface", "discolored", 0.0, 0.0

    ys, xs = np.nonzero(mask_bool)
    y0, y1 = max(0, int(ys.min()) - 24), min(h, int(ys.max()) + 25)
    x0, x1 = max(0, int(xs.min()) - 24), min(w, int(xs.max()) + 25)
    patch_rgb = rgb_array[y0:y1, x0:x1].astype(np.float32)
    patch_mask = mask_bool[y0:y1, x0:x1]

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

    return contrast, tone, color_shift, delta_lum


def extract_photometric_cues(rgb_array, mask_bool):
    contrast, tone, _, _ = extract_photometric_details(rgb_array, mask_bool)
    return contrast, tone


def is_photometric_defect(defect_type, color_shift, anomaly_regime="physical"):
    """Gate color/tone language so geometric/logical defects do NOT trigger Discoloration bias."""
    low = (defect_type or "").casefold()
    if any(k in low for k in PHOTOMETRIC_DEFECT_KEYWORDS):
        return True
    if anomaly_regime == "logical":
        return "color" in low
    if any(k in low for k in GEOMETRIC_DEFECT_KEYWORDS):
        return False
    return float(color_shift) >= 42.0


def area_size_label(area_fraction):
    if area_fraction < 0.002:
        return "tiny"
    if area_fraction < 0.012:
        return "small"
    if area_fraction < 0.05:
        return "medium-sized"
    return "large"


def _short_contrast(contrast):
    if "darker" in (contrast or ""):
        return "darker"
    if "brighter" in (contrast or ""):
        return "brighter"
    return "similar brightness"


def build_slot_facts(
    defective,
    anomaly_regime="physical",
    defect_type=None,
    location=None,
    size_label=None,
    shape_text=None,
    tone=None,
    contrast=None,
    photometric_salient=False,
):
    """Build 4 disentangled semantic slot strings for Factorized Register Flow (K = 4 x 6)."""
    if not defective:
        return {
            "status": "Status: normal, matches reference.",
            "spatial": "Location: none, entire intact.",
            "geometry": "Geometry: intact, normal shape.",
            "photometry": "Appearance: uniform, normal color.",
        }
    status = (
        "Status: logical structural anomaly."
        if anomaly_regime == "logical"
        else "Status: physical surface defect."
    )
    spatial = f"Location: {location or 'surface'}, {size_label or 'visible'}."
    mech = defect_type or ("logical anomaly" if anomaly_regime == "logical" else "surface defect")
    geometry = f"Mechanism: {mech}, {shape_text or 'irregular'}."
    sc = _short_contrast(contrast)
    if photometric_salient:
        photometry = f"Appearance: {tone or 'discolored'}, {sc}."
    else:
        photometry = f"Appearance: structural, {sc}."
    return {
        "status": status,
        "spatial": spatial,
        "geometry": geometry,
        "photometry": photometry,
    }


def extract_defect_facts(image_path, mask_bool, defect_type, anomaly_regime="physical"):
    """Compute grounded spatial, morphological, photometric, and 4-slot facts for one image."""
    with Image.open(image_path) as photo:
        rgb = np.asarray(photo.convert("RGB"))
    height, width = rgb.shape[:2]

    if mask_bool is None or not mask_bool.any():
        slots = build_slot_facts(defective=False, anomaly_regime="normal")
        return dict(
            defective=False,
            anomaly_regime="normal",
            photometric_salient=False,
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
            color_shift=0.0,
            slot_facts=slots,
            summary=(
                "Status: normal. No visible manufacturing defect. "
                "Surface color, texture, and structure match the normal reference image."
            ),
            description=None,
        )

    mh, mw = mask_bool.shape
    sx, sy = width / mw, height / mh
    labels, _ = ndimage.label(mask_bool, structure=np.ones((3, 3), dtype=bool))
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
    contrast, tone, color_shift, _ = extract_photometric_details(rgb, main_full_mask)
    loc = region_cell(main_box, width, height)
    zoom = zoom_crop_box(main_box, width, height)
    bbox_norm = [
        math.floor(1000 * main_box[0] / width),
        math.floor(1000 * main_box[1] / height),
        math.ceil(1000 * main_box[2] / width),
        math.ceil(1000 * main_box[3] / height),
    ]

    clean_type = type_name(defect_type) or (defect_type.replace("_", " ").strip() if defect_type else None)
    photometric_salient = is_photometric_defect(clean_type, color_shift, anomaly_regime=anomaly_regime)
    shape_text = f"{orientation} elongated" if (shape == "elongated" and orientation) else shape
    count_text = "single region" if len(components) == 1 else f"{len(components)} regions"
    type_text = clean_type or ("logical anomaly" if anomaly_regime == "logical" else "surface defect")

    slots = build_slot_facts(
        defective=True,
        anomaly_regime=anomaly_regime,
        defect_type=type_text,
        location=loc,
        size_label=size_label,
        shape_text=shape_text,
        tone=tone,
        contrast=contrast,
        photometric_salient=photometric_salient,
    )
    if photometric_salient:
        description = f"a {size_label}, {tone}, {shape_text} {type_text} ({contrast}) in the {loc} area"
        summary = (
            f"Status: {anomaly_regime} defect. Defect type: {type_text}. Location: {loc}. "
            f"Size: {size_label} ({count_text}). Shape: {shape_text}. "
            f"Appearance: {tone}, {contrast}."
        )
    else:
        description = f"a {size_label}, {shape_text} {type_text} ({contrast}) in the {loc} area"
        summary = (
            f"Status: {anomaly_regime} defect. Defect type: {type_text}. Location: {loc}. "
            f"Size: {size_label} ({count_text}). Shape: {shape_text}. "
            f"Appearance: structural contrast ({contrast})."
        )
    return dict(
        defective=True,
        anomaly_regime=anomaly_regime,
        photometric_salient=bool(photometric_salient),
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
        color_shift=round(float(color_shift), 2),
        slot_facts=slots,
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


def _find_salient_box(rgb_arr, rng):
    """Locate a foreground-rich patch box inside the product image for clean logical synthesis."""
    h, w = rgb_arr.shape[:2]
    gray = (0.299 * rgb_arr[:, :, 0] + 0.587 * rgb_arr[:, :, 1] + 0.114 * rgb_arr[:, :, 2]).astype(np.float32)
    border = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    bg_med = float(np.median(border))
    diff = np.abs(gray - bg_med)
    # Also include local gradient energy to pick structured object regions
    gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
    gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
    score = diff + 2.0 * (gx + gy)
    margin_y, margin_x = max(16, int(0.14 * h)), max(16, int(0.14 * w))
    inner = score[margin_y : max(margin_y + 1, h - margin_y), margin_x : max(margin_x + 1, w - margin_x)]
    ys, xs = np.nonzero(inner >= np.percentile(inner, 78))
    if len(xs) > 0:
        pick = rng.randrange(len(xs))
        cy = int(ys[pick]) + margin_y
        cx = int(xs[pick]) + margin_x
    else:
        cy = rng.randint(margin_y, max(margin_y, h - margin_y))
        cx = rng.randint(margin_x, max(margin_x, w - margin_x))

    frac_w = rng.uniform(0.11, 0.22)
    frac_h = rng.uniform(0.11, 0.22)
    bw = max(32, int(w * frac_w))
    bh = max(32, int(h * frac_h))
    x1 = max(8, min(cx - bw // 2, w - bw - 8))
    y1 = max(8, min(cy - bh // 2, h - bh - 8))
    return x1, y1, x1 + bw, y1 + bh


def _feathered_alpha(bh, bw, feather=6):
    mask = np.ones((bh, bw), dtype=np.float32)
    f = min(feather, max(1, min(bh, bw) // 5))
    for i in range(f):
        val = float(i + 1) / float(f + 1)
        mask[i, :] = np.minimum(mask[i, :], val)
        mask[bh - 1 - i, :] = np.minimum(mask[bh - 1 - i, :], val)
        mask[:, i] = np.minimum(mask[:, i], val)
        mask[:, bw - 1 - i] = np.minimum(mask[:, bw - 1 - i], val)
    return mask[:, :, None]


def synthesize_one_logical_image(src_image_path, dst_image_path, op_kind, seed):
    """Synthesize a clean compositional/logical anomaly on a normal image (0% MMAD overlap).

    Supported op_kind values:
      - ``missing component``: smoothly erase a foreground sub-part using border/background fill
      - ``extra component``: duplicate a clean foreground sub-part to a displaced valid location
      - ``misalignment``: shift and rotate a clean sub-part relative to the normal reference
      - ``color mismatch``: uniform hue shift on a localized component with intact surface texture
    """
    rng = random.Random(int.from_bytes(stable_rank(seed, "synth", src_image_path, op_kind)[:8], "big"))
    with Image.open(src_image_path) as im:
        rgb_img = im.convert("RGB")
    arr = np.asarray(rgb_img).copy()
    h, w = arr.shape[:2]
    x1, y1, x2, y2 = _find_salient_box(arr, rng)
    bw, bh = x2 - x1, y2 - y1
    alpha = _feathered_alpha(bh, bw, feather=max(4, min(bh, bw) // 8))
    mask = np.zeros((h, w), dtype=bool)

    if op_kind == "missing component":
        # Sample clean background color from image borders (median RGB + gentle local blur noise)
        borders = np.concatenate([arr[0:6, :, :].reshape(-1, 3), arr[-6:, :, :].reshape(-1, 3)], axis=0)
        bg_rgb = np.median(borders, axis=0).astype(np.float32)
        patch = arr[y1:y2, x1:x2].astype(np.float32)
        filled = patch * (1.0 - alpha) + bg_rgb[None, None, :] * alpha
        arr[y1:y2, x1:x2] = np.clip(filled, 0, 255).astype(np.uint8)
        mask[y1:y2, x1:x2] = True
    elif op_kind == "extra component":
        src_patch = arr[y1:y2, x1:x2].astype(np.float32)
        dx = rng.choice([-1, 1]) * rng.randint(max(16, bw // 2), max(24, int(bw * 1.1)))
        dy = rng.choice([-1, 1]) * rng.randint(max(16, bh // 2), max(24, int(bh * 1.1)))
        nx1 = max(8, min(x1 + dx, w - bw - 8))
        ny1 = max(8, min(y1 + dy, h - bh - 8))
        nx2, ny2 = nx1 + bw, ny1 + bh
        dst_patch = arr[ny1:ny2, nx1:nx2].astype(np.float32)
        blended = dst_patch * (1.0 - alpha) + src_patch * alpha
        arr[ny1:ny2, nx1:nx2] = np.clip(blended, 0, 255).astype(np.uint8)
        mask[ny1:ny2, nx1:nx2] = True
    elif op_kind == "misalignment":
        sub = rgb_img.crop((x1, y1, x2, y2))
        angle = rng.choice([-1, 1]) * rng.uniform(18.0, 35.0)
        rot = np.asarray(sub.rotate(angle, resample=Image.Resampling.BICUBIC, expand=False)).astype(np.float32)
        # Keep interior ellipse/feathered blend so rotated part clearly misaligns against reference
        orig = arr[y1:y2, x1:x2].astype(np.float32)
        blended = orig * (1.0 - alpha) + rot * alpha
        arr[y1:y2, x1:x2] = np.clip(blended, 0, 255).astype(np.uint8)
        mask[y1:y2, x1:x2] = True
    elif op_kind == "color mismatch":
        sub_hsv = np.asarray(rgb_img.crop((x1, y1, x2, y2)).convert("HSV")).copy()
        shift = rng.randint(55, 175)
        sub_hsv[:, :, 0] = (sub_hsv[:, :, 0].astype(np.int32) + shift) % 256
        sub_hsv[:, :, 1] = np.clip(sub_hsv[:, :, 1].astype(np.int32) + 45, 55, 255).astype(np.uint8)
        recolored = np.asarray(
            Image.frombytes("HSV", (sub_hsv.shape[1], sub_hsv.shape[0]), sub_hsv.tobytes()).convert("RGB")
        ).astype(np.float32)
        orig = arr[y1:y2, x1:x2].astype(np.float32)
        blended = orig * (1.0 - alpha) + recolored * alpha
        arr[y1:y2, x1:x2] = np.clip(blended, 0, 255).astype(np.uint8)
        mask[y1:y2, x1:x2] = True
    else:
        raise ValueError(f"Unsupported logical anomaly kind: {op_kind}")

    dst_image_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(dst_image_path, quality=95)
    return mask


LOGICAL_ANOMALY_KINDS = ("missing component", "extra component", "misalignment", "color mismatch")


def build_mcqs(record, source_type_pool, category_type_pool, seed):
    """Build 4-task MMAD-aligned MCQs (AD, DL, DC, DD) with anti-Discoloration hard negatives."""
    rng = random.Random(int.from_bytes(stable_rank(seed, "mcq", record["id"])[:8], "big"))
    mcqs = []
    regime = record.get("anomaly_regime", "physical" if record["defective"] else "normal")
    photo_salient = bool(record.get("photometric_salient", False))

    def make_mcq(task_name, question, truth, distractors):
        choices = [truth, *distractors]
        rng.shuffle(choices)
        letters = "ABCD"[:len(choices)]
        options = dict(zip(letters, choices))
        gold = next(k for k, v in options.items() if v == truth)
        return dict(task=task_name, question=question, options=options, answer=gold)

    # 1. Anomaly Detection (all images: normal, physical defect, and logical anomaly)
    mcqs.append(make_mcq(
        "Anomaly Detection",
        rng.choice(AD_QUESTIONS),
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
        rng.choice(DL_QUESTIONS),
        f"In the {loc} area.",
        [f"In the {d} area." for d in loc_distractors],
    ))

    # 3. Defect Classification — explicitly inject hard-negative Discoloration & Logical/Physical contrasts
    dtype = record["defect_type"]
    if dtype:
        if regime == "logical":
            # Mix specific logical subtype (50%) and high-level "Logical anomaly" (50%)
            if rng.random() < 0.5:
                truth_dc = "Logical anomaly"
                distractors_dc = ["Physical surface defect", "Discoloration", rng.choice(["Scratch", "Crack", "Corrosion"])]
            else:
                truth_dc = dtype
                others = [k for k in LOGICAL_ANOMALY_KINDS if k != dtype]
                hard = "Discoloration" if not photo_salient else "Scratch"
                distractors_dc = [hard, *rng.sample(others, 2)]
            mcqs.append(make_mcq(
                "Defect Classification",
                rng.choice(DC_QUESTIONS),
                truth_dc,
                distractors_dc[:3],
            ))
        else:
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

            chosen_distractors = []
            # Anti-collapse hard negative: teach model to REJECT "Discoloration" on non-color defects!
            if (not photo_salient) and ("discolor" not in dtype.casefold()) and rng.random() < 0.65:
                chosen_distractors.append("Discoloration")
            # Contrast physical defects against Logical anomaly so model distinguishes both regimes
            if rng.random() < 0.30 and "logical" not in dtype.casefold():
                chosen_distractors.append("Logical anomaly")
            for cand in pool:
                if len(chosen_distractors) >= 3:
                    break
                if cand.casefold() != dtype.casefold() and cand.casefold() not in {x.casefold() for x in chosen_distractors}:
                    chosen_distractors.append(cand)
            if len(chosen_distractors) >= 3:
                mcqs.append(make_mcq(
                    "Defect Classification",
                    rng.choice(DC_QUESTIONS),
                    dtype,
                    chosen_distractors[:3],
                ))

    # 4. Defect Description — debiased structural vs photometric wording with hard negatives
    size_l = record["size_label"]
    tone = record["tone"]
    shape = record["shape"]
    orient = record["orientation"]
    contrast = record["contrast"]
    type_text = dtype or "surface defect"
    shape_text = f"{orient} elongated" if (shape == "elongated" and orient) else shape

    alt_tone = COLOR_ALTERNATIVES.get(tone, "bright white")
    alt_contrast = CONTRAST_ALTERNATIVES.get(contrast, "brighter than the surrounding surface")
    alt_size = SIZE_ALTERNATIVES.get(size_l, "large")
    alt_shape = (
        f"{ORIENTATION_ALTERNATIVES[orient]} elongated"
        if (shape == "elongated" and orient in ORIENTATION_ALTERNATIVES)
        else SHAPE_ALTERNATIVES.get(shape, "compact round")
    )
    alt_loc = rng.choice([r for r in REGIONS if r != loc])

    if regime == "logical":
        logical_phrases = {
            "missing component": f"A missing component leaving an unexpected gap in the {loc} area compared with the normal reference.",
            "extra component": f"An extra duplicated component appearing unexpectedly in the {loc} area compared with the normal reference.",
            "misalignment": f"A misaligned or rotated component displaced from its normal orientation in the {loc} area.",
            "color mismatch": f"A localized color mismatch where the component hue differs cleanly from the normal reference in the {loc} area.",
        }
        true_desc = logical_phrases.get(
            type_text,
            f"A {size_l} logical structural anomaly in the {loc} area differing from the normal reference.",
        )
        neg1 = f"A surface discoloration or brownish stain spreading across the {loc} area."
        neg2 = f"A {alt_size}, {alt_shape} surface crack located in the {alt_loc} area."
        neg3 = f"A fine surface scratch with rough abrasion located in the {alt_loc} area."
    elif photo_salient:
        true_desc = f"A {size_l}, {tone}, {shape_text} {type_text} that is {contrast} in the {loc} area."
        neg1 = f"A {size_l}, {alt_tone}, {shape_text} {type_text} that is {alt_contrast} in the {loc} area."
        neg2 = f"A {alt_size}, {tone}, {alt_shape} {type_text} that is {contrast} in the {loc} area."
        neg3 = f"A {alt_size}, {alt_tone}, {alt_shape} {type_text} that is {alt_contrast} in the {alt_loc} area."
    else:
        # Non-photometric geometric/structural defect: describe geometry & contrast WITHOUT spurious color/discoloration!
        true_desc = f"A {size_l}, {shape_text} {type_text} that is {contrast} in the {loc} area."
        neg1 = f"A {size_l} brownish discoloration or surface stain in the {loc} area."
        neg2 = f"A {alt_size}, {alt_shape} {type_text} that is {alt_contrast} in the {loc} area."
        neg3 = f"A {alt_size}, {alt_shape} {type_text} located in the {alt_loc} area."

    distractors = []
    for cand in (neg1, neg2, neg3):
        if cand != true_desc and cand not in distractors:
            distractors.append(cand)
    if len(distractors) == 3:
        mcqs.append(make_mcq(
            "Defect Description",
            rng.choice(DD_QUESTIONS),
            true_desc,
            distractors,
        ))
    return mcqs


def audit_mmad_overlap(splits, mmad_images_root):
    known = {}
    for split, rows in splits.items():
        for row in rows:
            audit_path = row.get("src_image") if row.get("synthetic") else row["image"]
            if not audit_path:
                continue
            key = file_digest(audit_path)
            if key in known and known[key][0] != split:
                raise ValueError(f"Image appears in both splits: {known[key][1]} vs {audit_path}")
            known[key] = (split, audit_path)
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


def prepare(
    raw_root,
    out_dir,
    mmad_images,
    caps,
    seed,
    skip_mmad_audit=False,
    synth_logical_caps=None,
):
    raw_root = Path(raw_root).resolve()
    out_dir = Path(out_dir).resolve()
    synth_logical_caps = synth_logical_caps or {"train": 0, "val": 0}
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

    out_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out_dir.parent) as tmp:
        stage = Path(tmp) / "data"
        stage.mkdir()
        synth_root_final = out_dir / "synthetic_logical"
        synth_root_stage = stage / "synthetic_logical"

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

                facts = extract_defect_facts(
                    path, mask_bool, dtype,
                    anomaly_regime="physical" if item["label"] else "normal",
                )
                record = dict(
                    id=item["id"],
                    source=item["source"],
                    category=item["category"],
                    group=item["group"],
                    view=item.get("view"),
                    split=split,
                    image=str(path),
                    ref=item["ref"],
                    synthetic=False,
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
                st["photometric_salient"] += int(record["photometric_salient"])
                for mcq in record["mcqs"]:
                    st["mcq/" + mcq["task"]] += 1

            # Synthesize compositional/logical anomalies strictly from this split's own normal images
            n_synth = int(synth_logical_caps.get(split, 0))
            if n_synth > 0:
                norm_candidates = []
                for src in ("realiad", "mpdd"):
                    if src in active_sources:
                        norm_candidates.extend(normal_pools[(src, split)])
                # Avoid reusing the exact same normal images as normal queries when pool is large
                used_imgs = {r["image"] for r in materialized}
                fresh_norms = [x for x in norm_candidates if str(Path(x["image"]).resolve()) not in used_imgs]
                synth_pool = fresh_norms if len(fresh_norms) >= n_synth else norm_candidates
                chosen_norms = select_stratified(synth_pool, n_synth, seed + 777)
                # Assign same-category different-group normal references for every synthesized image
                all_norms_split = []
                for src in ("realiad", "mpdd"):
                    all_norms_split.extend(normal_pools[(src, split)])
                synth_copies = [dict(x) for x in chosen_norms]
                assign_references(synth_copies, all_norms_split, seed + 777)
                print(f"Synthesizing {len(synth_copies)} logical anomalies for {split} ...", flush=True)
                for idx_s, item in enumerate(synth_copies):
                    if item["ref"] is None:
                        continue
                    op_kind = LOGICAL_ANOMALY_KINDS[idx_s % len(LOGICAL_ANOMALY_KINDS)]
                    fname = f"{split}_{idx_s:05d}_{item['source']}_{item['category']}_{op_kind.replace(' ', '_')}.jpg"
                    stage_img = synth_root_stage / split / fname
                    final_img = synth_root_final / split / fname
                    mask_bool = synthesize_one_logical_image(Path(item["image"]).resolve(), stage_img, op_kind, seed + idx_s)
                    facts = extract_defect_facts(stage_img, mask_bool, op_kind, anomaly_regime="logical")
                    record = dict(
                        id=f"synth_logical:{split}:{idx_s:05d}:{item['id']}",
                        source=item["source"],
                        category=item["category"],
                        group=item["group"],
                        view=item.get("view"),
                        split=split,
                        image=str(final_img),
                        src_image=str(Path(item["image"]).resolve()),
                        ref=item["ref"],
                        synthetic=True,
                        **facts,
                    )
                    record["mcqs"] = build_mcqs(record, set(LOGICAL_ANOMALY_KINDS), set(LOGICAL_ANOMALY_KINDS), seed)
                    materialized.append(record)
                    st = stats["synth_logical"]
                    st["images"] += 1
                    st["defective"] += 1
                    st["with_ref"] += 1
                    st["kind/" + op_kind] += 1
                    for mcq in record["mcqs"]:
                        st["mcq/" + mcq["task"]] += 1

            splits_out[split] = materialized
            summary_stats[split] = {src: dict(sorted(cnt.items())) for src, cnt in sorted(stats.items())}

        train_groups = {r["group"] for r in splits_out["train"]}
        val_groups = {r["group"] for r in splits_out["val"]}
        if train_groups & val_groups:
            raise ValueError(f"Train/val group overlap detected: {len(train_groups & val_groups)}")

        mmad_checked = 0
        if not skip_mmad_audit:
            print("Auditing exact image bytes against MMAD ...", flush=True)
            mmad_checked = audit_mmad_overlap(splits_out, Path(mmad_images).resolve())

        manifest_sha = {}
        for split, rows in splits_out.items():
            path = stage / f"{split}.jsonl"
            with path.open("w", encoding="utf-8", newline="\n") as handle:
                for row in rows:
                    print(json.dumps(row, ensure_ascii=False), file=handle)
            manifest_sha[split] = file_digest(path).hex()
        report = dict(
            schema_version="v2",
            seed=seed,
            caps=caps,
            synth_logical_caps=synth_logical_caps,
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
    parser.add_argument("--raw", type=Path, default=Path("data/multidomain"), help="data/multidomain directory")
    parser.add_argument("--out", type=Path, default=Path("runs/flowreg-v2/data"), help="Output data directory")
    parser.add_argument("--mmad-images", type=Path, default=Path("data/mmad/images"))
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--realiad-train", type=int, default=8000, help="-1 for all, 0 to exclude")
    parser.add_argument("--realiad-val", type=int, default=600)
    parser.add_argument("--mpdd-train", type=int, default=1000)
    parser.add_argument("--mpdd-val", type=int, default=137)
    parser.add_argument("--vision-train", type=int, default=880)
    parser.add_argument("--vision-val", type=int, default=300)
    parser.add_argument("--synth-logical-train", type=int, default=1600, help="Synthetic logical anomalies for train")
    parser.add_argument("--synth-logical-val", type=int, default=160, help="Synthetic logical anomalies for val")
    parser.add_argument("--skip-mmad-audit", action="store_true")
    args = parser.parse_args()
    caps = {
        "realiad": {"train": args.realiad_train, "val": args.realiad_val},
        "mpdd": {"train": args.mpdd_train, "val": args.mpdd_val},
        "vision": {"train": args.vision_train, "val": args.vision_val},
    }
    synth_caps = {"train": args.synth_logical_train, "val": args.synth_logical_val}
    import fcntl
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with (args.out.parent / (args.out.name + ".prepare.lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        prepare(
            args.raw, args.out, args.mmad_images, caps, args.seed,
            skip_mmad_audit=args.skip_mmad_audit,
            synth_logical_caps=synth_caps,
        )


if __name__ == "__main__":
    main()
