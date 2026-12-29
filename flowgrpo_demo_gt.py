"""Offline VisA mask lookup and post-inference filtering for demonstration only."""
import base64
from collections import Counter
from io import BytesIO
from pathlib import Path
import math
import re

import numpy as np
from PIL import Image

MIN_IOU = 0.50
MIN_COVERAGE = 0.80
DEFECT_TASKS = ("AD", "DL", "DC", "DD", "DA")


class Reject(ValueError):
    """This candidate cannot be presented as a verified result."""


def check(ok, reason):
    if not ok:
        raise Reject(reason)


def find_mask(key, entry, images_root, gt_root=None):
    """Resolve the pinned MMAD annotation, or an explicitly supplied VisA root."""
    match = re.fullmatch(r"VisA/([a-z0-9_]+)/test/bad/(\d+)\.JPG", key)
    if not match:
        return None
    category, stem = match.groups()
    relative = entry.get("mask_path")
    if relative != f"ground_truth/bad/{stem}.png":
        return None
    base = Path(gt_root) if gt_root is not None else Path(images_root)
    for root in (base / "VisA" / category, base / category):
        for path in (root / relative, root / "Data/Masks/Anomaly" / f"{stem}.png"):
            if path.is_file():
                return path
    return None


def read_mask(mask_path, image_path):
    """Preserve all positive class IDs, components and the native image grid."""
    with Image.open(image_path) as query, Image.open(mask_path) as gt:
        check(gt.size == query.size, "mask/image shape mismatch")
        check(gt.format == "PNG", "expected PNG mask")
        values = np.asarray(gt)
        if values.ndim == 3 and gt.mode in ("RGB", "RGBA"):
            values = values[:, :, :3].max(axis=2)
        check(values.ndim == 2, "unsupported mask encoding")
        mask = values > 0
    check(mask.any() and not mask.all(), "empty or invalid mask")
    return mask


def metrics(mask, bbox, heat):
    """Use half-open pixel boxes, all positive pixels and the raw maximum patch."""
    check(isinstance(bbox, dict) and bbox.get("kind") == "spatial_aperture", "missing predicted BBox")
    check(isinstance(heat, dict) and heat.get("kind") in ("flowreg_query_saliency", "patch_contribution"),
          "missing Heatmap")
    if heat["kind"] == "patch_contribution":
        check(isinstance(heat.get("fallback"), bool), "invalid Heatmap fallback flag")
    check(.5 <= bbox.get("gate", -1) <= 1, "weak focus gate")
    x1, y1, x2, y2 = bbox["xyxy"]
    check(0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1, "invalid BBox")
    h, w = mask.shape
    # Pixel centres inside the unmodified normalized prediction.
    left, right = math.ceil(x1*w - .5), math.ceil(x2*w - .5)
    top, bottom = math.ceil(y1*h - .5), math.ceil(y2*h - .5)
    check(left < right and top < bottom, "subpixel box")
    xs = np.flatnonzero(mask.any(axis=0))
    ys = np.flatnonzero(mask.any(axis=1))
    check(xs.size and ys.size, "empty mask")
    x0, x3, y0, y3 = int(xs[0]), int(xs[-1])+1, int(ys[0]), int(ys[-1])+1
    common = max(0, min(right, x3)-max(left, x0)) * max(0, min(bottom, y3)-max(top, y0))
    box_area = (right-left)*(bottom-top)
    union = box_area + (x3-x0)*(y3-y0) - common
    inside = int(mask[top:bottom, left:right].sum())
    area = int(mask.sum())
    gh, gw, peak = heat["h"], heat["w"], heat.get("peak_index")
    values = heat["values"]
    check(isinstance(peak, int) and gh > 0 and gw > 0 and gh*gw == len(values)
          and 0 <= peak < len(values) and values[peak] == max(values) == 255 and min(values) == 0,
          "invalid Heatmap peak")
    row, col = divmod(peak, gw)
    cx, cy = (col+.5)/gw, (row+.5)/gh
    px, py = int(cx*w), int(cy*h)
    return dict(box_iou=common/union, coverage=inside/area, mask_iou=inside/(area+box_area-inside),
                gt_pixels=area, covered_pixels=inside, gt_box=[x0, y0, x3, y3],
                width=w, height=h, peak_xy=[px, py], peak_hit=bool(mask[py, px]),
                peak_in_box=bool(x1 <= cx < x2 and y1 <= cy < y2))


def validate_location(mask, bbox, heat):
    stats = metrics(mask, bbox, heat)
    check(stats["box_iou"] >= MIN_IOU, "low BBox IoU")
    check(stats["coverage"] >= MIN_COVERAGE, "low GT pixel coverage")
    check(stats["peak_hit"] and stats["peak_in_box"], "Heatmap peak off defect")
    # A separate lossless, binary display layer. Never used as model input.
    png = BytesIO()
    Image.fromarray(mask).save(png, format="PNG")
    stats["png"] = "data:image/png;base64," + base64.b64encode(png.getvalue()).decode("ascii")
    return stats


def eligible_pool(pool, annotation, images_root, gt_root=None):
    """Do cheap file and annotation checks before loading any model."""
    located = {}
    eligible = {t: [] for t in pool}
    for task, rows in pool.items():
        for row in rows:
            key = row["image"]
            if "/test/good/" in key:
                if task in ("AD", "OC", "OA") and annotation[key].get("mask_path") is None:
                    eligible[task].append(row)
                continue
            if task not in DEFECT_TASKS or "/test/bad/" not in key:
                continue
            if key not in located:
                located[key] = find_mask(key, annotation[key], images_root, gt_root)
            if located[key] is not None:
                eligible[task].append(row)
    masks = {k: v for k, v in located.items() if v is not None}
    print(f"VisA masks: {len(masks)} / {len(located)} distinct candidate photos", flush=True)
    if not masks:
        raise ValueError("No matching GT masks. Check data/mmad/images/VisA/<product>/ground_truth/bad/<id>.png "
                         "or use --gt-root /path/to/VisA (original <product>/Data/Masks/Anomaly/<id>.png).")
    missing = [t for t in DEFECT_TASKS if not any(a["image"] in masks for a in eligible.get(t, ()))]
    if missing:
        raise ValueError(f"No correct defect candidate with GT mask for {missing}. Check --gt-root and evaluation.")
    return eligible, masks


class Screen:
    """One GPU replay per attempted question. GT is only inspected outside replay."""

    def __init__(self, replay, masks, images_root):
        self.replay = replay
        self.masks = masks
        self.images_root = Path(images_root)
        self.reasons = Counter()
        self.counts = Counter()
        self.results = {}

    def __call__(self, item):
        key = (item["image"], item["idx"])
        if key in self.results:
            return self.results[key]
        task = item["t"]
        self.counts[task] += 1
        passed = False
        try:
            mask = None
            if "/test/bad/" in key[0]:
                check(key[0] in self.masks, "missing GT")
                mask = read_mask(self.masks[key[0]], self.images_root / key[0])
            check(self.replay(item), "replay mismatch")
            check(item.get("map"), "no Heatmap")
            if mask is not None:
                item["gt"] = validate_location(mask, item.get("bbox"), item["map"])
            else:
                check("bbox" not in item, "unexpected box on normal image")
            passed = True
        except (Reject, OSError) as exc:
            self.reasons[str(exc)] += 1
            for field in ("map", "bbox", "gt"):
                item.pop(field, None)
        self.results[key] = passed
        if passed or len(self.results) % 25 == 0:
            print(f"Screened {len(self.results)}: {dict(self.counts)} | accepted {sum(self.results.values())} "
                  f"| rejected {dict(self.reasons)}", flush=True)
        return passed
