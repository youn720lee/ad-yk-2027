"""Resolve the exact foreground box represented by an existing morphology training crop."""
import hashlib
import json
from pathlib import Path

from PIL import Image, ImageChops

from evaluate_adapter import file_hash
from morphology_data import index_selected, padded_square, read_mask, regions, vision_mask


def resolve_target(row, annotations):
    path = Path(row["original_image"]).resolve()
    target = row["candidates"][row["target_index"]]
    crop = tuple(target["crop"])
    with Image.open(path) as image, Image.open(target["image"]) as patch:
        size = image.size
        current = image.crop(crop).convert("RGB")
        if current.size != patch.size or ImageChops.difference(current, patch.convert("RGB")).getbbox():
            raise ValueError(f"Original photo no longer matches prepared crop: {path}")
    if row["source"] == "vision":
        masks = ((vision_mask(ann.get("segmentation"), *size), name) for name, ann in annotations)
    else:
        mask_path, name = annotations
        masks = [(read_mask(mask_path), name)]
    matches = []
    for mask, name in masks:
        if mask is None or name != row["native_defect_type"]:
            continue
        for box, attrs, _, _ in regions(mask, name, *size):
            if padded_square(box, *size) == crop and attrs == target["attributes"]:
                matches.append(box)
    if len(matches) != 1:
        raise ValueError(f"Expected one original mask component for {path}, found {len(matches)}")
    return matches[0], size


def attach_targets(rows, image_root):
    # Source indexes expect the original image path, not the actor's padded patch.
    sources = [dict(row, image=row["original_image"]) for row in rows]
    info = index_selected(sources, image_root)
    fingerprint = hashlib.sha256()
    for row in rows:
        path = Path(row["original_image"]).resolve()
        box, size = resolve_target(row, info[path])
        row["target_box"], row["original_size"] = box, list(size)
        identity = [row["id"], row["target_box"], row["original_size"], file_hash(path)]
        fingerprint.update((json.dumps(identity, separators=(",", ":")) + "\n").encode())
    return fingerprint.hexdigest()
