"""External supervised source: Real-IAD 1024px, using the official multi-view index."""
import json
import re
from pathlib import Path

from PIL import Image

from md_io import extract_zip, mask_boxes


REPO = "Real-IAD/Real-IAD"
REVISION = "6713deac4c5fb286c2139b2d674258a25af5ddde"
CATEGORIES = (
    "audiojack", "bottle_cap", "button_battery", "end_cap", "eraser", "fire_hood",
    "mint", "mounts", "pcb", "phone_battery", "plastic_nut", "plastic_plug",
    "porcelain_doll", "regulator", "rolled_strip_base", "sim_card_set", "switch",
    "tape", "terminalblock", "toothbrush", "toy", "toy_brick", "transistor1",
    "u_block", "usb", "usb_adaptor", "vcpill", "wooden_beads", "woodstick", "zipper",
)
DEFECT_NAMES = {
    "AK": "pit", "BX": "deformation", "CH": "abrasion", "HS": "scratch",
    "PS": "damage", "QS": "missing parts", "YW": "foreign objects", "ZW": "contamination",
}
# Tencent's sample-level evaluation identifies a part by the prefix before _C<view>_.
PART_VIEW = re.compile(r"^(.+)_C([1-5])_", re.IGNORECASE)


def download(root):
    from huggingface_hub import hf_hub_download
    from huggingface_hub.utils import GatedRepoError

    files = ["realiad_jsons.zip", *(f"realiad_1024/{name}.zip" for name in CATEGORIES)]
    for filename in files:
        print(f"Real-IAD: {filename}", flush=True)
        try:
            archive = hf_hub_download(REPO, filename, repo_type="dataset", revision=REVISION,
                                      local_dir=root / "archives")
        except GatedRepoError as exc:
            raise SystemExit(
                "Real-IAD requires approved Hugging Face dataset access. Accept the terms at "
                "https://huggingface.co/datasets/Real-IAD/Real-IAD, then authenticate on this "
                "server using 'hf auth login' with a read token for that account and retry."
            ) from exc
        extract_zip(Path(archive), root / Path(filename).parent)


def image_boxes(mask, image):
    with Image.open(image) as im, Image.open(mask) as m:
        w, h = im.size
        mw, mh = m.size
    boxes = mask_boxes(mask)
    if not boxes:
        raise ValueError(f"Real-IAD visible anomaly has an empty mask: {mask}")
    if (w, h) == (mw, mh):
        return boxes
    # The selected image resolution can differ from the annotation resolution.
    # Convert exclusive upper corners outward, preserving small connected components.
    if abs(w * mh - h * mw) > max(w, h, mw, mh):
        raise ValueError(f"Real-IAD image and mask aspect ratios differ: {image}, {mask}")
    return [[x1 * w // mw, y1 * h // mh, (x2 * w + mw - 1) // mw,
             (y2 * h + mh - 1) // mh] for x1, y1, x2, y2 in boxes]


def records(root, *, defer_masks=False):
    images = (root / "realiad_1024").resolve()
    for category in CATEGORIES:
        annotation = root / "realiad_jsons" / f"{category}.json"
        dataset = json.loads(annotation.read_text(encoding="utf-8-sig"))
        prefix = images / dataset["meta"]["prefix"]
        normal_class = dataset["meta"]["normal_class"]
        for split in ("train", "test"):
            for row in dataset[split]:
                image = (prefix / row["image_path"]).resolve()
                if row["category"] != category or not image.is_relative_to(images):
                    raise ValueError(f"Invalid Real-IAD metadata in {annotation}: {row}")
                if not image.is_file():
                    raise FileNotFoundError(image)
                part = PART_VIEW.match(image.stem)
                if not part:
                    raise ValueError(f"Missing physical-part ID/camera in Real-IAD filename: {image}")
                # The official loader uses a per-view label: some cameras do not see
                # the defect on a defective physical part and their mask_path is null.
                abnormal = row["anomaly_class"] != normal_class and row["mask_path"] is not None
                boxes, mask, defect_type = [], None, None
                if abnormal:
                    mask = (prefix / row["mask_path"]).resolve()
                    if not mask.is_relative_to(images):
                        raise ValueError(f"Invalid Real-IAD mask: {mask}")
                    if not mask.is_file():
                        raise FileNotFoundError(mask)
                    boxes = None if defer_masks else image_boxes(mask, image)
                    code = next((p.upper() for p in image.relative_to(images).parts[:-1]
                                 if p.upper() in DEFECT_NAMES), str(row["anomaly_class"]).upper())
                    defect_type = DEFECT_NAMES.get(code, row["anomaly_class"])
                physically_normal = split == "train" or "OK" in (
                    p.upper() for p in image.relative_to(images).parts[:-1]
                ) or part[1].upper().endswith("_OK")
                result = dict(source="realiad", category=category, image=image, group=part[1],
                              view="C" + part[2], label=abnormal, boxes=boxes, defect_type=defect_type,
                              official_split=split, reference_ok=physically_normal and not abnormal)
                if abnormal and defer_masks:
                    result["mask_path"] = mask
                yield result
