"""Metal Parts Defect Detection (Jezek et al.), version 1.

Official source: https://github.com/stepanje/MPDD
Pinned mirror: https://huggingface.co/datasets/meksamiao/mpdd
"""
import hashlib
from collections import Counter
from pathlib import Path

from PIL import Image

from md_io import extract_zip, mask_boxes


REPO = "meksamiao/mpdd"
REVISION = "7b6f213b2203f696b7018e8d94033fce6aacb30b"
ARCHIVE = "MPDD.zip"
SHA256 = "69f8da73eea4a31451a50251e5c261e83e0c53f2d1a39a7d4dfc78b5c434ddd6"
CATEGORIES = ("bracket_black", "bracket_brown", "bracket_white",
              "connector", "metal_plate", "tubes")
EXPECTED = {("train", False): 888, ("test", False): 176, ("test", True): 282}


def _dataset(root):
    # Accept the mirror layout or an already extracted copy from the authors.
    root = Path(root).resolve()
    for path in (root / "MPDD", root):
        if all((path / category).is_dir() for category in CATEGORIES):
            return path
    return None


def _index(dataset):
    samples = []
    expected_masks = set()
    counts = Counter()
    for category in CATEGORIES:
        folder = dataset / category
        for split in ("train", "test"):
            for image in sorted((folder / split).glob("*/*.png")):
                defect = image.parent.name
                abnormal = defect != "good"
                mask = None
                if abnormal:
                    mask = folder / "ground_truth" / defect / (image.stem + "_mask.png")
                    expected_masks.add(mask)
                counts[split, abnormal] += 1
                samples.append((category, split, image, defect, mask))
    actual_masks = set(dataset.glob("*/ground_truth/*/*.png"))
    if counts != EXPECTED or expected_masks != actual_masks:
        raise ValueError(f"Incomplete MPDD v1 in {dataset}: image counts={dict(counts)}, "
                         f"missing masks={len(expected_masks - actual_masks)}, "
                         f"unmatched masks={len(actual_masks - expected_masks)}")
    return samples


def download(root):
    root = Path(root).resolve()
    dataset = _dataset(root)
    if dataset is not None:
        try:
            _index(dataset)
        except ValueError:
            # Interrupted extraction of the pinned archive can be retried.
            if dataset == root:
                raise
        else:
            return

    archive = root / "downloads" / ARCHIVE
    if not archive.is_file():
        from huggingface_hub import hf_hub_download
        archive = Path(hf_hub_download(repo_id=REPO, repo_type="dataset", revision=REVISION,
                                       filename=ARCHIVE, local_dir=archive.parent))
    digest = hashlib.sha256()
    with archive.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != SHA256:
        raise ValueError(f"MPDD archive checksum mismatch: {archive}")
    extract_zip(archive, root, force=dataset is not None)
    _index(root / "MPDD")


def records(root):
    dataset = _dataset(root)
    if dataset is None:
        raise FileNotFoundError(f"MPDD missing under {root}. Run the download step or "
                                "extract the authors' MPDD v1 distribution here.")
    for category, split, image, defect, mask in _index(dataset):
        boxes = []
        if mask is not None:
            with Image.open(image) as photo, Image.open(mask) as annotation:
                if photo.size != annotation.size:
                    raise ValueError(f"Mask size differs from inspection image: {mask}")
            boxes = mask_boxes(mask)
            if not boxes:
                raise ValueError(f"Empty mask for a defective MPDD image: {mask}")
        yield dict(source="mpdd", image=image, category=category,
                   group=image.relative_to(dataset).as_posix(), official_split=split,
                   label=mask is not None, boxes=boxes,
                   defect_type=defect.replace("_", " ") if mask is not None else None)
