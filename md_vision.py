"""Load the labeled train/val portions of the VISION workshop release."""

from collections import defaultdict
import json
import math
from pathlib import Path, PurePosixPath
import shutil
import tarfile
import tempfile


REPO = "VISION-Workshop/VISION-Datasets"
REVISION = "bc14e85d80c1ba9fedb7b3e8164d1800a805bf57"
CATEGORIES = (
    "Cable", "Capacitor", "Casting", "Console", "Cylinder", "Electronics",
    "Groove", "Hemisphere", "Lens", "PCB_1", "PCB_2", "Ring", "Screw", "Wood",
)
SPLITS = ("train", "val")
ANNOTATIONS = "_annotations.coco.json"


def relative_path(name):
    path = PurePosixPath(name)
    if not path.parts or path.is_absolute() or ".." in path.parts or "\\" in name or ":" in name:
        raise ValueError(f"Invalid path in VISION release: {name!r}")
    return path


def extract_category(archive, destination, category):
    # Publish complete categories atomically, so a stopped download can resume.
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=f".{category}-") as tmp:
        stage = Path(tmp) / category
        with tarfile.open(archive, "r|gz") as tar:
            for member in tar:
                if not member.isfile():
                    continue
                path = relative_path(member.name)
                if len(path.parts) < 3 or path.parts[0] != category or path.parts[1] not in SPLITS:
                    continue
                if any(part.startswith(".") for part in path.parts):
                    continue  # the release contains macOS metadata next to the actual photos
                output = Path(tmp).joinpath(*path.parts)
                output.parent.mkdir(parents=True, exist_ok=True)
                with tar.extractfile(member) as src, output.open("xb") as dst:
                    shutil.copyfileobj(src, dst)
        for split in SPLITS:
            if not (stage / split / ANNOTATIONS).is_file():
                raise ValueError(f"Missing {category}/{split}/{ANNOTATIONS} in {archive}")
        stage.rename(destination)


def download(root):
    from filelock import FileLock
    from huggingface_hub import hf_hub_download
    from huggingface_hub.utils import GatedRepoError

    root = Path(root).resolve()
    images = root / REVISION
    images.mkdir(parents=True, exist_ok=True)
    with FileLock(str(root / ".download.lock")):
        for category in CATEGORIES:
            destination = images / category
            if all((destination / split / ANNOTATIONS).is_file() for split in SPLITS):
                continue
            if destination.exists():
                raise RuntimeError(f"Incomplete extracted VISION category: {destination}")
            print(f"VISION: {category}", flush=True)
            try:
                archive = hf_hub_download(
                    repo_id=REPO, repo_type="dataset", revision=REVISION,
                    filename=f"{category}.tar.gz", local_dir=root / "archives" / REVISION,
                )
            except GatedRepoError as error:
                raise RuntimeError(
                    "VISION is gated. Accept the terms at "
                    f"https://huggingface.co/datasets/{REPO}, then sign in to Hugging Face "
                    "on this server with an approved account."
                ) from error
            extract_category(archive, destination, category)


def category_records(directory, category, split):
    with (directory / ANNOTATIONS).open(encoding="utf-8-sig") as file:
        data = json.load(file)
    names = {item["id"]: item["name"] for item in data["categories"]}
    annotations = defaultdict(list)
    for ann in data["annotations"]:
        annotations[ann["image_id"]].append(ann)
    ids = {item["id"] for item in data["images"]}
    if len(ids) != len(data["images"]) or not annotations.keys() <= ids:
        raise ValueError(f"Invalid COCO image IDs in {directory}")
    missing_label = 0
    unusable_label = 0
    for image in data["images"]:
        labels = annotations[image["id"]]
        if not labels:
            # An absent COCO defect annotation is not a certified normal label.
            missing_label += 1
            continue
        width, height = int(image["width"]), int(image["height"])
        if width <= 0 or height <= 0:
            raise ValueError(f"Invalid VISION image size in {directory}: {image}")
        filename = relative_path(image["file_name"])
        path = directory.joinpath(*filename.parts)
        if not path.is_file():
            raise FileNotFoundError(path)
        boxes, box_types = [], []
        for ann in labels:
            x, y, w, h = map(float, ann["bbox"])
            if not all(math.isfinite(v) for v in (x, y, w, h)):
                raise ValueError(f"Non-finite VISION box: {path} {ann['bbox']}")
            box = [max(0, x), max(0, y), min(width, x + w), min(height, y + h)]
            if ann.get("iscrowd") or ann.get("ignore") or box[0] >= box[2] or box[1] >= box[3]:
                break  # region count would be unreliable; exclude the whole image
            boxes.append(box)
            box_types.append(names[ann["category_id"]])
        if len(boxes) != len(labels):
            unusable_label += 1
            continue
        yield {
            "source": "vision", "image": str(path.resolve()), "category": category,
            "group": f"{category}/{split}/{filename}", "official_split": split, "label": True,
            "width": width, "height": height, "boxes": boxes, "box_types": box_types,
            "defect_type": box_types[0] if len(set(box_types)) == 1 else None,
        }
    if missing_label or unusable_label:
        print(f"VISION {category}/{split}: excluded {missing_label} unannotated images "
              f"and {unusable_label} images with ambiguous regions", flush=True)


def records(root):
    images = Path(root).resolve() / REVISION
    for category in CATEGORIES:
        for split in SPLITS:
            directory = images / category / split
            yield from category_records(directory, category, split)
