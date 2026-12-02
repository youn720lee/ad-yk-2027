"""Exercise native source joins, image provenance, mask filtering and loader replay on CPU."""
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from PIL import Image, ImageDraw

from morphology_data import prepare, vision_mask
from morphology_grpo import read_pairs


def write_json(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record), encoding="utf-8")


def draw_image(path, box, mode):
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new(mode, (100, 100), 0)
    ImageDraw.Draw(image).rectangle(box, fill="white")
    image.save(path)


def fixture(root):
    raw = root / "raw"
    sft = root / "sft" / "final"
    for name in ("adapter_config.json", "adapter_model.bin"):
        write_json(sft / name, {})
    categories = {"vision": "Cable", "mpdd": "tubes", "realiad": "audiojack"}
    vision = raw / "vision" / "release" / categories["vision"] / "train"
    rows, annotations, entries = [], [], []
    for i, (name, box) in enumerate([("scratch", (45, 45, 90, 50)), ("pit", (45, 45, 56, 56))]):
        for source, category in categories.items():
            if source == "vision":
                path = vision / f"{i}.png"
                x, y, right, bottom = box
                polygon = [x, y, right, y, right, bottom - 1, right - 1, bottom, x, bottom]
                annotations.append(dict(image_id=i, category_id=i, bbox=[x, y, right-x, bottom-y],
                                        segmentation=[polygon]))
            elif source == "mpdd":
                folder = raw / source / "MPDD" / category
                path = folder / "test" / name / f"{i}.png"
                draw_image(folder / "ground_truth" / name / f"{i}_mask.png", box, "L")
            else:
                folder = raw / source / "realiad_1024" / category
                code = ("HS", "AK")[i]
                relative = Path(code) / f"{i}_C1_7.png"
                mask_path = relative.with_name("mask.png")
                path = folder / relative
                draw_image(folder / mask_path, box, "L")
                entries.append(dict(image_path=str(relative), mask_path=str(mask_path), anomaly_class=code))
            draw_image(path, box, "RGB")
            rows.append(dict(source=source, category=category, group=f"{category}/{i}", image=str(path),
                             boxes=[[0, 0, 1000, 1000]], ref=None, split="train", complete=True))
    write_json(vision / "_annotations.coco.json",
               dict(images=[dict(id=i, file_name=f"{i}.png") for i in range(2)],
                    categories=[dict(id=i, name=n) for i, n in enumerate(("scratch", "pit"))],
                    annotations=annotations))
    write_json(raw / "realiad" / "realiad_jsons" / "audiojack.json",
               dict(meta=dict(prefix="audiojack"), train=[], test=entries))
    data = root / "train.jsonl"
    data.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    checksum = hashlib.sha256(data.read_bytes()).hexdigest()
    write_json(root / "counts.json", dict(manifest_sha256=dict(train=checksum), sft_qa=len(rows),
                                          splits=dict(train={s: dict(queries=2) for s in categories})))
    write_json(sft.parent / "run.json", dict(manifest_sha256=checksum, examples=len(rows)))
    return SimpleNamespace(data=data, image_root=raw, sft=sft, morphology_data=root / "output" / "train.jsonl")


class MorphologyDataTest(unittest.TestCase):
    def test_native_sources_preparation_and_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = fixture(Path(tmp).resolve())
            for _ in range(2):
                prepare(args.data, args.image_root, args.sft, args.morphology_data.parent, seed=17)
            rows = read_pairs(args)
            self.assertEqual(len(rows), 6)
            for row in rows:
                target = row["candidates"][row["target_index"]]
                other = row["candidates"][1 - row["target_index"]]
                expected = {"shape": "compact"} if row["defect_type"] == "pit" else {
                    "shape": "elongated", "orientation": "horizontal"}
                self.assertEqual(target["attributes"], expected)
                self.assertNotEqual(target["attributes"]["shape"], other["attributes"]["shape"])
                self.assertEqual(set(row["type_options"]), {"pit", "scratch"})
            Path(rows[0]["image"]).write_bytes(b"edited crop")
            with self.assertRaisesRegex(ValueError, "Patch contents changed"):
                read_pairs(args)

    def test_detection_box_is_not_a_mask(self):
        self.assertIsNone(vision_mask([], 30, 30))
        self.assertIsNone(vision_mask([[4, 4, 10, 4, 10, 20, 4, 20]], 30, 30))
