"""Read the exact audited image cohort that produced a multi-domain SFT adapter."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def read_training_rows(path, image_root, sft):
    path, image_root, sft = (Path(item).resolve() for item in (path, image_root, sft))
    if not (sft / "adapter_config.json").is_file() or not any(
        (sft / name).is_file() for name in ("adapter_model.safetensors", "adapter_model.bin")
    ):
        raise ValueError(f"Missing completed SFT adapter in {sft}")
    counts = json.loads(path.with_name("counts.json").read_text(encoding="utf-8"))
    sft_run = json.loads((sft.parent / "run.json").read_text(encoding="utf-8"))
    content = path.read_bytes()
    checksum = hashlib.sha256(content).hexdigest()
    if checksum != counts["manifest_sha256"]["train"] or checksum != sft_run["manifest_sha256"]:
        raise ValueError(f"{path} differs from the training manifest recorded by preparation or SFT")

    # The audited manifest already contains every selected query, optional normal
    # reference, and all ground-truth boxes. Do not resample or reconstruct labels.
    rows = [json.loads(line) for line in content.decode("utf-8").splitlines()]
    if len(rows) != counts["sft_qa"] or len(rows) != sft_run["examples"]:
        raise ValueError("Number of training rows differs from the preparation or SFT record")
    sources = ("vision", "realiad", "mpdd")
    expected = {s: counts["splits"]["train"][s]["queries"] for s in sources}
    if min(expected.values()) < 1 or Counter(r["source"] for r in rows) != expected:
        raise ValueError("Unexpected multi-domain training source counts")

    for row in rows:
        if row["split"] != "train" or row["complete"] is not True:
            raise ValueError(f"Expected an audited training row for {row['image']}")
        for field in ("image", "ref"):
            if field == "ref" and row[field] is None:
                continue
            image = Path(row[field]).resolve()
            if not image.is_relative_to(image_root / row["source"]) or not image.is_file():
                raise ValueError(f"Missing or unexpected {field} for {row['source']}: {image}")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("data", "image-root", "sft"):
        parser.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()
    rows = read_training_rows(args.data, args.image_root, args.sft)
    for source in sorted({r["source"] for r in rows}):
        subset = [r for r in rows if r["source"] == source]
        defects = sum(bool(r["boxes"]) for r in subset)
        paired = sum(r["ref"] is not None for r in subset)
        print(f"{source}: {len(subset)} queries, {defects} defect, {len(subset)-defects} normal, {paired} with references")
    print(f"Verified {len(rows)} training queries from {args.data} against {args.sft.parent / 'run.json'}")
