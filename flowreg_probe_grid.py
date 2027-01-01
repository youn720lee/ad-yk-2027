"""Read-only 3x3 label and decoder checks on external data. No answer correction."""
from collections import Counter
import json

from flowreg_model import REGIONS_9, resolve_region_9_index


def grid_audit(records):
    counts = Counter()
    for r in records:
        counts["images"] += 1
        if not r["defective"]:
            continue
        counts["defective"] += 1
        loc = str(r.get("location") or "").replace("-", " ").replace("_", " ").lower()
        loc = " ".join(loc.split())
        if loc not in REGIONS_9:
            counts["noncanonical"] += 1
            continue
        # Reproduce the previous parser on canonical labels, independent of the fix.
        old = next(i for i, name in enumerate(REGIONS_9) if name in loc)
        expected = REGIONS_9.index(loc)
        if resolve_region_9_index(loc) != expected:
            raise ValueError("Non-bijective mapping from canonical regions to grid labels")
        bad = old != expected
        counts["legacy_wrong_target"] += int(bad)
        box = r.get("bbox_norm")
        if not (isinstance(box, (list, tuple)) and len(box) == 4):
            counts["legacy_wrong_no_gt_box"] += int(bad)
        elif resolve_region_9_index(bbox_norm=box) != expected:
            counts["bbox_center_disagrees"] += 1
        for q in r["mcqs"]:
            if q["task"] == "Defect Localization":
                text = q["options"][q["answer"]]
                counts["dl"] += 1
                counts["dl_gold_disagrees"] += int(resolve_region_9_index(text) != expected)
    return dict(counts)


def read_training_grid(path):
    with path.open(encoding="utf-8") as f:
        return grid_audit(json.loads(line) for line in f if line.strip())


def record_grid(results, items, ctx):
    """Compare the internal grid and decoder over the same 4 available options."""
    for i, it in enumerate(items):
        if it["task"] != "Defect Localization":
            continue
        mcq, rec = it["mcq"], it["record"]
        indices = [resolve_region_9_index(mcq["options"][k]) for k in sorted(mcq["options"])]
        if len(indices) != 4 or None in indices or len(set(indices)) != len(indices):
            continue
        row = results[rec["id"], it["mcq_idx"]]
        target = indices[row["gold"]]
        logits = ctx["spatial_pred"]["grid_logits"][i].float()
        row["grid4"] = int(logits[indices].argmax())
        top = int(logits.argmax())
        row["grid9_ok"] = top == target
        row["legacy_grid9_ok"] = top == (4 if target == 7 else target)
        row["has_ref"] = bool(rec.get("ref"))


def report_grid(rows, initial):
    dl = [r for r in rows if "grid4" in r]
    if not dl:
        return
    for label, group in (("full", dl), ("earlier", [r for r in dl if r["image_id"] in (initial or set())]),
                         ("earlier with reference", [r for r in dl if r["image_id"] in (initial or set())
                                                    and r["has_ref"]])):
        if not group:
            continue
        counts = Counter()
        for r in group:
            a, b = r["grid4"] == r["gold"], r["native"] == r["gold"]
            counts["grid4_only" if a and not b else "decoder_only" if b and not a
                   else "both_correct" if a else "both_wrong"] += 1
            counts["grid9_ok"] += int(r["grid9_ok"])
            counts["legacy_grid9_ok"] += int(r["legacy_grid9_ok"])
        print("DL diagnostic", label, len(group), dict(counts), flush=True)
