from collections import defaultdict

import torch

from flowreg_model import REGIONS_9
from flowreg_probe_grid import grid_audit, record_grid, report_grid


def test_audit_canonical_grid_and_option_alignment(capsys):
    rows = []
    for idx, loc in enumerate(REGIONS_9):
        opts = [REGIONS_9[(idx + j) % 9].capitalize() for j in (1, 0, 3, 6)]
        mcq = dict(task="Defect Localization", answer="B", options=dict(zip("ABCD", opts)))
        rows.append(dict(id=str(idx), defective=True, location=loc, mcqs=[mcq]))
    assert grid_audit(rows) == dict(images=9, defective=9, legacy_wrong_target=1,
                                    legacy_wrong_no_gt_box=1, dl=9, dl_gold_disagrees=0)
    original = rows[7]
    items = [dict(task="Defect Localization", record=original, mcq_idx=0, mcq=original["mcqs"][0])]
    results = defaultdict(dict)
    results["7", 0].update(native=2, gold=1, image_id="7")
    record_grid(results, items, dict(spatial_pred=dict(grid_logits=torch.eye(9)[7:8])))
    assert results["7", 0]["grid4"] == 1 and results["7", 0]["grid9_ok"]
    assert not results["7", 0]["legacy_grid9_ok"]
    report_grid(list(results.values()), {"7"})
    out = capsys.readouterr().out
    assert "grid4_only" in out and "earlier" in out
