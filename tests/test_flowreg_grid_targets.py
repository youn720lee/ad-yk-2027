"""Regression: the center of the bottom row is not the center of the image."""
import torch

from flowreg_data import REGIONS, region_cell
from flowreg_grpo import compute_aperture_grounding_bonus
from flowreg_model import REGIONS_9, compute_spatial_aperture_loss, resolve_region_9_index


def test_grid_round_trip_all_locations():
    assert tuple(REGIONS) == REGIONS_9
    for i, word in enumerate(REGIONS_9):
        y, x = divmod(i, 3)
        box = [x * 300 + 100, y * 300 + 100, x * 300 + 200, y * 300 + 200]
        assert region_cell(box, 900, 900) == word
        assert resolve_region_9_index(bbox_norm=[v / 900 for v in box]) == i
        assert resolve_region_9_index(bbox_norm=[v / .9 for v in box]) == i
        for name in (word, word.upper().replace(" ", "-"), word.replace(" ", "_"),
                     "in the " + word + " region."):
            assert resolve_region_9_index(name) == i
    assert resolve_region_9_index("middle center") == 4
    assert resolve_region_9_index("offcentered") is None


def test_grid_ce_raises_bottom_center_logit():
    logits = torch.zeros(9, requires_grad=True)
    record = dict(defective=True, location="bottom center", bbox_norm=[400, 700, 600, 900])
    loss = compute_spatial_aperture_loss(
        dict(grid_logits=logits, anom_logit=torch.zeros(()), box_xyxy=torch.tensor([.4, .7, .6, .9])),
        record)
    loss.backward()
    assert logits.grad.argmin().item() == 7
    assert logits.grad[7] < 0 < logits.grad[4]


def test_grpo_grid_only_when_box_is_unavailable():
    def reward(i, box):
        pred = dict(grid_logits=torch.eye(9)[i] * 9., focus_gate=torch.ones(()),
                    box_xyxy=torch.tensor([.4, .7, .6, .9]))
        record = dict(defective=True, location="bottom center", bbox_norm=box)
        return compute_aperture_grounding_bonus(pred, record, "Defect Localization", True, 1.)

    assert reward(7, None) > .99 and reward(4, None) < .01
    box = [400, 700, 600, 900]
    assert reward(7, box) == reward(4, box)
