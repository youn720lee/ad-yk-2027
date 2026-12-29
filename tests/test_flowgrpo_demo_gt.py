"""The demo must reject a correct answer if the localization is wrong."""
import base64
from io import BytesIO

import numpy as np
import pytest
from PIL import Image

import build_flowgrpo_demo as demo
from flowgrpo_demo_gt import Reject, Screen, eligible_pool, find_mask, read_mask, validate_location


def box(*coords):
    return dict(kind="spatial_aperture", gate=.75, xyxy=coords or (.2, .2, .6, .6))


def heat(peak=33):
    values = [0] * 100
    values[peak] = 255
    return dict(kind="flowreg_query_saliency", w=10, h=10, values=values, peak_index=peak)


def defect():
    m = np.zeros((10, 10), dtype=bool)
    m[2:6, 2:6] = True
    return m


@pytest.mark.parametrize("bbox,patch,msg", [
    (None, heat(), "missing predicted"),
    (box(), None, "missing Heatmap"),
    (dict(box(), gate=.49), heat(), "focus gate"),
    (box(.6, .6, .9, .9), heat(), "low BBox IoU"),
    (box(0., 0., 1., 1.), heat(), "low BBox IoU"),
    (box(.2, .2, .5, .6), heat(), "coverage"),
    (box(), heat(11), "off defect"),
    (box(), dict(heat(), peak_index=1), "invalid Heatmap"),
])
def test_rejects_wrong_or_missing_evidence(bbox, patch, msg):
    with pytest.raises(Reject, match=msg):
        validate_location(defect(), bbox, patch)


@pytest.mark.parametrize("fallback", [False, True])
def test_patch_map_uses_the_same_gt_screen(fallback):
    kwargs = dict(kind="patch_contribution", fallback=fallback)
    assert validate_location(defect(), box(), dict(heat(), **kwargs))["peak_hit"]
    with pytest.raises(Reject, match="off defect"):
        validate_location(defect(), box(), dict(heat(11), **kwargs))


def test_peak_must_land_on_an_actual_defect_pixel_inside_the_prediction():
    m = defect()
    m[3, 3] = False
    with pytest.raises(Reject, match="off defect"):
        validate_location(m, box(), heat(33))
    m[1, 3] = True
    with pytest.raises(Reject, match="off defect"):
        validate_location(m, box(), heat(13))


def test_all_components_and_inclusive_thresholds_are_used():
    m = defect()
    m[:, 4] = False
    stats = validate_location(m, box(.2, .2, 1., .6), heat())
    assert stats["box_iou"] == .5
    assert stats["gt_pixels"] == stats["covered_pixels"] == 12
    assert stats["gt_box"] == [2, 2, 6, 6]
    assert stats["peak_xy"] == [3, 3]
    with Image.open(BytesIO(base64.b64decode(stats["png"].split(",")[1]))) as img:
        assert np.array_equal(np.asarray(img), m)
    m[1, [2, 3, 5]] = True
    assert validate_location(m, box(), heat())["coverage"] == .8


def test_native_mask_and_path_matching(tmp_path):
    key = "VisA/candle/test/bad/012.JPG"
    query = tmp_path / key
    query.parent.mkdir(parents=True)
    Image.new("RGB", (10, 10)).save(query)
    rel = "ground_truth/bad/012.png"
    entry = dict(mask_path=rel)
    assert find_mask(key, entry, tmp_path) is None
    for path in (tmp_path / "candle/Data/Masks/Anomaly/012.png", tmp_path / "VisA/candle" / rel):
        path.parent.mkdir(parents=True)
        Image.fromarray(defect().astype(np.uint8) * 2).save(path)
        assert find_mask(key, entry, tmp_path) == path
        assert np.array_equal(read_mask(path, query), defect())
        assert find_mask(key, {"mask_path": "ground_truth/bad/002.png"}, tmp_path) is None
    for size in [(9, 10), (10, 10)]:
        Image.new("L", size).save(path)
        with pytest.raises(Reject):
            read_mask(path, query)


def test_screen_rechecks_each_question_without_passing_gt_to_replay(tmp_path):
    calls = []
    key = "VisA/pcb1/test/bad/050.JPG"
    img = tmp_path / key
    img.parent.mkdir(parents=True)
    Image.new("RGB", (10, 10)).save(img)
    gt = tmp_path / "mask.png"
    Image.fromarray(defect()).save(gt)

    def replay(item):
        assert "gt" not in item and "mask_path" not in item
        calls.append(item["idx"])
        item.update(bbox=box(), map=heat(1 if not item["idx"] else 33))
        return item["idx"] != 2

    verify = Screen(replay, {key: gt}, tmp_path)
    items = [dict(image=key, idx=i, t="DL", pred="A", gold="A") for i in range(3)]
    for i in (0, 1, 2, 0, 1):
        assert verify(items[i]) == (i == 1)
    assert calls == [0, 1, 2]
    assert items[1]["gt"]["coverage"] == 1.
    for idx in (0, 2):
        assert not {"bbox", "map", "gt"}.intersection(items[idx])


def test_no_html_without_a_complete_verified_set(tmp_path):
    with pytest.raises(ValueError, match="No matching GT"):
        eligible_pool({}, {}, tmp_path)
    pool = {}
    for code, (product, _) in demo.PRODUCTS.items():
        side = "good" if code in ("OC", "OA") else "bad"
        pool[code] = [dict(t=code, image=f"VisA/{product}/test/{side}/{i:03d}.JPG",
                           ref=f"VisA/{product}/train/good/{i:03d}.JPG", idx=0,
                           q="Question?", pred="A", en={"A": "Option"}) for i in (0, 1)]
    kept = demo.choose(pool, lambda a: a["image"].endswith("001.JPG"), per_task=1)
    assert len(kept) == 7 and all(a["image"].endswith("001.JPG") for a in kept)
    with pytest.raises(ValueError, match="GT-verified"):
        demo.choose(pool, lambda a: a["t"] != "DL")

def test_rejected_related_answer_is_not_shown():
    item = dict(t="AD", image="VisA/pcb1/test/bad/050.JPG", ref="r")
    answer = dict(item, t="DL", idx=1, pred="A", gold="A")
    demo.add_details([item], {"DL": [answer]}, verify=lambda a: False)
    assert "detail" not in item
