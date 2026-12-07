import pandas as pd
import pytest

from ovroad.data.classes import coco_categories
from ovroad.eval.coco_eval import evaluate


def _coco(ignore=None):
    return {"kitti": {
        "images": [{"id": 0, "width": 200, "height": 100, "dataset": "kitti", "group": "g",
                    "ignore_regions": ignore or []}],
        "annotations": [
            {"id": 1, "image_id": 0, "category_id": 1, "bbox": [10, 10, 50, 40], "area": 2000, "iscrowd": 0},
            {"id": 2, "image_id": 0, "category_id": 4, "bbox": [100, 20, 20, 60], "area": 1200, "iscrowd": 0}],
        "categories": coco_categories()}}


def _preds(rows):
    return pd.DataFrame(rows, columns=["image", "cls", "score", "x", "y", "w", "h"])


def test_perfect_predictions_ap_one_and_unavailable_class_unscored():
    p = _preds([("kitti/0", "car", 0.9, 10, 10, 50, 40), ("kitti/0", "pedestrian", 0.8, 100, 20, 20, 60),
                ("kitti/0", "bus", 0.9, 0, 0, 10, 10)])  # bus has no KITTI GT: ignored, not penalised
    r = evaluate(p, _coco(), ["kitti/0"]).set_index("cls")
    assert r.loc["car", "AP"] == pytest.approx(1.0) and r.loc["pedestrian", "AP"] == pytest.approx(1.0)
    assert "bus" not in r.index and r.loc["car", "n_gt"] == 1


def test_wrong_boxes_ap_zero():
    p = _preds([("kitti/0", "car", 0.9, 150, 50, 20, 20)])
    assert evaluate(p, _coco(), ["kitti/0"]).set_index("cls").loc["car", "AP"] == 0.0


def test_ignore_region_drops_false_positive_but_keeps_true_one():
    fp = ("kitti/0", "car", 0.99, 150, 50, 20, 20)
    tp = ("kitti/0", "car", 0.5, 10, 10, 50, 40)
    coco = _coco(ignore=[[140, 40, 60, 60]])
    with_ign = evaluate(_preds([fp, tp]), coco, ["kitti/0"]).set_index("cls").loc["car", "AP"]
    no_ign = evaluate(_preds([fp, tp]), coco, ["kitti/0"], drop_ignore=False).set_index("cls").loc["car", "AP"]
    assert with_ign == pytest.approx(1.0) and no_ign < 0.99
