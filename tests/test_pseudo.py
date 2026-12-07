import pandas as pd
import pytest

from ovroad.data.classes import coco_categories
from ovroad.pseudo.boxes import iou_matrix
from ovroad.pseudo.label_quality import match, pr_table
from ovroad.pseudo.methods import agree, nms

C = ["image", "cls", "score", "x", "y", "w", "h"]


def test_iou():
    import numpy as np
    m = iou_matrix(np.array([[0, 0, 10, 10.0]]), np.array([[5, 0, 10, 10.0], [0, 0, 10, 10.0]]))
    assert m[0, 0] == pytest.approx(1 / 3) and m[0, 1] == pytest.approx(1.0)


def test_nms_keeps_best_and_other_class():
    df = pd.DataFrame([("a", "car", 0.9, 0, 0, 10, 10), ("a", "car", 0.8, 1, 1, 10, 10),
                       ("a", "bus", 0.7, 1, 1, 10, 10), ("a", "car", 0.6, 50, 50, 10, 10)], columns=C)
    out = nms(df, 0.5)
    assert sorted(out.score) == [0.6, 0.7, 0.9]


def test_agree_needs_same_class_and_overlap_and_averages_score():
    a = pd.DataFrame([("a", "car", 0.9, 0, 0, 10, 10), ("a", "car", 0.9, 50, 50, 10, 10),
                      ("a", "bus", 0.9, 0, 0, 10, 10)], columns=C)
    b = pd.DataFrame([("a", "car", 0.5, 0, 0, 10, 10), ("a", "truck", 0.9, 0, 0, 10, 10)], columns=C)
    out = agree(a, b)
    assert len(out) == 1 and out.iloc[0].score == pytest.approx(0.7) and out.iloc[0].cls == "car"
    assert len(agree(a, b.iloc[0:0])) == 0


def _coco():
    return {"kitti": {"images": [{"id": 0, "width": 100, "height": 100, "dataset": "kitti", "group": "g", "ignore_regions": []}],
                      "annotations": [{"id": 1, "image_id": 0, "category_id": 1, "bbox": [0, 0, 10, 10], "area": 100, "iscrowd": 0},
                                      {"id": 2, "image_id": 0, "category_id": 1, "bbox": [50, 50, 10, 10], "area": 100, "iscrowd": 0}],
                      "categories": coco_categories()}}


def test_match_and_pr():
    preds = pd.DataFrame([("kitti/0", "car", 0.9, 0, 0, 10, 10), ("kitti/0", "car", 0.8, 80, 80, 5, 5),
                          ("kitti/0", "car", 0.3, 50, 50, 10, 10), ("kitti/0", "bus", 0.9, 0, 0, 10, 10)], columns=C)
    m, n_gt = match(preds, _coco(), ["kitti/0"])
    assert len(m) == 3 and m.tp.tolist() == [1, 0, 1]  # bus not in KITTI -> dropped
    t = pr_table(m, n_gt, 0.5).iloc[0]
    assert t.n_gt == 2 and t["R@P50"] == pytest.approx(1.0) and t.R_at_F1 == pytest.approx(1.0)


def test_apply_config_per_class_method_and_threshold_and_coco():
    from ovroad.pseudo.pipeline import apply_config, to_coco
    plain = pd.DataFrame([("a", "car", 0.9, 0, 0, 10, 10), ("a", "car", 0.2, 50, 50, 10, 10),
                          ("a", "pedestrian", 0.9, 0, 0, 5, 5)], columns=C)
    desc = pd.DataFrame([("a", "pedestrian", 0.5, 0, 0, 5, 5)], columns=C)
    cfg = {"classes": {"car": {"method": "plain+nms", "thr": 0.5}, "pedestrian": {"method": "agree(plain,desc)", "thr": 0.5}}}
    p = apply_config({"plain": plain, "descriptive": desc}, cfg)
    assert sorted(zip(p.cls, p.method)) == [("car", "plain+nms"), ("pedestrian", "agree(plain,desc)")]
    coco = to_coco(p, {"a": {"file_name": "f", "width": 10, "height": 10}, "b": {"file_name": "g", "width": 10, "height": 10}},
                   {"car": 0, "pedestrian": 3}, {"x": 1})
    assert len(coco["images"]) == 2 and len(coco["annotations"]) == 2 and coco["annotations"][0]["method"]
