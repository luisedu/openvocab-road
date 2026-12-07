"""COCO-style evaluation computed from stored raw predictions (parquet), never at inference time."""
from __future__ import annotations

import contextlib
import io

import numpy as np
import pandas as pd
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from ..data.classes import CLASS_AVAILABILITY, CLASS_ID, CLASSES
from ..data.splits import image_key

COLS = ["dataset", "cls", "n_gt", "n_img", "AP", "AP50", "AP75", "APs", "APm", "APl", "AR100"]


def _in_ignore(box, regions, thr=0.5) -> bool:
    x, y, w, h = box
    a = max(w * h, 1e-9)
    for rx, ry, rw, rh in regions:
        iw = min(x + w, rx + rw) - max(x, rx)
        ih = min(y + h, ry + rh) - max(y, ry)
        if iw > 0 and ih > 0 and iw * ih / a >= thr:
            return True
    return False


def _ap(prec: np.ndarray, k: int, area: int = 0, iou_idx: slice | int = slice(None)) -> float:
    p = np.atleast_2d(prec[iou_idx, :, k, area, 2])
    p = p[p > -1]
    return float(p.mean()) if p.size else float("nan")


def evaluate(preds: pd.DataFrame, cocos: dict[str, dict], keys: list[str], min_score: float = 0.0,
             drop_ignore: bool = True) -> pd.DataFrame:
    """Per (dataset, class) metrics on `keys`. A class is scored only where the dataset has GT for it."""
    rows = []
    keyset = set(keys)
    preds = preds[preds.score >= min_score]
    for ds, coco in cocos.items():
        ims = {im["id"]: im for im in coco["images"] if image_key(im) in keyset}
        if not ims:
            continue
        classes = [c for c in CLASSES if c in CLASS_AVAILABILITY[ds]]
        cat_ids = [CLASS_ID[c] + 1 for c in classes]
        gt = {"images": [{"id": i, "width": im["width"], "height": im["height"]} for i, im in ims.items()],
              "annotations": [a for a in coco["annotations"] if a["image_id"] in ims and a["category_id"] in cat_ids],
              "categories": [{"id": CLASS_ID[c] + 1, "name": c} for c in classes]}
        n_gt = pd.Series([a["category_id"] for a in gt["annotations"]]).value_counts().to_dict()
        n_img = {}
        for a in gt["annotations"]:
            n_img.setdefault(a["category_id"], set()).add(a["image_id"])
        key2id = {image_key(im): i for i, im in ims.items()}
        p = preds[preds.image.isin(key2id) & preds.cls.isin(classes)]
        dets = []
        for r in p.itertuples():
            iid = key2id[r.image]
            box = [r.x, r.y, r.w, r.h]
            if drop_ignore and _in_ignore(box, ims[iid]["ignore_regions"]):
                continue
            dets.append({"image_id": iid, "category_id": CLASS_ID[r.cls] + 1, "bbox": box, "score": r.score})
        with contextlib.redirect_stdout(io.StringIO()):
            g = COCO()
            g.dataset = gt
            g.createIndex()
            if not dets:
                dets = [{"image_id": next(iter(ims)), "category_id": cat_ids[0], "bbox": [0, 0, 1, 1], "score": 0.0}]
            d = g.loadRes(dets)
            ev = COCOeval(g, d, "bbox")
            ev.params.catIds = cat_ids
            ev.evaluate()
            ev.accumulate()
            ev.summarize()
        prec, rec = ev.eval["precision"], ev.eval["recall"]  # [T,R,K,A,M], [T,K,A,M]
        for k, c in enumerate(classes):
            cid = CLASS_ID[c] + 1
            r_ = rec[:, k, 0, 2]
            rows.append({
                "dataset": ds, "cls": c, "n_gt": int(n_gt.get(cid, 0)), "n_img": len(n_img.get(cid, ())),
                "AP": _ap(prec, k), "AP50": _ap(prec, k, 0, 0),
                "AP75": _ap(prec, k, 0, 5),
                "APs": _ap(prec, k, 1), "APm": _ap(prec, k, 2), "APl": _ap(prec, k, 3),
                "AR100": float(r_[r_ > -1].mean()) if (r_ > -1).any() else float("nan"),
            })
    return pd.DataFrame(rows, columns=COLS)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """mAP per dataset over scored classes with at least one GT box."""
    d = df[df.n_gt > 0]
    return d.groupby("dataset")[["AP", "AP50", "AR100"]].mean()
