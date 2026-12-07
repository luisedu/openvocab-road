"""Label quality of predictions vs GT: precision / recall at IoU 0.5, best-F1 and recall at fixed precision."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..data.classes import CLASS_AVAILABILITY, CLASS_ID, CLASSES
from ..data.splits import image_key
from ..eval.coco_eval import _in_ignore
from .boxes import iou_matrix, xywh


def match(preds: pd.DataFrame, cocos: dict[str, dict], keys: list[str], iou: float = 0.5) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Greedy score-ordered matching per (image, class). Returns (preds with `tp`, `dataset`; gt counts per dataset/class)."""
    keyset = set(keys)
    gt_by = {}  # (key, cls) -> boxes
    meta = {}
    counts = []
    for ds, coco in cocos.items():
        cats = {CLASS_ID[c] + 1: c for c in CLASSES if c in CLASS_AVAILABILITY[ds]}
        ims = {im["id"]: im for im in coco["images"] if image_key(im) in keyset}
        for im in ims.values():
            meta[image_key(im)] = (ds, im["ignore_regions"])
        for a in coco["annotations"]:
            if a["image_id"] in ims and a["category_id"] in cats:
                k = image_key(ims[a["image_id"]])
                gt_by.setdefault((k, cats[a["category_id"]]), []).append(a["bbox"])
                counts.append((ds, cats[a["category_id"]]))
    n_gt = pd.DataFrame(counts, columns=["dataset", "cls"]).value_counts().rename("n_gt").reset_index()
    p = preds[preds.image.isin(meta)].copy()
    p["dataset"] = p.image.map(lambda k: meta[k][0])
    p = p[[c in CLASS_AVAILABILITY[d] for c, d in zip(p.cls, p.dataset)]]
    p = p[[not _in_ignore([r.x, r.y, r.w, r.h], meta[r.image][1]) for r in p.itertuples()]].copy()
    tp = pd.Series(0, index=p.index, dtype=int)
    for (k, c), g in p.groupby(["image", "cls"], sort=False):
        gts = np.array(gt_by.get((k, c), []), dtype=float).reshape(-1, 4)
        if not len(gts):
            continue
        g = g.sort_values("score", ascending=False)
        m = iou_matrix(xywh(g), gts)
        used = np.zeros(len(gts), bool)
        for i, idx in enumerate(g.index):
            cand = np.where(~used & (m[i] >= iou))[0]
            if len(cand):
                j = cand[m[i, cand].argmax()]
                used[j] = True
                tp[idx] = 1
    p["tp"] = tp
    return p, n_gt


def pr_table(matched: pd.DataFrame, n_gt: pd.DataFrame, min_precision: float = 0.8) -> pd.DataFrame:
    """Per (dataset, class): best-F1 operating point and the recall reachable at precision >= min_precision."""
    rows = []
    for _, r in n_gt.iterrows():
        g = matched[(matched.dataset == r.dataset) & (matched.cls == r.cls)].sort_values("score", ascending=False)
        tp = g.tp.to_numpy().cumsum()
        fp = (1 - g.tp.to_numpy()).cumsum()
        prec = tp / np.maximum(tp + fp, 1)
        rec = tp / r.n_gt
        f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
        best = int(f1.argmax()) if len(g) else None
        ok = prec >= min_precision
        rows.append({
            "dataset": r.dataset, "cls": r.cls, "n_gt": int(r.n_gt), "n_pred": len(g),
            "F1": float(f1[best]) if best is not None else 0.0,
            "thr_F1": float(g.score.iloc[best]) if best is not None else float("nan"),
            "P_at_F1": float(prec[best]) if best is not None else 0.0,
            "R_at_F1": float(rec[best]) if best is not None else 0.0,
            f"R@P{int(min_precision * 100)}": float(rec[ok].max()) if ok.any() else 0.0,
        })
    return pd.DataFrame(rows)
