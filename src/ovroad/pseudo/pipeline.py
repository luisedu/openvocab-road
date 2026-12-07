"""Per-class pseudo-label pipeline: method + score threshold per class, from a YAML config."""
from __future__ import annotations

import pandas as pd

from .methods import COLS, REGISTRY


def apply_config(views: dict[str, pd.DataFrame], cfg: dict) -> pd.DataFrame:
    """cfg = {"classes": {cls: {"method": name, "thr": float}}}. Returns kept boxes with `method` column."""
    out = []
    cache: dict[str, pd.DataFrame] = {}
    for cls, c in cfg["classes"].items():
        if c["method"] not in cache:
            cache[c["method"]] = REGISTRY[c["method"]](views)
        p = cache[c["method"]]
        p = p[(p.cls == cls) & (p.score >= c["thr"])].copy()
        p["method"] = c["method"]
        out.append(p)
    return pd.concat(out)[[*COLS, "method"]].reset_index(drop=True)


def to_coco(preds: pd.DataFrame, images: dict[str, dict], class_ids: dict[str, int], provenance: dict) -> dict:
    """Pseudo-labels as COCO JSON with per-annotation provenance. Images with no boxes are kept (empty)."""
    keys = sorted(images)
    iid = {k: i for i, k in enumerate(keys)}
    anns = []
    for n, r in enumerate(preds.itertuples(), 1):
        anns.append({"id": n, "image_id": iid[r.image], "category_id": class_ids[r.cls] + 1,
                     "bbox": [r.x, r.y, r.w, r.h], "area": r.w * r.h, "iscrowd": 0,
                     "score": float(r.score), "method": r.method})
    ims = [{"id": iid[k], "key": k, "file_name": images[k]["file_name"], "width": images[k]["width"],
            "height": images[k]["height"]} for k in keys]
    from ..data.classes import coco_categories
    return {"images": ims, "annotations": anns, "categories": coco_categories(), "provenance": provenance}
