"""Pseudo-label methods over stored raw predictions (no GPU). Each returns a preds DataFrame.

Registry entries take a dict of views {variant: DataFrame} and return the filtered/merged predictions.
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from .boxes import iou_matrix, xywh

COLS = ["image", "cls", "score", "x", "y", "w", "h"]


def nms(df: pd.DataFrame, iou: float = 0.6) -> pd.DataFrame:
    """Class-wise NMS per image."""
    keep: list[int] = []
    for _, g in df.groupby(["image", "cls"], sort=False):
        g = g.sort_values("score", ascending=False)
        boxes = xywh(g)
        idx = g.index.to_numpy()
        alive = np.ones(len(g), bool)
        m = iou_matrix(boxes, boxes)
        for i in range(len(g)):
            if not alive[i]:
                continue
            keep.append(idx[i])
            alive &= ~(m[i] > iou)
            alive[i] = False
    return df.loc[sorted(keep)]


def agree(a: pd.DataFrame, b: pd.DataFrame, iou: float = 0.6, score: str = "mean") -> pd.DataFrame:
    """Keep boxes of `a` that have a same-class, same-image box in `b` with IoU >= iou.
    Score = mean / min of the two scores. Box geometry stays from `a`."""
    out = []
    bg = {k: g for k, g in b.groupby(["image", "cls"], sort=False)}
    for k, ga in a.groupby(["image", "cls"], sort=False):
        gb = bg.get(k)
        if gb is None:
            continue
        m = iou_matrix(xywh(ga), xywh(gb))
        j = m.argmax(1)
        ok = m[np.arange(len(ga)), j] >= iou
        if not ok.any():
            continue
        sel = ga[ok].copy()
        sb = gb["score"].to_numpy()[j[ok]]
        sel["score"] = (sel["score"].to_numpy() + sb) / 2 if score == "mean" else np.minimum(sel["score"].to_numpy(), sb)
        out.append(sel)
    return pd.concat(out) if out else a.iloc[0:0]


def _v(views: dict[str, pd.DataFrame], name: str) -> pd.DataFrame:
    return views[name][COLS]


REGISTRY: dict[str, Callable[[dict[str, pd.DataFrame]], pd.DataFrame]] = {
    "plain": lambda v: _v(v, "plain"),
    "plain+nms": lambda v: nms(_v(v, "plain")),
    "descriptive+nms": lambda v: nms(_v(v, "descriptive")),
    "agree(plain,desc)": lambda v: agree(nms(_v(v, "plain")), nms(_v(v, "descriptive"))),
    "agree(desc,plain)": lambda v: agree(nms(_v(v, "descriptive")), nms(_v(v, "plain"))),
    "agree(plain,desc,iou.75)": lambda v: agree(nms(_v(v, "plain")), nms(_v(v, "descriptive")), iou=0.75),
}
