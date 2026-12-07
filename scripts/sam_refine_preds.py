"""Refine candidate boxes with SAM2.1. Writes the same table plus refined box + mask score columns."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ovroad.data.load import images_by_key, load_canonical
from ovroad.models.sam2 import Sam2Refiner
from ovroad.pseudo.methods import REGISTRY

ap = argparse.ArgumentParser()
ap.add_argument("--zs-dir", default="outputs/zeroshot")
ap.add_argument("--method", default="plain+nms")
ap.add_argument("--min-score", type=float, default=0.2)
ap.add_argument("--out", default="outputs/pseudo_sam_val.parquet")
ap.add_argument("--views", nargs="+", default=["plain", "descriptive"])
a = ap.parse_args()
ROOT = Path(__file__).resolve().parents[1]
views = {v: pd.read_parquet(ROOT / a.zs_dir / f"gdino_tiny__{v}.parquet") for v in a.views}
preds = REGISTRY[a.method](views)
preds = preds[preds.score >= a.min_score].reset_index(drop=True)
imgs = images_by_key(load_canonical())
ref = Sam2Refiner()
res = np.zeros((len(preds), 4))
msc = np.zeros(len(preds))
for k, g in preds.groupby("image"):
    b, s = ref.refine(imgs[k]["file_name"], g[["x", "y", "w", "h"]].to_numpy(float))
    res[g.index], msc[g.index] = b, s
preds[["sx", "sy", "sw", "sh"]] = res
preds["mask_score"] = msc
preds.to_parquet(ROOT / a.out)
print(len(preds), "refined; mask_score mean", msc.mean().round(3))
