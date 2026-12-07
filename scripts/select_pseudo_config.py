"""Pick per-class method and threshold from the val ranking (n_gt-weighted F1). Writes configs/pseudo.yaml."""
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
d = pd.read_csv(ROOT / "outputs/pseudo_ranking.csv")
MIN_GT = 30  # classes with fewer GT boxes on val are not ranked: default method, flagged
DEFAULT = "plain+nms"
cfg = {"source": "outputs/pseudo_ranking.csv (val subset, tiny teacher)", "min_gt_to_rank": MIN_GT, "classes": {}}
for cls, g in d.groupby("cls"):
    total = int(g.groupby("method").n_gt.sum().iloc[0])
    if total >= MIN_GT:
        w = g.assign(wf=g.F1 * g.n_gt).groupby("method").agg(wf=("wf", "sum"), n=("n_gt", "sum"))
        method = (w.wf / w.n).idxmax()
        ranked = True
    else:
        method, ranked = DEFAULT, False
    m = g[g.method == method].sort_values("n_gt", ascending=False).iloc[0]  # thr from the dataset with most GT
    cfg["classes"][cls] = {"method": method, "thr": round(float(m.thr_F1), 3), "ranked": ranked,
                           "val_gt": total, "val_F1": round(float(m.F1), 3), "thr_from": m.dataset}
(ROOT / "configs/pseudo.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
print(yaml.safe_dump(cfg, sort_keys=False))
