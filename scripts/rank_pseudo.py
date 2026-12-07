"""Rank pseudo-label methods against GT on the val subset. Test split is never touched."""
from pathlib import Path

import pandas as pd
import yaml

from ovroad.data.load import load_canonical, subset_keys
from ovroad.pseudo.label_quality import match, pr_table
from ovroad.pseudo.methods import REGISTRY

ROOT = Path(__file__).resolve().parents[1]
cfg = yaml.safe_load((ROOT / "configs/zeroshot.yaml").read_text())
assert cfg["split"] == "val"
keys = subset_keys("val", cfg["subset"]["n"], cfg["subset"]["seed"])
cocos = load_canonical()
views = {v: pd.read_parquet(ROOT / f"outputs/zeroshot/gdino_tiny__{v}.parquet") for v in ("plain", "descriptive")}
rows = []
for name, fn in REGISTRY.items():
    preds = fn(views)
    m, n_gt = match(preds, cocos, keys)
    t = pr_table(m, n_gt, 0.8)
    t.insert(0, "method", name)
    t.insert(1, "n_kept", len(preds))
    rows.append(t)
df = pd.concat(rows)
df.to_csv(ROOT / "outputs/pseudo_ranking.csv", index=False)
valid = df[df.n_gt >= 30]  # ignore classes with too few GT boxes to rank on
summ = valid.groupby("method")[["F1", "R@P80"]].mean().sort_values("F1", ascending=False)
out = ["# Pseudo-label method ranking (val subset, classes with >=30 GT)\n", summ.to_markdown(floatfmt=".3f"),
       "\n## Per dataset/class (F1, recall at precision>=0.8)\n",
       df.pivot_table(index=["dataset", "cls", "n_gt"], columns="method", values=["F1", "R@P80"]).round(3).to_markdown()]
(ROOT / "outputs/pseudo_ranking.md").write_text("\n".join(out))
print("\n".join(out[:3]))
print(df.pivot_table(index=["dataset", "cls", "n_gt"], columns="method", values="F1").round(3).to_string())
print(df.pivot_table(index=["dataset", "cls", "n_gt"], columns="method", values="R@P80").round(3).to_string())
