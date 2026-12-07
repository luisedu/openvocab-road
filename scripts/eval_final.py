"""Final tables: students on val (dev, KITTI + nuScenes) and on test (full + the 200-image teacher subset)."""
from pathlib import Path

import pandas as pd
import yaml

from ovroad.data.load import ALL, load_canonical, split_keys, subset_keys
from ovroad.eval.coco_eval import evaluate

ROOT = Path(__file__).resolve().parents[1]
cfg = yaml.safe_load((ROOT / "configs/student.yaml").read_text())
cocos = load_canonical(ALL)
core = {k: v for k, v in cocos.items() if k != "bdd100k"}
rows = []


def add(run, scope, df, keys, cc):
    r = evaluate(df, cc, keys)
    r.insert(0, "scope", scope)
    r.insert(0, "run", run)
    rows.append(r)


val_keys = split_keys("val")
test_keys = split_keys("test", bdd=True)
sub_keys = subset_keys("test", 200, 0, ALL)
for name in cfg["setups"]:
    v = ROOT / f"outputs/student/{name}__val.parquet"
    if v.exists():
        add(name, "val_full", pd.read_parquet(v), val_keys, core)
    t = ROOT / f"outputs/student/{name}__test.parquet"
    if t.exists():
        df = pd.read_parquet(t)
        add(name, "test_full", df, test_keys, cocos)
        add(name, "test_sub200", df, sub_keys, cocos)
tp = ROOT / "outputs/teacher_test/gdino_tiny__plain.parquet"
if tp.exists():
    add("teacher_zeroshot", "test_sub200", pd.read_parquet(tp), sub_keys, cocos)
out = pd.concat(rows)
out.to_csv(ROOT / "outputs/results.csv", index=False)
m = out[out.n_gt > 0].groupby(["scope", "run", "dataset"])[["AP", "AP50"]].mean().round(3)
print(m.to_string())
