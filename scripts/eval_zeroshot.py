"""Evaluate stored zero-shot predictions on the same image subset. No model inference here."""
from pathlib import Path

import pandas as pd
import yaml

from ovroad.data.load import load_canonical, subset_keys
from ovroad.eval.coco_eval import evaluate, summarize

ROOT = Path(__file__).resolve().parents[1]
cfg = yaml.safe_load((ROOT / "configs/zeroshot.yaml").read_text())
keys = subset_keys(cfg["split"], cfg["subset"]["n"], cfg["subset"]["seed"])
cocos = load_canonical()
pred_dir = ROOT / "outputs/zeroshot"
per_class, overall = [], []
for f in sorted(pred_dir.glob("*__*.parquet")):
    if f.name.startswith("debug"):
        continue
    df = pd.read_parquet(f)
    res = evaluate(df, cocos, keys)
    res.insert(0, "run", f.stem)
    per_class.append(res)
    s = summarize(res).reset_index()
    s.insert(0, "run", f.stem)
    overall.append(s)
pc, ov = pd.concat(per_class), pd.concat(overall)
out = [f"# Zero-shot benchmark (val subset, {cfg['subset']['n']} imgs/dataset)\n", "## mAP over scored classes\n",
       ov.to_markdown(index=False, floatfmt=".3f"), "\n## Per class (AP, AP50, AR100, n_gt)\n",
       pc[["run", "dataset", "cls", "n_gt", "n_img", "AP", "AP50", "AR100"]].to_markdown(index=False, floatfmt=".3f")]
(ROOT / "outputs/zeroshot_report.md").write_text("\n".join(out))
pc.to_csv(ROOT / "outputs/zeroshot_per_class.csv", index=False)
print("\n".join(out))
