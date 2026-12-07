"""Apply configs/pseudo.yaml to raw teacher predictions -> pseudo-label COCO JSON (train split only)."""
import argparse
import json
from pathlib import Path

import pandas as pd
import yaml

from ovroad.data.classes import CLASS_ID
from ovroad.data.load import images_by_key, load_canonical, split_keys, subset_keys
from ovroad.data.splits import assert_test_sealed
from ovroad.pseudo.pipeline import apply_config, to_coco

ap = argparse.ArgumentParser()
ap.add_argument("--zs-dir", default="outputs/zeroshot_train")
ap.add_argument("--n", type=int, default=1200, help="images per dataset used in run_zeroshot --n")
ap.add_argument("--out", default="data/pseudo/train.json")
a = ap.parse_args()
ROOT = Path(__file__).resolve().parents[1]
cfg = yaml.safe_load((ROOT / "configs/pseudo.yaml").read_text())
views = {v: pd.read_parquet(ROOT / a.zs_dir / f"gdino_tiny__{v}.parquet") for v in ("plain", "descriptive")}
# images with zero detections are absent from the parquet: rebuild the processed set the same way the runner did
processed = subset_keys("train", a.n, 0)
assert set(views["plain"].image) <= set(processed)
train = set(split_keys("train"))
assert set(processed) <= train, "pseudo-labeling only on the train split"
assert_test_sealed(split_keys("test"), processed)
assert_test_sealed(split_keys("val"), processed)
imgs = images_by_key(load_canonical())
preds = apply_config(views, cfg)
coco = to_coco(preds, {k: imgs[k] for k in processed}, CLASS_ID,
               {"teacher": "grounding-dino-tiny", "config": cfg, "split": "train"})
out = ROOT / a.out
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(coco))
print(len(coco["images"]), "images,", len(coco["annotations"]), "pseudo boxes")
print(preds.groupby(["cls", "method"]).size())
