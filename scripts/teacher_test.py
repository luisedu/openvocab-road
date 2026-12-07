"""ONE-SHOT teacher (Grounding DINO tiny, plain prompts) on a fixed test subset: 200 images per dataset."""
from pathlib import Path

import pandas as pd
import yaml

from ovroad.data.load import ALL, images_by_key, load_canonical, subset_keys
from ovroad.models.gdino import GDino

ROOT = Path(__file__).resolve().parents[1]
cfg = yaml.safe_load((ROOT / "configs/zeroshot.yaml").read_text())
N = 200
f = ROOT / "outputs/teacher_test/gdino_tiny__plain.parquet"
assert not f.exists(), "teacher test predictions already exist (test is looked at once)"
f.parent.mkdir(parents=True, exist_ok=True)
keys = subset_keys("test", N, 0, ALL)
imgs = images_by_key(load_canonical(ALL))
det = GDino(cfg["models"]["gdino_tiny"])
bs, rows = cfg["batch_size"], []
for cls, phrase in cfg["prompts"]["plain"].items():
    for i in range(0, len(keys), bs):
        chunk = keys[i:i + bs]
        res = det.detect([imgs[k]["file_name"] for k in chunk], phrase, cfg["box_threshold"], cfg["text_threshold"])
        for k, dets in zip(chunk, res):
            rows += [(k, cls, *d) for d in dets]
    print(cls, len(rows), flush=True)
pd.DataFrame(rows, columns=["image", "cls", "score", "x", "y", "w", "h"]).to_parquet(f)
pd.Series(keys).to_csv(ROOT / "outputs/teacher_test/keys.csv", index=False, header=False)
