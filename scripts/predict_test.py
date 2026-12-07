"""ONE-SHOT test predictions for every pre-specified student run (no selection among runs).

Writes outputs/student/<setup>__test.parquet on KITTI test, nuScenes-mini test and BDD100K test.
Refuses to overwrite an existing test file: the test set is looked at once.
"""
from pathlib import Path

import yaml

from ovroad.data.load import ALL, images_by_key, load_canonical, split_keys
from ovroad.student.predict import predict_to_df

ROOT = Path(__file__).resolve().parents[1]
cfg = yaml.safe_load((ROOT / "configs/student.yaml").read_text())
imgs = images_by_key(load_canonical(ALL))
keys = split_keys("test", bdd=True)
for name in cfg["setups"]:
    f = ROOT / f"outputs/student/{name}__test.parquet"
    if f.exists():
        print("exists, not overwriting:", f.name)
        continue
    df = predict_to_df(str(ROOT / f"runs/{name}/weights/last.pt"), {k: imgs[k]["file_name"] for k in keys})
    df.to_parquet(f)
    print(name, len(keys), "test images,", len(df), "predictions", flush=True)
