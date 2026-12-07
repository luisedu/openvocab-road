"""Raw zero-shot predictions -> outputs/zeroshot/<model>__<variant>.parquet (resumable by file)."""
import argparse
import time
from pathlib import Path

import pandas as pd
import torch
import yaml

from ovroad.data.load import images_by_key, load_canonical, subset_keys
from ovroad.models.gdino import GDino

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--config", default=str(ROOT / "configs/zeroshot.yaml"))
ap.add_argument("--models", nargs="*")
ap.add_argument("--variants", nargs="*")
ap.add_argument("--split", help="override config split (never test)")
ap.add_argument("--n", type=int, help="images per dataset, overrides config subset")
ap.add_argument("--limit", type=int, help="debug: images per dataset")
ap.add_argument("--out", default=str(ROOT / "outputs/zeroshot"))
a = ap.parse_args()
cfg = yaml.safe_load(Path(a.config).read_text())
if a.split:
    cfg["split"] = a.split
assert cfg["split"] != "test", "test split is sealed"

n = a.limit or a.n or cfg["subset"]["n"]
keys = subset_keys(cfg["split"], n, cfg["subset"]["seed"])
imgs = images_by_key(load_canonical())
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
import json as _json

(out / "image_keys.json").write_text(_json.dumps(keys))
bs = cfg["batch_size"]

for mname, mid in cfg["models"].items():
    if a.models and mname not in a.models:
        continue
    det = None
    for vname, phrases in cfg["prompts"].items():
        if a.variants and vname not in a.variants:
            continue
        f = out / f"{mname}__{vname}.parquet"
        if f.exists() and not a.limit:
            print("skip", f.name)
            continue
        det = det or GDino(mid)
        rows, t0 = [], time.time()
        torch.cuda.reset_peak_memory_stats()
        for cls, phrase in phrases.items():
            for i in range(0, len(keys), bs):
                chunk = keys[i:i + bs]
                res = det.detect([imgs[k]["file_name"] for k in chunk], phrase,
                                 cfg["box_threshold"], cfg["text_threshold"])
                for k, dets in zip(chunk, res):
                    rows += [(k, mname, vname, cls, *d) for d in dets]
        df = pd.DataFrame(rows, columns=["image", "model", "variant", "cls", "score", "x", "y", "w", "h"])
        dt = time.time() - t0
        print(f"{mname}/{vname}: {len(df)} boxes, {len(keys)} imgs x {len(phrases)} phrases in {dt:.0f}s "
              f"({dt / (len(keys) * len(phrases)) * 1000:.0f} ms/img-phrase), peak {torch.cuda.max_memory_allocated() >> 20} MiB")
        df.to_parquet(f if not a.limit else out / f"debug_{f.name}")
    del det
    torch.cuda.empty_cache()
