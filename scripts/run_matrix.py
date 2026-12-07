"""Train the student matrix and store val predictions. Resumable: skips setups whose weights exist.

Test split is NOT touched here (final test eval is a separate, one-shot step).
"""
import argparse
import math
import time
from pathlib import Path

import yaml

import ovroad.student.dataset as D
from ovroad.data.load import images_by_key, load_canonical, split_keys, subset_keys
from ovroad.student.predict import predict_to_df

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--only", nargs="*")
ap.add_argument("--iterations", type=int, help="override (smoke test)")
ap.add_argument("--splits", nargs="*", default=["val"])
a = ap.parse_args()
assert "test" not in a.splits, "test is evaluated once, separately"
cfg = yaml.safe_load((ROOT / "configs/student.yaml").read_text())

import ultralytics.engine.trainer as T

T.check_amp = lambda *_a, **_k: True  # avoid downloading yolo11n.pt into the user's global weights dir

cocos = load_canonical()
imgs = images_by_key(cocos)
gt = D.gt_labels(cocos)
pseudo = D.pseudo_labels(ROOT / "data/pseudo/train.json")
pool = subset_keys("train", cfg["pool_n"], 0)
assert set(pool) == set(pseudo), "pseudo-labels must cover exactly the pool"
frac = D.nested_fractions(pool, [f for f in cfg["fractions"]] + [0.0], cfg["seed"])
out = ROOT / "outputs/student"
out.mkdir(parents=True, exist_ok=True)

for name, s in cfg["setups"].items():
    if a.only and name not in a.only:
        continue
    run = ROOT / "runs" / name
    best = run / "weights/last.pt"
    if not best.exists():
        if s.get("full_kitti_train"):
            src = {k: gt.get(k, []) for k in split_keys("train") if k.startswith("kitti/")}
        else:
            gt_keys = set(frac[s["gt_fraction"]]) if s["gt_fraction"] > 0 else set()
            src = {}
            for k in pool:
                if k in gt_keys:
                    src[k] = gt.get(k, [])
                elif s["pseudo_rest"]:
                    src[k] = pseudo[k]
            assert gt_keys <= set(src)
        train_dir = D.build_setup(name, src)
        yaml_path = D.YOLO_ROOT / name / "data.yaml"
        D.write_data_yaml(yaml_path, train_dir)
        its = a.iterations or s.get("iterations", cfg["iterations"])
        epochs = math.ceil(its / math.ceil(len(src) / cfg["batch"]))
        print(f"== {name}: {len(src)} train images, {epochs} epochs", flush=True)
        from ultralytics import YOLO
        t0 = time.time()
        YOLO(str(ROOT / cfg["weights"])).train(
            data=str(yaml_path), epochs=epochs, imgsz=cfg["imgsz"], batch=cfg["batch"], seed=cfg["seed"],
            project=str(ROOT / "runs"), name=name, exist_ok=True, val=False, plots=False, workers=4,
            amp=True, patience=0, verbose=False, save_period=-1)
        print(f"== {name} trained in {time.time() - t0:.0f}s", flush=True)
    for split in a.splits:
        f = out / f"{name}__{split}.parquet"
        if f.exists() and not a.iterations:
            continue
        keys = split_keys(split)
        df = predict_to_df(str(best), {k: imgs[k]["file_name"] for k in keys})
        df.to_parquet(f)
        print(f"== {name}: {len(df)} predictions on {split}", flush=True)
