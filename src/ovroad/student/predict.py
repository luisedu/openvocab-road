"""Run a trained YOLO on images and store raw predictions in the shared parquet schema."""
from __future__ import annotations

import pandas as pd

from ..data.classes import CLASSES
from ..data.guard import check_path


def predict_to_df(weights: str, items: dict[str, str], imgsz: int = 640, conf: float = 0.001, batch: int = 16) -> pd.DataFrame:
    """items: image key -> file path. Returns image, cls, score, x, y, w, h (xywh pixels)."""
    from ultralytics import YOLO

    model = YOLO(weights)
    keys = sorted(items)
    rows = []
    for i in range(0, len(keys), 64):
        chunk = keys[i:i + 64]
        res = model.predict([str(check_path(items[k])) for k in chunk], imgsz=imgsz, conf=conf, iou=0.6,
                            max_det=300, half=True, batch=batch, verbose=False)
        for k, r in zip(chunk, res):
            b = r.boxes
            for (x1, y1, x2, y2), s, c in zip(b.xyxy.tolist(), b.conf.tolist(), b.cls.tolist()):
                rows.append((k, CLASSES[int(c)], s, x1, y1, x2 - x1, y2 - y1))
    return pd.DataFrame(rows, columns=["image", "cls", "score", "x", "y", "w", "h"])
