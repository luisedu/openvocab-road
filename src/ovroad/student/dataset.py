"""Build YOLO-format training sets (symlinked images + label txt) from canonical GT and pseudo-labels.

Layout: data/yolo/<setup>/images/{train}/<name>.png, labels/{train}/<name>.txt. Ultralytics finds a label by
swapping /images/ -> /labels/ in the image path, so every setup gets its own folder (labels differ per setup).
"""
from __future__ import annotations

import json
import random
import shutil
from pathlib import Path

from ..data.classes import CLASS_ID, CLASSES
from ..data.guard import check_path
from ..data.load import ROOT, images_by_key, load_canonical
from ..data.splits import image_key

YOLO_ROOT = ROOT / "data/yolo"


def _line(cls_idx: int, bbox, w: int, h: int) -> str | None:
    x, y, bw, bh = bbox
    if bw <= 1 or bh <= 1:
        return None
    return f"{cls_idx} {(x + bw / 2) / w:.6f} {(y + bh / 2) / h:.6f} {bw / w:.6f} {bh / h:.6f}"


def gt_labels(cocos: dict[str, dict]) -> dict[str, list[tuple[int, list[float]]]]:
    out: dict[str, list] = {}
    for coco in cocos.values():
        ims = {im["id"]: image_key(im) for im in coco["images"]}
        for a in coco["annotations"]:
            out.setdefault(ims[a["image_id"]], []).append((a["category_id"] - 1, a["bbox"]))
    return out


def pseudo_labels(path: Path) -> dict[str, list[tuple[int, list[float]]]]:
    pl = json.loads(Path(path).read_text())
    keys = {i["id"]: i["key"] for i in pl["images"]}
    out: dict[str, list] = {i["key"]: [] for i in pl["images"]}  # empty list = image with no boxes
    for a in pl["annotations"]:
        out[keys[a["image_id"]]].append((a["category_id"] - 1, a["bbox"]))
    return out


def nested_fractions(keys: list[str], fractions: list[float], seed: int = 0) -> dict[float, list[str]]:
    """Nested subsets (10% inside 25% inside 100%) from one seeded shuffle."""
    ks = sorted(keys)
    random.Random(seed).shuffle(ks)
    return {f: sorted(ks[: max(1, round(f * len(ks)))]) for f in fractions}


def build_setup(name: str, label_source: dict[str, dict[str, list]], split: str = "train") -> Path:
    """label_source: image key -> labels, one dict per image (already chosen GT or pseudo per image).
    Returns the dataset images dir for this setup."""
    imgs = images_by_key(load_canonical())
    root = YOLO_ROOT / name
    if root.exists():
        shutil.rmtree(root)
    (root / f"images/{split}").mkdir(parents=True)
    (root / f"labels/{split}").mkdir(parents=True)
    for key, labels in label_source.items():
        im = imgs[key]
        src = check_path(im["file_name"])
        stem = key.replace("/", "_")
        link = root / f"images/{split}/{stem}{src.suffix}"
        link.symlink_to(src)
        lines = [ln for c, b in labels if (ln := _line(c, b, im["width"], im["height"]))]
        (root / f"labels/{split}/{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
    return root / f"images/{split}"


def write_data_yaml(path: Path, train_dir: Path, val_dir: Path | None = None) -> None:
    names = "\n".join(f"  {i}: {c}" for i, c in enumerate(CLASSES))
    val = val_dir or train_dir
    path.write_text(f"path: {path.parent}\ntrain: {train_dir}\nval: {val}\nnames:\n{names}\n")


assert CLASS_ID["car"] == 0
