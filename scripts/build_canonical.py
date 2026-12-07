"""Build canonical COCO files + group-wise splits. Writes data/canonical/*.json (git-ignored) and splits/*.txt."""
import json
from pathlib import Path

from ovroad.data import kitti, nuscenes_mini
from ovroad.data.contract import check_coco
from ovroad.data.splits import assert_disjoint, group_split

ROOT = Path(__file__).resolve().parents[1]
out = ROOT / "data/canonical"
out.mkdir(parents=True, exist_ok=True)

k = kitti.build_coco()
n = nuscenes_mini.build_coco()
for name, coco in (("kitti", k), ("nuscenes_mini", n)):
    errs = check_coco(coco)
    assert not errs, errs[:5]
    (out / f"{name}.json").write_text(json.dumps(coco))
    print(name, len(coco["images"]), "images", len(coco["annotations"]), "anns")

ks = group_split(k["images"], (0.7, 0.15, 0.15), seed=0)
# nuScenes mini is small: 6 scenes val, 4 scenes test (cross-domain), none for training.
ns = group_split(n["images"], (0.0, 0.6, 0.4), seed=0)
splits = {s: ks[s] + ns[s] for s in ("train", "val", "test")}
assert_disjoint(splits["train"], splits["val"], splits["test"])
(ROOT / "splits").mkdir(exist_ok=True)
for s, keys in splits.items():
    (ROOT / f"splits/{s}.txt").write_text("\n".join(sorted(keys)) + "\n")
    print(s, len(keys))
