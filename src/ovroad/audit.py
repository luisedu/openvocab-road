"""Read-only audit: `python -m ovroad.audit`. Checks official sizes, blocked path words, split integrity."""
import json
from pathlib import Path

from .data.contract import check_coco
from .data.guard import DataPolicyError, check_path
from .data.splits import assert_disjoint

ROOT = Path(__file__).resolve().parents[2]
OFFICIAL = {"kitti": (7481, 7), "nuscenes_mini": (404 * 6, 10)}  # images, groups (kitti drives checked loosely)


def _allowed(path: str) -> bool:
    try:
        check_path(path)
        return True
    except DataPolicyError:
        return False


def main() -> int:
    bad = 0
    for name, (n_img, _) in OFFICIAL.items():
        coco = json.loads((ROOT / f"data/canonical/{name}.json").read_text())
        errs = check_coco(coco)
        blocked = [i["file_name"] for i in coco["images"] if not _allowed(i["file_name"])]
        ok = len(coco["images"]) == n_img and not errs and not blocked
        bad += not ok
        print(f"{name}: images={len(coco['images'])} (official {n_img}) anns={len(coco['annotations'])} "
              f"contract_errors={len(errs)} blocked_paths={len(blocked)} -> {'OK' if ok else 'FAIL'}")
    sp = {s: (ROOT / f"splits/{s}.txt").read_text().split() for s in ("train", "val", "test")}
    assert_disjoint(*sp.values())
    print("splits:", {k: len(v) for k, v in sp.items()}, "disjoint OK")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
