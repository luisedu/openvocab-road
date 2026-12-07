"""Where the datasets live on this machine. Not committed.

Copy `configs/paths.example.yaml` to `configs/paths.local.yaml` (git-ignored) and edit it, or point the
environment variable OVROAD_PATHS at another YAML file.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import yaml

PROJECT = Path(__file__).resolve().parents[2]


@lru_cache(maxsize=1)
def load() -> dict:
    f = Path(os.environ.get("OVROAD_PATHS", PROJECT / "configs/paths.local.yaml"))
    if not f.exists():
        raise FileNotFoundError(
            f"{f} not found. Copy configs/paths.example.yaml to configs/paths.local.yaml and set your dataset paths.")
    cfg = yaml.safe_load(f.read_text()) or {}
    for key in ("kitti_root", "nuscenes_root"):
        if key not in cfg:
            raise KeyError(f"{f}: missing '{key}'")
    cfg.setdefault("blocked_substrings", [])
    return cfg


def kitti_root() -> Path:
    """Folder that contains training/image_2 (the KITTI object 'left color images' download)."""
    return Path(load()["kitti_root"]).expanduser()


def nuscenes_root() -> Path:
    """nuScenes v1.0-mini folder (contains samples/, v1.0-mini/ tables, maps/)."""
    return Path(load()["nuscenes_root"]).expanduser()


def blocked_substrings() -> list[str]:
    return [s.lower() for s in load()["blocked_substrings"]]
