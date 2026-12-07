# Data policy

Public data and public models only. No employer, customer or otherwise private images, labels, models or code.

## Rules
1. Every loader calls `ovroad.data.guard.check_path`. A path is accepted only under an allowlisted root, and a path component below that root that contains a word from `blocked_substrings` is refused (see `configs/paths.example.yaml`).
2. The repo ships no dataset images or labels: scripts, split lists (ids only), metrics and configs only.
3. README figures use images with permissive licenses (listed with attribution), not KITTI, nuScenes or BDD100K frames.
4. The test splits are sealed: never pseudo-labeled, never used for tuning or for choosing among runs. Student runs are pre-specified and each is evaluated on test once.
5. Dataset paths are local configuration (`configs/paths.local.yaml`, git-ignored).

## Datasets
| Source | Used for | License (verify before reuse) |
|---|---|---|
| KITTI object (left color images, official 2D labels, devkit mapping) | pseudo-label pool, training, evaluation | CC BY-NC-SA 3.0 |
| nuScenes v1.0-mini | evaluation (cross-domain) | CC BY-NC-SA 4.0 (non-commercial terms) |
| BDD100K val (10,000 images, per-image JSON labels) | evaluation only | UC Regents license: educational, research and not-for-profit use free; commercial use needs a license. Registration at the BDD100K site required. |
| COCO val (a few street images) | README illustrations only | per-image Creative Commons, listed in `docs/figures/ATTRIBUTION.md` |

These sets are non-commercial. Nothing from them is redistributed here.

## Models
| Model | License |
|---|---|
| Grounding DINO (tiny, base) via Hugging Face | Apache-2.0 |
| SAM 2.1 (tried, not in the final pipeline) | Apache-2.0 |
| Ultralytics YOLO11 (student) | AGPL-3.0 |

## Repo license
AGPL-3.0, because the student baseline uses Ultralytics YOLO (AGPL-3.0). Datasets and model weights keep their own licenses and are not covered by it.
