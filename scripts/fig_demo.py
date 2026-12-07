"""Qualitative figures on four permissively licensed COCO street photos (see docs/figures/ATTRIBUTION.md)."""
from pathlib import Path

import figstyle as S
import matplotlib.pyplot as plt
import yaml
from matplotlib.patches import Rectangle
from PIL import Image

from ovroad.models.gdino import GDino
from ovroad.student.predict import predict_to_df

S.apply()
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/figures"
IMG = {i: ROOT / f"data/coco/img/{i:012d}.jpg" for i in (206487, 423617, 213605, 301376)}
CLS_COLOR = {"car": "#257de0", "truck": "#f47230", "bus": "#00b894", "pedestrian": "#d63384",
             "cyclist": "#6a4ce2", "bicycle": "#008a17", "motorcycle": "#c98a00"}
cfg = yaml.safe_load((ROOT / "configs/zeroshot.yaml").read_text())


def draw(ax, img, boxes, title):
    """boxes: list of (label, score, x, y, w, h, color)."""
    ax.imshow(img); ax.axis("off"); ax.grid(False)
    for lab, sc, x, y, w, h, col in boxes:
        ax.add_patch(Rectangle((x, y), w, h, fc="none", ec=col, lw=2.2))
        ax.text(x + 2, y - 3, f"{lab} {sc:.2f}", color="white", fontsize=7.5, va="bottom",
                bbox={"fc": col, "ec": "none", "pad": 1.2, "alpha": 0.9})
    ax.set_title(title, fontsize=10.5, loc="left")


def prompt_demo():
    det = GDino(cfg["models"]["gdino_tiny"])
    iid = 206487
    img = Image.open(IMG[iid]).convert("RGB")
    prompts = ["car", "bus", "pedestrian", "person", "motorcycle", "a person riding a motorcycle"]
    fig, axs = plt.subplots(2, 3, figsize=(14, 7.6))
    for ax, ph in zip(axs.ravel(), prompts):
        res = det.detect([str(IMG[iid])], ph, 0.30, 0.2)[0]
        draw(ax, img, [(ph if len(ph) < 14 else "rider", s, x, y, w, h, S.TEACHER) for s, x, y, w, h in res], f'prompt: "{ph}"')
    fig.suptitle("Open-vocabulary detection: you type what to find, no retraining (same photo, six prompts)",
                 x=0.01, y=0.99, ha="left", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96), h_pad=3.0)
    fig.savefig(OUT / "prompt_demo.png"); plt.close(fig)


def qualitative():
    det = GDino(cfg["models"]["gdino_tiny"])
    runs = [("pseudo", "student: pseudo-labels only"), ("mix_f25", "student: 25% real + pseudo"), ("gt_full", "student: all real labels")]
    items = {str(i): str(p) for i, p in IMG.items()}
    preds = {r: predict_to_df(str(ROOT / f"runs/{r}/weights/last.pt"), items, conf=0.35) for r, _ in runs}
    fig, axs = plt.subplots(4, 4, figsize=(17, 11.6))
    thr = {"car": 0.36, "truck": 0.46, "bus": 0.5, "pedestrian": 0.3, "cyclist": 0.45, "bicycle": 0.35, "motorcycle": 0.45}
    for row, iid in enumerate(IMG):
        img = Image.open(IMG[iid]).convert("RGB")
        tb = []
        for cls, ph in cfg["prompts"]["plain"].items():
            tb += [(cls, s, x, y, w, h, CLS_COLOR[cls]) for s, x, y, w, h in det.detect([str(IMG[iid])], ph, thr[cls], 0.1)[0]]
        draw(axs[row, 0], img, tb, "teacher: Grounding DINO + text" if row == 0 else "")
        for col, (r, t) in enumerate(runs, 1):
            p = preds[r][preds[r].image == str(iid)]
            draw(axs[row, col], img, [(c.cls, c.score, c.x, c.y, c.w, c.h, CLS_COLOR[c.cls]) for c in p.itertuples()], t if row == 0 else "")
    fig.suptitle("Same four photos, four models (none of these photos was used for training)", x=0.01, y=0.995, ha="left", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(OUT / "qualitative_models.png"); plt.close(fig)


if __name__ == "__main__":
    import sys
    for f in sys.argv[1:] or ["prompt_demo", "qualitative"]:
        globals()[f]()
