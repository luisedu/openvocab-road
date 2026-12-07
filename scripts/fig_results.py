"""Result figures from outputs/*.csv (run after eval_final.py)."""
from pathlib import Path

import figstyle as S
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

S.apply()
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/figures"
NAMES = {"gt_f10": "10% real", "gt_f25": "25% real", "gt_f100": "100% real (1200 img)", "gt_full": "all KITTI train (5316 img)",
         "pseudo": "pseudo only", "mix_f10": "10% real + pseudo", "mix_f25": "25% real + pseudo"}


def prompt_sensitivity():
    d = pd.read_csv(ROOT / "outputs/zeroshot_per_class.csv")
    d = d[d.n_gt > 0]
    m = d[d.run.str.startswith("gdino_") & ~d.run.str.contains("synonyms")].groupby(["run", "dataset"]).AP.mean().reset_index()
    fig, axs = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    runs = ["gdino_tiny__plain", "gdino_tiny__descriptive", "gdino_base__plain", "gdino_base__descriptive"]
    labels = ["tiny\nplain", "tiny\ndescriptive", "base\nplain", "base\ndescriptive"]
    for ax, ds, title in zip(axs, ("kitti", "nuscenes_mini"), ("KITTI", "nuScenes mini")):
        v = [m[(m.run == r) & (m.dataset == ds)].AP.iloc[0] for r in runs]
        bars = ax.bar(range(4), v, color=S.TEACHER, width=0.62)
        for b, r in zip(bars, runs):
            if "descriptive" in r:
                b.set_alpha(0.55); b.set_hatch("//"); b.set_edgecolor("white")
            if "base" in r:
                b.set_alpha(0.75 if "plain" in r else 0.45)
        for i, x in enumerate(v):
            ax.text(i, x + 0.006, f"{x:.2f}", ha="center", fontsize=10)
        ax.set_xticks(range(4)); ax.set_xticklabels(labels); ax.set_title(title); ax.grid(axis="x", visible=False)
    axs[0].set_ylabel("mean AP over classes (higher = better)")
    fig.suptitle("Zero-shot teacher: plain class names beat descriptive phrases; the bigger model does not help", x=0.01, y=1.07, ha="left", fontsize=12.5, fontweight="bold")
    fig.savefig(OUT / "prompt_sensitivity.png"); plt.close(fig)


def pseudo_quality():
    import json

    from ovroad.data.load import load_canonical, subset_keys
    from ovroad.pseudo.label_quality import match
    pl = json.loads((ROOT / "data/pseudo/train.json").read_text())
    names = {c["id"]: c["name"] for c in pl["categories"]}
    key = {i["id"]: i["key"] for i in pl["images"]}
    p = pd.DataFrame([(key[a["image_id"]], names[a["category_id"]], a["score"], *a["bbox"]) for a in pl["annotations"]],
                     columns=["image", "cls", "score", "x", "y", "w", "h"])
    m, n = match(p, load_canonical(), subset_keys("train", 1200, 0))
    g = m.groupby("cls").agg(n=("tp", "size"), tp=("tp", "sum")).join(n[n.dataset == "kitti"].set_index("cls").n_gt)
    g["precision"], g["recall"] = g.tp / g.n, g.tp / g.n_gt
    g = g.loc[["car", "truck", "pedestrian", "cyclist"]]
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(g)); w = 0.36
    ax.bar(x - w / 2, g.precision, w, color="#f47230", label="precision: of the teacher's boxes, share that are right")
    ax.bar(x + w / 2, g.recall, w, color="#257de0", label="recall: of the real objects, share the teacher found")
    for i, (pr, rc) in enumerate(zip(g.precision, g.recall)):
        ax.text(i - w / 2, pr + 0.015, f"{pr:.2f}", ha="center", fontsize=10); ax.text(i + w / 2, rc + 0.015, f"{rc:.2f}", ha="center", fontsize=10)
    ax.set_xticks(x); ax.set_xticklabels([f"{c}\n({int(r.n_gt)} real boxes)" for c, r in g.iterrows()])
    ax.set_ylim(0, 1.05); ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right", fontsize=9, bbox_to_anchor=(1, 1.22), ncol=1)
    ax.set_title("How good are the free pseudo-labels? (1200 KITTI train images)", pad=48)
    fig.savefig(OUT / "pseudo_quality.png"); plt.close(fig)
    g.to_csv(ROOT / "outputs/pseudo_quality_kitti.csv")


def _mean_ap(r, scope, ds):
    d = r[(r.scope == scope) & (r.dataset == ds) & (r.n_gt > 0)]
    return d.groupby("run").AP.mean()


def label_efficiency(scope="test_full"):
    r = pd.read_csv(ROOT / "outputs/results.csv")
    k = _mean_ap(r, scope, "kitti")
    ref = "gt_full"
    # restrict to the 4 KITTI classes (n_gt > 0 already), x = real-labelled images
    pts_real = [(120, "gt_f10"), (300, "gt_f25"), (1200, "gt_f100")]
    pts_mix = [(0, "pseudo"), (120, "mix_f10"), (300, "mix_f25"), (1200, "gt_f100")]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot([x for x, _ in pts_real], [k[n] for _, n in pts_real], "-o", color=S.REAL, lw=2, ms=7)
    ax.plot([x for x, _ in pts_mix], [k[n] for _, n in pts_mix], "-o", color=S.MIX, lw=2, ms=7)
    ax.plot([5316], [k[ref]], "D", color=S.REAL, mfc="white", ms=9, mew=2)
    ax.axhline(k[ref], color=S.REAL, lw=1, ls=":", alpha=0.6)
    for x, n in pts_real:
        ax.annotate(f"{k[n]:.3f}", (x, k[n]), textcoords="offset points", xytext=(0, -16), ha="center", fontsize=9, color=S.INK2)
    for x, n in pts_mix[:-1]:
        ax.annotate(f"{k[n]:.3f}", (x, k[n]), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=9, color=S.INK2)
    ax.annotate(f"{k[ref]:.3f}", (5316, k[ref]), textcoords="offset points", xytext=(0, 10), ha="center", fontsize=9, color=S.INK2)
    ax.text(1250, k["gt_f100"] - 0.035, "real labels only", color="#1757ac", fontsize=10.5, fontweight="bold")
    ax.text(150, max(k["mix_f10"], k["mix_f25"]) + 0.045, "real labels + free pseudo-labels for the rest", color="#007a63", fontsize=10.5, fontweight="bold")
    ax.annotate("pseudo-labels only,\nzero human labels", (0, k["pseudo"]), xytext=(18, -34), textcoords="offset points", fontsize=9.5, color="#c2410c")
    ax.annotate("reference: real labels on\nall 5316 KITTI train images", (5316, k[ref]), xytext=(-175, -34), textcoords="offset points", fontsize=9.5, color="#1757ac")
    ax.set_xscale("symlog", linthresh=100); ax.set_xlim(-8, 9000)
    ax.set_xticks([0, 120, 300, 1200, 5316]); ax.set_xticklabels(["0", "120", "300", "1200", "5316"])
    ax.set_xlabel("images with real (human) labels in the training set"); ax.set_ylabel("mean AP on sealed KITTI test (higher = better)")
    ax.set_title("What are free pseudo-labels worth?", pad=10)
    fig.savefig(OUT / "label_efficiency.png"); plt.close(fig)


def per_class(scope="test_sub200"):
    r = pd.read_csv(ROOT / "outputs/results.csv")
    ref = "gt_full"
    runs = [("teacher_zeroshot", S.TEACHER, None, "teacher (no training)"), ("pseudo", S.PSEUDO, None, NAMES["pseudo"]),
            ("mix_f25", S.MIX, None, NAMES["mix_f25"]), ("gt_f100", S.REAL, None, NAMES["gt_f100"]),
            (ref, S.REAL, "//", NAMES.get(ref, "all real labels, long"))]
    dsets = [("kitti", "KITTI test"), ("nuscenes_mini", "nuScenes mini test"), ("bdd100k", "BDD100K test")]
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.6), sharey=True, gridspec_kw={"width_ratios": [4, 6, 7]})
    for ax, (ds, title) in zip(axs, dsets):
        d = r[(r.scope == scope) & (r.dataset == ds) & (r.n_gt > 0)]
        classes = list(dict.fromkeys(d.cls))
        n = {c: int(d[d.cls == c].n_gt.max()) for c in classes}
        w = 0.82 / len(runs)
        for j, (run, col, hatch, lab) in enumerate(runs):
            v = [d[(d.run == run) & (d.cls == c)].AP.mean() for c in classes]
            ax.bar(np.arange(len(classes)) + (j - (len(runs) - 1) / 2) * w, v, w * 0.92, color=col, hatch=hatch,
                   edgecolor="white" if hatch else col, label=lab)
        ax.set_xticks(range(len(classes))); ax.set_xticklabels([f"{c}\n(n={n[c]})" for c in classes], fontsize=8.5)
        ax.set_title(title); ax.grid(axis="x", visible=False)
    axs[0].set_ylabel("AP (higher = better)")
    axs[0].legend(fontsize=8, loc="upper right")
    fig.suptitle("Per class on the 200-image test subsets (n = labelled boxes: rare classes have very few)", x=0.01, y=1.04, ha="left", fontsize=12.5, fontweight="bold")
    fig.savefig(OUT / "per_class.png"); plt.close(fig)


if __name__ == "__main__":
    import sys
    only = sys.argv[1:] or ["prompt_sensitivity", "pseudo_quality", "label_efficiency", "per_class"]
    for f in only:
        globals()[f]()
