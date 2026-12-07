"""Concept diagrams for the README: pipeline, IoU / precision / recall, split logic."""
from pathlib import Path

import figstyle as S
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

S.apply()
OUT = Path(__file__).resolve().parents[1] / "docs/figures"


def box(ax, x, y, w, h, text, fc="#f4f6f8", ec=S.AXIS, tc=S.INK, fs=10.5, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=fc, ec=ec, lw=1.4))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc,
            fontweight="bold" if bold else "normal", linespacing=1.35)


def arrow(ax, p, q, color=S.INK2, style="-|>", ls="-", rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=14, color=color, lw=1.6, linestyle=ls,
                                 connectionstyle=f"arc3,rad={rad}"))


def pipeline():
    fig, ax = plt.subplots(figsize=(12, 5.2))
    ax.set_xlim(0, 12); ax.set_ylim(0, 5.2); ax.axis("off"); ax.grid(False)
    box(ax, 0.2, 3.4, 2.1, 1.2, "Street images\nNO labels", fc="#eef3fb", ec=S.REAL)
    box(ax, 3.0, 3.4, 2.6, 1.2, "TEACHER\nGrounding DINO\n+ text prompts", fc="#f0ecfc", ec=S.TEACHER, bold=True)
    box(ax, 6.3, 3.4, 2.4, 1.2, "Filter\nper-class method\n+ score threshold", fc="#f4f6f8")
    box(ax, 9.4, 3.4, 2.4, 1.2, "PSEUDO-LABELS\n(boxes + classes,\nsome wrong)", fc="#fdeee6", ec=S.PSEUDO, bold=True)
    box(ax, 9.4, 1.5, 2.4, 1.2, "STUDENT\nYOLO11s trained\non those boxes", fc="#e6f7f2", ec=S.MIX, bold=True)
    box(ax, 5.9, 1.5, 2.8, 1.2, "Exam on SEALED\ntest images with\nREAL labels", fc="#f4f6f8")
    box(ax, 0.2, 1.5, 2.6, 1.2, "A few REAL labels\n(optional: 10%, 25%)", fc="#eef3fb", ec=S.REAL)
    for a, b in [((2.3, 4.0), (3.0, 4.0)), ((5.6, 4.0), (6.3, 4.0)), ((8.7, 4.0), (9.4, 4.0)),
                 ((10.6, 3.4), (10.6, 2.7)), ((9.4, 2.1), (8.7, 2.1))]:
        arrow(ax, a, b)
    arrow(ax, (2.8, 2.1), (9.4, 1.85), color=S.REAL, ls="--", rad=0.18)
    ax.text(6.0, 0.55, "Question: how close does the student get to a model trained on real labels,\n"
            "and how many real labels is the free teacher worth?", ha="center", fontsize=11, color=S.INK2, style="italic")
    ax.text(0.2, 5.0, "How the project works", fontsize=14, fontweight="bold")
    fig.savefig(OUT / "pipeline.png"); plt.close(fig)


def iou_pr():
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.3))
    for a in axs:
        a.set_aspect("equal"); a.axis("off"); a.grid(False)
    # 1. IoU
    a = axs[0]; a.set_xlim(0, 10); a.set_ylim(0, 8)
    a.add_patch(Rectangle((1, 2), 5, 4, fc="none", ec=S.REAL, lw=2.5))
    a.add_patch(Rectangle((3, 3), 5, 4, fc="none", ec=S.PSEUDO, lw=2.5, ls="--"))
    a.add_patch(Rectangle((3, 3), 3, 3, fc="#9dc8f7", ec="none", alpha=0.8))
    a.text(1.1, 1.4, "real box (human)", color=S.REAL, fontsize=10)
    a.text(3.2, 7.35, "model's box", color=S.PSEUDO, fontsize=10)
    a.text(4.5, 4.5, "overlap", ha="center", fontsize=10)
    a.set_title("IoU = overlap ÷ union", pad=8)
    a.text(5, 0.3, "IoU 1.0 = same box   IoU ≥ 0.5 counts as a hit", ha="center", fontsize=9.5, color=S.INK2)
    # 2. TP FP FN (column of tiles, label to the right)
    a = axs[1]; a.set_xlim(0, 10); a.set_ylim(0, 8)
    rows = [(5.6, S.GOOD, "-", (0.15, 0.15, 1.7, 1.7), "Hit (true positive)", "box matches a real object"),
            (3.1, S.BAD, "--", (0.45, 0.45, 1.1, 1.0), "False positive", "box where nothing is"),
            (0.6, S.REAL, "-", (0.15, 0.15, 1.7, 1.7), "Missed (false negative)", "real object, no box")]
    for y, col, ls, (dx, dy, w, h), t1, t2 in rows:
        a.add_patch(Rectangle((0.3, y), 2.0, 2.0, fc="#f4f6f8", ec=S.AXIS, lw=1))
        a.add_patch(Rectangle((0.3 + dx, y + dy), w, h, fc="none", ec=col, lw=2.5, ls=ls))
        a.text(2.9, y + 1.25, t1, fontsize=11, fontweight="bold", va="center")
        a.text(2.9, y + 0.65, t2, fontsize=10, color=S.INK2, va="center")
    a.set_title("Every prediction is one of three", pad=8)
    # 3. P / R
    a = axs[2]; a.set_xlim(0, 10); a.set_ylim(0, 8)
    a.text(0.2, 7.2, "Precision", fontsize=14, fontweight="bold", color="#c2410c", va="top")
    a.text(0.2, 6.4, "Of the boxes the model drew,\nhow many were right?", fontsize=10.5, va="top")
    a.text(0.2, 4.4, "Recall", fontsize=14, fontweight="bold", color="#1757ac", va="top")
    a.text(0.2, 3.6, "Of the real objects,\nhow many did it find?", fontsize=10.5, va="top")
    a.text(0.2, 1.7, "AP: quality over every confidence\nthreshold, averaged over IoU 0.5-0.95.\n0 to 1, higher is better.", fontsize=9.5, color=S.INK2, va="top")
    a.set_title("Precision, recall, AP", pad=8)
    fig.savefig(OUT / "iou_precision_recall.png"); plt.close(fig)


def splits():
    import random
    rng = random.Random(3)
    cols = ["#257de0", "#f47230", "#00b894", "#6a4ce2", "#ee7fac", "#f2a600"]
    drives = [i for i in range(6) for _ in range(12)]
    fig, axs = plt.subplots(1, 2, figsize=(12, 3.9))
    for ax, title, assign in ((axs[0], "Wrong: split by frame", None), (axs[1], "Right: split by drive", {0: 0, 1: 0, 2: 0, 3: 1, 4: 1, 5: 2})):
        ax.set_xlim(0, 12); ax.set_ylim(-2.4, 7.0); ax.axis("off"); ax.grid(False)
        ax.set_title(title, pad=6)
        order = list(range(len(drives)))
        for n, i in enumerate(order):
            d = drives[i]
            x, y = n % 12, 5.6 - (n // 12)
            ax.add_patch(Rectangle((x + 0.06, y), 0.88, 0.8, fc=cols[d], ec="none", alpha=0.9))
            sp = rng.choice([0, 0, 0, 1, 2]) if assign is None else assign[d]
            ax.text(x + 0.5, y + 0.4, "TVS"[sp], ha="center", va="center", color="white", fontsize=9, fontweight="bold")
        ax.text(0, -0.15, "colour = drive the frame came from;  T = train, V = validation, S = sealed test", fontsize=9, color=S.INK2)
        axs[0].text(0, -1.0, "Neighbouring frames of one drive land in train AND test:\nthe model has seen the exam's twin (leak, inflated score).", fontsize=9.5, color=S.BAD, va="top")
    axs[1].text(0, -1.0, "A whole drive stays on one side:\nthe test is truly unseen.", fontsize=9.5, color="#006c10", va="top")
    fig.savefig(OUT / "splits.png"); plt.close(fig)


if __name__ == "__main__":
    pipeline(); iou_pr(); splits()
