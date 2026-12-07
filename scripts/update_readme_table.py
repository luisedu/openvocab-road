"""Rebuild the results tables from outputs/results.csv and write them into README.md (between markers)
and results/results_tables.md. Numbers in the README therefore always come from the stored predictions."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
r = pd.read_csv(ROOT / "outputs/results.csv")
r = r[r.n_gt > 0]
LABEL = {"teacher_zeroshot": "teacher: Grounding DINO + text prompts (no training)",
         "gt_f10": "student, 10% real labels (120 images)", "gt_f25": "student, 25% real labels (300 images)",
         "gt_f100": "student, 100% of pool real labels (1,200 images)", "pseudo": "student, pseudo-labels only (0 human labels)",
         "mix_f10": "student, 10% real + pseudo", "mix_f25": "student, 25% real + pseudo",
         "gt_full": "student, all 5,316 KITTI images, 3,000 steps", "gt_full_long": "student, all 5,316 KITTI images, 12,000 steps"}
ORDER = ["teacher_zeroshot", "gt_f10", "gt_f25", "gt_f100", "pseudo", "mix_f10", "mix_f25", "gt_full", "gt_full_long"]
COLS = [("kitti", "KITTI"), ("nuscenes_mini", "nuScenes mini"), ("bdd100k", "BDD100K")]


def table(scope: str) -> str:
    d = r[r.scope == scope].groupby(["run", "dataset"]).AP.mean().unstack()
    best = {c: d[c].max() for c, _ in COLS if c in d}
    lines = ["| model | " + " | ".join(n for _, n in COLS) + " |", "|---|" + "---:|" * len(COLS)]
    for run in ORDER:
        if run not in d.index:
            continue
        cells = []
        for c, _ in COLS:
            v = d.loc[run].get(c)
            cells.append("n/a" if pd.isna(v) else (f"**{v:.3f}**" if v == best[c] else f"{v:.3f}"))
        lines.append(f"| {LABEL[run]} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


md = ("**Students on the full sealed test sets (mean AP, best per column in bold):**\n\n" + table("test_full") +
      "\n\n**Same models on the fixed 200-images-per-dataset test subset the teacher was run on (apples to apples):**\n\n" +
      table("test_sub200") + "\n\n*mean AP is the average over the classes that have labels in that dataset: KITTI 4 classes, nuScenes mini 6, BDD100K 7. "
      "Classes a model was never trained on count as 0. Datasets are not comparable with each other because their classes differ.*")
(ROOT / "results").mkdir(exist_ok=True)
(ROOT / "results/results_tables.md").write_text(md + "\n")
p = ROOT / "README.md"
s = p.read_text()
a, b = "<!--RESULTS_TABLE-->", "<!--/RESULTS_TABLE-->"
i, j = s.index(a) + len(a), s.index(b)
p.write_text(s[:i] + "\n\n" + md + "\n\n" + s[j:])
print(md)
