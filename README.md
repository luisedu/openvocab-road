# ovroad: can you find cars, pedestrians and cyclists just by typing their names?

A small, honest experiment in computer vision. A "teacher" model finds objects in street photos from a text prompt such as *"car"* or *"a person riding a bicycle"*. Its guesses become free training labels for a small, fast "student" model. Then we measure how good those free labels really are, and how many human-made labels they are worth.

> **Status:** personal project, built with AI assistance (Claude), public data and public models only. Single training seed, small test sets for rare classes: read the [limits](#7-limits-read-these-before-quoting-any-number).

![How the project works](docs/figures/pipeline.png)

**Contents:** [TL;DR](#tldr) · [1. Background](#1-background-for-newcomers) · [2. The experiment](#2-the-experiment) · [3. Data](#3-the-data) · [4. Step by step](#4-step-by-step-what-was-built-and-what-happened) · [5. Results](#5-results) · [6. What this means](#6-what-this-means) · [7. Limits](#7-limits-read-these-before-quoting-any-number) · [8. Reproduce](#8-reproduce) · [9. Repo map](#9-repo-map) · [10. Glossary](#10-glossary) · [11. Licenses and credits](#11-licenses-credits-and-ai-assistance)

---

## TL;DR

- **The teacher** (Grounding DINO, an "open-vocabulary" detector) needs no training: you type what to find. It is good at cars, buses and trucks, weak at pedestrians, cyclists and two-wheelers.
- **The free pseudo-labels** are ~80% precise for cars but only ~30% for pedestrians and cyclists.
- **In the scenes it was trained on (KITTI), the student trained on free labels does worse than a student trained on just 120 human-labelled images.** Mixing a few real labels with the noisy free ones did not fix that.
- **On scenes from other cameras and cities (nuScenes, BDD100K), the free-label students beat every real-label student**, and they are the only students that know classes nobody labelled (bus, bicycle, motorcycle). Real-label students score exactly zero on those.
- **But the teacher itself beats every student there** (BDD100K mean AP 0.20 vs 0.09 at best). Distilling it into a small student on 1,200 KITTI images at 640 px kept only a fraction of its accuracy.
- So the honest summary: **free labels buy breadth and transfer, human labels buy precision in the domain you care about, and the student loses a lot of the teacher on the way.** Numbers in [section 5](#5-results).

---

## 1. Background for newcomers

*If you already know object detection, skip to [section 2](#2-the-experiment).*

### 1.1 What is object detection?
Given a photo, a detector draws a **box** around each object of interest and says what it is and how sure it is ("car, 0.91"). Self-driving and driver-assistance systems use this to find other vehicles, pedestrians and cyclists.

### 1.2 The classic way: learn from labelled examples
A person draws boxes on thousands of photos (a **label** is one box plus its class). A model such as **YOLO** is trained to reproduce those boxes. It works well, but:
- labelling is slow and expensive;
- the model only knows the classes you labelled. Never labelled a "bus"? It can never find one.

### 1.3 The new way: open-vocabulary detection
Models like **Grounding DINO** were trained on huge amounts of images paired with text. You give them a photo **and a sentence** ("car. person.") and they box whatever matches. No retraining, new classes by typing new words. The price: they are heavier, slower, and less precise on a specific domain than a model trained for it.

### 1.4 Teacher, student, pseudo-labels
Run the open-vocabulary model (the **teacher**) over thousands of unlabelled photos and keep its boxes as **pseudo-labels** ("fake" labels, free but sometimes wrong). Train a small fast model (the **student**, here YOLO11s) on them. If the pseudo-labels were perfect, you would get a student for free.

![](docs/figures/pseudo_quality.png)

*They are not perfect, and how imperfect depends a lot on the class.*

### 1.5 How do we grade a detector?
- **IoU** (intersection over union): how much a predicted box overlaps the true box. We count an IoU of 0.5 or more as a hit.
- **Precision**: of the boxes drawn, how many were right. **Recall**: of the real objects, how many were found.
- **AP** (average precision): one number from 0 to 1 that combines both across all confidence levels; **mAP** averages it over classes. Higher is better. Typical values here are low (0.1 to 0.4) because we score every labelled object, including tiny and half-hidden ones.

![](docs/figures/iou_precision_recall.png)

### 1.6 Why the exam must be sealed
Two rules keep the numbers honest:
1. **The test images are never used to make any decision.** Prompts, thresholds and which runs to train were chosen on separate *validation* images. Each model is evaluated on the test images once.
2. **Split by drive, not by frame.** Consecutive frames from one drive look almost identical. If some land in training and some in the test, the model has effectively seen the answers.

![](docs/figures/splits.png)

---

## 2. The experiment

Questions:
1. How well does a text-prompted teacher detect road users with **no** training?
2. How good are its boxes as **pseudo-labels**, and can we filter them to be better?
3. A student trained on pseudo-labels: how does it compare with students trained on **real** labels, as the amount of real labels grows from 0 to everything?
4. Does it hold on **other cameras and cities**?

Seven students are trained, all from the same public COCO-pretrained YOLO11s start, the same images, the same budget of 3,000 training steps (so small label sets are not starved of updates):

| Name | Training labels |
|---|---|
| `gt_f10`, `gt_f25`, `gt_f100` | real labels on 10% / 25% / 100% of a 1,200-image pool (120 / 300 / 1,200 images) |
| `pseudo` | teacher pseudo-labels only, zero human labels |
| `mix_f10`, `mix_f25` | real labels on 10% / 25%, pseudo-labels on the rest |
| `gt_full` | real labels on all 5,316 KITTI training images (reference) |
| `gt_full_long` | same, trained 4x longer (an extra check, see [limits](#7-limits-read-these-before-quoting-any-number)) |

---

## 3. The data

| Dataset | What it is | How it is used | Why |
|---|---|---|---|
| **KITTI** object (7,481 images) | German city/highway driving, human boxes | pseudo-label pool, real-label training, test | the classic road benchmark |
| **nuScenes mini** (2,424 camera images) | Boston and Singapore, 6 cameras | evaluation only | different cameras, cities, weather |
| **BDD100K** val (10,000 images) | US driving, many weather and light conditions, riders and bikes | evaluation only | has riders, bikes and motorcycles |

Seven classes: **car, truck, bus, pedestrian, cyclist, bicycle, motorcycle**.

Two things worth knowing:
- **"Cyclist" is not "bicycle".** In KITTI a cyclist box covers rider + bike. In nuScenes and BDD100K, bicycle and motorcycle boxes cover the *vehicle only*. For BDD100K we rebuild KITTI-style cyclist boxes by merging a rider with the bike under them. Each class is scored only on datasets that have labels for it.
- **KITTI has no labels for bus, bicycle or motorcycle.** Only the open-vocabulary route can teach those.

The repo contains **no dataset images or labels**, only code, split lists (ids only) and results. Data policy: [`docs/DATA_POLICY.md`](docs/DATA_POLICY.md).

---

## 4. Step by step: what was built and what happened

### 4.1 Teacher with no training
Grounding DINO is asked, one class at a time, to find that class in each image; raw boxes and confidences are stored, and scores are computed later from the stored boxes (so every model, teacher and students, is graded by exactly the same code).

![](docs/figures/prompt_demo.png)

*Same photo, six prompts: you change what is found by changing the words.*

**Which words?** We tried plain class names vs descriptive phrases, and a small and a larger model:

![](docs/figures/prompt_sensitivity.png)

- **Plain names won** ("car", "pedestrian"), by about 0.08 mAP on KITTI.
- **The bigger model did not help** and was slower.
- One exception: for cyclists, "a person riding a bicycle" beat "cyclist".
- No single wording won everywhere (e.g. "person" helped KITTI pedestrians but not nuScenes), and with only 16 to 70 labelled boxes per class most per-class gaps are within noise.

### 4.2 From raw boxes to pseudo-labels
We scored several ways to clean the teacher's boxes against real labels on validation images (best F1, and recall at 80% precision):

| Method | mean F1 | mean recall at 80% precision |
|---|---|---|
| plain prompt + remove duplicate boxes (NMS) | **0.515** | **0.247** |
| keep only boxes two different prompts agree on | 0.475 | 0.242 |
| descriptive prompt + NMS | 0.424 | 0.146 |

Two ideas that **did not work** (kept in the repo on purpose):
- **"Agreement" between two prompts** did not raise precision on average, because the second prompt is weaker. It helped pedestrians only.
- **Tightening boxes with SAM 2.1** (a segmentation model) did not help (F1 0.505 vs 0.515). Likely cause: the human boxes are looser than a tight mask outline.

The final recipe is one method and one confidence threshold per class, picked on validation images ([`configs/pseudo.yaml`](configs/pseudo.yaml)). Applied to 1,200 KITTI training images it produced 9,233 pseudo-boxes, scored against real labels in the chart in section 1.4: good for cars (precision 0.81, recall 0.79), poor for pedestrians (0.31 / 0.47), cyclists (0.27 / 0.31) and trucks (precision 0.25: many vans and big cars are called trucks).

### 4.3 Train students
YOLO11s, 640 px, 3,000 steps, seed 0, no hyperparameter tuning, the last checkpoint is used (no real-label peeking to choose a checkpoint, which would unfairly help the pseudo-only student).

### 4.4 One-shot evaluation
Predictions of every student on all test images (KITTI, nuScenes mini, BDD100K), and of the teacher on a fixed random 200-image-per-dataset test subset (the teacher is much slower). The scripts refuse to overwrite existing test outputs.

---

## 5. Results

Sealed test sets, mean AP over the classes that have labels in each dataset (higher is better). Students are evaluated on the full test sets.

<!--RESULTS_TABLE-->

**Students on the full sealed test sets (mean AP, best per column in bold):**

| model | KITTI | nuScenes mini | BDD100K |
|---|---:|---:|---:|
| student, 10% real labels (120 images) | 0.246 | 0.051 | 0.026 |
| student, 25% real labels (300 images) | 0.282 | 0.061 | 0.036 |
| student, 100% of pool real labels (1,200 images) | 0.371 | 0.071 | 0.047 |
| student, pseudo-labels only (0 human labels) | 0.208 | 0.089 | 0.072 |
| student, 10% real + pseudo | 0.221 | 0.088 | **0.080** |
| student, 25% real + pseudo | 0.232 | **0.090** | 0.076 |
| student, all 5,316 KITTI images, 3,000 steps | **0.400** | 0.071 | 0.049 |
| student, all 5,316 KITTI images, 12,000 steps | 0.363 | 0.065 | 0.043 |

**Same models on the fixed 200-images-per-dataset test subset the teacher was run on (apples to apples):**

| model | KITTI | nuScenes mini | BDD100K |
|---|---:|---:|---:|
| teacher: Grounding DINO + text prompts (no training) | 0.342 | **0.176** | **0.203** |
| student, 10% real labels (120 images) | 0.257 | 0.053 | 0.022 |
| student, 25% real labels (300 images) | 0.308 | 0.061 | 0.025 |
| student, 100% of pool real labels (1,200 images) | 0.394 | 0.074 | 0.059 |
| student, pseudo-labels only (0 human labels) | 0.235 | 0.094 | 0.060 |
| student, 10% real + pseudo | 0.261 | 0.090 | 0.091 |
| student, 25% real + pseudo | 0.249 | 0.087 | 0.087 |
| student, all 5,316 KITTI images, 3,000 steps | **0.415** | 0.071 | 0.053 |
| student, all 5,316 KITTI images, 12,000 steps | 0.386 | 0.065 | 0.031 |

*mean AP is the average over the classes that have labels in that dataset: KITTI 4 classes, nuScenes mini 6, BDD100K 7. Classes a model was never trained on count as 0. Datasets are not comparable with each other because their classes differ.*

<!--/RESULTS_TABLE-->

![](docs/figures/label_efficiency.png)

*On KITTI itself, real labels win and mixing in noisy pseudo-labels did not help.*

![](docs/figures/per_class.png)

*Per class on the 200-image test subsets (violet is the teacher, hatched blue the all-KITTI-labels student). Some classes have very few boxes (n under each name), so single bars are noisy: the teacher's KITTI pedestrian AP is 0.53 on these 33 boxes but only 0.11 on the validation subset. Note the zero bars: a model cannot find a class it was never labelled for.*

![](docs/figures/qualitative_models.png)

*Four street photos (public COCO images, not part of any training or test set). Left: the teacher from text prompts. Right: three students. The students only know what KITTI labels or the teacher's boxes taught them, so they miss things the teacher finds (motorcycles, buses).*

---

## 6. What this means

1. **Free labels are not free accuracy.** Where the target scenes look like your labelled data, 120 human-labelled images beat 1,200 teacher-labelled ones on KITTI (0.246 vs 0.208). The cost is mostly noise on the hard classes (pedestrians, cyclists).
2. **Naively mixing the two did not help in-domain.** Adding the noisy pseudo-labels to 10% or 25% real labels scored lower on KITTI than using the real labels alone. A cleaner filter, or down-weighting pseudo-labels, would be the next thing to try.
3. **Out of domain the picture flips among students.** The teacher learned from the open web, not from KITTI, so its students transfer better to other cameras and cities (BDD100K mean AP 0.07 to 0.08 vs 0.03 to 0.05) and cover classes with no labels at all.
4. **The teacher still beats all its students.** On the 200-image test subsets it scores 0.176 (nuScenes) and 0.203 (BDD100K) against at most 0.094 and 0.091 for the students; on KITTI it sits between the 25% and 100% real-label students (0.342). The student is far cheaper to run, but this setup (1,200 training images, 640 px, noisy labels) throws away much of the teacher. More pseudo-labelled images, higher resolution, or other domains in the pool are untested next steps.
5. **Use the teacher where labels do not exist yet**, for example to bootstrap a new class or a new city, and spend human labelling effort on the classes it is bad at.

---

## 7. Limits (read these before quoting any number)

- **One training seed per setup.** Differences of a few hundredths of AP are inside the run-to-run noise. The large effects (pseudo vs real in-domain, zero scores for unseen classes) are not.
- **Small test counts for rare classes**: e.g. KITTI test has 113 cyclists and 210 pedestrians; nuScenes mini test has 71 bicycles; BDD100K test has 151 cyclists and 227 motorcycles.
- **Pseudo-label recipe tuned on validation images it was also scored on**, so its quality numbers are optimistic. The student numbers on the sealed test sets are the clean ones.
- **The "all labels" reference scored below the 1,200-image student on validation** (0.312 vs 0.332), with the same 3,000 steps (only 10 passes over 5,316 images). Suspecting under-training I added `gt_full_long` (12,000 steps). It did not help: 0.311 on validation, 0.363 on test (vs 0.400 for 3,000 steps). Both are reported; the figures use the pre-planned `gt_full`. Extra steps do not buy accuracy here, and with one seed the gap between these two runs is likely noise.
- **Teacher test numbers use a fixed 200-image-per-dataset subset**, so rare classes have very few boxes (KITTI pedestrian 33, cyclist 25; BDD100K cyclist 4). Per-class teacher results there are noisy: KITTI pedestrian AP is 0.53 on the test subset but 0.11 on the validation subset.
- **The pedestrian pseudo threshold came from nuScenes** (0.245) although labels were made on KITTI, where 0.334 was best. This probably made pedestrian pseudo-labels noisier than necessary.
- **Class-definition conflict:** the teacher's "bicycle" boxes on KITTI mostly sit on bikes that KITTI already labels as part of a cyclist box. The student sees both on the same object.
- **Students train on KITTI images at 640 px only.** Their low absolute scores on nuScenes (6 cameras, 1600x900) and BDD100K say as much about that gap as about pseudo-labels.
- **Strict scoring.** Every labelled object counts, including tiny and heavily hidden ones, so absolute AP is lower than leaderboard numbers computed on filtered subsets.
- **Teacher test uses plain prompts only** (the prompt choice was made on validation).
- No e-scooter ground truth exists in these datasets, so e-scooters are not measured.

---

## 8. Reproduce

Needs Python 3.12, an NVIDIA GPU with ~8 GB, and the datasets downloaded yourself (they are not redistributed; read their licenses).

```bash
uv venv --python 3.12 && source .venv/bin/activate
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128   # pick your CUDA wheel
uv pip install -e ".[dev]"
cp configs/paths.example.yaml configs/paths.local.yaml   # edit: where KITTI images and nuScenes mini are

# data: KITTI official labels + devkit go in data/kitti_official/, BDD100K val in data/bdd100k/raw/ (see docs/DATA_POLICY.md)
python scripts/build_canonical.py          # canonical COCO files + splits by drive/scene
python -m ovroad.audit                     # sanity checks
python scripts/run_zeroshot.py             # teacher on a validation subset (raw boxes to parquet)
python scripts/eval_zeroshot.py            # AP tables from the stored boxes
python scripts/rank_pseudo.py              # rank cleaning methods against real labels
python scripts/select_pseudo_config.py     # one method + threshold per class
python scripts/run_zeroshot.py --split train --n 1200 --models gdino_tiny --variants plain descriptive --out outputs/zeroshot_train
python scripts/make_pseudo.py              # pseudo-labels for the training pool
python scripts/run_matrix.py               # train the students (about 10 minutes each on an RTX 4060)
python scripts/predict_test.py             # one-shot test predictions
python scripts/teacher_test.py             # one-shot teacher test subset
python scripts/eval_final.py && python scripts/fig_results.py
pytest -q
```

---

## 9. Repo map

```
configs/        zeroshot.yaml  pseudo.yaml (generated)  student.yaml  paths.example.yaml
splits/         image ids per split (no images)
src/ovroad/
  data/         loaders, class maps, group splits, data guard
  models/       Grounding DINO and SAM 2.1 wrappers
  pseudo/       cleaning methods, label-quality scoring, per-class pipeline
  student/      YOLO dataset builder and prediction
  eval/         COCO-style AP from stored predictions
scripts/        one script per step above, plus figure scripts
docs/           DATA_POLICY.md  EXPERIMENTS.md (full log incl. negative results)  figures/
results/        result tables (csv/md) behind the figures
tests/          unit tests (guard, splits, eval, pseudo methods, label matching)
```

The full chronological log with every number, including the dead ends, is [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md).

---

## 10. Glossary

- **Annotation / label**: a human-drawn box with a class.
- **AP / mAP**: average precision / its mean over classes (0 to 1).
- **Box threshold**: minimum confidence to keep a box.
- **COCO**: a big public image set; also the name of the common label file format used here.
- **Cross-domain**: tested on cameras and cities the model never trained on.
- **IoU**: overlap of two boxes divided by their union.
- **NMS**: removing near-duplicate boxes for the same object.
- **Open-vocabulary**: detects classes given as text at run time.
- **Prompt**: the text you give the teacher, e.g. "car".
- **Pseudo-label**: a model-made label used as if it were human-made.
- **Sealed test set**: images used once, only for the final grade.
- **Student / teacher**: small fast trained model / large text-prompted model that labels for it.
- **YOLO**: a family of fast object detectors; here YOLO11s.

---

## 11. Licenses, credits and AI assistance

- **Code:** AGPL-3.0 ([`LICENSE`](LICENSE)), because the student uses Ultralytics YOLO (AGPL-3.0).
- **Data** is not redistributed. KITTI (CC BY-NC-SA 3.0), nuScenes (CC BY-NC-SA 4.0, non-commercial) and BDD100K (UC Regents license: research and non-profit use; commercial use needs a license) are non-commercial, so this project is too. Details in [`docs/DATA_POLICY.md`](docs/DATA_POLICY.md).
- **Photos in two figures** come from COCO under CC BY 2.0, listed in [`docs/figures/ATTRIBUTION.md`](docs/figures/ATTRIBUTION.md).
- **Models:** Grounding DINO (Apache-2.0), SAM 2.1 (Apache-2.0), YOLO11 (AGPL-3.0).
- **Please cite the originals:** Geiger et al., *Are we ready for autonomous driving? The KITTI vision benchmark suite*, CVPR 2012 · Caesar et al., *nuScenes*, CVPR 2020 · Yu et al., *BDD100K*, CVPR 2020 · Liu et al., *Grounding DINO*, ECCV 2024 · Ravi et al., *SAM 2*, 2024 · Lin et al., *Microsoft COCO*, ECCV 2014 · Jocher et al., *Ultralytics YOLO*.
- **Built with AI assistance:** the code, experiments and this write-up were developed by the author together with Claude (Anthropic). Every number comes from the stored predictions and scripts in this repo.
