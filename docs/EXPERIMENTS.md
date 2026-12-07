# Experiments log (include negative results)

## 2026-12-07 Step 1: canonical data
- Local KITTI `image_2` has 7481 images (official size) but **no labels** (the local copy has an unrelated, non-official label folder that is not used). Official `label_2` + devkit mapping downloaded from the public KITTI bucket into `data/kitti_official/`.
- nuScenes mini = official sizes (404 samples, 10 scenes, 2424 camera images). 3D boxes projected to 2D, visibility >= 40%, min side 4 px.
- Splits by drive (KITTI, 141 drives) and scene (nuScenes). KITTI 70/15/15; nuScenes mini: 6 scenes val, 4 scenes test, none for training. Zero groups span two splits.
- Caveat: small test counts for rare classes: KITTI test cyclist 113, pedestrian 210; nuScenes test bicycle 71. Report with sample counts, expect wide confidence intervals.
- Caveat: KITTI cyclist (rider + bike) and nuScenes bicycle/motorcycle (vehicle only) are different objects, scored separately.

## 2026-12-07 Step 2: zero-shot Grounding DINO (val subset, 150 imgs per dataset, 300 total)
Setup: one forward per class phrase per image, box thr 0.15, raw boxes stored, COCO AP computed from parquet. All GT boxes scored (no KITTI min-height filter). Test split untouched.

mAP (AP 0.5:0.95) over scored classes:
| run | KITTI | nuScenes mini |
|---|---|---|
| tiny, plain | 0.280 | 0.173 |
| tiny, descriptive | 0.200 | 0.115 |
| base, plain | 0.275 | 0.163 |
| base, descriptive | 0.177 | 0.108 |

Findings
- **Plain class names beat descriptive phrases** for both models and both datasets (about -0.08 on KITTI). Exception: KITTI cyclist, 0.17 with "a person riding a bicycle" vs 0.06-0.08 plain.
- **Base is not better than tiny** (0.275 vs 0.280 on KITTI plain) and is slower (306 vs 234 ms per image-phrase on the RTX 4060). Use tiny as teacher by default.
- Strong: car, truck, bus (KITTI car AP50 0.81 tiny plain). Weak: pedestrian (AP 0.05-0.11), bicycle and motorcycle on nuScenes (0.02-0.07).
- Caveats: small n (KITTI test-like val subset: 52 cyclist, 68 pedestrian boxes; nuScenes bicycle 16, motorcycle 23), so per-class differences under ~0.05 are noise. Pedestrian AP is likely dragged down by tiny and occluded GT boxes; check size-bucket AP (APs/APm/APl) before concluding the model is bad at people.
- Not yet done: failure gallery, size-bucket analysis, OWLv2 / YOLO-World comparison.

## 2026-12-07 Decisions
- Repo license: AGPL-3.0, Ultralytics YOLO as student baseline.
- Extra data: BDD100K (rider/bike/motor GT) added for measured micromobility numbers. Needs manual registered download by Luis (100K images + detection labels). Plan: keep val + a train subset, delete the rest. BDD `rider` (person on bike) and `bike`/`motor` (vehicle) are separate boxes like nuScenes; may derive KITTI-style `cyclist` by merging rider + overlapping bike.

### Step 2b: size buckets and synonym sweep (tiny, same 300 val images)
- Size buckets (tiny, plain): pedestrian AP small/medium/large = 0.04/0.16/0.34 on KITTI, 0.02/0.03/0.11 on nuScenes. Size explains part of it, but large pedestrians on nuScenes are still weak (0.11).
- Synonyms ("person", "rider", "bike", "motorbike" instead of "pedestrian", "cyclist", "bicycle", "motorcycle"):
  | dataset / class | plain AP | synonym AP |
  |---|---|---|
  | KITTI pedestrian | 0.106 | 0.160 (recall 0.30 -> 0.41) |
  | KITTI cyclist | 0.058 | 0.056 |
  | nuScenes pedestrian | 0.051 | 0.048 |
  | nuScenes bicycle | 0.039 | 0.028 |
  | nuScenes motorcycle | 0.044 | 0.031 |
- Reading: wording changes AP, but no phrase wins everywhere. "person" helps KITTI pedestrians only, "a person riding a bicycle" helps KITTI cyclists only. With 16-70 GT boxes per class these gaps are within noise except KITTI pedestrian and cyclist-descriptive. Do not pick prompts per dataset; pick one prompt set per class on val and report it.
- Implication for Step 3: zero-shot is weak on vulnerable road users, so the pseudo-label filter (teacher agreement, mask check) matters most there. Not yet measured: failure gallery, OWLv2 / YOLO-World.

## Step 3: pseudo-label method ranking (val subset, tiny teacher, labels vs GT at IoU 0.5)
Methods (stored predictions, no GPU): plain / descriptive prompt views, class-wise NMS, agreement of two prompt views (IoU >= 0.6/0.75, same class, mean score). Metric: best-F1 and recall at precision >= 0.8; classes with >= 30 GT only for the mean.
| method | mean F1 | mean R@P80 |
|---|---|---|
| plain+nms | 0.515 | 0.247 |
| plain | 0.514 | 0.247 |
| agree(desc,plain) | 0.475 | 0.242 |
| agree(plain,desc) | 0.459 | 0.239 |
| agree(plain,desc,iou .75) | 0.428 | 0.231 |
| descriptive+nms | 0.424 | 0.146 |
- **Negative result:** two-view agreement does not improve precision on average. The descriptive view is weaker, so averaging adds noise. It helps only pedestrians (nuScenes F1 0.29 -> 0.38). Cyclist is best from the descriptive view alone (0.51 vs 0.38).
- **Negative result:** SAM2.1 box refinement does not help: F1 0.505 (SAM boxes) vs 0.515 (raw boxes); mask-score gate >= 0.7 neutral (0.516), >= 0.9 hurts badly (0.356). Probable cause: GT boxes are looser than tight mask boxes (nuScenes GT is projected 3D). SAM is left out of the default pipeline.
- Label quality is modest where it matters: at best F1, pedestrian P ~ R ~ 0.3, cyclist P 0.41-0.63 / R 0.33, car P 0.85 / R 0.75 (KITTI). Expect the student to inherit this noise; compare against a GT-trained student in Step 4.
- Per-class config chosen by n_gt-weighted F1 and written to `configs/pseudo.yaml` (`scripts/select_pseudo_config.py`). Bus (27 GT), bicycle (16) and motorcycle (23) have too few val boxes to rank: default plain+nms, flagged `ranked: false`.
- Caveat: method and thresholds are tuned on the same 300 val images they are scored on, so the val F1 is optimistic. The sealed test split is untouched.
- Caveat: pedestrian threshold comes from nuScenes (most GT) but pseudo-labels are made on KITTI train images (KITTI-optimal pedestrian threshold was 0.334 vs 0.245 used). Revisit if the student's pedestrian recall looks off.

## Step 3 result: pseudo-labels on 1200 KITTI train images (teacher: Grounding DINO tiny, configs/pseudo.yaml)
Teacher inference: 1200 imgs x 7 phrases x 2 views, about 25 min per view on the RTX 4060 (172-181 ms per image-phrase), peak 2.1 GB. 9233 pseudo boxes in `data/pseudo/train.json` (git-ignored, with per-box method and score).
Quality vs real KITTI labels on the same images (train split only, IoU 0.5, DontCare regions ignored):
| class | pseudo boxes | precision | recall | GT boxes |
|---|---|---|---|---|
| car | 5052 | 0.81 | 0.79 | 5213 |
| pedestrian | 1477 | 0.31 | 0.47 | 986 |
| cyclist | 286 | 0.27 | 0.31 | 250 |
| truck | 318 | 0.25 | 0.76 | 105 |
Not scoreable on KITTI (no GT for the class): bicycle 552, bus 111, motorcycle 133 pseudo boxes.
- Pedestrian recall (0.47) beats the val estimate; precision is as low as predicted (0.31). Threshold from nuScenes (0.245) is probably too low for KITTI: see the earlier caveat.
- Truck precision 0.25: three times as many truck boxes as GT; likely vans/large cars labelled "truck" by the teacher (KITTI Van is mapped to car).
- The 552 bicycle boxes mostly sit on bikes ridden by KITTI cyclists, which GT labels as one cyclist box (rider + bike). The student will see both a cyclist and a bicycle box on the same object. Report this as a class-definition conflict when evaluating the student, not as model error.

## BDD100K (evaluation only)
- Downloaded from the official host with segmented range requests (single streams were throttled to ~0.3 MB/s; 4-8 parallel ranges gave ~20 MB/s). `bdd100k_det_20_labels.zip` on that host turned out to hold 2000 JPEGs, not labels; the per-image JSON labels are in `bdd100k_labels.zip` (older 2018-style labels).
- Extracted val only (10,000 images + labels) to `data/bdd100k/raw/`; train images not extracted. The 100K images zip and the det_20 zip were deleted afterwards (redownloadable).
- Canonical mapping (`src/ovroad/data/bdd100k.py`): car/truck/bus same; person -> pedestrian; bike -> bicycle; motor -> motorcycle; cyclist = union of a rider box and its overlapping bike box (KITTI definition); riders without a bike (mostly motorcycle riders) become ignore regions (357). Ridden bikes also stay in the bicycle class (per-class AP is independent).
- 10,000 images, 123,279 boxes: car 102,440, pedestrian 13,251, truck 4,243, bus 1,597, bicycle 1,005, motorcycle 451, cyclist 292. Cyclist and motorcycle counts are still small.
- Split by drive id (5,931 groups): 5,000 images `bdd_val`, 5,000 `bdd_test` (sealed), zero drives span both. Split files: `splits/bdd_val.txt`, `splits/bdd_test.txt` (kept separate from `val.txt`/`test.txt` while the student matrix was running).

## Sealed test results (one shot)

Students on full test sets, mean AP over classes with GT (KITTI / nuScenes mini / BDD100K):
gt_f10 .246/.051/.026; gt_f25 .282/.061/.036; gt_f100 .371/.071/.047; pseudo .208/.089/.072; mix_f10 .221/.088/.080; mix_f25 .232/.090/.076; gt_full .400/.071/.049; gt_full_long .363/.065/.043.

Teacher (Grounding DINO tiny, plain prompts) on a fixed 200-image subset per dataset: .342/.176/.203. Students on the same subset are in `results/results.csv` (scope `test_sub200`).

Findings:
- Teacher beats every student on nuScenes and BDD100K and sits between gt_f25 and gt_f100 on KITTI: large distillation gap (1,200 KITTI images, 640 px, noisy labels).
- Among students, pseudo/mix beat all real-label students out of domain; real labels win in domain. Real-only students score 0 on bus/bicycle/motorcycle.
- Negative: gt_full (3,000 steps) scored below gt_f100 on validation (.312 vs .332). gt_full_long (12,000 steps) did not help (val .311, test .363 vs .400). Figures use the pre-planned gt_full; both reported.
- Caveat: teacher subset has few boxes for rare classes (KITTI pedestrian 33, cyclist 25, BDD cyclist 4); KITTI pedestrian AP .527 on test subset vs .106 on val subset is small-sample noise.
