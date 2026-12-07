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
