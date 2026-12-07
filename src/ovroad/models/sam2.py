"""SAM 2.1 box-prompted refinement: box -> mask -> tight box + mask score."""
from __future__ import annotations

import numpy as np
import torch
from PIL import Image
from transformers import Sam2Model, Sam2Processor

from ..data.guard import check_path


class Sam2Refiner:
    def __init__(self, model_id: str = "facebook/sam2.1-hiera-small", device: str = "cuda"):
        self.device = device
        self.proc = Sam2Processor.from_pretrained(model_id, local_files_only=True)
        self.model = Sam2Model.from_pretrained(model_id, local_files_only=True).to(device).eval()

    @torch.no_grad()
    def refine(self, path: str, boxes_xywh: np.ndarray, chunk: int = 32) -> tuple[np.ndarray, np.ndarray]:
        """Returns (refined boxes xywh [N,4], mask IoU score [N]). Empty masks give a zero-size box and score 0."""
        img = Image.open(check_path(path)).convert("RGB")
        out_boxes, out_scores = [], []
        for i in range(0, len(boxes_xywh), chunk):
            b = boxes_xywh[i:i + chunk]
            xyxy = [[[x, y, x + w, y + h] for x, y, w, h in b.tolist()]]
            inp = self.proc(images=img, input_boxes=xyxy, return_tensors="pt").to(self.device)
            out = self.model(**inp, multimask_output=False)
            masks = self.proc.post_process_masks(out.pred_masks.cpu(), inp["original_sizes"].cpu(), binarize=True)[0]
            masks = masks.reshape(len(b), -1, *masks.shape[-2:])[:, 0].numpy()  # [n,H,W]
            iou = out.iou_scores.float().cpu().reshape(len(b), -1)[:, 0].numpy()
            for m, s in zip(masks, iou):
                ys, xs = np.where(m)
                if len(xs) == 0:
                    out_boxes.append([0, 0, 0, 0]); out_scores.append(0.0)
                else:
                    out_boxes.append([xs.min(), ys.min(), xs.max() - xs.min() + 1, ys.max() - ys.min() + 1])
                    out_scores.append(float(s))
        return np.array(out_boxes, dtype=float).reshape(-1, 4), np.array(out_scores)
