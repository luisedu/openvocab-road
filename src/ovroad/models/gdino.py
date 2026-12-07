"""Grounding DINO zero-shot detector (HF transformers). Raw boxes, no class-specific thresholds."""
from __future__ import annotations

import torch
from PIL import Image
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

from ..data.guard import check_path


class GDino:
    def __init__(self, model_id: str, device: str = "cuda"):
        self.device = device
        self.proc = AutoProcessor.from_pretrained(model_id, local_files_only=True)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(
            model_id, local_files_only=True).to(device).eval()

    @torch.no_grad()
    def detect(self, paths: list[str], phrase: str, box_thr: float, text_thr: float) -> list[list[tuple]]:
        """Per image: list of (score, x, y, w, h) in pixels for one text phrase."""
        imgs = [Image.open(check_path(p)).convert("RGB") for p in paths]
        text = [phrase.rstrip(".") + "."] * len(imgs)
        inp = self.proc(images=imgs, text=text, return_tensors="pt", padding=True).to(self.device)
        out = self.model(**inp)
        res = self.proc.post_process_grounded_object_detection(
            out, inp.input_ids, threshold=box_thr, text_threshold=text_thr,
            target_sizes=[im.size[::-1] for im in imgs])
        rows = []
        for r in res:
            rows.append([(s.item(), b[0].item(), b[1].item(), b[2].item() - b[0].item(), b[3].item() - b[1].item())
                         for s, b in zip(r["scores"], r["boxes"])])
        return rows
