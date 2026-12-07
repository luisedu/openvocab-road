"""Step 0 smoke test: Grounding DINO tiny forward pass on a public COCO image (offline from HF cache)."""
import sys

import torch
from PIL import Image
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

MID = "IDEA-Research/grounding-dino-tiny"
img = Image.open(sys.argv[1]).convert("RGB")
proc = AutoProcessor.from_pretrained(MID, local_files_only=True)
model = AutoModelForZeroShotObjectDetection.from_pretrained(MID, local_files_only=True).cuda().eval()
inp = proc(images=img, text="a cat. a remote control.", return_tensors="pt").to("cuda")
with torch.no_grad():
    out = model(**inp)
res = proc.post_process_grounded_object_detection(
    out, inp.input_ids, threshold=0.35, text_threshold=0.25, target_sizes=[img.size[::-1]]
)[0]
for s, l, b in zip(res["scores"], res["labels"], res["boxes"]):
    print(l, round(s.item(), 2), [round(x) for x in b.tolist()])
print("VRAM MiB", torch.cuda.max_memory_allocated() // 2**20)
