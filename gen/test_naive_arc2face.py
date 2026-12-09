"""Test 15: the same naive-vs-manifold question, with no photo to lean on.

Arc2Face draws a whole face from an identity vector alone, so it shows what a vector "looks like" as
a person. Same v3 seeds (source.py):
  naive     hash bytes (HKDF), read as numbers in [-1, 1], scaled to length 1
  manifold  mu + V^T (sigma * z) on statistics of Arc2Face's own ArcFace space (test 1's basis), length 1
Two generation seeds each; 25 steps, guidance 3.0, as in test 1. Local (MPS).
"""

import sys
from pathlib import Path

import numpy as np
import torch
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from diffusers import DPMSolverMultistepScheduler, StableDiffusionPipeline, UNet2DConditionModel
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, "Arc2Face")
from arc2face import CLIPTextModelWrapper, project_face_embs  # noqa: E402

from source import SOURCE  # noqa: E402  (puts local/ on the path for persona)
from persona import gaussians  # noqa: E402

OUT = Path(f"work/naive_arc2face{SOURCE.suffix}")
OUT.mkdir(parents=True, exist_ok=True)
DEVICE, DTYPE = "mps", torch.float32
GEN_SEEDS = [0, 1]
unit = lambda v: v / np.linalg.norm(v)  # noqa: E731


def naive(seed):
    raw = HKDF(algorithm=hashes.SHA256(), length=512, salt=None, info=b"facehash-naive/arcface").derive(seed)
    return unit(np.frombuffer(raw, dtype=np.uint8).astype(np.float64) / 127.5 - 1.0)


b = np.load("work/arc2face/basis.npz")
mu, V, sigma = b["mu"], b["V"], b["sigma"]
vecs = {"naive": {p: naive(SOURCE.seed(p)) for p in SOURCE.labels},
        "manifold": {p: unit(mu + (sigma * gaussians(SOURCE.seed(p), len(sigma), b"facehash-v2/arcface")) @ V)
                     for p in SOURCE.labels}}

encoder = CLIPTextModelWrapper.from_pretrained("models", subfolder="encoder", torch_dtype=DTYPE)
unet = UNet2DConditionModel.from_pretrained("models", subfolder="arc2face", torch_dtype=DTYPE)
pipe = StableDiffusionPipeline.from_pretrained("stable-diffusion-v1-5/stable-diffusion-v1-5", text_encoder=encoder,
                                               unet=unet, torch_dtype=DTYPE, safety_checker=None)
pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
pipe = pipe.to(DEVICE)

imgs = {}
for group, vs in vecs.items():
    for p, v in vs.items():
        emb = project_face_embs(pipe, torch.tensor(v[None], dtype=DTYPE, device=DEVICE))
        for s in GEN_SEEDS:
            img = pipe(prompt_embeds=emb, num_inference_steps=25, guidance_scale=3.0,
                       generator=torch.Generator(device="cpu").manual_seed(s)).images[0]
            imgs[(group, p, s)] = img
            img.save(OUT / f"{group}_{p}_s{s}.png")
            print(group, p, s, flush=True)

S, LW, TOP, GAP = 220, 110, 34, 18
font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 18)
small = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 15)
n = len(SOURCE.labels) * len(GEN_SEEDS)
sheet = Image.new("RGB", (LW + n * S, TOP + 2 * (S + GAP)), "white")
d = ImageDraw.Draw(sheet)
for r, (group, title) in enumerate([("naive", "naive"), ("manifold", "on the face manifold")]):
    y = TOP + r * (S + GAP)
    d.text((8, y + S // 2 - 9), title if group == "naive" else "manifold", fill="black", font=small)
    for i, p in enumerate(SOURCE.labels):
        for j, s in enumerate(GEN_SEEDS):
            x = LW + (i * len(GEN_SEEDS) + j) * S
            if r == 0:
                d.text((x + 6, 8), f"{p}, render seed {s}", fill="black", font=small)
            sheet.paste(imgs[(group, p, s)].resize((S, S)), (x, y))
sheet.save(f"work/naive_arc2face{SOURCE.suffix}_sheet.jpg", quality=88)
print(sheet.size)
