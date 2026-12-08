"""Test 2: stock NullFace as an attribute-preservation baseline on Zack's photos.

The algorithm and hyperparameters are NullFace's published ones (anonymize_face.py, README
values): DDPM inversion of the photo, then regeneration through IP-Adapter-FaceID with the
*negated* source embedding (is_opposite=True). No target persona. The only changes are for the
Mac: device "mps", float32, no CUDA autocast, InsightFace on CPU. No mask file, so NullFace's own
fallback applies (a white mask: the whole image may change).

Each output is re-embedded with Arc2Face's ArcFace (the same model as test 1) and compared with
the source photo.
"""

import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from diffusers import DDIMScheduler, StableDiffusionInpaintPipeline
from insightface.app import FaceAnalysis
from PIL import Image

sys.path.insert(0, "nullface")
from ddm_inversion.inversion_utils import inversion_forward_process, inversion_reverse_process  # noqa: E402
from ddm_inversion.utils import image_grid  # noqa: E402
from prompt_to_prompt.ptp_classes import load_512  # noqa: E402
from utils.face_embedding import FaceEmbeddingExtractor  # noqa: E402

from paths import LOCAL as FH  # noqa: E402
OUT = Path("work/nullface")
OUT.mkdir(parents=True, exist_ok=True)
DEVICE, DTYPE = "mps", torch.float32
SD = "stable-diffusion-v1-5/stable-diffusion-v1-5"
PHOTOS = ["zack-normal-03", "zack-normal-04", "zack-normal-09"]
# README hyperparameters
GUIDANCE, STEPS, ETA, SKIP, IP_SCALE, ID_SCALE, SEED, MASK_DELAY = 10.0, 100, 1.0, 70, 1.0, 1.0, 0, 10

arc = FaceAnalysis(name="antelopev2", root=".", providers=["CPUExecutionProvider"])
arc.prepare(ctx_id=-1, det_size=(640, 640))


def embed(img_bgr):
    faces = arc.get(img_bgr)
    if not faces:
        return None
    f = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
    return f.embedding / np.linalg.norm(f.embedding)


def face_crop(stem):
    """A square 512 crop with the face at about CelebA-HQ scale (face box ≈ half the frame)."""
    img = cv2.imread(str(FH / "in" / f"{stem}.jpeg"))
    f = max(arc.get(img), key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
    x0, y0, x1, y1 = f.bbox
    cx, cy, side = (x0 + x1) / 2, (y0 + y1) / 2 - 0.05 * (y1 - y0), 2.0 * max(x1 - x0, y1 - y0)
    h, w = img.shape[:2]
    side = min(side, w, h)
    left = int(np.clip(cx - side / 2, 0, w - side))
    top = int(np.clip(cy - side / 2, 0, h - side))
    crop = cv2.resize(img[top : top + int(side), left : left + int(side)], (512, 512), interpolation=cv2.INTER_AREA)
    path = OUT / f"{stem}_input.png"
    cv2.imwrite(str(path), crop)
    return path


pipe = StableDiffusionInpaintPipeline.from_pretrained(SD, torch_dtype=DTYPE, safety_checker=None).to(DEVICE)
pipe.load_ip_adapter("h94/IP-Adapter-FaceID", subfolder=None, weight_name="ip-adapter-faceid_sd15.bin", image_encoder_folder=None)
pipe.set_ip_adapter_scale(IP_SCALE)
extractor = FaceEmbeddingExtractor(ctx_id=-1, det_thresh=0.1, det_size=(640, 640), model_path="~/.insightface")

for stem in PHOTOS:
    src = face_crop(stem)
    id_inv, id_emb = extractor.get_face_embeddings(
        image_path=str(src), is_opposite=True, seed=SEED, scale_factor=ID_SCALE, dtype=DTYPE, device=DEVICE
    )
    pipe.scheduler = DDIMScheduler.from_config(SD, subfolder="scheduler")
    pipe.scheduler.set_timesteps(STEPS)
    x0 = load_512(str(src), 0, 0, 0, 0, DEVICE).to(dtype=DTYPE)
    mask = Image.new("RGB", (512, 512), "white")  # NullFace's no-mask fallback
    with torch.inference_mode():
        w0 = (pipe.vae.encode(x0).latent_dist.mode() * 0.18215).to(dtype=DTYPE)
    _, zs, wts = inversion_forward_process(
        pipe, w0, etas=ETA, prompt="", cfg_scale=GUIDANCE, prog_bar=False, num_inference_steps=STEPS, ip_adapter_image_embeds=[id_inv]
    )
    w0, _ = inversion_reverse_process(
        pipe, xT=wts[STEPS - SKIP], etas=ETA, prompts=[""], cfg_scales=[GUIDANCE], prog_bar=False, zs=zs[: STEPS - SKIP],
        controller=None, ip_adapter_image_embeds=[id_emb], init_image=x0, mask_image=mask,
        generator=torch.manual_seed(SEED), mask_delay_steps=MASK_DELAY,
    )
    with torch.inference_mode():
        x = pipe.vae.decode(1 / 0.18215 * w0).sample
    out = image_grid(x if x.dim() == 4 else x[None])
    out_path = OUT / f"{stem}_nullface.png"
    out.save(out_path)
    a, b = embed(cv2.imread(str(src))), embed(cv2.cvtColor(np.array(out), cv2.COLOR_RGB2BGR))
    print(f"{stem}: ArcFace cosine source vs anonymised = {'no face' if b is None else f'{float(a @ b):+.3f}'}", flush=True)
