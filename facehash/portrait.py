"""Arc2Face: draw a whole face from an identity vector alone (SD 1.5 + Arc2Face's UNet and encoder)."""

from __future__ import annotations

from functools import cache

import numpy as np
import torch
from diffusers import DPMSolverMultistepScheduler, StableDiffusionPipeline, UNet2DConditionModel

from .arc2face import CLIPTextModelWrapper, project_face_embs
from .paths import MODELS

BASE = "stable-diffusion-v1-5/stable-diffusion-v1-5"
DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32


@cache
def _pipeline():
    encoder = CLIPTextModelWrapper.from_pretrained(MODELS, subfolder="encoder", torch_dtype=DTYPE)
    unet = UNet2DConditionModel.from_pretrained(MODELS, subfolder="arc2face", torch_dtype=DTYPE)
    pipe = StableDiffusionPipeline.from_pretrained(BASE, text_encoder=encoder, unet=unet, torch_dtype=DTYPE,
                                                   safety_checker=None)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    return pipe.to(DEVICE)


def render(identity: np.ndarray, seed: int = 0, steps: int = 25, guidance: float = 3.0):
    """A 512x512 PIL portrait of the identity. `seed` only varies the rendering (pose, light,
    background); the person comes from `identity`."""
    pipe = _pipeline()
    emb = project_face_embs(pipe, torch.tensor(np.asarray(identity)[None], dtype=DTYPE, device=DEVICE))
    return pipe(prompt_embeds=emb, num_inference_steps=steps, guidance_scale=guidance,
                generator=torch.Generator(device="cpu").manual_seed(seed)).images[0]
