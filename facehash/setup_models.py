"""Download the model weights into MODELS (about 4.5 GB; SD 1.5's VAE and tokenizer are fetched by
diffusers on first use)."""

from __future__ import annotations

import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

from huggingface_hub import hf_hub_download

from .paths import MODELS

ARC2FACE = ["arc2face/config.json", "arc2face/diffusion_pytorch_model.safetensors",
            "encoder/config.json", "encoder/pytorch_model.bin", "arcface.onnx"]
ANTELOPEV2 = "https://github.com/deepinsight/insightface/releases/download/v0.7/antelopev2.zip"
BISENET = "https://github.com/facefusion/facefusion-assets/releases/download/models-3.0.0/bisenet_resnet_34.onnx"


def _fetch(url: str, dest: Path):
    print(f"downloading {url}")
    with urllib.request.urlopen(url) as r, open(dest, "wb") as f:
        shutil.copyfileobj(r, f)


def main():
    ante = MODELS / "antelopev2"
    ante.mkdir(parents=True, exist_ok=True)
    for name in ARC2FACE:
        if name == "arcface.onnx":
            if not (ante / name).exists():
                shutil.copy(hf_hub_download("FoivosPar/Arc2Face", name), ante / name)
        elif not (MODELS / name).exists():
            hf_hub_download("FoivosPar/Arc2Face", name, local_dir=MODELS)
    if not (ante / "scrfd_10g_bnkps.onnx").exists():
        with tempfile.TemporaryDirectory() as tmp:
            z = Path(tmp) / "antelopev2.zip"
            _fetch(ANTELOPEV2, z)
            with zipfile.ZipFile(z) as zf:
                member = next(n for n in zf.namelist() if n.endswith("scrfd_10g_bnkps.onnx"))
                (ante / "scrfd_10g_bnkps.onnx").write_bytes(zf.read(member))
    if not (MODELS / "bisenet_resnet_34.onnx").exists():
        _fetch(BISENET, MODELS / "bisenet_resnet_34.onnx")
    print(f"models ready in {MODELS}")
