"""The face manifold: mean, principal directions and spread of synthetic faces' identity vectors.

Synthetic Faces High Quality (SFHQ, bitmind/SyntheticFacesHQ on Hugging Face) is fully synthetic,
so no real person's face goes into the basis. Two small sample zips give about 1,500 faces.
"""

from __future__ import annotations

import io
import zipfile

import cv2
import numpy as np
from huggingface_hub import hf_hub_download
from PIL import Image

from .faces import embed
from .paths import BASIS

DATASET = "bitmind/SyntheticFacesHQ"
ZIPS = ("small-sample.zip", "small-sample-4.zip")


def synthetic_faces(zips=ZIPS, max_size=512):
    for name in zips:
        with zipfile.ZipFile(hf_hub_download(DATASET, name, repo_type="dataset")) as z:
            for entry in z.namelist():
                if entry.startswith("__MACOSX") or not entry.lower().endswith((".jpg", ".jpeg", ".png")):
                    continue
                img = Image.open(io.BytesIO(z.read(entry))).convert("RGB")
                img.thumbnail((max_size, max_size))
                yield cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)


def fit(E, var=0.95):
    """E: (N, D) unit vectors -> mu (D,), V (k, D), sigma (k,), keeping the principal axes that hold
    `var` of the variance."""
    E = np.asarray(E, np.float64)
    mu = E.mean(0)
    _, S, Vt = np.linalg.svd(E - mu, full_matrices=False)
    ev = S**2 / (len(E) - 1)
    k = int(np.searchsorted(np.cumsum(ev) / ev.sum(), var) + 1)
    return mu, Vt[:k], np.sqrt(ev[:k])


def build(out=BASIS):
    E = [e for img in synthetic_faces() if (e := embed(img)) is not None]
    mu, V, sigma = fit(E)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, mu=mu, V=V, sigma=sigma, n=len(E))
    print(f"basis from {len(E)} synthetic faces: {len(sigma)} directions hold 95% of the variance -> {out}")


def load(path=BASIS):
    if not path.exists():
        raise SystemExit(f"no basis at {path}: run `python -m facehash basis` first")
    b = np.load(path)
    return {k: b[k].astype(np.float64) for k in ("mu", "V", "sigma")}
