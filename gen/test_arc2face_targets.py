"""Test 1's target vectors (same code as test_arc2face.py), without loading the pipeline."""
import hashlib
import sys
from pathlib import Path

import cv2
import numpy as np
from insightface.app import FaceAnalysis

from paths import LOCAL as FH
sys.path.insert(0, str(FH))
from persona import gaussians, persona_seed  # noqa: E402

SECRET = hashlib.sha256(b"facehash-test-secret").digest()
TOKEN = hashlib.sha256(b"facehash-test-token").digest()
unit = lambda v: v / np.linalg.norm(v, axis=-1, keepdims=True)  # noqa: E731
b = np.load("work/arc2face/basis.npz")
mu, V, sigma = b["mu"], b["V"], b["sigma"]
personas = {p: unit(mu + (sigma * gaussians(persona_seed(SECRET, TOKEN, p), len(sigma), b"facehash-v2/arcface")) @ V) for p in ["p1", "p2", "p3", "p4"]}
_app = FaceAnalysis(name="antelopev2", root=".", providers=["CPUExecutionProvider"])
_app.prepare(ctx_id=-1, det_size=(640, 640))
_z = []
for p in sorted((FH / "in").glob("zack-normal-*.jpeg")):
    f = max(_app.get(cv2.imread(str(p))), key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
    _z.append(unit(f.embedding.astype(np.float64)))
zack_c = unit(np.mean(_z, axis=0))
print("basis axes:", len(sigma), "from", int(b["n"]), "synthetic faces")
