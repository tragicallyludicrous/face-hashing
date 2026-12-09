"""Export test 15's Arc2Face renders as the TL-Lab post's step-3 (naive) and step-4 (manifold) figures.

Each figure: the input (a mosaic of the nine enrollment photos the personas are hashed from), then one
column per persona with its two renders (render seeds 0 and 1). Also prints the scores the captions quote
(antelopev2, Arc2Face's recognition model): each render vs the vector it was drawn from, and the two
renders of one persona vs each other.

    cd <data dir> && FACEHASH_LABELS=p1,p2,p3,p11 .venv/bin/python "<face-hashing>/gen/export_arc2face_strips.py" ~/code/TL-Lab
"""

import sys
from pathlib import Path

import cv2
import numpy as np
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from insightface.app import FaceAnalysis
from PIL import Image, ImageDraw, ImageFont

from paths import LOCAL
from source import SOURCE  # noqa: E402  (puts local/ on the path for persona)
from persona import gaussians  # noqa: E402

DEST = Path(sys.argv[1]).expanduser() / "src/assets/face-hashing/sheets"
SRC = Path(f"work/naive_arc2face{SOURCE.suffix}")
P = SOURCE.labels
ENROLLMENT = [LOCAL / "in" / f"zack-normal-{i:02d}.jpeg" for i in range(1, 10)]
S, TOP = 256, 30
unit = lambda v: v / np.linalg.norm(v)  # noqa: E731

app = FaceAnalysis(name="antelopev2", root=".", providers=["CPUExecutionProvider"])
app.prepare(ctx_id=-1, det_size=(640, 640))


def emb(img):
    m = img.shape[0] // 3
    fs = app.get(cv2.copyMakeBorder(img, m, m, m, m, cv2.BORDER_REPLICATE))
    return unit(max(fs, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1])).embedding)


b = np.load("work/arc2face/basis.npz")
vecs = {
    "naive": {p: unit(np.frombuffer(HKDF(algorithm=hashes.SHA256(), length=512, salt=None, info=b"facehash-naive/arcface")
                                    .derive(SOURCE.seed(p)), dtype=np.uint8) / 127.5 - 1) for p in P},
    "manifold": {p: unit(b["mu"] + (b["sigma"] * gaussians(SOURCE.seed(p), len(b["sigma"]), b"facehash-v2/arcface")) @ b["V"])
                 for p in P},
}


def square(path, side):
    im = Image.open(path).convert("RGB")
    w, h = im.size
    c = min(w, h)
    return im.crop(((w - c) // 2, (h - c) // 2, (w - c) // 2 + c, (h - c) // 2 + c)).resize((side, side))


mosaic = Image.new("RGB", (2 * S, 2 * S), "white")
cell = 2 * S // 3
for i, path in enumerate(ENROLLMENT):
    mosaic.paste(square(path, cell), ((i % 3) * cell, (i // 3) * cell))

font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 18)
for group, vs in vecs.items():
    sheet = Image.new("RGB", ((2 + len(P)) * S + 16, TOP + 2 * S), "white")
    d = ImageDraw.Draw(sheet)
    d.text((6, 6), "input: my enrollment (9 photos)", fill="black", font=font)
    sheet.paste(mosaic, (0, TOP))
    for j, p in enumerate(P):
        x = 2 * S + 16 + j * S
        d.text((x + 6, 6), f"persona {p}", fill="black", font=font)
        r = [cv2.imread(str(SRC / f"{group}_{p}_s{s}.png")) for s in (0, 1)]
        for k, im in enumerate(r):
            sheet.paste(Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)).resize((S, S)), (x, TOP + k * S))
        e = [emb(im) for im in r]
        print(group, p, "render vs vector", [round(float(x @ vs[p]), 2) for x in e], "renders vs each other", round(float(e[0] @ e[1]), 2))
    sheet.save(DEST / f"arc2face_{group}.jpg", quality=86)
    print(group, sheet.size)
