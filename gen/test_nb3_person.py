"""Test 18: whole-person replacement with Nano Banana 3 (google/nano-banana-3/edit on fal).

Two images per call: the photo, and the persona's Arc2Face portrait (test 15, manifold, render seed 0)
as the identity reference. The prompt asks for the whole person to be replaced (face, hair, skin, ears,
neck, build, clothes) while keeping pose, head angle, expression, gaze, framing, lighting and background.
  masked  with mask_url: only the person region (face parser's person labels + the persona FLAME head
          render from fullswap_cond.py, dilated) may change; the rest is kept pixel for pixel
  free    no mask: the model decides what to change
1K resolution, 18 calls. Cached per output with a .prompt.txt sidecar, like flame_warp2.edit_look.
NB3_REF=naive uses test 15's naive portraits (hash bytes used directly, off the face manifold) instead,
writing to work/nb3_person<suffix>_naive.
"""

import json
import os
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import fal_client
import numpy as np
from insightface.app import FaceAnalysis
from PIL import Image, ImageDraw, ImageFont

import flame_warp2 as f2  # face parser; loads the fal key
from source import SOURCE  # noqa: F401  (puts local/ on the path for persona)
from persona import gaussians

MODEL = "google/nano-banana-3/edit"
PHOTOS = ["zack-normal-03", "zack-normal-04", "zack-normal-09"]
P = SOURCE.labels
REFSET = os.environ.get("NB3_REF", "manifold")
assert REFSET in ("manifold", "naive")
OUT = Path(f"work/nb3_person{SOURCE.suffix}" + ("" if REFSET == "manifold" else "_naive"))
OUT.mkdir(parents=True, exist_ok=True)
REF = Path(f"work/naive_arc2face{SOURCE.suffix}")
COND = Path(f"work/fullswap{SOURCE.suffix}/cond")
unit = lambda v: v / np.linalg.norm(v)  # noqa: E731

PROMPT = ("Replace the person in the first image completely with the person shown in the second image: their face, "
          "facial features, hair, skin tone, ears, neck and build. Dress them in different, plain everyday clothes. "
          "Nothing of the original person's face, hair, beard, glasses or clothing should remain. Keep exactly the "
          "first image's pose, head angle, facial expression, mouth shape, gaze direction, camera angle, framing, "
          "lighting and background. Photorealistic, same photo, the new person lit by the same light as the scene.")

a2f = FaceAnalysis(name="antelopev2", root=".", providers=["CPUExecutionProvider"])
a2f.prepare(ctx_id=-1, det_size=(640, 640))


def emb(img):
    m = max(img.shape[:2]) // 4
    fs = a2f.get(cv2.copyMakeBorder(img, m, m, m, m, cv2.BORDER_REPLICATE))
    if not fs:
        return None
    return unit(max(fs, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1])).embedding.astype(np.float64))


b = np.load("work/arc2face/basis.npz")
if REFSET == "manifold":
    ids = {p: unit(b["mu"] + (b["sigma"] * gaussians(SOURCE.seed(p), len(b["sigma"]), b"facehash-v2/arcface")) @ b["V"])
           for p in P}
else:  # as in test_naive_arc2face.naive (importing that module would re-render)
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.kdf.hkdf import HKDF
    ids = {p: unit(np.frombuffer(HKDF(algorithm=hashes.SHA256(), length=512, salt=None, info=b"facehash-naive/arcface")
                                 .derive(SOURCE.seed(p)), dtype=np.uint8).astype(np.float64) / 127.5 - 1.0) for p in P}
originals = {ph: cv2.imread(f"work/flame{SOURCE.suffix}/{ph}.png") for ph in PHOTOS}
zack = unit(np.mean([emb(im) for im in originals.values()], axis=0))

# inputs: photo PNG (no EXIF), reference portrait, and per (photo, persona) the binary mask
uploads = {}
for ph, img in originals.items():
    cv2.imwrite(str(OUT / f"{ph}.png"), img)
    person = (f2.parse(img) > 0).astype(np.uint8)
    H, W = img.shape[:2]
    for p in P:
        head = (np.abs(cv2.imread(str(COND / f"{ph}_{p}.png")).astype(int) - 128).sum(2) > 6).astype(np.uint8)
        region = cv2.dilate(np.maximum(person, head), np.ones((3, 3), np.uint8), iterations=max(H, W) // 60)
        cv2.imwrite(str(OUT / f"{ph}_{p}_mask.png"), region * 255)


def url(path):
    if path not in uploads:
        uploads[path] = fal_client.upload_file(str(path))
    return uploads[path]


def run(job):
    ph, p, variant = job
    dest = OUT / f"{ph}_{p}_{variant}.png"
    sidecar = dest.with_suffix(".prompt.txt")
    if not (dest.exists() and sidecar.exists() and sidecar.read_text() == PROMPT):
        args = {"prompt": PROMPT, "image_urls": [url(OUT / f"{ph}.png"), url(REF / f"{REFSET}_{p}_s0.png")],
                "resolution": "1K", "output_format": "png", "seed": 0}
        if variant == "masked":
            args["mask_url"] = url(OUT / f"{ph}_{p}_mask.png")
        r = fal_client.subscribe(MODEL, arguments=args)
        urllib.request.urlretrieve(r["images"][0]["url"], dest)
        sidecar.write_text(PROMPT)
    return job, cv2.resize(cv2.imread(str(dest)), originals[ph].shape[1::-1], interpolation=cv2.INTER_AREA)


jobs = [(ph, p, v) for ph in PHOTOS for p in P for v in ("masked", "free")]
for ph in PHOTOS:  # upload shared inputs once, before the threads
    url(OUT / f"{ph}.png")
for p in P:
    url(REF / f"{REFSET}_{p}_s0.png")
with ThreadPoolExecutor(6) as ex:
    out = dict(ex.map(run, jobs))

# to_persona: the hashed identity vector the portrait was drawn from; to_portrait: the reference image NB3
# actually saw (how faithfully it copied it); to_zack: Zack's average. All antelopev2.
portrait = {p: emb(cv2.imread(str(REF / f"{REFSET}_{p}_s0.png"))) for p in P}
rows = []
for (ph, p, v), im in out.items():
    e = emb(im)
    score = lambda ref: None if e is None or ref is None else round(float(e @ ref), 3)  # noqa: E731
    rows.append({"photo": ph, "persona": p, "variant": v, "to_persona": score(ids[p]),
                 "to_portrait": score(portrait[p]), "to_zack": score(zack)})
    print(rows[-1], flush=True)
json.dump(rows, open(OUT / "results.json", "w"), indent=1)

# sheet: rows = personas; reference | per photo: masked | free; top row = originals
S, LW, TOP, GAP = 240, 50, 52, 14
font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 16)
small = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 14)
W = LW + S + GAP + len(PHOTOS) * (2 * S + GAP)
sheet = Image.new("RGB", (W, TOP + (len(P) + 1) * S + GAP), "white")
d = ImageDraw.Draw(sheet)
d.text((LW + 6, 8), "reference (Arc2Face)", fill="black", font=font)


def tile(img, ph):
    f = f2.fw.largest(f2.fw.buf, originals[ph])
    m = max(img.shape[:2]) // 4
    x0, y0, x1, y1 = f.bbox - m
    side = 2.2 * max(x1 - x0, y1 - y0)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2 + 0.1 * (y1 - y0)
    H, W = img.shape[:2]
    box = (int(max(cx - side / 2, 0)), int(max(cy - side / 2, 0)), int(min(cx + side / 2, W)), int(min(cy + side / 2, H)))
    return Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).crop(box).resize((S, S))


for j, ph in enumerate(PHOTOS):
    x = LW + S + GAP + j * (2 * S + GAP)
    d.text((x + 6, 8), f"photo {ph[-1]}", fill="black", font=font)
    d.text((x + 6, 30), "masked", fill="#555", font=small)
    d.text((x + S + 6, 30), "no mask", fill="#555", font=small)
    sheet.paste(tile(originals[ph], ph), (x, TOP))
for i, p in enumerate(P):
    y = TOP + S + GAP + i * S
    d.text((8, y + S // 2 - 8), p, fill="black", font=font)
    sheet.paste(Image.open(REF / f"{REFSET}_{p}_s0.png").convert("RGB").resize((S, S)), (LW, y))
    for j, ph in enumerate(PHOTOS):
        x = LW + S + GAP + j * (2 * S + GAP)
        sheet.paste(tile(out[(ph, p, "masked")], ph), (x, y))
        sheet.paste(tile(out[(ph, p, "free")], ph), (x + S, y))
sheet.save(f"{OUT}_sheet.jpg", quality=88)
print(sheet.size)
