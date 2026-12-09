"""Test 14: what goes wrong if the hash is applied without the face model ("naive").

Same v3 seeds (source.py), two ways to turn each seed into a 512-number identity:
  naive     the hash's bytes, expanded with HKDF, read as numbers in [-1, 1] and scaled to length 1:
            a direction chosen uniformly at random in 512-d space
  manifold  the pipeline's persona: mu + V^T (sigma * z) on the synthetic-face statistics, length 1
Each is swapped into the unwarped, unedited photos with HyperSwap 1a (identity weight 1.0, as in the
pipeline), so identity is the only thing that differs. Local; no fal calls.

Reported per group: how close each vector sits to the average synthetic face (real faces share a
common direction; random vectors don't), how well the render lands on its target, how distinct the
three personas' renders are from each other on the same photo, and similarity to Zack.
"""

import json
from pathlib import Path

import cv2
import numpy as np
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from PIL import Image, ImageDraw, ImageFont

import flame_warp as fw
import flame_warp2 as f2
from source import SOURCE

OUT = Path(f"work/naive{SOURCE.suffix}")
OUT.mkdir(parents=True, exist_ok=True)
PHOTOS = fw.PHOTOS
P = fw.PERSONAS


def naive(seed):
    raw = HKDF(algorithm=hashes.SHA256(), length=512, salt=None, info=b"facehash-naive/arcface").derive(seed)
    v = np.frombuffer(raw, dtype=np.uint8).astype(np.float64) / 127.5 - 1.0  # 512 numbers in [-1, 1]
    return fw.unit(v)


vecs = {"naive": {p: naive(SOURCE.seed(p)) for p in P}, "manifold": {p: fw.vecs[p] for p in P}}

# real faces, for scale: how close do the SFHQ faces sit to their own average?
mean_dir = fw.unit(fw.mu)
real = [fw.emb(fw.buf, cv2.imread(str(f))) for f in sorted(Path("work/sfhq").glob("*.jpg"))[:200:10]]
real_to_mean = [float(e @ mean_dir) for e in real]

renders, rows = {}, []
for group, vs in vecs.items():
    for p, v in vs.items():
        for ph in PHOTOS:
            img = f2.hyperswap(fw.originals[ph], v.astype(np.float32), "hyperswap_1a_256", weight=f2.SWAP_WEIGHT)
            renders[(group, p, ph)] = img
            cv2.imwrite(str(OUT / f"{group}_{p}_{ph}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            e = fw.emb(fw.buf, img)
            rows.append({"group": group, "persona": p, "photo": ph, "emb": e, "to_target": float(e @ v),
                         "to_zack": float(e @ fw.zack_buf)})

summary = {"real_faces_to_mean": [round(min(real_to_mean), 3), round(max(real_to_mean), 3)]}
for group, vs in vecs.items():
    R = [r for r in rows if r["group"] == group]
    between = [float(a["emb"] @ b["emb"]) for ph in PHOTOS for a in R for b in R
               if a["photo"] == b["photo"] == ph and a["persona"] < b["persona"]]
    within = [float(a["emb"] @ b["emb"]) for p in P for a in R for b in R
              if a["persona"] == b["persona"] == p and a["photo"] < b["photo"]]
    summary[group] = {
        "vector_to_mean_face": [round(float(v @ mean_dir), 3) for v in vs.values()],
        "render_to_target": [round(min(r["to_target"] for r in R), 3), round(max(r["to_target"] for r in R), 3)],
        "different_personas_same_photo": round(float(np.mean(between)), 3),
        "same_persona_across_photos": round(float(np.mean(within)), 3),
        "to_zack_max": round(max(r["to_zack"] for r in R), 3),
    }
for r in rows:
    r.pop("emb")
json.dump({"summary": summary, "rows": rows}, open(OUT / "results.json", "w"), indent=1)
print(json.dumps(summary, indent=1))

# sheet: rows = photos; columns = original | naive p1..p3 | on the manifold p1..p3
S, LW, TOP, GAP = 260, 70, 58, 18
font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 18)
small = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 15)
W = LW + S + GAP + 3 * S + GAP + 3 * S
sheet = Image.new("RGB", (W, TOP + len(PHOTOS) * S), "white")
d = ImageDraw.Draw(sheet)
x_naive, x_man = LW + S + GAP, LW + S + GAP + 3 * S + GAP
d.text((LW + 6, 8), "original", fill="black", font=font)
d.text((x_naive + 6, 8), "naive: hash bytes used as the identity", fill="black", font=font)
d.text((x_man + 6, 8), "on the face manifold", fill="black", font=font)
for j, p in enumerate(P):
    d.text((x_naive + j * S + 6, 34), p, fill="#555", font=small)
    d.text((x_man + j * S + 6, 34), p, fill="#555", font=small)
for i, ph in enumerate(PHOTOS):
    y = TOP + i * S
    d.text((8, y + S // 2 - 9), f"photo {ph[-1]}", fill="black", font=small)
    tile = lambda img: Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).crop(fw.boxes[ph]).resize((S, S))  # noqa: E731
    sheet.paste(tile(fw.originals[ph]), (LW, y))
    for j, p in enumerate(P):
        sheet.paste(tile(renders[("naive", p, ph)]), (x_naive + j * S, y))
        sheet.paste(tile(renders[("manifold", p, ph)]), (x_man + j * S, y))
sheet.save(f"work/naive{SOURCE.suffix}_sheet.jpg", quality=88)
print(sheet.size)
