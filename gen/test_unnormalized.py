"""Test 13: the persona's identity vector with and without its final L2 normalisation.

Same warped photo, same draw u = mu + V^T (sigma * z) from the synthetic-face statistics, fed straight
to HyperSwap 1a (FaceFusion's path takes the vector as given; identity weight 0.5, so nothing is blended
in). Columns: unit(u), the pipeline's input | u as drawn | k * unit(u) for larger k, to see what length
alone does. Local; no fal calls, no hair edit. Scores are buffalo_l cosine, which ignores length.
"""

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import flame_warp as fw
import flame_warp2 as f2
from persona import gaussians
from source import SOURCE

OUT = Path(f"work/unnormalized{SOURCE.suffix}")
OUT.mkdir(parents=True, exist_ok=True)
PHOTOS = [ph for ph in ["zack-normal-03", "zack-normal-04"] if ph in fw.PHOTOS]

u = {p: fw.mu + (fw.sigma * gaussians(SOURCE.seed(p), len(fw.sigma), b"facehash-v2/arcface")) @ fw.V for p in fw.PERSONAS}
COLS = [("unit(u)", lambda v: fw.unit(v)), ("u, unnormalised", lambda v: v),
        ("2 · unit(u)", lambda v: 2 * fw.unit(v)), ("4 · unit(u)", lambda v: 4 * fw.unit(v)),
        ("8 · unit(u)", lambda v: 8 * fw.unit(v))]
print("length of u:", {p: round(float(np.linalg.norm(v)), 3) for p, v in u.items()})

rows, tiles = [], {}
for ph in PHOTOS:
    for p in fw.PERSONAS:
        mx, my = fw.warp_field(np.load(fw.GEO / f"{ph}_{p}.npz"))
        warped = cv2.remap(fw.originals[ph], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        tiles[(ph, p, "warped photo")] = warped
        for name, fn in COLS:
            img = f2.hyperswap(warped, fn(u[p]).astype(np.float32), "hyperswap_1a_256", weight=0.5)
            tiles[(ph, p, name)] = img
            cv2.imwrite(str(OUT / f"{p}_{ph}_{name.replace(' ', '').replace('·', 'x').replace(',', '')}.jpg"), img,
                        [cv2.IMWRITE_JPEG_QUALITY, 92])
            try:
                eb = fw.emb(fw.buf, img)
                rows.append({"photo": ph, "persona": p, "input": name, "to_target": float(eb @ fw.unit(u[p])),
                             "to_zack": float(eb @ fw.zack_buf)})
            except ValueError:
                rows.append({"photo": ph, "persona": p, "input": name, "no_face": True})
json.dump(rows, open(OUT / "results.json", "w"), indent=1)
for r in rows:
    print(f"{r['photo'][-2:]} {r['persona']} {r['input']:16s} " + ("no face detected" if r.get("no_face")
          else f"to target {r['to_target']:+.3f}  to Zack {r['to_zack']:+.3f}"))

S, LW, TOP = 230, 90, 30
names = ["warped photo"] + [n for n, _ in COLS]
font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 16)
sheet = Image.new("RGB", (LW + len(names) * S, TOP + len(PHOTOS) * len(fw.PERSONAS) * S), "white")
d = ImageDraw.Draw(sheet)
for j, n in enumerate(names):
    d.text((LW + j * S + 6, 6), n, fill="black", font=font)
r = 0
for ph in PHOTOS:
    for p in fw.PERSONAS:
        y = TOP + r * S
        d.text((8, y + S // 2 - 8), f"{p} · {ph[-1]}", fill="black", font=font)
        for j, n in enumerate(names):
            t = Image.fromarray(cv2.cvtColor(tiles[(ph, p, n)], cv2.COLOR_BGR2RGB)).crop(fw.boxes[ph]).resize((S, S))
            sheet.paste(t, (LW + j * S, y))
        r += 1
sheet.save(f"work/unnormalized{SOURCE.suffix}_sheet.jpg", quality=88)
print(sheet.size)
