"""Test 12: the hash without the "plausible face" step ("monsters"). Local; no fal calls, no hair edit.

Same seeds as the persona (source.py), two shortcuts around the face model:
  raw identity  the inner-face vector is the hash's normal draws used as they are, unit(z) in 512-d,
                instead of mu + V^T (sigma * z) on the synthetic-face statistics
  shape x3/x6   the FLAME shape is the unclipped draw times 3 or 6 (FLAME's prior is N(0, I); the persona
                clips at ±3σ), from flame_geometry.py run with FACEHASH_SHAPE_SCALE=3 / 6
Columns: original | persona (warp + swap) | raw identity | shape x3 | shape x6 | shape x6 + raw identity.

    FACEHASH_SHAPE_SCALE=3 <local venv> flame_geometry.py; FACEHASH_SHAPE_SCALE=6 <local venv> flame_geometry.py
    .venv/bin/python test_monsters.py
"""

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import flame_warp as fw
from persona import gaussians
from source import SOURCE

OUT = Path(f"work/monsters{SOURCE.suffix}")
OUT.mkdir(parents=True, exist_ok=True)
PHOTOS = [ph for ph in ["zack-normal-03", "zack-normal-04"] if ph in fw.PHOTOS]

raw = {p: fw.unit(gaussians(SOURCE.seed(p), 512, b"facehash-v2/arcface")) for p in fw.PERSONAS}


def warped(ph, p, scale):
    geo = Path(f"work/flame{SOURCE.suffix}" + ("" if scale == 1 else f"_x{scale:g}"))
    mx, my = fw.warp_field(np.load(geo / f"{ph}_{p}.npz"))
    return cv2.remap(fw.originals[ph], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


COLS = [("original", None), ("persona", (1, "persona")), ("raw identity", (1, "raw")),
        ("shape ×3", (3, None)), ("shape ×6", (6, None)), ("shape ×6 + raw id", (6, "raw"))]
rows, tiles = [], {}
for ph in PHOTOS:
    for p in fw.PERSONAS:
        for name, spec in COLS:
            if spec is None:
                img = fw.originals[ph]
            else:
                scale, ident = spec
                img = warped(ph, p, scale)
                if ident:
                    try:
                        img = fw.swap(img, fw.vecs[p] if ident == "persona" else raw[p])
                    except ValueError:  # the detector finds no face in the warped head: keep the warp, record it
                        rows.append({"photo": ph, "persona": p, "column": name, "no_face": True})
                        ident = None
            tiles[(ph, p, name)] = img
            cv2.imwrite(str(OUT / f"{p}_{ph}_{name.replace(' ', '_').replace('×', 'x').replace('+', '')}.jpg"), img,
                        [cv2.IMWRITE_JPEG_QUALITY, 92])
            if spec and ident:
                eb = fw.emb(fw.buf, img)
                target = fw.vecs[p] if ident == "persona" else raw[p]
                rows.append({"photo": ph, "persona": p, "column": name, "to_target": float(eb @ target),
                             "to_zack": float(eb @ fw.zack_buf)})
json.dump(rows, open(OUT / "results.json", "w"), indent=1)
for r in rows:
    print(f"{r['photo'][-2:]} {r['persona']} {r['column']:18s} " + ("no face detected, swap skipped" if r.get("no_face")
          else f"to target {r['to_target']:+.3f}  to Zack {r['to_zack']:+.3f}"))
print("raw identity vectors vs the synthetic-face mean:",
      {p: round(float(v @ fw.unit(fw.mu)), 3) for p, v in raw.items()},
      " persona vectors:", {p: round(float(v @ fw.unit(fw.mu)), 3) for p, v in fw.vecs.items()})

S, LW, TOP = 230, 90, 30
font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 16)
sheet = Image.new("RGB", (LW + len(COLS) * S, TOP + len(PHOTOS) * len(fw.PERSONAS) * S), "white")
d = ImageDraw.Draw(sheet)
for j, (name, _) in enumerate(COLS):
    d.text((LW + j * S + 6, 6), name, fill="black", font=font)
r = 0
for ph in PHOTOS:
    x0, y0, x1, y1 = fw.boxes[ph]
    for p in fw.PERSONAS:
        y = TOP + r * S
        d.text((8, y + S // 2 - 8), f"{p} · {ph[-1]}", fill="black", font=font)
        for j, (name, _) in enumerate(COLS):
            t = Image.fromarray(cv2.cvtColor(tiles[(ph, p, name)], cv2.COLOR_BGR2RGB)).crop((x0, y0, x1, y1)).resize((S, S))
            sheet.paste(t, (LW + j * S, y))
        r += 1
sheet.save(f"work/monsters{SOURCE.suffix}_sheet.jpg", quality=88)
print(sheet.size)
