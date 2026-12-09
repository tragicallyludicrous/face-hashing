"""Test 17: test 16's Arc2Face identities through the rest of the pipeline.

Holds the warp, the look edit and the paste-back fixed: reuses flame_warp2's nine cached 2K edits
(work/flame_warp2_v3/*_edit2k.png, no fal calls) and runs flame_warp2.finish on each, once with the stock
persona vector and once with the Arc2Face person of the same label (buffalo_l mean of test 15's two
manifold portraits). Only the swapped identity differs. The looks were chosen for the stock personas,
so hair and presentation may not suit the Arc2Face person.
"""

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import flame_warp as fw
import flame_warp2 as f2
from source import SOURCE

SRC = Path(f"work/naive_arc2face{SOURCE.suffix}")
EDITS = Path(f"work/flame_warp2{SOURCE.suffix}")
OUT = Path(f"work/arc2face_pipeline{SOURCE.suffix}")
OUT.mkdir(parents=True, exist_ok=True)
P, PHOTOS = fw.PERSONAS, fw.PHOTOS

portraits = {p: [cv2.imread(str(SRC / f"manifold_{p}_s{s}.png")) for s in (0, 1)] for p in P}
a2f_buf = {p: fw.unit(np.mean([fw.emb(fw.buf, im) for im in ims], axis=0)) for p, ims in portraits.items()}
a2f_a2f = {p: fw.unit(np.mean([fw.emb(fw.a2f, im) for im in ims], axis=0)) for p, ims in portraits.items()}
ids = {"stock": fw.vecs, "arc2face": a2f_buf}

finals, rows = {}, []
for p in P:
    for ph in PHOTOS:
        orig = fw.originals[ph]
        edited = cv2.resize(cv2.imread(str(EDITS / f"{p}_{ph}_edit2k.png")), (orig.shape[1], orig.shape[0]),
                            interpolation=cv2.INTER_AREA)
        finals[("edit", p, ph)] = edited
        for name, vs in ids.items():
            final, _, _ = f2.finish(p, edited, lambda im: f2.hyperswap(im, vs[p], "hyperswap_1a_256", weight=f2.SWAP_WEIGHT))
            finals[(name, p, ph)] = final
            cv2.imwrite(str(OUT / f"{name}_{p}_{ph}.jpg"), final, [cv2.IMWRITE_JPEG_QUALITY, 92])
            eb, ea = fw.emb(fw.buf, final), fw.emb(fw.a2f, final)
            rows.append({"identity": name, "persona": p, "photo": ph,
                         "buf_to_identity": round(float(eb @ vs[p]), 3),
                         "a2f_to_arc2face_portraits": round(float(ea @ a2f_a2f[p]), 3),
                         "buf_to_zack": round(float(eb @ fw.zack_buf), 3), "a2f_to_zack": round(float(ea @ fw.zack_a2f), 3)})
            print(rows[-1], flush=True)

summary = {}
for name in ids:
    R = [r for r in rows if r["identity"] == name]
    summary[name] = {k: [round(min(r[k] for r in R), 3), round(max(r[k] for r in R), 3)]
                     for k in ("buf_to_identity", "a2f_to_arc2face_portraits", "buf_to_zack", "a2f_to_zack")}
json.dump({"summary": summary, "rows": rows}, open(OUT / "results.json", "w"), indent=1)
print(json.dumps(summary, indent=1))

# sheet: rows = personas; Arc2Face portrait | then per photo: stock final | Arc2Face final
S, LW, TOP, GAP = 230, 50, 52, 14
font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 16)
small = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 14)
W = LW + S + GAP + len(PHOTOS) * (2 * S + GAP)
sheet = Image.new("RGB", (W, TOP + len(P) * S), "white")
d = ImageDraw.Draw(sheet)
d.text((LW + 6, 8), "Arc2Face portrait", fill="black", font=font)
for j, ph in enumerate(PHOTOS):
    x = LW + S + GAP + j * (2 * S + GAP)
    d.text((x + 6, 8), f"photo {ph[-1]}", fill="black", font=font)
    d.text((x + 6, 30), "pipeline persona", fill="#555", font=small)
    d.text((x + S + 6, 30), "Arc2Face identity", fill="#555", font=small)
for i, p in enumerate(P):
    y = TOP + i * S
    d.text((8, y + S // 2 - 8), p, fill="black", font=font)
    sheet.paste(Image.fromarray(cv2.cvtColor(portraits[p][0], cv2.COLOR_BGR2RGB)).resize((S, S)), (LW, y))
    for j, ph in enumerate(PHOTOS):
        x0, y0, x1, y1 = fw.boxes[ph]
        pad = int(0.2 * (x1 - x0))
        Himg, Wimg = fw.originals[ph].shape[:2]
        box = (max(x0 - pad, 0), max(y0 - pad, 0), min(x1 + pad, Wimg), min(y1 + pad, Himg))
        x = LW + S + GAP + j * (2 * S + GAP)
        for k, name in enumerate(ids):
            tile = Image.fromarray(cv2.cvtColor(finals[(name, p, ph)], cv2.COLOR_BGR2RGB)).crop(box).resize((S, S))
            sheet.paste(tile, (x + k * S, y))
sheet.save(f"work/arc2face_pipeline{SOURCE.suffix}_sheet.jpg", quality=88)
print(sheet.size)
