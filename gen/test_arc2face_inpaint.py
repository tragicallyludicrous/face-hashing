"""Test 16: the Arc2Face personas of test 15, swapped into the photos.

Test 15's manifold personas and the pipeline's personas share seeds and z, but not a space: Arc2Face's
basis is fitted in antelopev2's ArcFace (glintr100), the pipeline's in buffalo_l's (w600k_r50), so the
same z names different people. Here each Arc2Face portrait pair is embedded with buffalo_l (mean of the
two renders) and that identity is swapped into the unwarped, unedited photos with HyperSwap 1a at
weight 1.0, as in the pipeline. Local; no fal calls.

Reports: how the Arc2Face people relate to the pipeline personas of the same label; whether each swap
lands on its identity; and how much the swapped photo resembles the Arc2Face portrait, scored by both
recognition models (antelopev2 is the one that did not pick the identity).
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
OUT = Path(f"work/arc2face_inpaint{SOURCE.suffix}")
OUT.mkdir(parents=True, exist_ok=True)
P, PHOTOS, unit = fw.PERSONAS, fw.PHOTOS, fw.unit

portraits = {p: [cv2.imread(str(SRC / f"manifold_{p}_s{s}.png")) for s in (0, 1)] for p in P}
a2f_people = {p: unit(np.mean([fw.emb(fw.buf, im) for im in ims], axis=0)) for p, ims in portraits.items()}
a2f_people_a2f = {p: unit(np.mean([fw.emb(fw.a2f, im) for im in ims], axis=0)) for p, ims in portraits.items()}

summary = {"arc2face_person_vs_pipeline_persona": {f"{p}->{q}": round(float(a2f_people[p] @ fw.vecs[q]), 3)
                                                    for p in P for q in P}}
rows, swaps = [], {}
for p in P:
    for ph in PHOTOS:
        img = f2.hyperswap(fw.originals[ph], a2f_people[p].astype(np.float32), "hyperswap_1a_256", weight=f2.SWAP_WEIGHT)
        swaps[(p, ph)] = img
        cv2.imwrite(str(OUT / f"{p}_{ph}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        eb, ea = fw.emb(fw.buf, img), fw.emb(fw.a2f, img)
        rows.append({"persona": p, "photo": ph,
                     "buf_to_identity": round(float(eb @ a2f_people[p]), 3),
                     "a2f_to_portrait": round(float(ea @ a2f_people_a2f[p]), 3),
                     "buf_to_zack": round(float(eb @ fw.zack_buf), 3),
                     "a2f_to_zack": round(float(ea @ fw.zack_a2f), 3)})
        print(rows[-1], flush=True)
# a baseline for "same person" in each model: the two portraits of one persona, and Zack's photos vs his average
summary["portrait_pair_buf"] = [round(float(fw.emb(fw.buf, a) @ fw.emb(fw.buf, b)), 3) for a, b in portraits.values()]
summary["portrait_pair_a2f"] = [round(float(fw.emb(fw.a2f, a) @ fw.emb(fw.a2f, b)), 3) for a, b in portraits.values()]
json.dump({"summary": summary, "rows": rows}, open(OUT / "results.json", "w"), indent=1)
print(json.dumps(summary, indent=1))

# sheet: rows = personas; columns = Arc2Face portraits (2) | photo 3, 4, 9 swapped | originals in a top row
S, LW, TOP, GAP = 240, 60, 30, 16
font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 16)
W = LW + 2 * S + GAP + 3 * S
sheet = Image.new("RGB", (W, TOP + (len(P) + 1) * S + GAP), "white")
d = ImageDraw.Draw(sheet)
d.text((LW + 6, 6), "Arc2Face portraits", fill="black", font=font)
d.text((LW + 2 * S + GAP + 6, 6), "that identity swapped into my photos", fill="black", font=font)
tile = lambda img, ph: Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).crop(fw.boxes[ph]).resize((S, S))  # noqa: E731
for j, ph in enumerate(PHOTOS):
    sheet.paste(tile(fw.originals[ph], ph), (LW + 2 * S + GAP + j * S, TOP))
d.text((8, TOP + S // 2 - 8), "me", fill="black", font=font)
for i, p in enumerate(P):
    y = TOP + S + GAP + i * S
    d.text((8, y + S // 2 - 8), p, fill="black", font=font)
    for j, im in enumerate(portraits[p]):
        sheet.paste(Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)).resize((S, S)), (LW + j * S, y))
    for j, ph in enumerate(PHOTOS):
        sheet.paste(tile(swaps[(p, ph)], ph), (LW + 2 * S + GAP + j * S, y))
sheet.save(f"work/arc2face_inpaint{SOURCE.suffix}_sheet.jpg", quality=88)
print(sheet.size)
